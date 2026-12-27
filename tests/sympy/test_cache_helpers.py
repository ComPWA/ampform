from __future__ import annotations

import logging
import os
import pickle
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from concurrent.futures import ThreadPoolExecutor
from textwrap import dedent
from threading import Event
from typing import TYPE_CHECKING

import pytest
import qrules
import sympy as sp
from frozendict import frozendict
from sympy.core.cache import clear_cache

import ampform
from ampform._qrules import get_qrules_version
from ampform.dynamics import BreitWigner, EnergyDependentWidth
from ampform.dynamics.builder import RelativisticBreitWignerBuilder
from ampform.dynamics.phasespace import (
    PhaseSpaceFactor,
    PhaseSpaceFactorAbs,
    PhaseSpaceFactorComplex,
)
from ampform.sympy import _cache
from ampform.sympy._cache import (
    cache_to_disk,
    get_readable_hash,
    make_hashable,
    to_bytes,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from _typeshed import SupportsWrite
    from qrules.transition import SpinFormalism

    from ampform.dynamics.phasespace import PhaseSpaceFactorProtocol


def describe_cache_to_disk():
    def it_writes_atomically(tmp_path: Path, monkeypatch: MonkeyPatch):
        monkeypatch.setattr(_cache, "_get_cache_dir", lambda: tmp_path)
        monkeypatch.delenv("NO_CACHE", raising=False)
        first_write_started = Event()
        continue_first_write = Event()
        dump_calls = 0

        def dump_in_two_steps(value: Any, stream: SupportsWrite[bytes]) -> None:
            nonlocal dump_calls
            dump_calls += 1
            data = pickle.dumps(value)
            if dump_calls == 1:
                stream.write(data[:1])
                first_write_started.set()
                continue_first_write.wait(timeout=5)
                stream.write(data[1:])
            else:
                stream.write(data)

        @cache_to_disk(dump_function=dump_in_two_steps)
        def cached_function():
            return "result"

        with ThreadPoolExecutor(max_workers=1) as executor:
            first_result = executor.submit(cached_function)
            try:
                assert first_write_started.wait(timeout=5)
                assert cached_function() == "result"
            finally:
                continue_first_write.set()
            assert first_result.result(timeout=5) == "result"

        assert not list(tmp_path.rglob("*.tmp"))
        cache_files = [path for path in tmp_path.rglob("*") if path.is_file()]
        assert len(cache_files) == 1
        assert pickle.loads(cache_files[0].read_bytes()) == "result"

    @pytest.mark.parametrize("corrupt_data", [b"", b"not a pickle"])
    def it_repairs_corrupt_file(
        corrupt_data: bytes, tmp_path: Path, monkeypatch: MonkeyPatch
    ):
        monkeypatch.setattr(_cache, "_get_cache_dir", lambda: tmp_path)
        monkeypatch.delenv("NO_CACHE", raising=False)
        call_count = 0

        @cache_to_disk
        def cached_function():
            nonlocal call_count
            call_count += 1
            return "result"

        assert cached_function() == "result"
        cache_files = [path for path in tmp_path.rglob("*") if path.is_file()]
        assert len(cache_files) == 1
        cache_files[0].write_bytes(corrupt_data)

        assert cached_function() == "result"
        assert cached_function() == "result"
        assert call_count == 2

    @pytest.mark.parametrize(
        ("package", "new_version", "expected_calls"),
        [
            ("dependency", "0.5.1.dev6+g9b4608a83", 1),
            ("dependency", "0.5.1.dev24+g3c1b3cec", 2),
            ("dependency", "0.5.1", 2),
            ("own_package", "0.5.1.dev24+g3c1b3cec", 1),
            ("own_package", "0.5.2", 2),
        ],
    )
    def it_is_invalidated_by_versions(
        package: str,
        new_version: str,
        expected_calls: int,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
    ):
        monkeypatch.setattr(_cache, "_get_cache_dir", lambda: tmp_path)
        monkeypatch.delenv("NO_CACHE", raising=False)
        versions = dict.fromkeys(["dependency", "own_package"], "0.5.1.dev6+g9b4608a83")
        monkeypatch.setattr(_cache, "version", versions.__getitem__)
        monkeypatch.setattr(
            _cache, "_package_with_version", _cache._package_with_version.__wrapped__
        )
        call_count = 0

        def function():
            nonlocal call_count
            call_count += 1
            return "result"

        function.__module__ = "own_package.module"
        cache_to_disk(dependencies=["dependency"])(function)()
        versions[package] = new_version
        cache_to_disk(dependencies=["dependency"])(function)()
        assert call_count == expected_calls


def describe_make_hashable():
    def it_ignores_set_and_dict_order():
        forward = make_hashable({"beta": {"b", "a"}, "alpha": {2, 1}})
        backward = make_hashable({"alpha": {1, 2}, "beta": {"a", "b"}})
        assert to_bytes(forward) == to_bytes(backward)

    def it_sorts_items_of_mixed_types():
        forward = make_hashable({1, "a", (2, 3)})
        backward = make_hashable({(2, 3), "a", 1})
        assert to_bytes(forward) == to_bytes(backward)

    def it_distinguishes_a_set_from_a_sequence():
        assert to_bytes(make_hashable({1, 2})) != to_bytes(make_hashable((1, 2)))

    @pytest.mark.parametrize("seed", ["0", "1", "12345"])
    def it_hashes_string_sets_identically_across_hash_seeds(seed: str):
        obj = {"x": {"a", "b", "c"}, "y": ("d", "e")}
        source = dedent("""
            from ampform.sympy._cache import get_readable_hash, make_hashable

            obj = {"x": {"a", "b", "c"}, "y": ("d", "e")}
            print(get_readable_hash(make_hashable(obj)))
        """)
        output = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [sys.executable, "-c", source],
            capture_output=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
            text=True,
        )
        assert output.stdout.strip() == get_readable_hash(make_hashable(obj))


def describe_get_readable_hash():
    def it_preserves_variant_hashes_across_processes_and_cache_states():
        script = dedent("""\
            import pickle
            import sympy as sp
            from sympy.core.cache import clear_cache
            from ampform.dynamics import BreitWigner, EnergyDependentWidth
            from ampform.dynamics.phasespace import PhaseSpaceFactorSWave
            from ampform.sympy import argument, unevaluated
            from ampform.sympy._cache import get_readable_hash, to_bytes

            @unevaluated(implement_doit=False)
            class ConventionExpr(sp.Expr):
                x: sp.Expr
                normalize: bool = argument(default=True, sympify=False)
                numerator: str = argument(default="mass-width", sympify=False)

            x, y = sp.symbols("x y")
            expressions = [
                ConventionExpr(x + y, normalize=normalize, numerator=numerator)
                for normalize in (True, False)
                for numerator in ("mass-width", "unity")
            ]
            expressions += [
                cls(x, 1, 1, 0, 0, 0, 1, phsp_factor=PhaseSpaceFactorSWave)
                for cls in (BreitWigner, EnergyDependentWidth)
            ]
            hashes = []
            for expr in expressions:
                original = to_bytes(expr)
                expr.func
                clear_cache()
                rebuilt = expr.func(*expr.args)
                assert type(rebuilt) is type(expr)
                assert to_bytes(rebuilt) == original
                assert pickle.loads(original) == expr
                shared = sp.Tuple(expr, expr)
                separate = sp.Tuple(expr, rebuilt)
                assert to_bytes(shared) == to_bytes(separate)
                hashes.append(get_readable_hash(separate))
            assert len(set(hashes)) == len(expressions)
            print(hashes)
            """)
        results = []
        for seed, cache_size in [("0", "1000"), ("1", "1"), ("12345", "0")]:
            output = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                [sys.executable, "-c", script],
                check=True,
                capture_output=True,
                text=True,
                env={
                    **os.environ,
                    "PYTHONHASHSEED": seed,
                    "SYMPY_CACHE_SIZE": cache_size,
                },
            )
            results.append(output.stdout.strip())
        assert len(set(results)) == 1

    @pytest.mark.parametrize(
        ("expected_hash", "assumptions"),
        [
            ("238baa6", dict()),
            ("72a46dd", dict(real=True)),
            ("f34cac7", dict(rational=True)),
        ],
        ids=["symbol", "symbol-real", "symbol-rational"],
    )
    def it_hashes_symbol_assumptions(
        assumptions: dict, expected_hash: str, caplog: LogCaptureFixture
    ):
        caplog.set_level(logging.WARNING)
        x, y = sp.symbols("x y", **assumptions)
        expr = x**2 + y
        h = get_readable_hash(expr)[:7]
        assert h == expected_hash
        assert not caplog.text

    def it_hashes_energy_dependent_widths_consistently():
        angular_momentum = sp.Symbol("L", integer=True)
        s, m0, w0, m_a, m_b, d = sp.symbols("s m0 Gamma0 m_a m_b d", nonnegative=True)
        expr = EnergyDependentWidth(
            s=s,
            mass0=m0,
            gamma0=w0,
            m_a=m_a,
            m_b=m_b,
            angular_momentum=angular_momentum,
            meson_radius=d,
        )
        h = get_readable_hash(expr)[:7]
        assert h == "1b63a45"

    @pytest.mark.parametrize(
        ("expected_hash", "obj"),
        [
            ("a36cb47", b"raw bytes"),
            ("cb5e378", "a string"),
            ("dc0dafb", (1, "a", (2, 3))),
            ("af94f10", frozendict({"b": 2, "a": 1})),
            ("d7210d2", frozendict({"x": frozenset({1, 2, 3}), "y": (4, 5)})),
        ],
        ids=["bytes", "str", "tuple", "frozendict", "nested"],
    )
    def it_hashes_containers(expected_hash: str, obj: Any):
        assert get_readable_hash(obj)[:7] == expected_hash

    def it_ignores_how_sub_expressions_are_shared():
        """Equal expressions must hash the same, however SymPy shared their parts.

        SymPy returns a cached instance for an equal expression, but its cache is a
        bounded LRU, so an expression can end up with either one shared sub-expression
        or two equal ones depending on what was built before it.
        """
        x, y = sp.symbols("x y")
        shared = sp.sqrt(x**2 + y**2)
        with_one_instance = shared + y * shared
        clear_cache()
        duplicate = sp.sqrt(x**2 + y**2)
        with_two_instances = shared + y * duplicate

        assert with_one_instance == with_two_instances
        assert to_bytes(with_one_instance) == to_bytes(with_two_instances)

    @pytest.mark.parametrize("expression_type", [EnergyDependentWidth, BreitWigner])
    def it_distinguishes_phase_space_factors(expression_type):
        """Arguments that are not sympified must still reach the hash."""
        s, m0, w0, m_a, m_b, d = sp.symbols("s m0 Gamma0 m_a m_b d", nonnegative=True)
        angular_momentum = sp.Symbol("L", integer=True)

        def make_width(phsp_factor: PhaseSpaceFactorProtocol) -> sp.Expr:
            return expression_type(
                s,
                m0,
                w0,
                m_a,
                m_b,
                angular_momentum=angular_momentum,
                meson_radius=d,
                phsp_factor=phsp_factor,
            )

        hashes = {
            get_readable_hash(make_width(phsp_factor))
            for phsp_factor in (
                PhaseSpaceFactor,
                PhaseSpaceFactorAbs,
                PhaseSpaceFactorComplex,
            )
        }
        assert len(hashes) == 3


def describe_large_hash():
    initial_state = [("J/psi(1S)", [-1, 1])]
    final_state = ["gamma", "pi0", "pi0"]
    allowed_intermediate_particles = ["f(0)(980)", "f(0)(1500)"]
    allowed_interaction_types = "strong"

    @pytest.mark.parametrize(
        ("expected_hash", "formalism"),
        [
            (
                "627ee45",
                "canonical-helicity",
            ),
            (
                "422ec6b",
                "helicity",
            ),
        ],
        ids=["canonical-helicity", "helicity"],
    )
    def it_hashes_reactions_consistently(expected_hash: str, formalism: SpinFormalism):
        if get_qrules_version() < (0, 10):
            pytest.skip("Hashes of are not stable in qrules<0.10")
        reaction = qrules.generate_transitions(
            initial_state=initial_state,
            final_state=final_state,
            allowed_intermediate_particles=allowed_intermediate_particles,
            allowed_interaction_types=allowed_interaction_types,
            formalism=formalism,
        )
        h = get_readable_hash(reaction)[:7]
        assert h == expected_hash

    @pytest.mark.parametrize(
        ("expected_hash", "formalism"),
        [
            ("6165ac0", "canonical-helicity"),
            ("8f6174c", "helicity"),
        ],
        ids=["canonical-helicity", "helicity"],
    )
    @pytest.mark.slow
    def it_hashes_amplitude_models_consistently(
        expected_hash: str, formalism: SpinFormalism
    ):
        reaction = qrules.generate_transitions(
            initial_state=[("J/psi(1S)", [-1, 1])],
            final_state=["p~", "K0", "Sigma+"],
            allowed_intermediate_particles=[
                "N(1650)+",  # largest branching fraction
                "N(1675)+",  # high LS couplings
                "Sigma(1385)",  # largest branching fraction
                "Sigma(1775)",  # high LS couplings
            ],
            allowed_interaction_types="strong",
            formalism=formalism,
        )
        model_builder = ampform.get_builder(reaction)
        has_ls_couplings = formalism == "canonical-helicity"
        dynamics_builder = RelativisticBreitWignerBuilder(
            form_factor=has_ls_couplings,
            energy_dependent_width=has_ls_couplings,
        )
        for name in reaction.get_intermediate_particles().names:
            model_builder.dynamics.assign(name, dynamics_builder)
        model = model_builder.formulate()

        intensity = model.intensity.doit()
        assert any(isinstance(s, sp.Indexed) for s in intensity.free_symbols)

        intensity_hash = get_readable_hash(intensity)[:7]
        assert intensity_hash == "1cd3567"

        amplitudes = frozendict({k: v.doit() for k, v in model.amplitudes.items()})
        unfolded_intensity = intensity.xreplace(amplitudes)
        unfolded_intensity_hash = get_readable_hash(unfolded_intensity)[:7]
        assert unfolded_intensity_hash == expected_hash
