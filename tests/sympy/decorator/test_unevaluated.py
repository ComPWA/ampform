from __future__ import annotations

# cspell:ignore srepr
import inspect
import pickle
from collections.abc import Mapping
from typing import Any, ClassVar

import pytest
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from ampform.sympy._decorator import argument, unevaluated


@unevaluated(implement_doit=False)
class _Outer(sp.Expr):
    x: Any


@unevaluated(implement_doit=False)
class _Inner(sp.Expr):
    x: Any
    typ: type = argument(default=int, sympify=False)


class _PositionalMapping(Mapping):
    """Mapping that also accepts integer keys as positions, like `.ParameterValues`."""

    def __init__(self, mapping: dict) -> None:
        self.__mapping = dict(mapping)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            key = list(self.__mapping)[key]
        return self.__mapping[key]

    def __iter__(self):
        return iter(self.__mapping)

    def __len__(self) -> int:
        return len(self.__mapping)


def describe_unevaluated():
    def it_shares_class_variables_between_instances():
        @unevaluated
        class MyExpr(sp.Expr):
            x: float
            m: ClassVar[int] = 2
            class_name = "MyExpr"

            def evaluate(self) -> sp.Expr:
                return self.x**self.m  # ty: ignore[invalid-explicit-return]

        x_expr = MyExpr(4)
        assert x_expr.x is sp.Integer(4)
        assert x_expr.m is 2  # ruff: ignore[is-literal]

        y_expr = MyExpr(5)
        assert x_expr.doit() == 4**2
        assert y_expr.doit() == 5**2
        assert x_expr.class_name == "MyExpr"
        assert y_expr.class_name == "MyExpr"
        MyExpr.m = 3
        new_name = "different name"
        MyExpr.class_name = new_name
        assert x_expr.doit() == 4**3
        assert y_expr.doit() == 5**3
        assert x_expr.class_name == new_name
        assert y_expr.class_name == new_name

    def it_preserves_attributes_marked_as_non_sympy():
        class CannotBeSympified: ...

        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr):
            sympifiable: Any
            non_sympy: CannotBeSympified = argument(sympify=False)

        obj = CannotBeSympified()
        expr = MyExpr(
            sympifiable=3,
            non_sympy=obj,
        )
        assert expr.sympifiable is not 3  # ruff: ignore[is-literal]
        assert expr.sympifiable is sp.Integer(3)
        assert expr.non_sympy is obj

    def it_uses_default_arguments_unless_overridden():
        @unevaluated
        class MyExpr(sp.Expr):
            x: Any
            m: int = 2

            def evaluate(self) -> sp.Expr:
                return self.x**self.m

        expr1 = MyExpr(x=5)
        assert str(expr1) == "MyExpr(5, 2)"
        assert expr1.doit() == 5**2

        expr2 = MyExpr(4, 3)
        assert expr2.doit() == 4**3

    def it_keeps_default_arguments_separate_from_class_variables():
        @unevaluated
        class FunkyPower(sp.Expr):
            x: Any
            m: int = 1
            default_return: ClassVar[float | None] = None

            def evaluate(self) -> sp.Expr:
                if self.default_return is None:
                    return self.x**self.m
                return sp.sympify(self.default_return)

        x = sp.Symbol("x")
        exprs = (
            FunkyPower(x),
            FunkyPower(x, 2),
            FunkyPower(x, m=3),
        )
        assert exprs[0].doit() == x
        assert exprs[1].doit() == x**2
        assert exprs[2].doit() == x**3
        for expr in exprs:
            assert expr.x is x
            assert isinstance(expr.m, sp.Integer)
            assert expr.default_return is None

        half = sp.Rational(1, 2)
        FunkyPower.default_return = half  # ty: ignore[invalid-assignment]
        assert exprs[0].doit() == half
        assert exprs[1].doit() == half
        assert exprs[2].doit() == half
        for expr in exprs:
            assert expr.x is x
            assert isinstance(expr.m, sp.Integer)
            assert expr.default_return is half

    def it_uses_qualified_class_names_in_hashable_content():
        class CannotBeSympified: ...

        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr):
            x: Any
            typ: type[CannotBeSympified] = argument(sympify=False)

        x = sp.Symbol("x")
        expr = MyExpr(x, typ=CannotBeSympified)
        assert expr._hashable_content() == (
            x,
            f"{CannotBeSympified.__module__}.{CannotBeSympified.__qualname__}",
        )

    def it_warns_about_misspelled_latex_attributes():
        with pytest.warns(
            UserWarning,
            match=r"Class defines a _latex_repr attribute, but it should be _latex_repr_",
        ):

            @unevaluated(real=False)
            class MyExpr(sp.Expr):
                x: sp.Symbol
                _latex_repr = "<The attribute name is wrong>"

                def evaluate(self) -> sp.Expr:
                    return self.x

    def it_leaves_expressions_unevaluated_when_doit_is_disabled():
        @unevaluated(implement_doit=False)
        class Squared(sp.Expr):
            x: Any

            def evaluate(self) -> sp.Expr:
                return self.x**2

        sqrt = Squared(2)
        assert str(sqrt) == "Squared(2)"
        assert str(sqrt.doit()) == "Squared(2)"

        @unevaluated(complex=True, implement_doit=False)
        class MySqrt(sp.Expr):
            x: Any

        expr = MySqrt(-1)
        assert expr.is_commutative
        assert expr.is_complex

    def it_accepts_numeric_and_expression_arguments():
        @unevaluated
        class BreakupMomentum(sp.Expr):
            s: Any
            m1: Any
            m2: Any
            _latex_repr_ = R"q\left({s}\right)"

            def evaluate(self) -> sp.Expr:
                s, m1, m2 = self.args
                return sp.sqrt((s - (m1 + m2) ** 2) * (s - (m1 - m2) ** 2))

        m0, ma, mb = sp.symbols("m0 m_a m_b")
        expr = BreakupMomentum(m0**2, ma, mb)
        assert expr.s is m0**2
        assert expr.m1 is ma
        assert expr.m2 is mb
        assert expr.is_commutative is True
        args_str = list(inspect.signature(expr.__new__).parameters)
        assert args_str == ["s", "m1", "m2", "args", "evaluate", "kwargs"]
        latex = sp.latex(expr)
        assert latex == R"q\left(m_{0}^{2}\right)"

        q_value = BreakupMomentum(1, m1=0.2, m2=0.4)
        assert isinstance(q_value.s, sp.Integer)
        assert isinstance(q_value.m1, sp.Float)
        assert isinstance(q_value.m2, sp.Float)

    def it_preserves_nested_expressions_in_a_pickle_roundtrip():
        x = sp.Symbol("x")
        expr = _Outer(_Inner(x, typ=float))
        pickled_expr: _Outer = pickle.loads(pickle.dumps(expr))
        assert pickled_expr == expr
        assert isinstance(pickled_expr.x, _Inner)
        assert pickled_expr.x.x == x
        assert pickled_expr.x.typ is float

        sympifiable_expr = _Outer(_Outer(x))
        pickled_expr = pickle.loads(pickle.dumps(sympifiable_expr))
        assert pickled_expr == sympifiable_expr
        assert isinstance(pickled_expr.x, _Outer)

    def it_preserves_non_sympy_attributes_during_substitution():
        class Protocol: ...

        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr):
            x: Any
            protocol: type[Protocol] = argument(default=Protocol, sympify=False)

        x, y = sp.symbols("x y")
        expr = MyExpr(x)
        replaced_expr: MyExpr = expr.subs(x, y)
        assert replaced_expr.x is not x
        assert replaced_expr.x is y
        assert replaced_expr.protocol is Protocol

    def it_validates_arguments_on_construction_and_rebuild():
        validated: list[Any] = []

        def check_label(value: str) -> None:
            validated.append(value)
            if value not in {"a", "b"}:
                msg = f"Invalid label {value!r}"
                raise ValueError(msg)

        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr):
            x: Any
            label: str = argument(default="a", sympify=False, validator=check_label)

        x, y = sp.symbols("x y")
        with pytest.raises(ValueError, match="Invalid label 'c'"):
            MyExpr(x, label="c")
        expr = MyExpr(x, label="b")
        validated.clear()
        assert expr.subs(x, y).label == "b"
        assert expr.func(*expr.args).label == "b"
        assert validated == ["b", "b"]

    def it_replaces_symbols_and_non_sympy_attributes():
        class Protocol: ...

        class Protocol1(Protocol): ...

        class Protocol2(Protocol): ...

        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr):
            x: Any
            protocol: type[Protocol] = argument(default=Protocol1, sympify=False)

        x, y = sp.symbols("x y")
        expr = MyExpr(x)
        replaced_expr: MyExpr = expr.xreplace({x: y, Protocol1: Protocol2})
        assert replaced_expr.x is not x
        assert replaced_expr.x is y
        assert replaced_expr.protocol is not Protocol1
        assert replaced_expr.protocol is Protocol2

    @pytest.mark.parametrize(
        "rule",
        [
            {sp.Symbol("x"): 1, sp.Integer(0): 7},
            {sp.Symbol("x"): 1, 0: 7},
            _PositionalMapping({sp.Symbol("x"): 1}),
        ],
        ids=["sympy-integer-key", "int-key", "positional-mapping"],
    )
    def it_does_not_replace_non_sympy_attributes_by_loose_equality(rule):
        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr):
            x: Any
            flag: bool = argument(default=True, sympify=False)

        replaced_expr: MyExpr = MyExpr(sp.Symbol("x"), flag=False).xreplace(rule)
        assert replaced_expr.x == 1
        assert replaced_expr.flag is False

    @pytest.mark.parametrize(
        "rebuild",
        [
            lambda expr: expr.func(*expr.args),
            lambda expr: expr.replace(sp.Symbol("x"), sp.Symbol("y")),
            lambda expr: expr.rewrite(sp.exp),
            lambda expr: (2 * expr).doit(),
        ],
        ids=["func", "replace", "rewrite", "doit"],
    )
    def it_preserves_non_sympy_attributes_when_rebuilt_from_args(rebuild):
        expr = _Inner(sp.Symbol("x"), typ=float)
        (rebuilt,) = sp.sympify(rebuild(expr)).atoms(_Inner)
        assert rebuilt.typ is float

    def it_uses_the_class_as_func_for_default_non_sympy_attributes():
        expr = _Inner(sp.Symbol("x"))
        assert expr.func is _Inner

    def it_uses_a_class_like_func_for_other_non_sympy_attributes():
        x = sp.Symbol("x")
        expr = _Inner(x, typ=float)
        assert isinstance(expr.func, type)
        assert issubclass(expr.func, _Inner)
        assert expr.func == _Inner
        assert hash(expr.func) == hash(_Inner)
        assert len({expr.func, _Inner}) == 1
        assert expr.func.__name__ == _Inner.__name__
        assert expr.func == _Inner(sp.Symbol("y"), typ=float).func
        assert isinstance(expr, expr.func)
        assert not isinstance(_Inner(x), expr.func)
        assert inspect.signature(expr.func) == inspect.signature(_Inner)
        rebuilt = expr.func(*expr.args)
        assert type(rebuilt) is _Inner
        assert rebuilt == expr

    def it_supports_sympy_type_queries_with_the_bound_constructor():
        x = sp.Symbol("x")
        expr = _Inner(x, typ=float)
        assert expr.has(expr.func)
        assert expr.find(expr.func) == {expr}
        assert (x + expr).replace(expr.func, lambda _: sp.Integer(1)) == x + 1

    def it_preserves_custom_metaclass_construction():
        class Meta(type):
            def __call__(cls, *args, **kwargs):
                expr = super().__call__(*args, **kwargs)
                expr.construction_count = getattr(expr, "construction_count", 0) + 1
                return expr

        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr, metaclass=Meta):
            x: Any
            mode: str = argument(default="default", sympify=False)

        expr = MyExpr(sp.Symbol("x"), mode="unity")
        rebuilt = expr.func(*expr.args)
        assert type(rebuilt) is MyExpr
        assert rebuilt == expr
        assert rebuilt.construction_count == 1

    @pytest.mark.parametrize("value", [False, 0, 0.0, ["unity"]])
    def it_preserves_the_type_of_constructor_overrides(value):
        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr):
            x: Any
            mode: Any = argument(default=None, sympify=False)

        x = sp.Symbol("x")
        assert MyExpr(x, mode=False).func(x).mode is False
        rebuilt = MyExpr(x, mode=value).func(x)
        assert type(rebuilt.mode) is type(value)
        assert rebuilt.mode == value
        if type(value) is not bool:
            assert not isinstance(rebuilt, MyExpr(x, mode=False).func)

    @pytest.mark.parametrize("flag", [True, False])
    def it_rebuilds_interleaved_fields(flag):
        @unevaluated(implement_doit=False)
        class MyExpr(sp.Expr):
            flag: bool = argument(default=True, sympify=False)
            x: Any = 0

        expr = MyExpr(flag, sp.Symbol("x"))
        assert expr.func(*expr.args) == expr
        assert expr.rewrite(sp.exp) == expr
        assert parse_expr(str(expr), local_dict={"MyExpr": MyExpr}) == expr

    def it_allows_explicit_constructor_overrides():
        x = sp.Symbol("x")
        expr = _Inner(x, typ=float)
        assert expr.func(x, typ=str).typ is str
        assert expr.func(x, str).typ is str

    @pytest.mark.parametrize("printer", [str, sp.srepr])
    @pytest.mark.parametrize("value", [int, float, "unity", False, ["unity"]])
    def it_round_trips_non_sympy_values_through_printers(printer, value):
        expr = _Inner(sp.Symbol("x"), typ=value)
        namespace = {"_Inner": _Inner, "int": int, "float": float}
        rebuilt = parse_expr(printer(expr), local_dict=namespace)
        assert rebuilt == expr
        assert type(rebuilt.typ) is type(value)

    def it_preserves_variants_in_common_subexpression_elimination():
        x, y = sp.symbols("x y")
        expressions = [_Inner(x + y, typ=typ) for typ in (int, float, str)]
        replacements, reduced = sp.cse(expressions)
        assert replacements
        restored = [expr.subs(replacements) for expr in reduced]
        assert restored == expressions

    @pytest.mark.parametrize("protocol", range(2, pickle.HIGHEST_PROTOCOL + 1))
    def it_pickles_rebuilt_instances_as_the_original_class(protocol):
        expr = _Inner(sp.Symbol("x"), typ=float)
        rebuilt = expr.func(*expr.args)
        restored = pickle.loads(pickle.dumps(rebuilt, protocol=protocol))
        assert type(restored) is _Inner
        assert restored == expr
