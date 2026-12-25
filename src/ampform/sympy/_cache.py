"""Helper functions for :func:`.cached.doit` and related functions.

These methods are private, but can be imported from this module:

.. code-block:: python

    import ampform.sympy._cache
"""

# cspell:ignore pickler
from __future__ import annotations

import hashlib
import inspect
import io
import logging
import os
import pickle  # ruff: ignore[suspicious-pickle-import]
import re
import sys
import tempfile
from collections import abc
from contextlib import suppress
from functools import cache, wraps
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, overload

import sympy as sp
from frozendict import frozendict

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable
    from io import BufferedReader
    from typing import Any, ParamSpec, TypeVar

    from _typeshed import SupportsWrite

    P = ParamSpec("P")
    T = TypeVar("T")

_LOGGER = logging.getLogger(__name__)


@overload
def cache_to_disk(func: Callable[P, T]) -> Callable[P, T]: ...
@overload
def cache_to_disk(
    *,
    dump_function: Callable[[Any, SupportsWrite[bytes]], None] = pickle.dump,
    load_function: Callable[[BufferedReader], Any] = pickle.load,  # ruff: ignore[suspicious-pickle-usage]
    dependencies: list[str] | None = None,
    function_name: str | None = None,
) -> Callable[[Callable[P, T]], Callable[P, T]]: ...
def cache_to_disk(
    func: Callable[P, T] | None = None,
    *,
    dump_function: Callable[[Any, SupportsWrite[bytes]], None] = pickle.dump,
    load_function: Callable[[BufferedReader], Any] = pickle.load,  # ruff: ignore[suspicious-pickle-usage]
    dependencies: list[str] | None = None,
    function_name: str | None = None,
):
    """Decorator for caching the result of a function to disk.

    This function works similarly to `functools.cache`, but it stores the result of the
    function to disk as a pickle file.

    The cache is invalidated if the version of one of the ``dependencies`` changes,
    including its development suffix, such as ``.dev24+g3c1b3cec``. That suffix is
    ignored for the package that defines the function.

    .. tip::

        - Caching can be disabled by setting the environment variable ``NO_CACHE``. This
          can be useful to test if caches are correctly invalidated.
        - Set ``COMPWA_CACHE_DIR`` to change the cache directory. Alternatively, have a
          look at the implementation of :func:`get_system_cache_directory` to see how
          the cache directory is determined from system environment variables.
    """
    if func is None:
        return _cache_to_disk_implementation(
            dump_function=dump_function,
            load_function=load_function,
            dependencies=dependencies,
            function_name=function_name,
        )
    return _cache_to_disk_implementation()(func)


def _cache_to_disk_implementation(
    *,
    dump_function: Callable[[Any, SupportsWrite[bytes]], None] = pickle.dump,
    load_function: Callable[[BufferedReader], Any] = pickle.load,  # ruff: ignore[suspicious-pickle-usage]
    dependencies: list[str] | None = None,
    function_name: str | None = None,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        if "NO_CACHE" in os.environ:
            _warn_once("AmpForm cache disabled by NO_CACHE environment variable.")
            return func
        python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        function_identifier = f"{func.__module__}.{func.__name__}"
        src = inspect.getsource(func)
        dependency_identifiers = _get_dependency_identifiers(func, dependencies or [])
        nonlocal function_name
        if function_name is None:
            function_name = func.__name__

        @wraps(func)
        def wrapped_function(*args: P.args, **kwargs: P.kwargs) -> T:
            hashable_object = make_hashable(
                function_identifier,
                src,
                python_version,
                *dependency_identifiers,
                args,
                kwargs,
            )
            h = get_readable_hash(hashable_object)
            cache_file = _get_cache_dir() / h[:2] / h[2:]
            if cache_file.exists():
                try:
                    with open(cache_file, "rb") as f:
                        return load_function(f)
                except (EOFError, pickle.UnpicklingError):
                    _LOGGER.warning("Ignoring corrupt cache file %s", cache_file)
            msg = f"No cache file {cache_file}, performing {function_name}()..."
            _LOGGER.warning(msg)
            result = func(*args, **kwargs)
            try:
                _dump_to_cache_file(result, cache_file, dump_function)
            except OSError as exception:
                msg = f"Could not write cache file {cache_file}: {exception}"
                _LOGGER.warning(msg)
            return result

        return wrapped_function

    return decorator


def _dump_to_cache_file(
    result: Any,
    cache_file: Path,
    dump_function: Callable[[Any, SupportsWrite[bytes]], None],
) -> None:
    """Dump to a temporary file and rename, so that readers never see a partial file."""
    cache_file.parent.mkdir(exist_ok=True, parents=True)
    temporary_file = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_file.parent,
            prefix=f".{cache_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temporary_file = Path(f.name)
            dump_function(result, f)
        os.replace(temporary_file, cache_file)
    except BaseException:
        if temporary_file is not None:
            temporary_file.unlink(missing_ok=True)
        raise


def _get_dependency_identifiers(func: Callable, dependencies: list[str]) -> list[str]:
    """Identify the package that defines the function and its dependencies by version.

    Dependencies keep their full version, because cached objects may not be compatible
    with another development version of the package that defines them. The package that
    defines the function is identified by its release number only, so that its cache
    survives each commit during development.
    """
    identifiers = [_to_identifier(name, _get_version(name)) for name in dependencies]
    if (function_package := _get_package(func)) is not None:
        version = _get_version(function_package)
        if version is not None:
            version = _remove_dev(version)
        identifiers.append(_to_identifier(function_package, version))
    return sorted(identifiers)


def _get_package(func: Callable) -> str | None:
    if "." not in func.__module__:
        return None
    return func.__module__.split(".")[0]


def _to_identifier(distribution_name: str, version: str | None) -> str:
    """Join a package name and its version, if it has one.

    >>> _to_identifier("sympy", "1.14.0")
    'sympy-1.14.0'
    >>> _to_identifier("local_module", None)
    'local_module'
    """
    if version is None:
        return distribution_name
    return f"{distribution_name}-{version}"


@cache
def _get_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None


def _remove_dev(version: str) -> str:
    """Remove the ".dev" suffix from a version string.

    >>> _remove_dev("0.15.7.dev15+g3c1b3cec.d20250301")
    '0.15.7'
    >>> _remove_dev("0.15.7")
    '0.15.7'
    >>> _remove_dev("0.15.7.post1")
    '0.15.7'
    """
    return re.sub(r"(\.(dev|post).*)?$", "", version)


@cache
def _get_cache_dir() -> Path:
    if compwa_cache_dir := os.getenv("COMPWA_CACHE_DIR"):
        system_cache_dir = compwa_cache_dir
    else:
        system_cache_dir = get_system_cache_directory()
    return Path(system_cache_dir) / "ampform"


@cache
def _warn_once(msg, /):
    _LOGGER.warning(msg)


def get_system_cache_directory() -> str:
    r"""Return the system cache directory for the current platform.

    >>> import sys
    >>> if sys.platform.startswith("darwin"):
    ...     assert get_system_cache_directory().endswith("/Library/Caches")
    >>> if sys.platform.startswith("linux"):
    ...     assert get_system_cache_directory().endswith("/.cache")
    >>> if sys.platform.startswith("win"):
    ...     assert get_system_cache_directory().endswith(R"\AppData\Local")
    """
    if sys.platform.startswith("linux"):
        cache_directory = os.getenv("XDG_CACHE_HOME")
        if cache_directory is not None:
            return cache_directory
    if sys.platform.startswith("darwin"):  # macos
        return os.path.expanduser("~/Library/Caches")
    if sys.platform.startswith("win"):
        cache_directory = os.getenv("LocalAppData")  # ruff: ignore[uncapitalized-environment-variables]
        if cache_directory is not None:
            return cache_directory
        return os.path.expanduser("~/AppData/Local")
    return os.path.expanduser("~/.cache")


@cache
def get_readable_hash(obj: Hashable, /) -> str:
    """Get a human-readable hash of any hashable Python object.

    The hash follows from the value of the object, not from the identity of the parts it
    is built from. Two SymPy expressions that compare equal therefore hash the same, no
    matter what was constructed before them or in which process, which is what makes the
    hash usable as a cache key in :func:`.cache_to_disk`.

    A `set` or `dict` handed to this function directly is serialized in iteration order,
    which depends on ``PYTHONHASHSEED`` when its elements or keys are `str`. Pass it
    through :func:`.make_hashable` first, as :func:`.cache_to_disk` does, to put it in a
    fixed order.

    :param obj: Any hashable object, mutable or immutable, to be hashed.
    """
    return hashlib.md5(to_bytes(obj), usedforsecurity=False).hexdigest()


def to_bytes(obj, /) -> bytes:
    """Convert any Python object to `bytes` with `pickle`.

    The bytes depend on the value of the object rather than on which of its parts happen
    to be the same instance. See :func:`.get_readable_hash` for what that guarantees.
    """
    if isinstance(obj, (bytes, bytearray)):
        return obj
    stream = io.BytesIO()
    _dump_deterministically(obj, stream)
    return stream.getvalue()


def _dump_deterministically(obj, /, stream: SupportsWrite[bytes]) -> None:
    """Pickle an object so that the bytes depend on its value alone."""
    _DeterministicPickler(stream).dump(obj)


class _DeterministicPickler(pickle._Pickler):  # ruff: ignore[private-member-access]
    """Pickler whose output does not depend on object identity.

    A pickle stores a repeated object as a back-reference to the first time it was
    written, keyed on identity. SymPy hands out a cached instance for equal expressions,
    but its cache is a bounded LRU (``SYMPY_CACHE_SIZE``), so which sub-expressions are
    the *same* instance depends on what was constructed before and in which order. Equal
    expressions are therefore mapped to one representative here, which makes the
    back-references depend on the expression rather than on the cache state.

    Two SymPy objects that compare equal always carry the same ``_hashable_content()``,
    which for `.unevaluated` classes includes the arguments that are not sympified, so
    equal objects also pickle to the same bytes.

    Only those canonicalized SymPy objects are memoized. Anything else is written out in
    full on each occurrence, because whether two equal non-SymPy objects are one shared
    instance depends on caches and string interning elsewhere.

    The pure-Python pickler is subclassed because the C accelerator does not dispatch to
    these overrides.
    """

    def __init__(self, stream: SupportsWrite[bytes]) -> None:
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        self._representatives: dict[tuple[type, Any], Any] = {}

    def save(self, obj, *args, **kwargs) -> None:
        if isinstance(obj, sp.Basic):
            with suppress(TypeError):
                obj = self._representatives.setdefault((type(obj), obj), obj)
        super().save(obj, *args, **kwargs)

    def memoize(self, obj) -> None:
        if isinstance(obj, sp.Basic):
            super().memoize(obj)


def make_hashable(*args) -> Hashable:
    """Make a hashable object from any Python object.

    Sets and dictionaries are put in a fixed order, because a `set` iterates in an order
    that depends on ``PYTHONHASHSEED`` for `str` elements, and a `dict` built by
    iterating one inherits that order. A cache key built from them would otherwise
    differ in every process.

    >>> make_hashable("a", 1, {"b": 2}, {3, 4})
    ('a', 1, frozendict.frozendict({'b': 2}), _SortedSet(items=(3, 4)))
    >>> make_hashable({"a": {"sub-key": {1, 2, 3}, "b": [4, 5]}})
    frozendict.frozendict({'a': frozendict.frozendict({'b': (4, 5), 'sub-key': _SortedSet(items=(1, 2, 3))})})
    >>> make_hashable("already-hashable")
    'already-hashable'
    """
    if len(args) == 1:
        return _make_hashable_impl(args[0])
    return tuple(_make_hashable_impl(x) for x in args)


def _make_hashable_impl(obj, /) -> Hashable:
    if isinstance(obj, abc.Mapping):
        keys = _sorted_deterministically(obj.keys())
        return frozendict({k: _make_hashable_impl(obj[k]) for k in keys})
    if isinstance(obj, str):
        return obj
    if isinstance(obj, abc.Iterable):
        hashable_items = (_make_hashable_impl(x) for x in obj)
        if isinstance(obj, abc.Sequence):
            return tuple(hashable_items)
        if isinstance(obj, set):
            return _SortedSet(_sorted_deterministically(hashable_items))
    return obj


class _SortedSet(NamedTuple):
    """Order-normalized stand-in for a `set`, tagged so it cannot pass for a `tuple`."""

    items: tuple


def _sorted_deterministically(items: Iterable[T], /) -> tuple[T, ...]:
    """Sort items, falling back to their serialization when they cannot be compared."""
    try:
        return tuple(sorted(items))
    except TypeError:
        return tuple(sorted(items, key=to_bytes))
