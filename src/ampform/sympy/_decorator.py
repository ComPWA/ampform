from __future__ import annotations

# cspell:ignore srepr
import dataclasses
import functools
import inspect
import warnings
from collections import abc
from dataclasses import MISSING, Field
from inspect import isclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    TypedDict,
    TypeVar,
    dataclass_transform,
    overload,
)

import sympy as sp
from sympy.core.basic import _aresame  # ruff: ignore[import-private-name]
from sympy.utilities.exceptions import SymPyDeprecationWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable
    from typing import ParamSpec, Unpack

    from _typeshed import DataclassInstance
    from sympy.printing.latex import LatexPrinter

    H = TypeVar("H", bound=Hashable)
    P = ParamSpec("P")
    T = TypeVar("T")

ExprClass = TypeVar("ExprClass", bound=sp.Expr)


class SymPyAssumptions(TypedDict, total=False):
    """See https://docs.sympy.org/latest/guides/assumptions.html#predicates."""

    algebraic: bool
    commutative: bool
    complex: bool
    extended_negative: bool
    extended_nonnegative: bool
    extended_nonpositive: bool
    extended_nonzero: bool
    extended_positive: bool
    extended_real: bool
    finite: bool
    hermitian: bool
    imaginary: bool
    infinite: bool
    integer: bool
    irrational: bool
    negative: bool
    noninteger: bool
    nonnegative: bool
    nonpositive: bool
    nonzero: bool
    positive: bool
    rational: bool
    real: bool
    transcendental: bool
    zero: bool


@overload
def argument(
    *,
    default: T = MISSING,  # ty: ignore[invalid-parameter-default]
    kw_only: bool = MISSING,  # ty: ignore[invalid-parameter-default]
    sympify: bool = True,
    validator: Callable[[T], None] | None = None,
) -> T: ...
@overload
def argument(
    *,
    default_factory: Callable[[], T] = MISSING,  # ty: ignore[invalid-parameter-default]
    kw_only: bool = MISSING,  # ty: ignore[invalid-parameter-default]
    sympify: bool = True,
    validator: Callable[[T], None] | None = None,
) -> T: ...
def argument(
    *,
    default=MISSING,
    default_factory=MISSING,
    kw_only=MISSING,
    sympify=True,
    validator=None,
):
    """Add qualifiers to fields of `unevaluated` SymPy expression classes.

    Creates a :class:`dataclasses.Field` with additional metadata for
    :func:`unevaluated` by wrapping around :func:`dataclasses.field`.

    A ``validator`` is called with the (sympified) value of the argument whenever an
    instance is constructed, including when SymPy rebuilds the expression. It should
    raise an exception if the value is invalid:

    >>> def check_positive(value: int) -> None:
    ...     if value <= 0:
    ...         raise ValueError(f"Expected a positive value, got {value}")
    >>> @unevaluated
    ... class Power(sp.Expr):
    ...     x: Any
    ...     n: int = argument(sympify=False, validator=check_positive)
    ...
    ...     def evaluate(self) -> sp.Expr:
    ...         return self.x**self.n
    >>> Power(sp.Symbol("x"), n=-1)
    Traceback (most recent call last):
        ...
    ValueError: Expected a positive value, got -1

    .. version-added:: 0.14.8

    .. version-changed:: 0.16.2

        Added the :code:`validator` argument.
    """
    return dataclasses.field(
        default=default,
        default_factory=default_factory,
        kw_only=kw_only,
        metadata={"sympify": sympify, "validator": validator},
    )


@overload
def unevaluated(cls: type[ExprClass]) -> type[ExprClass]: ...
@overload
def unevaluated(
    *,
    implement_doit: bool = True,
    **assumptions: Unpack[SymPyAssumptions],
) -> Callable[[type[ExprClass]], type[ExprClass]]: ...
@dataclass_transform(field_specifiers=(argument, dataclasses.field))
def unevaluated(
    cls: type[ExprClass] | None = None, *, implement_doit=True, **assumptions
):
    r"""Decorator for defining 'unevaluated' SymPy expressions.

    Unevaluated expressions are handy for defining large expressions that consist of
    several sub-definitions. They are 'unfolded' to their definition once you call their
    :meth`~sympy.core.expr.Expr.doit` method. For example:

    >>> @unevaluated
    ... class MyExpr(sp.Expr):
    ...     x: sp.Symbol
    ...     y: sp.Symbol
    ...     _latex_repr_ = R"z\left({x}, {y}\right)"
    ...
    ...     def evaluate(self) -> sp.Expr:
    ...         x, y = self.args
    ...         return x**2 + y**2
    >>> a, b = sp.symbols("a b")
    >>> expr = MyExpr(a, b**2)
    >>> sp.latex(expr)
    'z\\left(a, b^{2}\\right)'
    >>> expr.doit()
    a**2 + b**4

    A LaTeX representation for the unevaluated state can be provided by providing an
    `f-string <https://docs.python.org/3/reference/lexical_analysis.html#f-strings>`_ or
    method called ``_latex_repr_``:

    >>> @unevaluated
    ... class Function(sp.Expr):
    ...     x: sp.Symbol
    ...     _latex_repr_ = R"f\left({x}\right)"  # not an f-string!
    ...
    ...     def evaluate(self) -> sp.Expr:
    ...         return sp.sqrt(self.x)
    >>> y = sp.Symbol("y", nonnegative=True)
    >>> expr = Function(x=y**2)
    >>> sp.latex(expr)
    'f\\left(y^{2}\\right)'
    >>> expr.doit()
    y

    Or, `as a method
    <https://docs.sympy.org/latest/modules/printing.html#example-of-custom-printing-method>`_:

    >>> from sympy.printing.latex import LatexPrinter
    >>> @unevaluated
    ... class Function(sp.Expr):
    ...     x: sp.Symbol
    ...
    ...     def evaluate(self) -> sp.Expr:
    ...         return self.x**2
    ...
    ...     def _latex_repr_(self, printer: LatexPrinter, *args) -> str:
    ...         x = printer._print(self.x)  # important to convert to string first
    ...         x, *_ = map(printer._print, self.args)  # also possible via its args
    ...         return Rf"g\left({x}\right)"  # this is an f-string
    >>> expr = Function(y)
    >>> sp.latex(expr)
    'g\\left(y\\right)'

    Attributes to the class are fed to the `~object.__new__` constructor of the
    `~sympy.core.expr.Expr` class and are therefore also called "arguments". Just like
    in the `~sympy.core.expr.Expr` class, these arguments are automatically `sympified
    <https://docs.sympy.org/latest/modules/core.html#module-sympy.core.sympify>`_.
    Attributes/arguments that should not be sympified with :func:`argument`:

    >>> class Transformation:
    ...     def __call__(self, x: sp.Basic, y: sp.Basic) -> sp.Expr: ...
    >>> @unevaluated
    ... class MyExpr(sp.Expr):
    ...     x: Any
    ...     y: Any
    ...     functor: Callable = argument(sympify=False)
    ...
    ...     def evaluate(self) -> sp.Expr:
    ...         return self.functor(self.x, self.y)
    >>> expr = MyExpr(0, y=3.14, functor=Transformation)
    >>> isinstance(expr.x, sp.Integer)
    True
    >>> isinstance(expr.y, sp.Float)
    True
    >>> expr.functor is Transformation
    True

    Such non-sympy attributes are not part of `~sympy.core.basic.Basic.args`. They are
    nonetheless preserved when SymPy rebuilds the expression through
    ``expr.func(*expr.args)``, as it does in :meth:`~sympy.core.basic.Basic.replace`,
    :meth:`~sympy.core.basic.Basic.rewrite`, and :meth:`~sympy.core.basic.Basic.doit`:

    >>> rebuilt = expr.func(*expr.args)
    >>> rebuilt.functor is Transformation
    True
    >>> rebuilt == expr
    True

    The constructor compares equal to the expression's class, but repeated accesses to
    `~sympy.core.basic.Basic.func` need not return the same object. Use equality rather
    than identity for class-based dispatch.

    The default string and :func:`~sympy.printing.repr.srepr` printers include
    non-default non-sympy attributes as keyword arguments. Parsing these representations
    requires a namespace containing the expression class and any classes used as
    attribute values. Custom printer methods and LaTeX output are preserved.

    >>> str(expr)
    'MyExpr(0, 3.14, functor=Transformation)'

    .. version-added:: 0.14.8

    .. version-changed:: 0.14.7

        Renamed from :code:`@unevaluated_expression()` to :code:`@unevaluated()`.
    """
    if assumptions is None:
        assumptions = {}
    if not assumptions.get("commutative"):
        assumptions["commutative"] = True

    def decorator(cls: type[ExprClass]) -> type[ExprClass]:
        cls = _implement_new_method(cls)  # ty: ignore[invalid-assignment]
        if implement_doit:
            cls = _implement_doit(cls)  # ty: ignore[invalid-assignment]
        typos = ["_latex_repr"]
        for typo in typos:
            if hasattr(cls, typo):
                msg = f"Class defines a {typo} attribute, but it should be _latex_repr_"
                warnings.warn(msg, category=UserWarning, stacklevel=1)
        if hasattr(cls, "_latex_repr_"):
            cls = _implement_latex_repr(cls)  # ty: ignore[invalid-assignment]
        _set_assumptions(**assumptions)(cls)
        return cls

    if cls is None:
        return decorator
    return decorator(cls)


@dataclass_transform(field_specifiers=(argument, dataclasses.field))
def _implement_new_method(cls: type[ExprClass]) -> type[ExprClass]:
    """Implement :meth:`~object.__new__` for dataclass-like SymPy expression classes.

    >>> @_implement_new_method
    ... class MyExpr(sp.Expr):
    ...     a: sp.Symbol
    ...     b: sp.Symbol
    >>> x, y = sp.symbols("x y")
    >>> expr = MyExpr(x**2, y**2)
    >>> expr.a
    x**2
    >>> expr.args
    (x**2, y**2)
    >>> sp.sqrt(expr)
    sqrt(MyExpr(x**2, y**2))
    """
    cls = dataclasses.dataclass(
        init=False,  # __new__ method through sp.Expr
        repr=False,
        eq=False,
        order=False,
        unsafe_hash=False,
        frozen=False,
    )(cls)
    cls = _update_field_metadata(cls)
    non_sympy_fields = tuple(f for f in dataclasses.fields(cls) if not _is_sympify(f))
    cls.__slots__ = tuple(f.name for f in non_sympy_fields)

    @functools.wraps(cls.__new__)
    @_insert_args_in_signature([f.name for f in dataclasses.fields(cls)], idx=1)
    def new_method(cls, *args, evaluate: bool = False, **kwargs) -> type[ExprClass]:
        fields_with_values, hints = _extract_field_values(cls, *args, **kwargs)
        fields_with_sympified_values = {
            field: _validate(field, _safe_sympify(field, value))
            for field, value in fields_with_values.items()
        }
        sympy_args = tuple(
            value
            for field, value in fields_with_sympified_values.items()
            if _is_sympify(field)
        )
        expr = sp.Expr.__new__(cls, *sympy_args, **hints)
        for field, value in fields_with_sympified_values.items():
            if prop := getattr(type(expr), field.name, None):  # ruff: ignore[collapsible-if]
                if isinstance(prop, property):
                    continue
            setattr(expr, field.name, value)
        if evaluate:
            return expr.evaluate()
        return expr

    methods: dict[str, object] = {
        "__new__": new_method,
        "__getnewargs__": _get_field_values,
        "_hashable_content": _hashable_content_method,
    }
    if non_sympy_fields:
        methods["_eval_subs"] = _eval_subs_method
        methods["_xreplace"] = _xreplace_method
        methods["func"] = property(_func_method)
        if not hasattr(cls, "_sympystr"):
            methods["_sympystr"] = _print_expression
        if not hasattr(cls, "_sympyrepr"):
            methods["_sympyrepr"] = _print_expression
    for name, method in methods.items():
        setattr(cls, name, method)
    return cls


def _func_method(self: ExprClass) -> type:
    """Return a class-valued constructor preserving non-sympy arguments.

    SymPy's type queries require a class, while downstream dispatch compares it with the
    original class. Constructed instances retain their original type and pickle
    representation.
    """
    cls = type(self)
    overrides = {
        field.name: getattr(self, field.name)
        for field in get_non_sympy_fields(cls)
        if not _has_default_value(self, field)
    }
    if not overrides and _has_trailing_non_sympy_fields(cls):
        return cls
    metaclass = _ExpressionConstructor
    if not issubclass(metaclass, type(cls)):
        metaclass = type("ExpressionConstructor", (metaclass, type(cls)), {})
    return metaclass(
        cls.__name__,
        (cls,),
        {
            "__module__": cls.__module__,
            "__signature__": inspect.signature(cls),
            "_base": cls,
            "_overrides": overrides,
        },
    )


def _has_default_value(instance: DataclassInstance, field: Field) -> bool:
    if field.default is MISSING:
        return False
    value = getattr(instance, field.name)
    return type(value) is type(field.default) and _get_hashable_object(
        value
    ) == _get_hashable_object(field.default)


def _has_trailing_non_sympy_fields(cls: type) -> bool:
    fields = dataclasses.fields(cls)
    return all(_is_sympify(field) for field in fields[: len(get_sympy_fields(cls))])


def _print_expression(self: ExprClass, printer) -> str:
    positional = _has_trailing_non_sympy_fields(type(self))
    arguments = []
    for field in dataclasses.fields(self):
        value = getattr(self, field.name)
        if _is_sympify(field):
            rendered = printer._print(value)
            arguments.append(rendered if positional else f"{field.name}={rendered}")
        elif not _has_default_value(self, field):
            rendered = value.__name__ if isclass(value) else repr(value)
            arguments.append(f"{field.name}={rendered}")
    return f"{type(self).__name__}({', '.join(arguments)})"


class _ExpressionConstructor(type):
    """Reconstruct original instances while retaining SymPy's class-based dispatch."""

    def __call__(cls, *args, **kwargs):
        fields = dataclasses.fields(cls._base)
        sympy_fields = get_sympy_fields(cls._base)
        if len(args) == len(sympy_fields) < len(fields):
            kwargs = {
                f.name: a for f, a in zip(sympy_fields, args, strict=True)
            } | kwargs
            args = ()
        covered = {f.name for f in fields[: len(args)]} | set(kwargs)
        defaults = {k: v for k, v in cls._overrides.items() if k not in covered}
        return cls._base(*args, **defaults, **kwargs)

    def __eq__(cls, other: object) -> bool:
        return other is cls._base or (
            isinstance(other, _ExpressionConstructor) and other._base is cls._base
        )

    def __hash__(cls) -> int:
        return hash(cls._base)

    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, cls._base) and all(
            type(getattr(instance, name)) is type(value)
            and _get_hashable_object(getattr(instance, name))
            == _get_hashable_object(value)
            for name, value in cls._overrides.items()
        )


def _update_field_metadata(cls: T) -> T:
    """Set the ``sympify`` metadata for all fields of a dataclass-like class."""
    for field in dataclasses.fields(cls):
        new_metadata = dict(field.metadata)
        if "sympify" not in new_metadata:
            new_metadata["sympify"] = True
        field.metadata = MappingProxyType(new_metadata)
    return cls


@overload
def _get_hashable_object(obj: type) -> str: ...
@overload
def _get_hashable_object(obj: H) -> H: ...
@overload
def _get_hashable_object(obj: Any) -> str: ...
def _get_hashable_object(obj):
    if obj is None:
        obj = type(None)
    if isclass(obj):
        return f"{obj.__module__}.{obj.__qualname__}"
    try:
        hash(obj)
    except TypeError:
        return str(obj)
    return obj


def _extract_field_values(
    cls: type, *args, **kwargs
) -> tuple[dict[Field, Any], dict[str, Any]]:
    """Extract the attribute values from the constructor arguments.

    Returns a `tuple` of:

    1. the values for the dataclass fields extracted from ``*args`` and ``**kwargs``,
    2. a `dict` of remaining keyword arguments that can be used hints for the
       constructed :class:`sp.Expr <sympy.core.expr.Expr>` instance.

    An attempt is made to get any missing attributes from the type hints in the class
    definition.
    """
    fields = dataclasses.fields(cls)
    if len(args) == len(fields):
        return dict(zip(fields, args, strict=True)), kwargs
    if len(args) > len(fields):
        msg = (
            f"Expecting {len(fields)} positional arguments"
            f" ({', '.join(f.name for f in fields)}), but got {len(args)}"
        )
        raise ValueError(msg)
    fields_with_values = dict(zip(fields, args, strict=False))
    remaining_attrs = fields[len(args) :]
    missing: list[str] = []
    for field in remaining_attrs:
        if field.name in kwargs:
            fields_with_values[field] = kwargs.pop(field.name)
        elif field.default is MISSING:
            missing.append(field.name)
        else:
            fields_with_values[field] = field.default
    if missing:
        msg = f"Missing constructor arguments: {', '.join(missing)}"
        raise ValueError(msg)
    return fields_with_values, kwargs


def _safe_sympify(field: Field, value: dict[Field, Any]) -> dict[Field, Any]:
    if _is_sympify(field):
        try:
            return sp.sympify(value)  # ty: ignore[invalid-explicit-return]
        except (sp.SympifyError, TypeError, SymPyDeprecationWarning) as exc:
            msg = (
                f"Attribute {field.name} could not be sympified. Did you forget to mark"
                " it with argument(sympify=False)?"
            )
            raise TypeError(msg) from exc
    return value


def _validate(field: Field, value: T) -> T:
    if validator := field.metadata.get("validator"):
        validator(value)
    return value


class LatexMethod(Protocol):
    def __call__(self, printer: LatexPrinter, *args) -> str: ...


@dataclass_transform(field_specifiers=(argument, dataclasses.field))
def _implement_latex_repr(cls: type[T]) -> type[T]:
    repr_name = "_latex_repr_"
    _latex_repr_: LatexMethod | str | None = getattr(cls, repr_name, None)
    if _latex_repr_ is None:
        msg = (
            f"You need to define a {repr_name} str or method in order to decorate an"
            " unevaluated expression with a printer method for LaTeX representation."
        )
        raise NotImplementedError(msg)
    if callable(_latex_repr_):
        cls._latex = _latex_repr_
    else:
        attr_names = _get_attribute_names(cls)

        def latex_method(self, printer: LatexPrinter, *args) -> str:
            format_kwargs = {
                name: printer._print(getattr(self, name), *args) for name in attr_names
            }
            return _latex_repr_.format(**format_kwargs)

        cls._latex = latex_method
    return cls


@dataclass_transform(field_specifiers=(argument, dataclasses.field))
def _implement_doit(cls: type[ExprClass]) -> type[ExprClass]:
    _check_has_implementation(cls)

    @functools.wraps(cls.doit)
    def doit_method(self, deep: bool = True) -> sp.Expr:
        expr = self.evaluate()
        if deep:
            return expr.doit()
        return expr

    cls.doit = doit_method  # ty: ignore[invalid-assignment]
    return cls


def _check_has_implementation(cls: type) -> None:
    implementation_method = getattr(cls, "evaluate", None)
    if implementation_method is None:
        msg = "Decorated class must have an evaluate() method"
        raise ValueError(msg)
    if not callable(implementation_method):
        msg = "evaluate() must be a callable method"
        raise TypeError(msg)


def _insert_args_in_signature(
    new_params: Iterable[str] | None = None, idx: int = 0
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    if new_params is None:
        new_params = []

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        original_signature = inspect.signature(func)
        original_pars = list(original_signature.parameters.values())
        new_parameters = [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in new_params
        ]
        new_parameters = [*original_pars[:idx], *new_parameters, *original_pars[idx:]]
        wrapper.__signature__ = inspect.Signature(
            parameters=new_parameters,
            return_annotation=original_signature.return_annotation,
        )
        return wrapper

    return decorator


def _get_attribute_names(cls: type) -> tuple[str, ...]:
    """Get the public attributes of a class with dataclass-like semantics.

    >>> class MyClass:
    ...     a: int
    ...     b: int
    ...     _c: int
    ...     n: ClassVar[int] = 2
    ...
    ...     def print(self): ...
    >>> _get_attribute_names(MyClass)
    ('a', 'b')
    """
    return tuple(
        k
        for k, v in cls.__annotations__.items()
        if not callable(k)
        if not k.startswith("_")
        if not str(v).startswith("ClassVar")
    )


@dataclass_transform(field_specifiers=(argument, dataclasses.field))
def _set_assumptions(
    **assumptions: Unpack[SymPyAssumptions],
) -> Callable[[type[T]], type[T]]:
    def class_wrapper(cls: T) -> T:
        for assumption, value in assumptions.items():
            setattr(cls, f"is_{assumption}", value)
        return cls

    return class_wrapper


def _eval_subs_method(self, old, new, **hints):
    # https://github.com/sympy/sympy/blob/sympy-1.12/sympy/core/basic.py#L1117-L1147
    hit = False
    old_args = _get_field_values(self)
    new_args = list(old_args)
    for i, old_arg in enumerate(old_args):
        if not hasattr(old_arg, "_eval_subs"):
            continue
        if isclass(old_arg):
            continue
        new_attr = old_arg._subs(old, new, **hints)  # ruff: ignore[private-member-access]
        if not _aresame(new_attr, old_arg):
            hit = True
            new_args[i] = new_attr
    if hit:
        rv = type(self)(*new_args)
        hack2 = hints.get("hack2", False)
        if hack2 and self.is_Mul and not rv.is_Mul:  # 2-arg hack
            coefficient = sp.S.One
            nonnumber = []
            for i in new_args:
                if i.is_Number:
                    coefficient *= i
                else:
                    nonnumber.append(i)
            nonnumber = self.func(*nonnumber)
            if coefficient is sp.S.One:
                return nonnumber
            return self.func(coefficient, nonnumber, evaluate=False)
        return rv
    return self


def _hashable_content_method(self) -> tuple:
    hashable_content = super(sp.Expr, self)._hashable_content()
    if not dataclasses.is_dataclass(self):
        return hashable_content
    remaining_content = (
        _get_hashable_object(getattr(self, field.name))
        for field in dataclasses.fields(self)
        if not _is_sympify(field)
    )
    return (*hashable_content, *remaining_content)


def _xreplace_method(self, rule) -> tuple[sp.Expr, bool]:
    # https://github.com/sympy/sympy/blob/sympy-1.12/sympy/core/basic.py#L1233-L1253
    if self in rule:
        return rule[self], True
    if rule:
        new_args = []
        hit = False
        for arg in _get_field_values(self):
            if hasattr(arg, "_xreplace") and not isclass(arg):
                replace_result, is_replaced = arg._xreplace(rule)  # ruff: ignore[private-member-access]
            else:
                replace_result, is_replaced = _replace_non_sympy_value(arg, rule)
            new_args.append(replace_result)
            hit |= is_replaced
        if hit:
            return type(self)(*new_args), True
    return self, False


def _replace_non_sympy_value(value: Any, rule: Any) -> tuple[Any, bool]:
    """Replace a non-sympy attribute only if the rule has a key of the same type.

    A lookup through ``value in rule`` is too lenient for such attributes: `False`
    equals ``0`` and ``sympy.Integer(0)``, and mappings like `.ParameterValues` also
    accept integer keys as positions.
    """
    if not isinstance(rule, abc.Mapping):
        return value, False
    for key, replacement in rule.items():
        if type(key) is type(value) and key == value:
            return replacement, True
    return value, False


def _get_field_values(self: DataclassInstance) -> tuple[Any, ...]:
    """Get the field values of a dataclass-like class without recursing.

    This is a shallow alternative to :func:`dataclasses.astuple`, which recurses into
    nested dataclasses and converts them to `tuple` as well. Since decorated classes are
    both dataclasses and `~sympy.core.expr.Expr` instances, that recursion would destroy
    nested expressions, for instance when pickling.
    """
    return tuple(getattr(self, field.name) for field in dataclasses.fields(self))


def get_sympy_fields(
    cls: DataclassInstance | type[DataclassInstance],
) -> tuple[Field[Any], ...]:
    return tuple(f for f in dataclasses.fields(cls) if _is_sympify(f))


def get_non_sympy_fields(
    cls: DataclassInstance | type[DataclassInstance],
) -> tuple[Field[Any], ...]:
    return tuple(f for f in dataclasses.fields(cls) if not _is_sympify(f))


def _is_sympify(field: Field[Any]) -> bool:
    return bool(field.metadata.get("sympify"))
