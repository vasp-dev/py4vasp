# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Show the arguments of the routine that a generic routine forwards them to.

A mixin implements routines like *plot* for all classes, so they accept any arguments and
pass them on to the routine that the class defines. A user who calls help() needs the
arguments of the latter.
"""

import inspect
import types

from py4vasp._util import docstring


def document_arguments(cls: type, mixin: type, names: tuple[str, ...], target: str):
    """Document the generic routines of a mixin with the arguments of the target.

    Parameters
    ----------
    cls
        The class that inherits from the mixin. If it defines the target, it obtains its
        own version of every generic routine.
    mixin
        The class that implements the generic routines.
    names
        The names of the generic routines. The ones that the class or one of its parents
        implements in a different way are not modified.
    target
        The name of the routine that receives the arguments.
    """
    if target not in cls.__dict__:
        return
    for name in names:
        generic = mixin.__dict__[name]
        if getattr(getattr(cls, name), "__code__", None) is generic.__code__:
            routine = _copy_with_arguments_of(cls.__dict__[target], generic)
            routine.__module__ = cls.__module__
            routine.__qualname__ = f"{cls.__qualname__}.{name}"
            setattr(cls, name, routine)


def _copy_with_arguments_of(target, generic):
    # same code, so the documented routine cannot behave differently from the generic one
    routine = types.FunctionType(
        generic.__code__,
        generic.__globals__,
        generic.__name__,
        generic.__defaults__,
        generic.__closure__,
    )
    returns = inspect.signature(generic).return_annotation
    parameters = [
        parameter.replace(annotation=_resolve(parameter.annotation, target))
        for parameter in inspect.signature(target).parameters.values()
    ]
    signature = inspect.Signature(parameters, return_annotation=returns)
    routine.__signature__ = signature
    routine.__annotations__ = _annotations(signature)
    routine.__doc__ = docstring.copy_parameters(
        inspect.getdoc(target), inspect.getdoc(generic)
    )
    return routine


def _resolve(annotation, target):
    # a string refers to names in the module of the target, not in the one of the mixin
    if not isinstance(annotation, str):
        return annotation
    try:
        return eval(annotation, target.__globals__)
    except Exception:
        return annotation


def _annotations(signature):
    annotations = {
        name: parameter.annotation for name, parameter in signature.parameters.items()
    }
    annotations["return"] = signature.return_annotation
    empty = inspect.Signature.empty
    return {name: hint for name, hint in annotations.items() if hint is not empty}
