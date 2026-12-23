# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Checks every routine a quantity offers to tools that present it to a user.

A tool builds a form for each of these routines from what py4vasp declares: the
docstring describes the routine and its parameters, the annotations their types. So
the docstrings must parse and read as prose outside the examples.
"""

import inspect
import re
import types
import typing

import numpy as np
import numpy.typing
import pytest

from py4vasp._calculation import _ensure_all_quantities_imported
from py4vasp._calculation.dispatch import _REGISTRY
from py4vasp._util import docstring, slicing

ROUTINES = (
    "read",
    "to_dict",
    "plot",
    "to_graph",
    "to_view",
    "to_contour",
    "to_quiver",
    "to_stm",
    "_to_database",
    "print",
    "__str__",
    "selections",
    "number_steps",
)


def _quantity_classes():
    _ensure_all_quantities_imported()
    for name, entry in _REGISTRY.items():
        if name.startswith("_"):
            continue
        if isinstance(entry, dict):
            yield from (cls for key, cls in entry.items() if not key.startswith("_"))
        else:
            yield entry


def _routines():
    for cls in _quantity_classes():
        for name in ROUTINES:
            routine = getattr(cls, name, None)
            if routine is None or routine is getattr(object, name, None):
                continue
            yield pytest.param(routine, id=f"{cls.__name__}.{name}")


def _prose(routine):
    parsed = docstring.parse(inspect.getdoc(routine))
    prose = [parsed.summary, parsed.extended_summary]
    prose += [entry.description for entry in parsed.parameters + parsed.returns]
    prose += [text for name, text in parsed.sections.items() if name != "Examples"]
    return prose


@pytest.mark.parametrize("routine", list(_routines()))
def test_docstring_is_prose_outside_the_examples(routine):
    assert not any(">>>" in text for text in _prose(routine))


# A tool shows the documentation of a routine without its Examples section, so the
# rest must not send the reader there; it can give a short example inline instead.
_POINTS_TO_THE_EXAMPLES = re.compile(
    r"(?<!for )\bexamples?\s+(below|above)\b"
    r"|\bthe\s+examples\b|\bexamples?\s+section\b"
    r"|\bsee\s+(the\s+)?examples?\b|\bfollowing\s+examples?\b",
    re.IGNORECASE,
)


def _all_public_routines():
    for cls in _quantity_classes():
        for name in sorted(name for name in dir(cls) if not name.startswith("_")):
            routine = getattr(cls, name)
            if callable(routine) and inspect.getdoc(routine):
                yield pytest.param(routine, id=f"{cls.__name__}.{name}")


@pytest.mark.parametrize(
    "text, points",
    [
        ("the examples below show how to list them", True),
        ("see Examples for how to list them", True),
        ("as the following example shows", True),
        ("details are in the Example section", True),
        ("states, for example below the Fermi energy, are", False),
        ("For the example data of the demo module", False),
    ],
)
def test_what_counts_as_pointing_to_the_examples(text, points):
    assert bool(_POINTS_TO_THE_EXAMPLES.search(text)) == points


@pytest.mark.parametrize("routine", list(_all_public_routines()))
def test_prose_does_not_point_to_the_examples(routine):
    prose = _prose(routine)
    pointers = [text for text in prose if _POINTS_TO_THE_EXAMPLES.search(text)]
    assert pointers == []


@pytest.mark.parametrize("routine", list(_routines()))
def test_every_parameter_and_the_return_are_annotated(routine):
    hints = typing.get_type_hints(routine, include_extras=True)
    parameters = inspect.signature(routine).parameters
    assert [name for name in parameters if name not in hints and name != "self"] == []
    assert "return" in hints


@pytest.mark.parametrize("routine", list(_routines()))
def test_documented_types_match_the_annotations(routine):
    hints = typing.get_type_hints(routine, include_extras=True)
    for entry in docstring.parse(inspect.getdoc(routine)).parameters:
        assert entry.name in hints, f"{entry.name} is documented but not annotated"
        assert entry.type == docstring.format_type(hints[entry.name]), entry.name


# Types a type checker accepted for these parameters before they were annotated for
# forms. Existing code passes them, so the annotations must keep accepting them.
_ACCEPTED_BEFORE = {
    "supercell": np.ndarray,
    "normal": str,
    "omega": np.ndarray,
    "radius": np.ndarray,
    "ion_types": np.ndarray,
}
# Older numpy versions write ArrayLike as a plain union, newer ones as an alias.
_ARRAY_LIKE = getattr(numpy.typing.ArrayLike, "__value__", numpy.typing.ArrayLike)


@pytest.mark.parametrize("parameter, type_", _ACCEPTED_BEFORE.items())
def test_annotations_keep_accepting_what_they_accepted_before(parameter, type_):
    rejecting = []
    for routine in _all_public_routines():
        routine, id_ = routine.values[0], routine.id
        if parameter not in inspect.signature(routine).parameters:
            continue
        # some routines return a type of an optional package, which cannot be resolved
        annotation = inspect.signature(routine).parameters[parameter].annotation
        hint = _resolve(annotation, routine)
        if not _accepts(hint, type_):
            rejecting.append(f"{id_}: {docstring.format_type(hint)}")
    assert rejecting == []


def _resolve(annotation, routine):
    if annotation is inspect.Parameter.empty:
        return typing.Any
    holder = types.SimpleNamespace(__annotations__={"parameter": annotation})
    namespace = routine.__globals__
    return typing.get_type_hints(holder, namespace)["parameter"]


def _accepts(annotation, type_):
    "Whether a type checker accepts a value of the type for the annotation."
    if annotation in (typing.Any, numpy.typing.ArrayLike, _ARRAY_LIKE):
        return True  # numpy accepts arrays, scalars, and nested sequences
    arguments = typing.get_args(annotation)
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        merged_array_like = set(typing.get_args(_ARRAY_LIKE)) <= set(arguments)
        return merged_array_like or any(_accepts(arg, type_) for arg in arguments)
    origin = typing.get_origin(annotation) or annotation
    return isinstance(origin, type) and issubclass(type_, origin)


@pytest.mark.parametrize("routine", list(_routines()))
def test_cut_plane_takes_exactly_one_of_a_b_c(routine):
    hints = typing.get_type_hints(routine, include_extras=True)
    cuts = [name for name in "abc" if name in inspect.signature(routine).parameters]
    assert cuts in ([], ["a", "b", "c"])
    assert all(hints[name] == slicing.CutFraction for name in cuts)
