# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
import typing

import numpy as np
import pytest

from py4vasp import exception
from py4vasp._util import slicing


@pytest.mark.parametrize("cut, index", [("a", 0), ("b", 1), ("c", 2)])
def test_orthorhombic(cut, index, Assert):
    cell = np.diag((3, 4, 5))
    expected_plane = np.delete(np.delete(cell, index, axis=0), index, axis=1)
    actual_plane = slicing.plane(cell, cut)
    Assert.allclose(actual_plane.vectors, expected_plane)
    assert actual_plane.cut == cut


@pytest.mark.parametrize("cut, indices", [("a", (0, 2)), ("b", (1, 0)), ("c", (2, 1))])
def test_unusual_orthorhombic(cut, indices, Assert):
    cell = np.roll(np.diag((3, 4, 5)), shift=1, axis=0)
    expected_plane = np.delete(np.delete(cell, indices[0], axis=0), indices[1], axis=1)
    actual_plane = slicing.plane(cell, cut)
    Assert.allclose(actual_plane.vectors, expected_plane)
    assert actual_plane.cut == cut


@pytest.mark.parametrize("cut, index", [("a", 0), ("b", 1), ("c", 2)])
def test_nearly_orthorhombic(cut, index, Assert):
    cell = 0.01 * np.ones((3, 3)) + np.diag((3, 4, 5))
    expected_plane = np.delete(cell, index, axis=0)
    # the expected plane is in 3d and the actual plane in 2d should have same angles
    # and lengths
    approximate_plane = np.delete(np.delete(cell, index, axis=0), index, axis=1)
    actual_plane = slicing.plane(cell, cut).vectors
    Assert.allclose(actual_plane @ actual_plane.T, expected_plane @ expected_plane.T)
    assert np.max(np.abs(approximate_plane - actual_plane)) < 0.1


XX = np.sqrt(1 - np.sqrt(0.75))


@pytest.mark.parametrize(
    "normal, expected_plane",
    [
        ("x", [[XX, 1 + XX], [1 + XX, XX]]),
        ("y", [[1, 1], [1 + XX, -XX]]),
        ("z", [[XX + 1, -XX], [1, 1]]),
    ],
)
def test_rotate_to_user_defined_axis(normal, expected_plane, Assert):
    cell = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    actual_plane = slicing.plane(cell, "a", normal)
    Assert.allclose(actual_plane.vectors, expected_plane)
    Assert.allclose(actual_plane.cell, cell)


@pytest.mark.parametrize(
    "normal, rotation",
    (("x", [[1, 0], [0, 1]]), ("y", [[-1, 0], [0, 1]]), ("z", [[0, 1], [-1, 0]])),
)
def test_normal_with_orthonormal_cell(normal, rotation, Assert):
    cell = np.diag((3, 4, 5))
    expected_plane = np.dot(np.delete(np.delete(cell, 0, axis=0), 0, axis=1), rotation)
    actual_plane = slicing.plane(cell, "a", normal)
    Assert.allclose(actual_plane.vectors, expected_plane)
    Assert.allclose(actual_plane.cell, cell)
    assert actual_plane.cut == "a"


@pytest.mark.parametrize("cut, diagonal", [("a", [4, 5]), ("b", [3, 5]), ("c", [3, 4])])
def test_no_rotation_orthorhombic_cell(cut, diagonal, Assert):
    cell = np.diag((3, 4, 5))
    expected_plane = np.diag(diagonal)
    actual_plane = slicing.plane(cell, cut, normal=None)
    Assert.allclose(actual_plane.vectors, expected_plane)


@pytest.mark.parametrize("cut, index", [("a", 0), ("b", 1), ("c", 2)])
def test_no_rotation_nontrivial_cell(cut, index, Assert):
    cell = np.array([[0, 1, 1.1], [0.9, 0, 1.1], [0.9, 1, 0]])
    vectors = np.delete(cell, index, axis=0)
    expected_products = vectors @ vectors.T
    actual_plane = slicing.plane(cell, cut, normal=None).vectors
    Assert.allclose(actual_plane[0, 1], 0)
    actual_products = actual_plane @ actual_plane.T
    Assert.allclose(actual_products, expected_products)


def test_raise_error_if_normal_is_not_obvious():
    with pytest.raises(exception.IncorrectUsage):
        slicing.plane(np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), "a")


def test_raise_error_for_unknown_choices():
    with pytest.raises(exception.IncorrectUsage):
        slicing.plane(np.eye(3), "unknown")
    with pytest.raises(exception.IncorrectUsage):
        slicing.plane(np.eye(3), "a", normal="unknown")


@pytest.mark.parametrize("cut", ("a", "b", "c"))
@pytest.mark.parametrize("fraction", (-0.4, 0, 0.4, 0.8, 1.2))
def test_slice_grid_scalar(cut, fraction, Assert):
    grid_scalar = np.random.random((10, 12, 14)) + 0.1
    if cut == "a":
        index = np.round(fraction * 10).astype(np.int_) % 10
        expected_data = grid_scalar[index, :, :]
    elif cut == "b":
        index = np.round(fraction * 12).astype(np.int_) % 12
        expected_data = grid_scalar[:, index, :]
    else:
        index = np.round(fraction * 14).astype(np.int_) % 14
        expected_data = grid_scalar[:, :, index]
    plane = slicing.Plane(
        vectors=None, cut=cut
    )  # vectors & cell should not be necessary
    actual_data = slicing.grid_scalar(grid_scalar, plane, fraction)
    Assert.allclose(actual_data, expected_data)


@pytest.mark.parametrize("cut", ("a", "b", "c"))
@pytest.mark.parametrize("fraction", (-0.4, 0, 0.4, 0.8, 1.2))
def test_slice_grid_vector(cut, fraction, Assert):
    grid_vector = np.random.random((3, 10, 12, 14)) + 0.1
    ignored = 99
    if cut == "a":
        index = np.round(fraction * 10).astype(np.int_) % 10
        cell = np.diag((ignored, 2, 3))
        expected_data = grid_vector[1:, index, :, :]
    elif cut == "b":
        index = np.round(fraction * 12).astype(np.int_) % 12
        expected_data = grid_vector[::2, :, index, :]
        cell = np.diag((2, ignored, 3))
    else:
        index = np.round(fraction * 14).astype(np.int_) % 14
        expected_data = grid_vector[:2, :, :, index]
        cell = np.diag((2, 3, ignored))
    plane = slicing.Plane(vectors=[[2, 0], [0, 3]], cell=cell, cut=cut)
    actual_data = slicing.grid_vector(grid_vector, plane, fraction)
    Assert.allclose(actual_data, expected_data)


@pytest.mark.parametrize("cut, index", [("a", 0), ("b", 1), ("c", 2)])
def test_slice_grid_vector_nontrivial_cell(cut, index, Assert):
    fraction = 0
    cell = np.array([[0, 1, 1.1], [0.9, 0, 1.1], [0.9, 1, 0]])
    vectors = np.delete(cell, index, axis=0)
    normal = np.cross(*vectors)
    plane = slicing.plane(cell, cut, normal=None)
    alpha = np.linspace(-1, 2, 10)
    beta = np.linspace(-2, 1, 12)
    gamma = np.linspace(-1.5, 1.5, 14)
    grid_vector = np.array(
        [
            [
                [a * vectors[0] + b * vectors[1] + c * normal for a in alpha]
                for b in beta
            ]
            for c in gamma
        ]
    ).T
    if cut == "a":
        expected_data = np.array(
            [
                [alpha[0] * plane.vectors[0] + b * plane.vectors[1] for b in beta]
                for c in gamma
            ]
        ).T
    elif cut == "b":
        expected_data = np.array(
            [
                [a * plane.vectors[0] + beta[0] * plane.vectors[1] for a in alpha]
                for c in gamma
            ]
        ).T
    else:
        expected_data = np.array(
            [[a * plane.vectors[0] + b * plane.vectors[1] for a in alpha] for b in beta]
        ).T
    actual_data = slicing.grid_vector(grid_vector, plane, fraction)
    Assert.allclose(actual_data, expected_data)


def test_cut_fraction_is_a_required_exclusive_group_of_fractions():
    base, *metadata = typing.get_args(slicing.CutFraction)
    assert typing.get_origin(slicing.CutFraction) is typing.Annotated
    assert base == float | None
    (group,) = [item for item in metadata if isinstance(item, slicing.ExclusiveGroup)]
    assert (group.name, group.required) == ("cut", True)
    assert "lattice vectors" in group.description
    # the fraction wraps periodically, so this interval holds every distinct cut
    assert slicing.Range(minimum=0.0, maximum=1.0) in metadata


@pytest.mark.parametrize(
    "marker", (slicing.ExclusiveGroup("cut"), slicing.Range(minimum=0.0))
)
def test_markers_cannot_be_changed(marker):
    field = dataclasses.fields(marker)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(marker, field, None)


def test_group_and_range_are_optional_by_default():
    assert slicing.ExclusiveGroup("cut").required is False
    assert slicing.Range() == slicing.Range(minimum=None, maximum=None)


@pytest.mark.parametrize(
    "marker, text",
    (
        (slicing.Shape(int, 3), "Shape(int, length=3)"),
        (slicing.Shape(float), "Shape(float)"),
        (slicing.Choices("x", "auto"), "Choices('x', 'auto')"),
        (slicing.ExclusiveGroup("cut"), "ExclusiveGroup('cut')"),
        (
            slicing.ExclusiveGroup("cut", required=True, description="Which vector."),
            "ExclusiveGroup('cut', required=True)",
        ),
    ),
)
def test_marker_is_brief_in_a_signature(marker, text):
    assert repr(marker) == text


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("supercell", [None, 2, 2.0, np.int64(3), np.array(2), [2]])
def test_parse_supercell_scalar(supercell, dimension, Assert):
    actual = slicing.parse_supercell(supercell, dimension)
    assert actual.dtype == np.int_
    expected = 1 if supercell is None else supercell
    Assert.allclose(actual, np.full(dimension, expected))


@pytest.mark.parametrize("supercell", [(2, 1), [3, 4], np.ceil([1.5, 1.2]), (1, 2, 3)])
def test_parse_supercell_vector(supercell, Assert):
    actual = slicing.parse_supercell(supercell, len(supercell))
    assert actual.dtype == np.int_
    Assert.allclose(actual, supercell)


@pytest.mark.parametrize(
    "supercell, reason",
    [
        ("foo", "integer"),
        ("2", "integer"),
        ([[1], [1, 2]], "integer"),
        ((None, 1), "integer"),
        ((2.5, 2), "noninteger"),
        (np.nan, "noninteger"),
        (np.inf, "noninteger"),
        ((1, 2, 3), "one or two integers"),
        ([], "one or two integers"),
        (np.eye(2), "one or two integers|noninteger"),
        (0, "at least once"),
        ((-1, 2), "at least once"),
    ],
)
@pytest.mark.filterwarnings("error")
def test_parse_supercell_error(supercell, reason):
    with pytest.raises(exception.IncorrectUsage, match=reason) as error:
        slicing.parse_supercell(supercell, 2)
    assert "supercell" in str(error.value)


def test_parse_supercell_error_names_dimension():
    with pytest.raises(exception.IncorrectUsage, match="one or three integers"):
        slicing.parse_supercell((1, 2), 3)
