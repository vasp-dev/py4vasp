# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import itertools
import re
import types
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pytest

from py4vasp import demo, exception, interpolate, raw
from py4vasp._calculation.effective_coulomb import (
    EffectiveCoulomb,
    EffectiveCoulombHandler,
    image_potential_at_cells,
)
from py4vasp._raw.models import EffectiveCoulombModel
from py4vasp._third_party import numeric
from py4vasp._util import check, convert, ewald


@dataclass
class Setup:
    has_frequencies: bool
    has_positions: bool
    is_nonpolarized: bool
    is_collinear: bool
    number_wannier: int


@pytest.fixture(params=["crpa", "crpa_two_center", "crpar", "crpar_two_center"])
def effective_coulomb(raw_data, request):
    return create_coulomb_reference(raw_data, request.param)


@pytest.fixture
def collinear_crpa(raw_data):
    return create_coulomb_reference(raw_data, "crpa_two_center")


@pytest.fixture
def nonpolarized_crpar(raw_data):
    return create_coulomb_reference(raw_data, "crpar_two_center")


@pytest.fixture
def collinear_crpar(raw_data):
    return create_coulomb_reference(raw_data, "crpar")


def create_coulomb_reference(raw_data, param):
    raw_coulomb = raw_data.effective_coulomb(param)
    coulomb = EffectiveCoulomb.from_data(raw_coulomb)
    coulomb.ref = types.SimpleNamespace()
    setup = determine_setup(raw_coulomb)
    coulomb.ref.read_data = setup_read_data(setup, raw_coulomb)
    coulomb.ref.omega_data = setup_omega_data(setup, coulomb.ref.read_data)
    coulomb.ref.radial_data = setup_radial_data(setup, coulomb.ref.read_data)
    coulomb.ref.overview_data = setup_overview_data(setup, coulomb.ref.read_data)
    coulomb.ref.is_collinear = setup.is_collinear
    return coulomb


def determine_setup(raw_coulomb):
    return Setup(
        has_frequencies=len(raw_coulomb.frequencies) > 1,
        has_positions=not check.is_none(raw_coulomb.positions),
        is_nonpolarized=(len(raw_coulomb.bare_potential_low_cutoff) == 1),
        is_collinear=(len(raw_coulomb.bare_potential_low_cutoff) == 3),
        number_wannier=raw_coulomb.number_wannier_states,
    )


def setup_read_data(setup, raw_coulomb):
    axis_U = 2 if setup.has_frequencies else 1
    C = unpack(setup.number_wannier, raw_coulomb.bare_potential_low_cutoff, axis=1)
    V = unpack(setup.number_wannier, raw_coulomb.bare_potential_high_cutoff, axis=1)
    U = unpack(setup.number_wannier, raw_coulomb.screened_potential, axis=axis_U)
    if setup.has_positions:
        V = np.moveaxis(V, -1, 0)
        U = np.moveaxis(U, -1, 0)
    if setup.has_frequencies:
        U = np.moveaxis(U, 1 if setup.has_positions else 0, -1)
        V = V[..., np.newaxis]
        C = C[..., np.newaxis]
    result = {
        "bare_high_cutoff": V,
        "bare_low_cutoff": C,
        "screened": U,
    }
    if setup.has_frequencies:
        result["frequencies"] = convert.to_complex(raw_coulomb.frequencies[:])
    if not check.is_none(raw_coulomb.positions):
        if check.is_none(raw_coulomb.cell.scale):
            lattice_vectors = raw_coulomb.cell.lattice_vectors
        else:
            lattice_vectors = raw_coulomb.cell.scale * raw_coulomb.cell.lattice_vectors
        result["lattice_vectors"] = lattice_vectors
        result["positions"] = raw_coulomb.positions
    if not check.is_none(raw_coulomb.dielectric_function):
        dielectric_function = convert.to_complex(raw_coulomb.dielectric_function[:])
        if not setup.has_frequencies:
            dielectric_function = dielectric_function[..., 0]
        result["dielectric_function"] = dielectric_function
    return result


def unpack(num_wannier, data, axis):
    data = convert.to_complex(data[:])
    shape = (
        data.shape[:axis]
        + (num_wannier, num_wannier, num_wannier, num_wannier)
        + data.shape[axis + 1 :]
    )
    return data.reshape(shape)


def setup_omega_data(setup, read_data):
    if not setup.has_frequencies:
        return None
    weight = (1 if setup.is_nonpolarized else 0.5) / setup.number_wannier
    weight_j = 1 / (setup.number_wannier - 1)
    if setup.has_positions:
        screened_potential = read_data["screened"][0]
        bare_potential = read_data["bare_high_cutoff"][0]
        U_for_both = weight * np.einsum(f"rsiiiiw->rw", read_data["screened"])
    else:
        screened_potential = read_data["screened"]
        bare_potential = read_data["bare_high_cutoff"]
        U_for_both = None
    U = weight * np.einsum(f"siiiiw->sw", screened_potential)
    u = weight_j * (weight * np.einsum(f"sijjiw->sw", screened_potential) - U)
    J = weight_j * (weight * np.einsum(f"sijijw->sw", screened_potential) - U)
    V = weight * np.einsum(f"siiiiw->sw", bare_potential)
    v = weight_j * (weight * np.einsum(f"sijjiw->sw", bare_potential) - V)
    Vj = weight_j * (weight * np.einsum(f"sijijw->sw", bare_potential) - V)
    return {
        "frequencies": read_data.get("frequencies"),
        "screened U": U,
        "screened u": u,
        "screened J": J,
        "screened V": U,
        "screened v": u,
        "bare V": V,
        "bare v": v,
        "bare J": Vj,
        "bare U": V,
        "bare u": v,
        "U for both": U_for_both,
    }


def setup_radial_data(setup, read_data):
    if not setup.has_positions:
        return None
    weight = (1 if setup.is_nonpolarized else 0.5) / setup.number_wannier
    weight_j = 1 / (setup.number_wannier - 1)
    if setup.has_frequencies:
        screened_potential = read_data["screened"][..., 0]
        bare_potential = read_data["bare_high_cutoff"][..., 0]
    else:
        screened_potential = read_data["screened"]
        bare_potential = read_data["bare_high_cutoff"]
    U = weight * np.einsum("rsiiii->sr", screened_potential.real)
    J = weight_j * (weight * np.einsum("rsijij->sr", screened_potential.real) - U)
    return {
        "radius": nearest_image_distance(
            read_data["positions"][:], read_data["lattice_vectors"]
        ),
        "screened U": U,
        "screened J": J,
        "bare V": np.einsum("rsiiii->sr", bare_potential.real) * weight,
        "label for both": [
            f"screened U @ {position}" for position in read_data["positions"]
        ],
    }


def nearest_image_distance(positions, lattice_vectors, reach=4):
    # The data repeats in the supercell spanned by the k-point mesh. Trying far more
    # images than necessary is slow but obviously correct.
    mesh = np.max(positions, axis=0) + 1
    shifts = np.array(list(itertools.product(range(-reach, reach + 1), repeat=3)))
    images = positions[:, np.newaxis] + shifts * mesh
    return np.min(np.linalg.norm(images @ lattice_vectors, axis=-1), axis=1)


def setup_overview_data(setup, read_data):
    weight = (1 if setup.is_nonpolarized else 0.5) / setup.number_wannier
    weight_j = 1 / (setup.number_wannier - 1)
    U_ijkl = read_data["screened"]
    V_ijkl = read_data["bare_high_cutoff"]
    if setup.has_frequencies:  # only omega = 0
        U_ijkl = U_ijkl[..., 0]
        V_ijkl = V_ijkl[..., 0]
    if setup.has_positions:  # only r = 0
        U_ijkl = U_ijkl[0]
        V_ijkl = V_ijkl[0]
    # make spin diagonal
    U_ijkl = U_ijkl[:2]
    V_ijkl = V_ijkl[:2]
    U = weight * np.einsum("siiii->", U_ijkl)
    u = weight_j * (weight * np.einsum("sijji->", U_ijkl) - U)
    J = weight_j * (weight * np.einsum("sijij->", U_ijkl) - U)
    V = weight * np.einsum("siiii->", V_ijkl)
    v = weight_j * (weight * np.einsum("sijji->", V_ijkl) - V)
    Vj = weight_j * (weight * np.einsum("sijij->", V_ijkl) - V)
    return {
        "screened_U_uppercase": U,
        "screened_u_lowercase": u,
        "screened_J_uppercase": J,
        "bare_V_uppercase": V,
        "bare_v_lowercase": v,
        "bare_J_uppercase": Vj,
    }


def test_read(effective_coulomb, Assert):
    actual = effective_coulomb.read()
    assert actual.keys() == effective_coulomb.ref.read_data.keys()
    for key in actual.keys():
        assert actual[key].shape == effective_coulomb.ref.read_data[key].shape
        Assert.allclose(actual[key], effective_coulomb.ref.read_data[key])


def test_plot(effective_coulomb, Assert):
    if effective_coulomb.ref.omega_data is not None:
        graph = effective_coulomb.plot(omega=...)
        omega_data = effective_coulomb.ref.omega_data
        expected_labels = ["screened U", "screened J", "bare V"]
        check_plot_has_correct_series(graph, omega_data, expected_labels, Assert)
    else:
        check_plot_raises_error(effective_coulomb)


@pytest.mark.parametrize("selection", ["U u J", "screened(U, u, J)", "bare(V, v, J)"])
def test_plot_component_selection(collinear_crpar, selection, Assert):
    graph = collinear_crpar.plot(selection)
    omega_data = collinear_crpar.ref.omega_data
    if "bare" in selection:
        expected_labels = ["bare V", "bare v", "bare J"]
    else:
        expected_labels = ["screened U", "screened u", "screened J"]
    check_plot_has_correct_series(graph, omega_data, expected_labels, Assert)


@pytest.mark.parametrize(
    "selection, expected_labels",
    [
        ("screened(V, v)", ["screened V", "screened v"]),
        ("bare(U, u)", ["bare U", "bare u"]),
    ],
)
def test_plot_with_unusual_labels(collinear_crpar, selection, expected_labels, Assert):
    graph = collinear_crpar.plot(selection)
    omega_data = collinear_crpar.ref.omega_data
    check_plot_has_correct_series(graph, omega_data, expected_labels, Assert)


def check_plot_has_correct_series(graph, omega_data, expected_labels, Assert):
    assert len(graph) == len(expected_labels)
    assert graph.xlabel == "Im(ω) (eV)"
    assert graph.ylabel == "Coulomb potential (eV)"
    for series, label in zip(graph, expected_labels):
        Assert.allclose(series.x, omega_data["frequencies"].imag)
        potential = omega_data[label]
        Assert.allclose(series.y, np.sum(potential[:2], axis=0).real)
        assert series.label == label


def check_plot_raises_error(effective_coulomb):
    with pytest.raises(exception.DataMismatch):
        effective_coulomb.plot(omega=...)


@pytest.mark.parametrize("selection", ["total", "up~up", "down~down", "up~down"])
def test_plot_selected_spin(collinear_crpar, selection, Assert):
    effective_coulomb = collinear_crpar
    if selection == "total":
        spin_selection = slice(None, 2)
        factor = 1.0
    else:
        spin_map = {"up~up": 0, "down~down": 1, "up~down": 2}
        spin_selection = slice(spin_map[selection], spin_map[selection] + 1)
        factor = 2.0

    # not specifying omega or radius defaults to frequency plot
    graph = effective_coulomb.plot(selection)
    assert len(graph) == 1
    potential = factor * effective_coulomb.ref.omega_data["screened U"]
    Assert.allclose(graph[0].y, np.sum(potential[spin_selection], axis=0).real)
    assert graph[0].label == f"screened {selection}"


@pytest.mark.parametrize(
    "selection", ["up~up", "down~down", "up~down", "invalid_selection"]
)
def test_plot_invalid_selection(nonpolarized_crpar, selection):
    # must not use magnetism-specific selections for nonpolarized data
    effective_coulomb = nonpolarized_crpar
    with pytest.raises(exception.IncorrectUsage):
        effective_coulomb.plot(selection)


def test_plot_with_analytic_continuation(nonpolarized_crpar, Assert):
    pytest.importorskip("scipy")
    omega_data = nonpolarized_crpar.ref.omega_data
    omega = np.linspace(0, 10, 20)
    expected_U = numeric.analytic_continuation(
        omega_data["frequencies"], omega_data["screened U"], omega
    )
    graph = nonpolarized_crpar.plot("U", omega=omega)
    assert len(graph) == 1
    assert graph.xlabel == "ω (eV)"
    assert graph.ylabel == "Coulomb potential (eV)"
    series = graph[0]
    Assert.allclose(series.x, omega)
    # the rational fit of random data is ill-conditioned near the edge of the
    # frequency range, so plot and reference may differ by a few 1e-12
    Assert.allclose(series.y, expected_U[0].real, tolerance=10_000)
    assert series.label == "screened U"


def test_plot_with_analytic_continuation_and_spin_selection(collinear_crpar, Assert):
    pytest.importorskip("scipy")
    omega_data = collinear_crpar.ref.omega_data
    omega = np.linspace(0, 10, 20)
    expected_output = 2 * numeric.analytic_continuation(
        omega_data["frequencies"], omega_data["screened U"], omega
    )
    graph = collinear_crpar.plot("down~down", omega=omega)
    assert len(graph) == 1
    series = graph[0]
    Assert.allclose(series.x, omega)
    # the rational fit of random data is ill-conditioned near the edge of the
    # frequency range, so plot and reference may differ by a few 1e-12
    Assert.allclose(series.y, expected_output[1].real, tolerance=10_000)
    assert series.label == "screened down~down"


def test_plot_with_custom_analytic_continuation_parameters(nonpolarized_crpar, Assert):
    config = interpolate.AAAConfig(
        rtol=1e-5, max_terms=50, clean_up=False, clean_up_tol=1e-6
    )
    omega = np.linspace(0, 10, 20)
    with patch("py4vasp._third_party.numeric.analytic_continuation") as mock:
        mock.return_value = np.zeros_like(omega)
        graph = nonpolarized_crpar.plot("U", omega=omega, config=config)
        mock.assert_called_once()
        assert mock.call_args.kwargs["config"] == config


def test_plot_radial_potential(effective_coulomb, Assert):
    if effective_coulomb.ref.radial_data is not None:
        check_radial_plot_has_correct_series(effective_coulomb, Assert)
    else:
        check_radial_plot_raises_error(effective_coulomb)


def check_radial_plot_has_correct_series(effective_coulomb, Assert):
    graph = effective_coulomb.plot(radius=...)
    assert len(graph) == 3
    assert graph.xlabel == "Radius (Å)"
    assert graph.ylabel == "Coulomb potential (eV)"
    expected_labels = ["screened U", "screened J", "bare V"]
    for series, label in zip(graph, expected_labels):
        Assert.allclose(series.x, effective_coulomb.ref.radial_data["radius"])
        potential = effective_coulomb.ref.radial_data[label]
        Assert.allclose(series.y, np.sum(potential[:2], axis=0))
        assert series.label == label
        assert series.marker == "*"


FCC = 2.0 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
TRICLINIC = np.array([[3.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.5, 0.7, 5.0]])
# the second vector is not reduced so that the nearest image is several cells away
SKEWED = np.array([[3.0, 0.0, 0.0], [7.0, 3.0, 0.0], [0.0, 0.0, 4.0]])


def two_center_coulomb(
    lattice_vectors, mesh, potential_function=None, dielectric_constants=None
):
    """One Wannier state in every cell of the mesh.

    The potential is the given function of the distance or enumerates the cells. If you
    set the dielectric constants, they are available to the correction of the images."""
    positions = np.array(list(itertools.product(*map(range, mesh))), dtype=np.float64)
    potential = np.zeros((1, 1, len(positions), 2))
    if potential_function is None:
        potential[..., 0] = np.arange(len(positions))
    else:
        radius = nearest_image_distance(positions, lattice_vectors)
        potential[..., 0] = potential_function(radius)
    raw_coulomb = raw.EffectiveCoulomb(
        number_wannier_states=1,
        spin_labels=raw.VaspData(np.array(["total"])),
        frequencies=raw.VaspData(np.zeros((1, 2))),
        bare_potential_high_cutoff=raw.VaspData(potential),
        bare_potential_low_cutoff=raw.VaspData(potential[:, :, 0]),
        screened_potential=raw.VaspData(potential),
        cell=raw.Cell(lattice_vectors=raw.VaspData(lattice_vectors)),
        positions=raw.VaspData(positions),
        dielectric_function=raw_dielectric_function(dielectric_constants),
    )
    return EffectiveCoulomb.from_data(raw_coulomb), positions


def raw_dielectric_function(dielectric_constants):
    if dielectric_constants is None:
        return raw.VaspData(None)
    number_frequencies = 1
    dielectric_function = np.zeros((3, 3, number_frequencies, 2))
    dielectric_function[:, :, 0, 0] = np.diag(dielectric_constants)
    return raw.VaspData(dielectric_function)


def ohno_coulomb(
    lattice_vectors=FCC, onsite=7.5, delta=0.6, images=None, dielectric_constants=None
):
    """The interaction has the Ohno form and includes the periodic images in a medium with
    the given dielectric constants. The dielectric function may be missing on the file.
    """
    mesh = (4, 4, 4)
    positions = np.array(list(itertools.product(*map(range, mesh))), dtype=np.float64)

    def potential(radius):
        result = onsite / np.sqrt(1 + (radius / delta) ** 2)
        if images is None:
            return result
        return result + image_potential_at_cells(positions, lattice_vectors, images)

    return two_center_coulomb(lattice_vectors, mesh, potential, dielectric_constants)[0]


@pytest.mark.parametrize("mesh", [(6, 6, 6), (5, 4, 1)])
@pytest.mark.parametrize("lattice_vectors", [FCC, TRICLINIC, SKEWED])
def test_plot_radial_uses_nearest_periodic_image(lattice_vectors, mesh, Assert):
    effective_coulomb, positions = two_center_coulomb(lattice_vectors, mesh)
    series = effective_coulomb.plot("U", radius=...)[0]
    Assert.allclose(series.x, nearest_image_distance(positions, lattice_vectors))
    Assert.allclose(series.y, np.arange(len(positions)))


def test_plot_radial_opposite_cells_have_same_radius(Assert):
    effective_coulomb, positions = two_center_coulomb(FCC, (6, 6, 6))
    series = effective_coulomb.plot("U", radius=...)[0]
    nearest_neighbors = np.isclose(series.x, np.linalg.norm(FCC[0]))
    assert np.count_nonzero(nearest_neighbors) == 12
    # (0, 0, 5) is equivalent to (0, 0, -1)
    assert nearest_neighbors[positions.tolist().index([0, 0, 5])]


def test_plot_radial_cutoff_includes_nearest_periodic_images():
    effective_coulomb, _ = two_center_coulomb(FCC, (6, 6, 6))
    first_shell = np.linalg.norm(FCC[0]) + 0.1
    series = effective_coulomb.plot("U", radius_max=first_shell)[0]
    assert len(series.x) == len(series.y) == 13  # the origin and 12 neighbors


@pytest.mark.parametrize("mesh", [(5, 5, 5), (7, 7, 7)])
def test_plot_radial_cutoff_at_shell_includes_whole_shell(mesh):
    # equivalent cells have the same distance only up to rounding errors
    lattice_vectors = 1.95 / 2.0 * FCC
    effective_coulomb, _ = two_center_coulomb(lattice_vectors, mesh)
    first_shell = np.linalg.norm(lattice_vectors[0])
    series = effective_coulomb.plot("U", radius_max=first_shell)[0]
    assert len(series.x) == len(series.y) == 13  # the origin and 12 neighbors


def check_radial_plot_raises_error(effective_coulomb):
    with pytest.raises(exception.DataMismatch):
        effective_coulomb.plot(radius=...)


def test_plot_radial_with_cutoff(nonpolarized_crpar, Assert):
    effective_coulomb = nonpolarized_crpar
    graph = effective_coulomb.plot("U", radius_max=6)
    assert len(graph) == 1
    series = graph[0]
    mask = effective_coulomb.ref.radial_data["radius"] < 6
    Assert.allclose(series.x, effective_coulomb.ref.radial_data["radius"][mask])
    Assert.allclose(series.y, effective_coulomb.ref.radial_data["screened U"][0, mask])
    assert series.label == "screened U"


@pytest.mark.parametrize("selection", ["total", "up~up", "down~down", "up~down"])
def test_plot_radial_selected_spin(collinear_crpa, selection, Assert):
    effective_coulomb = collinear_crpa
    if selection == "total":
        spin_selection = slice(None, 2)
        factor = 1.0
    else:
        spin_map = {"up~up": 0, "down~down": 1, "up~down": 2}
        spin_selection = slice(spin_map[selection], spin_map[selection] + 1)
        factor = 2.0
    graph = effective_coulomb.plot(selection, radius=...)
    assert len(graph) == 1
    series = graph[0]
    potential = factor * effective_coulomb.ref.radial_data["screened U"]
    Assert.allclose(series.y, np.sum(potential[spin_selection], axis=0))
    assert series.label == f"screened {selection}"


@pytest.mark.parametrize(
    "selection", ["up~up", "down~down", "up~down", "invalid_selection"]
)
def test_plot_radial_invalid_selection(nonpolarized_crpar, selection):
    # must not use magnetism-specific selections for nonpolarized data
    effective_coulomb = nonpolarized_crpar
    with pytest.raises(exception.IncorrectUsage):
        effective_coulomb.plot(selection, radius=...)


def test_plot_radial_interpolation(nonpolarized_crpar, Assert):
    pytest.importorskip("scipy")
    radial_data = nonpolarized_crpar.ref.radial_data
    radius_in = radial_data["radius"]
    radius_out = np.linspace(0.0, np.max(radius_in), 30)
    ref_graph = nonpolarized_crpar.plot(radius=...)
    graph = nonpolarized_crpar.plot(radius=radius_out, image_correction="none")
    assert len(graph) == len(ref_graph)
    assert graph.xlabel == "Radius (Å)"
    assert graph.ylabel == "Coulomb potential (eV)"
    for series, ref_series in zip(graph, ref_graph):
        Assert.allclose(series.x, radius_out)
        interpolated_values = interpolate_r(radius_in, ref_series.y, radius_out)
        Assert.allclose(series.y, interpolated_values, tolerance=100)
        assert series.label == ref_series.label
        assert series.marker is None


def test_plot_radial_interpolation_with_cutoff(nonpolarized_crpar, Assert):
    pytest.importorskip("scipy")
    radial_data = nonpolarized_crpar.ref.radial_data
    radius_in = radial_data["radius"][radial_data["radius"] < 6]
    radius_out = np.linspace(0.0, np.max(radius_in), 30)
    ref_graph = nonpolarized_crpar.plot(radius=..., radius_max=6)
    graph = nonpolarized_crpar.plot(
        radius=radius_out, radius_max=6, image_correction="none"
    )
    assert len(graph) == len(ref_graph)
    assert graph.xlabel == "Radius (Å)"
    assert graph.ylabel == "Coulomb potential (eV)"
    for series, ref_series in zip(graph, ref_graph):
        Assert.allclose(series.x, radius_out)
        interpolated_values = interpolate_r(radius_in, ref_series.y, radius_out)
        Assert.allclose(series.y, interpolated_values, tolerance=100)
        assert series.label == ref_series.label
        assert series.marker is None


def test_plot_radial_interpolation_spin_selection(collinear_crpa, Assert):
    pytest.importorskip("scipy")
    effective_coulomb = collinear_crpa
    radius_in = effective_coulomb.ref.radial_data["radius"]
    radius_out = np.linspace(0, 10)
    ref_graph = effective_coulomb.plot("up~down(U V)", radius=...)
    graph = effective_coulomb.plot(
        "up~down(U V)", radius=radius_out, image_correction="none"
    )
    expected_labels = ["screened up~down_U", "bare up~down_V"]
    assert len(graph) == len(ref_graph)
    for series, ref_series, label in zip(graph, ref_graph, expected_labels):
        Assert.allclose(series.x, radius_out)
        Assert.allclose(series.y, interpolate_r(radius_in, ref_series.y, radius_out))
        assert series.label == label


ANISOTROPIC = np.array([6.0, 5.0, 2.0])


@pytest.mark.parametrize("lattice_vectors", [FCC, TRICLINIC, SKEWED])
@pytest.mark.parametrize("dielectric_constants", [None, ANISOTROPIC])
def test_image_potential_of_opposite_cells(lattice_vectors, dielectric_constants):
    mesh = np.array([5, 4, 3])
    positions = np.array(list(itertools.product(*map(range, mesh))))
    potential = image_potential_at_cells(
        positions, lattice_vectors, dielectric_constants
    )
    assert potential.shape == (len(positions),)
    assert np.isclose(potential[0], 0, rtol=0, atol=1e-12)
    cells = positions.tolist()
    opposite = [cells.index(cell.tolist()) for cell in -positions % mesh]
    assert np.allclose(potential, potential[opposite], rtol=0, atol=1e-9)


def test_image_potential_uses_nearest_image(Assert):
    positions = np.array(list(itertools.product(range(6), repeat=3)))
    potential = image_potential_at_cells(positions, FCC)
    # (0, 0, 5) is equivalent to (0, 0, -1)
    index = positions.tolist().index([0, 0, 5])
    expected = ewald.image_potential(-FCC[2:], 6 * FCC)
    Assert.allclose(potential[index], expected[0])


def test_image_potential_at_cells_with_the_same_distance_to_several_images():
    # The cell (1, 1, 0) is halfway to four images of the origin, two of them at each of
    # the distances in the metric of the dielectric tensor.
    lattice_vectors = np.array([[3.0, 3.0, 0.0], [3.0, -3.0, 0.0], [0.0, 0.0, 4.0]])
    positions = np.array(list(itertools.product(range(2), repeat=3)))
    potential = image_potential_at_cells(positions, lattice_vectors, ANISOTROPIC)
    index = positions.tolist().index([1, 1, 0])
    closest = np.array([[6.0, 0.0, 0.0]])  # larger dielectric constant along x
    expected = ewald.image_potential(closest, 2 * lattice_vectors, ANISOTROPIC)
    assert np.isclose(potential[index], expected[0], rtol=0, atol=1e-9)


def test_ohno_potential(Assert):
    delta = 0.5
    radius = np.array([0.0, delta, np.sqrt(3) * delta])
    expected = [1.0, 1 / np.sqrt(2), 0.5]
    Assert.allclose(EffectiveCoulomb.ohno_potential(radius, delta), expected)
    # a fit may return a negative parameter
    Assert.allclose(EffectiveCoulomb.ohno_potential(radius, -delta), expected)


def test_ohno_potential_decays_like_coulomb_potential():
    delta = 0.5
    radius = np.array([1e3, 1e4])
    potential = EffectiveCoulomb.ohno_potential(radius, delta)
    assert np.allclose(potential, delta / radius, rtol=1e-6, atol=0)


def test_plot_radial_fits_ohno_potential(Assert):
    pytest.importorskip("scipy")

    def screened_potential(radius):
        return 7.5 / np.sqrt(1 + (radius / 0.6) ** 2)

    effective_coulomb, _ = two_center_coulomb(FCC, (4, 4, 4), screened_potential)
    radius = np.array([0.0, 1.0, 2.0, 20.0])
    series = effective_coulomb.plot("U", radius=radius, image_correction="none")[0]
    Assert.allclose(series.y, screened_potential(radius), tolerance=1e6)


FIT_KEYS = {"U0", "delta", "epsilon", "epsilon_fit", "rms"}


def test_fit_ohno_without_image_correction():
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(onsite=7.5, delta=0.6)
    fit = effective_coulomb.fit_ohno("U", image_correction="none")
    assert fit.keys() == {"screened U"}
    assert fit["screened U"].keys() == FIT_KEYS
    assert fit["screened U"]["U0"] == pytest.approx(7.5)
    assert fit["screened U"]["delta"] == pytest.approx(0.6)
    assert fit["screened U"]["epsilon"] is None
    epsilon = convert.COULOMB_CONSTANT / (7.5 * 0.6)
    assert fit["screened U"]["epsilon_fit"] == pytest.approx(epsilon)
    assert fit["screened U"]["rms"] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("lattice_vectors", [FCC, TRICLINIC, SKEWED])
def test_fit_ohno_with_dielectric_function_from_file(lattice_vectors):
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(
        lattice_vectors, images=ANISOTROPIC, dielectric_constants=ANISOTROPIC
    )
    fit = effective_coulomb.fit_ohno("U", image_correction="file")["screened U"]
    assert fit["U0"] == pytest.approx(7.5)
    assert fit["delta"] == pytest.approx(0.6)
    # VASP averages the inverse of the dielectric tensor
    assert fit["epsilon"] == pytest.approx(3 / (1 / 6 + 1 / 5 + 1 / 2))
    assert fit["rms"] == pytest.approx(0, abs=1e-6)


def test_fit_ohno_uses_vacuum_for_bare_potential():
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(
        images=np.ones(3), dielectric_constants=ANISOTROPIC
    )
    fit = effective_coulomb.fit_ohno("V", image_correction="file")["bare V"]
    assert fit["delta"] == pytest.approx(0.6)
    assert fit["epsilon"] == 1
    assert fit["rms"] == pytest.approx(0, abs=1e-6)


def test_fit_ohno_rms_measures_deviation_from_data():
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(images=np.full(3, 4.0))
    series = effective_coulomb.plot("U", radius=...)[0]
    fit = effective_coulomb.fit_ohno("U", image_correction="none")["screened U"]
    model = fit["U0"] * EffectiveCoulomb.ohno_potential(series.x, fit["delta"])
    expected = np.sqrt(np.mean((model - series.y) ** 2))
    assert expected > 1e-3
    assert fit["rms"] == pytest.approx(expected)


def test_fit_ohno_selections(collinear_crpa):
    pytest.importorskip("scipy")
    selection = "U(up~up) u V bare(v)"
    fit = collinear_crpa.fit_ohno(selection, image_correction="none")
    labels = [series.label for series in collinear_crpa.plot(selection, radius=...)]
    assert list(fit) == labels


def test_fit_ohno_includes_only_data_within_cutoff():
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(
        images=np.full(3, 4.0), dielectric_constants=np.full(3, 4.0)
    )
    cutoff = {"radius_max": np.linalg.norm(FCC[0])}
    # the potential of the images depends on the supercell and not on the cutoff
    with_images = effective_coulomb.fit_ohno("U", image_correction="file", **cutoff)
    assert with_images["screened U"]["delta"] == pytest.approx(0.6)
    all_data = effective_coulomb.fit_ohno("U", image_correction="none")
    close_data = effective_coulomb.fit_ohno("U", image_correction="none", **cutoff)
    assert close_data["screened U"]["rms"] < all_data["screened U"]["rms"]


def test_fit_ohno_takes_static_limit(nonpolarized_crpar):
    pytest.importorskip("scipy")
    series = nonpolarized_crpar.plot("U", radius=...)[0]
    fit = nonpolarized_crpar.fit_ohno("U", image_correction="none")["screened U"]
    assert fit["U0"] == pytest.approx(series.y[0])


@pytest.mark.parametrize("image_correction", ["auto", "fit"])
def test_fit_ohno_determines_dielectric_constant(image_correction):
    pytest.importorskip("scipy")
    # the decay of the Ohno potential implies how strongly the images are screened
    epsilon = convert.COULOMB_CONSTANT / (7.5 * 0.6)
    effective_coulomb = ohno_coulomb(images=np.full(3, epsilon))
    fit = effective_coulomb.fit_ohno("U", image_correction=image_correction)
    assert fit["screened U"]["U0"] == pytest.approx(7.5)
    assert fit["screened U"]["delta"] == pytest.approx(0.6)
    assert fit["screened U"]["epsilon"] is None
    assert fit["screened U"]["epsilon_fit"] == pytest.approx(epsilon)
    assert fit["screened U"]["rms"] == pytest.approx(0, abs=1e-6)


def test_fit_ohno_prefers_dielectric_function_from_file():
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(
        images=ANISOTROPIC, dielectric_constants=ANISOTROPIC
    )
    from_file = effective_coulomb.fit_ohno("U V", image_correction="file")
    for arguments in ({}, {"image_correction": "auto"}):
        fits = effective_coulomb.fit_ohno("U V", **arguments)
        assert fits.keys() == from_file.keys()
        for label, fit in fits.items():
            assert fit == pytest.approx(from_file[label])
    from_fit = effective_coulomb.fit_ohno("U V", image_correction="fit")
    assert from_fit["screened U"]["epsilon"] is None
    assert from_fit["bare V"]["epsilon"] is None
    assert from_fit["screened U"]["rms"] > from_file["screened U"]["rms"] + 1e-3


def test_fit_ohno_without_dielectric_function_uses_vacuum_for_bare_potential():
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(images=np.ones(3))
    for image_correction in ("auto", "file"):
        fit = effective_coulomb.fit_ohno("V", image_correction=image_correction)
        assert fit["bare V"]["epsilon"] == 1
        assert fit["bare V"]["delta"] == pytest.approx(0.6)


def test_fit_ohno_raises_error_for_unknown_image_correction():
    with pytest.raises(exception.IncorrectUsage) as error:
        ohno_coulomb().fit_ohno("U", image_correction="flie")
    assert error.value.field == "image_correction"
    assert '"file"' in str(error.value)


def test_fit_ohno_raises_error_if_file_lacks_dielectric_function():
    with pytest.raises(exception.DataMismatch, match="dielectric function"):
        ohno_coulomb().fit_ohno("U", image_correction="file")


@pytest.mark.parametrize("selection", ["J", "bare(J)", "U J", "U - u", "J + J"])
@pytest.mark.parametrize("image_correction", ["auto", "none"])
def test_fit_ohno_raises_error_without_coulomb_tail(selection, image_correction):
    # these integrals vanish at large distances instead of decaying like 1/r
    with pytest.raises(exception.IncorrectUsage) as error:
        ohno_coulomb().fit_ohno(selection, image_correction=image_correction)
    assert error.value.field == "selection"


def test_fit_ohno_of_combined_potentials():
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(
        images=ANISOTROPIC, dielectric_constants=ANISOTROPIC
    )
    single = effective_coulomb.fit_ohno("U")["screened U"]
    (double,) = effective_coulomb.fit_ohno("U(total) + U(total)").values()
    assert double["U0"] == pytest.approx(2 * single["U0"])
    for key in ("delta", "epsilon", "epsilon_fit"):
        assert double[key] == pytest.approx(single[key])


@pytest.mark.parametrize("selection", ["crpa", "crpar"])
def test_fit_ohno_raises_error_without_positions(raw_data, selection):
    effective_coulomb = EffectiveCoulomb.from_data(
        raw_data.effective_coulomb(selection)
    )
    with pytest.raises(exception.DataMismatch, match="position"):
        effective_coulomb.fit_ohno("U")


@pytest.mark.parametrize(
    "selection", ["U - J + u", "U - u + U", "J - U - U", "U - J - J", "-U - u"]
)
def test_fit_ohno_of_chained_operations(selection):
    # The operations are evaluated from left to right. If the images had the wrong weight,
    # the data would not have the form of the Ohno potential.
    pytest.importorskip("scipy")
    effective_coulomb = demo.calculation().effective_coulomb
    (fit,) = effective_coulomb.fit_ohno(selection).values()
    assert fit["epsilon_fit"] == pytest.approx(fit["epsilon"], rel=0.05)
    assert fit["rms"] < 0.02 * np.abs(fit["U0"])


@pytest.mark.parametrize("selection", ["-U + u", "U - u - J", "J - U + u"])
def test_fit_ohno_raises_error_if_chained_operations_cancel_tail(selection):
    with pytest.raises(exception.IncorrectUsage, match="decays faster"):
        demo.calculation().effective_coulomb.fit_ohno(selection)


def test_fit_raises_error_if_cutoff_excludes_all_neighbors():
    # the fit would return its initial guess and a vanishing deviation from the data
    effective_coulomb = ohno_coulomb()
    for radius_max in (-1, 0, 2):
        with pytest.raises(exception.IncorrectUsage) as error:
            effective_coulomb.fit_ohno("U", radius_max=radius_max)
        assert error.value.field == "radius_max"
        assert "2.83" in str(error.value)  # distance of the nearest neighbor
        with pytest.raises(exception.IncorrectUsage):
            effective_coulomb.plot("U", radius=[1.0, 2.0], radius_max=radius_max)
    # there is no need for neighbors to show the data
    assert len(effective_coulomb.plot("U", radius=..., radius_max=2)[0].x) == 1


def test_fit_raises_error_for_single_cell():
    effective_coulomb, _ = two_center_coulomb(FCC, (1, 1, 1), lambda radius: 7.5)
    with pytest.raises(exception.DataMismatch, match="k-point mesh"):
        effective_coulomb.fit_ohno("U", image_correction="none")


@pytest.mark.parametrize("constants", [[0, 0, 0], [-3, 4, 4], [np.nan, 4, 4]])
@pytest.mark.parametrize("image_correction", ["auto", "file"])
def test_fit_ohno_raises_error_for_unphysical_dielectric_function(
    constants, image_correction
):
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(dielectric_constants=constants)
    with pytest.raises(exception.DataMismatch, match="dielectric function"):
        effective_coulomb.fit_ohno("U", image_correction=image_correction)
    for other_correction in ("fit", "none"):
        effective_coulomb.fit_ohno("U", image_correction=other_correction)


@pytest.mark.parametrize("selection", ["U - U", "J"])  # J is empty for a single state
def test_plot_radial_raises_error_if_there_is_no_onsite_interaction(selection):
    with pytest.raises(exception.DataMismatch, match="same site"):
        ohno_coulomb().plot(selection, radius=[1.0, 2.0])


def test_plot_radial_for_single_radius(Assert):
    pytest.importorskip("scipy")
    series = ohno_coulomb().plot("U", radius=2.0)[0]
    Assert.allclose(series.x, [2.0])
    Assert.allclose(series.y, ohno_coulomb().plot("U", radius=[2.0])[0].y)


def test_plot_static_data_suggests_radius():
    with pytest.raises(exception.DataMismatch, match=r"radius=\.\.\."):
        ohno_coulomb().plot("U")


def test_plot_static_data_without_positions_does_not_suggest_radius(raw_data):
    effective_coulomb = EffectiveCoulomb.from_data(raw_data.effective_coulomb("crpa"))
    with pytest.raises(exception.DataMismatch) as error:
        effective_coulomb.plot("U")
    assert "radius" not in str(error.value)


@pytest.mark.parametrize("selection", ["crpa", "crpar"])
def test_fit_ohno_is_available_only_for_neighboring_cells(raw_data, selection):
    onsite = EffectiveCoulomb.from_data(raw_data.effective_coulomb(selection))
    assert onsite.is_available(method="fit_ohno") is False
    two_center = raw_data.effective_coulomb(f"{selection}_two_center")
    two_center = EffectiveCoulomb.from_data(two_center)
    assert two_center.is_available(method="fit_ohno") is True


IMAGE_CORRECTIONS = ["auto", "file", "fit", "none"]


@pytest.mark.parametrize("image_correction", IMAGE_CORRECTIONS)
def test_plot_radial_draws_fitted_potential(image_correction, Assert):
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(
        images=ANISOTROPIC, dielectric_constants=ANISOTROPIC
    )
    radius = np.linspace(0, 30)
    graph = effective_coulomb.plot(
        "U V", radius=radius, image_correction=image_correction
    )
    fits = effective_coulomb.fit_ohno("U V", image_correction=image_correction)
    assert len(graph) == len(fits) == 2
    for series, (label, fit) in zip(graph, fits.items()):
        assert series.label == label
        ohno_potential = EffectiveCoulomb.ohno_potential(radius, fit["delta"])
        Assert.allclose(series.y, fit["U0"] * ohno_potential)


def test_plot_radial_removes_periodic_images_from_fit_by_default(Assert):
    pytest.importorskip("scipy")
    effective_coulomb = ohno_coulomb(
        onsite=7.5, delta=0.6, images=ANISOTROPIC, dielectric_constants=ANISOTROPIC
    )
    radius = np.linspace(0, 30)
    series = effective_coulomb.plot("U", radius=radius)[0]
    expected = 7.5 / np.sqrt(1 + (radius / 0.6) ** 2)
    Assert.allclose(series.y, expected, tolerance=1e6)


@pytest.mark.parametrize("image_correction", IMAGE_CORRECTIONS)
@pytest.mark.parametrize("arguments", [{"radius": ...}, {"radius_max": 6}])
def test_plot_radial_shows_unmodified_data(image_correction, arguments, Assert):
    # without radii to evaluate the fit at, there is nothing to correct
    effective_coulomb, positions = two_center_coulomb(FCC, (4, 4, 4))
    series = effective_coulomb.plot(
        "U", image_correction=image_correction, **arguments
    )[0]
    radius = nearest_image_distance(positions, FCC)
    mask = radius < arguments.get("radius_max", np.inf)
    Assert.allclose(series.y, np.arange(len(positions))[mask])


def test_plot_radial_does_not_correct_exchange(collinear_crpa, Assert):
    pytest.importorskip("scipy")
    radius = np.linspace(0, 10)
    expected = collinear_crpa.plot("J", radius=radius, image_correction="none")[0]
    for image_correction in IMAGE_CORRECTIONS:
        series = collinear_crpa.plot(
            "J", radius=radius, image_correction=image_correction
        )[0]
        Assert.allclose(series.y, expected.y)


def test_plot_raises_error_for_unknown_image_correction(effective_coulomb):
    with pytest.raises(exception.IncorrectUsage) as error:
        effective_coulomb.plot("U", radius=..., image_correction="unknown")
    assert error.value.field == "image_correction"


def interpolate_r(radius_in, potential, radius_out):
    U0 = potential[0]
    ohno_potential = EffectiveCoulomb.ohno_potential
    (delta,) = numeric.fit_function(ohno_potential, radius_in, potential / U0)
    return U0 * ohno_potential(radius_out, delta)


def test_plot_radial_and_frequency(effective_coulomb, Assert):
    omega_data = effective_coulomb.ref.omega_data
    radial_data = effective_coulomb.ref.radial_data
    if radial_data is None or omega_data is None:
        with pytest.raises(exception.DataMismatch):
            effective_coulomb.plot("U", omega=..., radius=...)
        return
    graph = effective_coulomb.plot("U", omega=..., radius=...)
    assert len(graph) == len(radial_data["radius"])
    assert graph.xlabel == "Im(ω) (eV)"
    assert graph.ylabel == "Coulomb potential (eV)"
    expected_labels = radial_data["label for both"]
    expected_lines = omega_data["U for both"].real
    for series, expected_line, label in zip(graph, expected_lines, expected_labels):
        Assert.allclose(series.x, omega_data["frequencies"].imag)
        Assert.allclose(series.y, expected_line)
        assert series.label == label


def test_plot_radial_and_frequency_with_cutoff(nonpolarized_crpar, Assert):
    omega_data = nonpolarized_crpar.ref.omega_data
    radial_data = nonpolarized_crpar.ref.radial_data
    graph = nonpolarized_crpar.plot("U", omega=..., radius_max=6)
    mask = radial_data["radius"] < 6
    assert len(graph) == sum(mask)
    assert graph.xlabel == "Im(ω) (eV)"
    assert graph.ylabel == "Coulomb potential (eV)"
    expected_labels = [
        label
        for label, is_within_cutoff in zip(radial_data["label for both"], mask)
        if is_within_cutoff
    ]
    expected_lines = omega_data["U for both"][mask].real
    for series, expected_line, label in zip(graph, expected_lines, expected_labels):
        Assert.allclose(series.x, omega_data["frequencies"].imag)
        Assert.allclose(series.y, expected_line)
        assert series.label == label


def test_plot_radial_and_frequency_nondefault_radius(nonpolarized_crpar, Assert):
    with pytest.raises(exception.NotImplemented):
        nonpolarized_crpar.plot(omega=..., radius=np.array([1.0, 2.0]))


def test_selections(effective_coulomb):
    selections = effective_coulomb.selections()
    selections.pop("effective_coulomb")
    assert selections.keys() == {"spin", "potential", "screening"}
    assert selections["screening"] == ["screened", "bare"]
    assert set(selections["potential"]) == {"U", "u", "J", "V", "v"}
    if effective_coulomb.ref.is_collinear:
        assert set(selections["spin"]) == {"total", "up~up", "down~down", "up~down"}
    else:
        assert set(selections["spin"]) == {"total"}


def test_to_database(raw_data, Assert):
    for param in ("crpa", "crpa_two_center", "crpar", "crpar_two_center"):
        raw_coulomb = raw_data.effective_coulomb(param)
        handler = EffectiveCoulombHandler.from_data(raw_coulomb)
        data: EffectiveCoulombModel = handler.to_database()
        assert isinstance(data, EffectiveCoulombModel)
        setup = determine_setup(raw_coulomb)
        read_data = setup_read_data(setup, raw_coulomb)
        expected = setup_overview_data(setup, read_data)
        for key in expected.keys():
            assert hasattr(data, key)
            # only the real part of the interaction is stored in the database
            Assert.allclose(getattr(data, key), np.real(expected[key]))


def test_print(effective_coulomb, format_):
    expected_result = r"""averaged bare interaction
bare Hubbard U =\s+[-\d.]+\s+[-\d.]+
bare Hubbard u =\s+[-\d.]+\s+[-\d.]+
bare Hubbard J =\s+[-\d.]+\s+[-\d.]+

averaged interaction parameter
screened Hubbard U =\s+[-\d.]+\s+[-\d.]+
screened Hubbard u =\s+[-\d.]+\s+[-\d.]+
screened Hubbard J =\s+[-\d.]+\s+[-\d.]+"""
    actual, _ = format_(effective_coulomb)
    assert actual.keys() == {"text/plain"}, (
        "EffectiveCoulomb should only have a text/plain representation but has: "
        + ", ".join(actual.keys())
        + " | "
        + str(actual)
    )
    assert re.search(expected_result, actual["text/plain"], re.MULTILINE)


def test_print_writes_to_stdout(effective_coulomb, capsys):
    assert effective_coulomb.print() is None
    assert capsys.readouterr().out == str(effective_coulomb) + "\n"


def test_read_dielectric_function(raw_data, Assert):
    raw_coulomb = raw_data.effective_coulomb("crpa")
    actual = EffectiveCoulomb.from_data(raw_coulomb).read()["dielectric_function"]
    assert actual.shape == (3, 3)
    Assert.allclose(actual, raw_coulomb.dielectric_function[:, :, 0, 0])


def test_read_dielectric_function_for_multiple_frequencies(raw_data, Assert):
    raw_coulomb = raw_data.effective_coulomb("crpar")
    number_frequencies = len(raw_coulomb.frequencies)
    real_and_imaginary = np.random.default_rng(0).random((3, 3, number_frequencies, 2))
    raw_coulomb.dielectric_function = raw.VaspData(real_and_imaginary)
    actual = EffectiveCoulomb.from_data(raw_coulomb).read()["dielectric_function"]
    assert actual.shape == (3, 3, number_frequencies)
    Assert.allclose(actual, real_and_imaginary @ [1, 1j])


def test_read_without_dielectric_function(raw_data):
    # the low-scaling algorithms do not write the dielectric function to the HDF5 file
    effective_coulomb = EffectiveCoulomb.from_data(raw_data.effective_coulomb("crpar"))
    assert "dielectric_function" not in effective_coulomb.read()


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.effective_coulomb("crpa")
    check_factory_methods(EffectiveCoulomb, data)


def test_is_available(raw_data):
    single_frequency = EffectiveCoulomb.from_data(raw_data.effective_coulomb("crpa"))
    multiple_frequencies = EffectiveCoulomb.from_data(
        raw_data.effective_coulomb("crpar")
    )
    # the default frequency plot needs more than one frequency
    assert single_frequency.is_available("default", method="to_graph") is False
    assert multiple_frequencies.is_available("default", method="to_graph") is True
    # reading the data works regardless of the number of frequencies
    assert single_frequency.is_available("default") is True


def test_plot_takes_the_frequencies_as_a_list(nonpolarized_crpar):
    # the frequencies a form holds arrive as a list rather than an array
    pytest.importorskip("scipy")
    omega = [0.0, 2.5, 5.0]
    from_list = nonpolarized_crpar.plot("U", omega=omega)
    from_array = nonpolarized_crpar.plot("U", omega=np.array(omega))
    assert np.allclose(from_list[0].y, from_array[0].y)
