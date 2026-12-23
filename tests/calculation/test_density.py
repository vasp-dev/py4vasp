# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
import types

import numpy as np
import pytest

from py4vasp import exception, raw
from py4vasp._calculation.density import Density
from py4vasp._calculation.dispatch import DictSource
from py4vasp._calculation.structure import Structure, StructureHandler
from py4vasp._third_party.view import Isosurface
from py4vasp._util.bader import BaderAnalysis


@pytest.fixture(params=[None, "kinetic_energy"])
def density_source(request):
    return request.param


@pytest.fixture(params=["Sr2TiO4", "Fe3O4 collinear", "Fe3O4 noncollinear"])
def reference_density(raw_data, density_source, request):
    return make_reference_density(raw_data, request.param, density_source)


@pytest.fixture
def nonpolarized_density(raw_data):
    return make_reference_density(raw_data, "Sr2TiO4")


@pytest.fixture
def collinear_density(raw_data, density_source):
    return make_reference_density(raw_data, "Fe3O4 collinear", density_source)


@pytest.fixture
def noncollinear_density(raw_data, density_source):
    return make_reference_density(raw_data, "Fe3O4 noncollinear", density_source)


@pytest.fixture
def empty_density(raw_data):
    raw_density = raw.Density(raw_data.structure("Sr2TiO4"), charge=raw.VaspData(None))
    return Density.from_data(raw_density)


@dataclasses.dataclass
class Expectation:
    label: str
    density: np.ndarray
    isosurfaces: list
    scheme: str = "positive"


def make_reference_density(raw_data, selection, source=None):
    raw_density = raw_data.density(selection)
    density = Density.from_data(raw_density)
    density.ref = types.SimpleNamespace()
    density.ref.structure = Structure.from_data(raw_density.structure)
    density.ref.output = get_expected_dict(raw_density.charge, source)
    density.ref.string = get_expected_string(selection, source)
    density.ref.selections = get_expected_selections(raw_density.charge)
    density.ref.source = source or "charge"
    if source:
        density = density[source]
    return density


def get_expected_dict(charge, source):
    if source:
        return {source: np.array([component.T for component in charge])}
    else:
        if len(charge) == 1:  # nonpolarized
            return {"charge": charge[0].T}
        if len(charge) == 2:  # collinear
            return {"charge": charge[0].T, "magnetization": charge[1].T}
        # noncollinear
        magnetization = np.moveaxis(charge[1:].T, -1, 0)
        return {"charge": charge[0].T, "magnetization": magnetization}


def get_expected_string(selection, source):
    structure, *density = selection.split()
    if source == "kinetic_energy":
        density = "Kinetic energy"
    elif not density:
        density = "Nonpolarized"
    else:
        density = density[0].capitalize()
    return f"""{density} density:
    structure: {structure}
    grid: 10, 12, 14"""


def get_expected_selections(charge):
    result = {"density": list(raw.selections("density")), "component": ["0"]}
    if len(charge) == 2:  # collinear
        result["component"] += ["3"]
    if len(charge) == 4:  # noncollinear
        result["component"] += ["1", "2", "3"]
    return result


def test_read(reference_density, Assert):
    actual = reference_density.read()
    actual_structure = actual.pop("structure")
    Assert.same_structure(actual_structure, reference_density.ref.structure.read())
    assert actual.keys() == reference_density.ref.output.keys()
    for key in actual:
        Assert.allclose(actual[key], reference_density.ref.output[key])


@pytest.mark.parametrize("method", ["read", "to_dict"])
def test_read_selects_source(raw_data, method, Assert):
    density = make_reference_density(raw_data, "Fe3O4 collinear")
    expected = density["kinetic_energy"].read()
    actual = getattr(density, method)("kinetic_energy")
    assert actual.keys() == expected.keys()
    Assert.allclose(actual["kinetic_energy"], expected["kinetic_energy"])
    # an explicit selection takes precedence over the one from indexing
    actual = getattr(density["kinetic_energy"], method)("default")
    Assert.allclose(actual["charge"], density.read()["charge"])
    both = getattr(density, method)("default, kinetic_energy")
    assert both.keys() == {"default", "kinetic_energy"}
    assert "kinetic_energy" in both["kinetic_energy"]


def test_to_numpy_and_to_quiver_select_source(raw_data, Assert):
    density = make_reference_density(raw_data, "Fe3O4 collinear")
    expected = density["kinetic_energy"]
    Assert.allclose(density.to_numpy("kinetic_energy"), expected.to_numpy())
    actual = density.to_quiver("kinetic_energy", a=-0.2).series[0]
    reference = expected.to_quiver(a=-0.2).series[0]
    Assert.allclose(actual.data, reference.data)
    assert actual.label == reference.label == "kinetic_energy"


@pytest.mark.parametrize("source", ["tau", "kinetic_energy"])
def test_source_name_labels_the_density(raw_data, source):
    density = make_reference_density(raw_data, "Fe3O4 collinear")
    assert "kinetic_energy" in density.read(source)
    assert "kinetic_energy" in density[source].read()


def test_plots_select_source(raw_data, Assert):
    density = make_reference_density(raw_data, "Fe3O4 collinear")
    expected = density["kinetic_energy"]
    actual = density.to_contour("tau", c=0).series[0]
    reference = expected.to_contour(c=0).series[0]
    Assert.allclose(actual.data, reference.data)
    assert actual.label == reference.label
    # a component chosen on an indexed density keeps the indexed source
    actual = density["tau"].to_contour("3", c=0).series[0]
    reference = expected.to_contour("3", c=0).series[0]
    Assert.allclose(actual.data, reference.data)
    view = density.to_view("kinetic_energy")
    Assert.allclose(
        view.grid_scalars[0].quantity, expected.to_view().grid_scalars[0].quantity
    )


def test_explicit_and_implicit_default_source_are_combined(raw_data):
    density = make_reference_density(raw_data, "Fe3O4 noncollinear")
    graph = density.to_contour("default(1), 2", a=0.3)
    assert len(graph.series) == 2


def test_missing_all_electron_density_names_vaspout(raw_data):
    raw_density = raw.Density(raw_data.structure("Sr2TiO4"), charge=raw.VaspData(None))
    density = Density.from_data(raw_density)["all_electron"]
    with pytest.raises(exception.NoData) as error:
        density.read()
    assert "vaspout.h5" in str(error.value)
    assert "vaspwave.h5" not in str(error.value)


def test_nonpolarized_to_quiver(nonpolarized_density):
    # there is no magnetization to draw arrows for
    with pytest.raises(exception.NoData, match="magnetization"):
        nonpolarized_density.to_quiver(a=0.3)


def test_spin_checks_select_source(raw_data):
    density = make_reference_density(raw_data, "Fe3O4 collinear")
    assert density.is_collinear("tau") is True
    with pytest.raises(exception.IncorrectUsage):
        density.is_collinear("unknown_source")


@pytest.mark.parametrize("method", ["read", "to_numpy"])
def test_component_is_not_a_source(raw_data, method):
    density = make_reference_density(raw_data, "Fe3O4 collinear")
    with pytest.raises(exception.IncorrectUsage):
        getattr(density, method)("magnetization")


def test_empty_density(empty_density):
    with pytest.raises(exception.NoData):
        empty_density.read()


@pytest.mark.parametrize("selection", [None, "0", "unity", "sigma_0", "scalar"])
def test_charge_plot(selection, reference_density, Assert):
    source = reference_density.ref.source
    isosurfaces = [Isosurface(isolevel=0.2)]
    if source == "charge":
        expected = Expectation(
            label=selection if selection else "charge",
            density=reference_density.ref.output[source],
            isosurfaces=isosurfaces,
        )
    else:
        expected = Expectation(
            label=source + (f"({selection})" if selection else ""),
            density=reference_density.ref.output[source][0],
            isosurfaces=isosurfaces,
        )
    if selection:
        check_view(reference_density, expected, Assert, selection=selection)
    else:
        check_view(reference_density, expected, Assert)


def check_view(density, expected, Assert, **kwargs):
    view = density.plot(**kwargs)
    expected_view = density.ref.structure.plot(kwargs.get("supercell"))
    Assert.same_structure_view(view, expected_view)
    assert len(view.grid_scalars) == 1
    grid_scalar = view.grid_scalars[0]
    assert grid_scalar.label == expected.label
    assert grid_scalar.quantity.ndim == 4
    Assert.allclose(grid_scalar.quantity, expected.density)
    assert len(grid_scalar.isosurfaces) == len(expected.isosurfaces)
    assert grid_scalar.isosurfaces == expected.isosurfaces
    # a density is positive, a magnetization symmetric because spin up and down are
    # opposite phenomena, and a sum of components may have either sign
    assert grid_scalar.scheme == expected.scheme


def test_accessing_spin_raises_error(nonpolarized_density):
    with pytest.raises(exception.NoData):
        nonpolarized_density.plot("3")


def plot_density(density, method, selection):
    kwargs = {"c": 0} if method == "to_contour" else {}
    return getattr(density, method)(selection, **kwargs)


@pytest.mark.parametrize("method", ["to_view", "to_contour"])
@pytest.mark.parametrize(
    "selection", ["1", "sigma_y", "3", "magnetization", "mag", "m", "0 + 3", "0, m"]
)
def test_magnetization_missing_without_polarization(
    nonpolarized_density, method, selection
):
    with pytest.raises(exception.NoData, match="ISPIN = 2"):
        plot_density(nonpolarized_density, method, selection)


@pytest.mark.parametrize("method", ["to_view", "to_contour"])
@pytest.mark.parametrize("selection", ["1", "sigma_y", "3 - 2"])
def test_noncollinear_component_missing_for_collinear_density(
    collinear_density, method, selection
):
    with pytest.raises(exception.NoData, match="noncollinear magnetization"):
        plot_density(collinear_density, method, selection)


@pytest.mark.parametrize("method", ["to_view", "to_contour"])
def test_misspelled_component_is_not_missing_data(nonpolarized_density, method):
    with pytest.raises(exception.IncorrectUsage, match="nonsense"):
        plot_density(nonpolarized_density, method, "nonsense")


@pytest.mark.parametrize(
    "selection", ["3", "sigma_z", "z", "sigma_3", "magnetization", "mag", "m"]
)
def test_collinear_plot(selection, collinear_density, Assert):
    source = collinear_density.ref.source
    isosurfaces = [
        Isosurface(isolevel=0.1),
    ]
    if source == "charge":
        expected = Expectation(
            label=selection,
            density=collinear_density.ref.output["magnetization"],
            isosurfaces=isosurfaces,
            scheme="symmetric",
        )
    else:
        expected = Expectation(
            label=f"{source}({selection})",
            density=collinear_density.ref.output[source][1],
            isosurfaces=isosurfaces,
            scheme="symmetric",
        )
        if selection in ("magnetization", "mag", "m"):
            # magnetization not allowed for kinetic_energy
            return
    check_view(collinear_density, expected, Assert, selection=selection, isolevel=0.1)


def test_magnetization_keeps_a_negative_isolevel(collinear_density):
    # the sign does not matter: the positive color is drawn at +0.1 either way
    view = collinear_density.plot("3", isolevel=-0.1)
    (grid_scalar,) = view.grid_scalars
    assert grid_scalar.isosurfaces == [Isosurface(isolevel=-0.1)]
    assert grid_scalar.scheme == "symmetric"


def test_magnetization_leaves_the_colors_to_vasp_viewer(collinear_density):
    # the viewer picks the colors and the opacity from the color scheme
    config = collinear_density.plot("3").to_vasp_viewer_config()
    (dataset,) = config["volume_datasets"]
    assert dataset["scheme"] == "symmetric"
    (isosurface,) = dataset["isosurfaces"]
    assert isosurface["color"] is None
    assert isosurface["opacity"] is None


@pytest.mark.parametrize("options", [{}, {"color": "red", "opacity": 0.3}])
def test_charge_sends_color_and_opacity_only_when_given(reference_density, options):
    config = reference_density.plot(**options).to_vasp_viewer_config()
    (isosurface,) = config["volume_datasets"][0]["isosurfaces"]
    assert isosurface["color"] == options.get("color")
    assert isosurface["opacity"] == options.get("opacity")


def test_accessing_noncollinear_element_raises_error(collinear_density):
    with pytest.raises(exception.NoData):
        collinear_density.plot("1")


@pytest.mark.parametrize(
    "selections",
    [
        ("1", "2", "3"),
        ("sigma_x", "sigma_y", "sigma_z"),
        ("x", "y", "z"),
        ("sigma_1", "sigma_2", "sigma_3"),
        (
            "m(1)",
            "mag(2)",
            "magnetization(3)",
        ),  # the magnetization label should be ignored
    ],
)
def test_plotting_noncollinear_density(selections, noncollinear_density, Assert):
    source = noncollinear_density.ref.source
    if source == "charge":
        if "(" in selections[0]:  # magnetization filtered from selections
            expected_labels = ("1", "2", "3")
        else:
            expected_labels = selections

        expected_density = noncollinear_density.ref.output["magnetization"]
    else:
        expected_labels = (f"{source}({selection})" for selection in selections)
        expected_density = noncollinear_density.ref.output[source][1:]
        if "(" in selections[0]:  # magnetization not allowed for kinetic_energy
            return
    isosurfaces = [
        Isosurface(isolevel=0.2, opacity=0.3),
    ]
    for selection, density, label in zip(selections, expected_density, expected_labels):
        expected = Expectation(label, density, isosurfaces, scheme="symmetric")
        kwargs = {"selection": selection, "opacity": 0.3}
        check_view(noncollinear_density, expected, Assert, **kwargs)


def test_adding_components(noncollinear_density, Assert):
    source = noncollinear_density.ref.source
    if source == "charge":
        expected_label = "1 + 2"
        expected_density = noncollinear_density.ref.output["magnetization"]
    else:
        expected_label = f"{source}(1 + 2)"
        expected_density = noncollinear_density.ref.output[source][1:]
    expected = Expectation(
        label=expected_label,
        density=expected_density[0] + expected_density[1],
        isosurfaces=[Isosurface(isolevel=0.4)],
        scheme="auto",
    )
    check_view(noncollinear_density, expected, Assert, selection="1 + 2", isolevel=0.4)


@pytest.mark.parametrize("supercell", [2, (3, 2, 1)])
def test_plotting_supercell(supercell, reference_density, Assert):
    source = reference_density.ref.source
    isosurfaces = [Isosurface(isolevel=0.2)]
    if source == "charge":
        expected = Expectation(
            label=source,
            density=reference_density.ref.output[source],
            isosurfaces=isosurfaces,
        )
    else:
        expected = Expectation(
            label=source,
            density=reference_density.ref.output[source][0],
            isosurfaces=isosurfaces,
        )
    check_view(reference_density, expected, Assert, supercell=supercell)


@pytest.mark.parametrize(
    "kwargs, index, position",
    (({"a": 0.1}, 0, 1), ({"b": 0.7}, 1, 8), ({"c": 1.3}, 2, 4)),
)
def test_contour_of_charge(nonpolarized_density, kwargs, index, position, Assert):
    graph = nonpolarized_density.to_contour(**kwargs)
    slice_ = [slice(None), slice(None), slice(None)]
    slice_[index] = position
    data = nonpolarized_density.ref.output["charge"][tuple(slice_)]
    assert len(graph) == 1
    series = graph.series[0]
    Assert.allclose(series.data, data)
    lattice_vectors = nonpolarized_density.ref.structure.lattice_vectors()
    lattice_vectors = np.delete(lattice_vectors, index, axis=0)
    expected_products = lattice_vectors @ lattice_vectors.T
    actual_products = series.lattice.vectors @ series.lattice.vectors.T
    Assert.allclose(actual_products, expected_products)
    assert series.label == "charge"


def test_incorrect_slice_raises_error(nonpolarized_density):
    with pytest.raises(exception.IncorrectUsage):
        nonpolarized_density.to_contour()
    with pytest.raises(exception.IncorrectUsage):
        nonpolarized_density.to_contour(a=1, b=2)
    with pytest.raises(exception.IncorrectUsage):
        nonpolarized_density.to_contour(3)


@pytest.mark.parametrize(
    "selection", ["3", "sigma_z", "z", "sigma_3", "magnetization", "mag", "m"]
)
def test_collinear_to_contour(selection, collinear_density, Assert):
    source = collinear_density.ref.source
    if source == "charge":
        expected_label = selection
        expected_data = collinear_density.ref.output["magnetization"][:, :, 7]
    else:
        expected_label = f"{source}({selection})"
        expected_data = collinear_density.ref.output[source][1, :, :, 7]
        if selection in ("magnetization", "mag", "m"):
            # magnetization not allowed for kinetic_energy
            return
    expected_lattice = collinear_density.ref.structure.lattice_vectors()[:2, :2]
    graph = collinear_density.to_contour(selection, c=-0.5)
    assert len(graph) == 1
    series = graph.series[0]
    Assert.allclose(series.data, expected_data)
    Assert.allclose(series.lattice.vectors, expected_lattice)
    assert series.label == expected_label
    assert series.isolevels


@pytest.mark.parametrize(
    "selections",
    [
        ("1", "2", "3"),
        ("sigma_x", "sigma_y", "sigma_z"),
        ("x", "y", "z"),
        ("sigma_1", "sigma_2", "sigma_3"),
        (
            "m(1)",
            "mag(2)",
            "magnetization(3)",
        ),  # the magnetization label should be ignored
    ],
)
def test_noncollinear_to_contour(noncollinear_density, selections, Assert):
    source = noncollinear_density.ref.source
    if source == "charge":
        if "(" in selections[0]:  # magnetization filtered from selections
            expected_labels = ("1", "2", "3")
        else:
            expected_labels = selections
        expected_data = noncollinear_density.ref.output["magnetization"][:, :, 5, :]
    else:
        expected_labels = (f"{source}({selection})" for selection in selections)
        expected_data = noncollinear_density.ref.output[source][1:, :, 5, :]
        if "(" in selections[0]:  # magnetization not allowed for kinetic_energy
            return
    graph = noncollinear_density.to_contour(" ".join(selections), b=0.4)
    expected_lattice = noncollinear_density.ref.structure.lattice_vectors()[::2, ::2]
    assert len(graph) == len(expected_data)
    for density, label, series in zip(expected_data, expected_labels, graph.series):
        Assert.allclose(series.data, density)
        Assert.allclose(series.lattice.vectors, expected_lattice)
        assert series.label == label


def test_to_contour_supercell(nonpolarized_density, Assert):
    graph = nonpolarized_density.to_contour(a=0, supercell=2)
    Assert.allclose(graph.series[0].supercell, (2, 2))
    graph = nonpolarized_density.to_contour(a=0, supercell=(2, 1))
    Assert.allclose(graph.series[0].supercell, (2, 1))


def test_raise_error_if_normal_not_reasonable(nonpolarized_density):
    with pytest.raises(exception.IncorrectUsage):
        # cell is not close to cartesian vectors
        nonpolarized_density.to_contour(a=0, normal="auto")
    with pytest.raises(exception.IncorrectUsage):
        nonpolarized_density.to_contour(a=0, normal="unknown choice")


@pytest.mark.parametrize(
    "normal, rotation",
    [
        ("auto", np.eye(2)),
        ("x", np.array([[0, -1], [1, 0]])),
        ("y", np.diag((1, -1))),
        ("z", np.eye(2)),
    ],
)
def test_to_contour_normal_vector(collinear_density, normal, rotation, Assert):
    graph = collinear_density.to_contour(c=0.5, normal=normal)
    lattice_vectors = collinear_density.ref.structure.lattice_vectors()
    expected_lattice = lattice_vectors[:2, :2] @ rotation
    Assert.allclose(graph.series[0].lattice.vectors, expected_lattice)


def test_to_contour_operation(collinear_density, Assert):
    graph = collinear_density.to_contour("0 - 3", c=0)
    source = collinear_density.ref.source
    output = collinear_density.ref.output
    if source == "charge":
        expected_data = output["charge"][:, :, 0] - output["magnetization"][:, :, 0]
    else:
        expected_data = output[source][0, :, :, 0] - output[source][1, :, :, 0]
    Assert.allclose(graph.series[0].data, expected_data)


def test_collinear_to_quiver(collinear_density, Assert):
    source = collinear_density.ref.source
    if source == "charge":
        expected_label = "magnetization"
        expected_data = collinear_density.ref.output["magnetization"][8]
    else:
        expected_label = source
        expected_data = collinear_density.ref.output[source][1, 8]
    expected_data = np.array((np.zeros_like(expected_data), expected_data))
    lattice_vectors = collinear_density.ref.structure.lattice_vectors()[1:]
    expected_lattice = np.diag(np.linalg.norm(lattice_vectors, axis=1))
    graph = collinear_density.to_quiver(a=-0.2)
    assert len(graph) == 1
    series = graph.series[0]
    Assert.allclose(series.data, expected_data)
    Assert.allclose(series.lattice.vectors, expected_lattice)
    assert series.label == expected_label


def test_noncollinear_to_quiver(noncollinear_density, Assert):
    source = noncollinear_density.ref.source
    if source == "charge":
        expected_label = "magnetization"
        expected_data = noncollinear_density.ref.output["magnetization"][:2, :, :, 6]
    else:
        expected_label = source
        expected_data = noncollinear_density.ref.output[source][1:3, :, :, 6]
    expected_lattice = noncollinear_density.ref.structure.lattice_vectors()[:2, :2]
    graph = noncollinear_density.to_quiver(c=1.4)
    assert len(graph) == 1
    series = graph.series[0]
    Assert.allclose(series.data, expected_data)
    Assert.allclose(series.lattice.vectors, expected_lattice)
    assert series.label == expected_label


def test_to_quiver_supercell(collinear_density, Assert):
    graph = collinear_density.to_quiver(a=0, supercell=2)
    Assert.allclose(graph.series[0].supercell, (2, 2))
    graph = collinear_density.to_quiver(a=0, supercell=(2, 1))
    Assert.allclose(graph.series[0].supercell, (2, 1))


@pytest.mark.parametrize(
    "normal, rotation",
    [
        ("auto", np.eye(2)),
        ("x", np.array([[0, -1], [1, 0]])),
        ("y", np.diag((1, -1))),
        ("z", np.eye(2)),
    ],
)
def test_to_quiver_normal_vector(noncollinear_density, normal, rotation, Assert):
    unrotated_graph = noncollinear_density.to_quiver(c=0.5)
    rotated_graph = noncollinear_density.to_quiver(c=0.5, normal=normal)
    expected_lattice = unrotated_graph.series[0].lattice.vectors @ rotation
    Assert.allclose(rotated_graph.series[0].lattice.vectors, expected_lattice)
    expected_data = (unrotated_graph.series[0].data.T @ rotation).T
    Assert.allclose(rotated_graph.series[0].data, expected_data)


def test_to_numpy(reference_density, Assert):
    source = reference_density.ref.source
    if source == "charge":
        if reference_density.is_nonpolarized():
            expected_density = [reference_density.ref.output["charge"]]
        elif reference_density.is_collinear():
            expected_density = [
                reference_density.ref.output["charge"],
                reference_density.ref.output["magnetization"],
            ]
        else:
            expected_density = [
                reference_density.ref.output["charge"],
                *reference_density.ref.output["magnetization"],
            ]
    else:
        expected_density = reference_density.ref.output[source]
    Assert.allclose(reference_density.to_numpy(), expected_density)


def test_selections(reference_density):
    assert reference_density.selections() == reference_density.ref.selections


def test_selections_empty_density(empty_density):
    assert empty_density.selections() == {"density": list(raw.selections("density"))}


def test_missing_element(reference_density):
    with pytest.raises(exception.IncorrectUsage):
        reference_density.plot("unknown tag")


def test_color_specified_for_sigma_z(collinear_density):
    with pytest.raises(exception.NotImplemented):
        collinear_density.plot("3", color="brown")


@pytest.mark.parametrize("selection", ("m", "mag", "magnetization"))
def test_magnetization_without_component(selection, raw_data):
    data = raw_data.density("Fe3O4 noncollinear")
    with pytest.raises(exception.IncorrectUsage):
        Density.from_data(data).plot(selection)


def test_print(reference_density, format_):
    actual, _ = format_(reference_density)
    assert actual == {"text/plain": reference_density.ref.string}


def test_bader_analysis_returns_analysis(raw_data):
    raw_density = raw_data.density("Sr2TiO4")
    density = Density.from_data(raw_density)
    analysis = density.bader_analysis()
    assert isinstance(analysis, BaderAnalysis)
    view = analysis.plot()
    assert len(view.grid_domains) == 1


def test_bader_charge_conserves_total(raw_data, Assert):
    raw_density = raw_data.density("Sr2TiO4")
    density = Density.from_data(raw_density)
    structure = StructureHandler.from_data(raw_density.structure)

    charges = density.bader_charge(bader_analysis=density.bader_analysis())

    assert list(charges) == structure.to_dict()["names"]
    scalar = density.to_numpy()[0]
    Assert.allclose(sum(charges.values()), scalar.sum() / scalar.size)


def test_bader_charge_requires_analysis(raw_data):
    density = Density.from_data(raw_data.density("Sr2TiO4"))
    with pytest.raises(exception.IncorrectUsage):
        density.bader_charge()


def test_bader_charge_of_missing_component(raw_data):
    density = Density.from_data(raw_data.density("Sr2TiO4"))
    analysis = density.bader_analysis()
    with pytest.raises(exception.NoData, match="ISPIN = 2"):
        density.bader_charge("magnetization", bader_analysis=analysis)


def test_bader_charge_integrates_component_in_given_basins(raw_data, Assert):
    density = Density.from_data(raw_data.density("Fe3O4 collinear"))
    analysis = density.bader_analysis("scalar")

    # integrating the magnetization in scalar-defined basins goes through the
    # analysis object directly
    charges = density.bader_charge("m", bader_analysis=analysis)
    manual = analysis.charges(density.to_numpy()[1])

    assert charges.keys() == manual.keys()
    for key in charges:
        Assert.allclose(charges[key], manual[key])


def test_bader_charge_multiple_selections(raw_data):
    density = Density.from_data(raw_data.density("Fe3O4 collinear"))

    result = density.bader_charge("scalar, m", bader_analysis=density.bader_analysis())

    assert len(result) == 2
    assert all(isinstance(value, dict) for value in result.values())


def test_all_electron_is_selectable(nonpolarized_density):
    assert "all_electron" in nonpolarized_density.selections()["density"]


def test_bader_honors_getitem_source(raw_data, Assert):
    # a source that distinguishes the default (pseudo) from the all_electron data
    pseudo = raw_data.density("Fe3O4 collinear")
    all_electron = raw_data.density("all_electron")
    source = DictSource({"density": pseudo, ("density", "all_electron"): all_electron})
    density = Density(source)

    # a fixed set of basins so only the integrand source varies between the calls
    basins = density.bader_analysis()

    from_getitem = density["all_electron"].bader_charge(bader_analysis=basins)
    from_selection = density.bader_charge("all_electron", bader_analysis=basins)

    assert from_getitem.keys() == from_selection.keys()
    for key in from_getitem:
        Assert.allclose(from_getitem[key], from_selection[key])


def test_bader_combines_getitem_source_with_selection(raw_data, Assert):
    # a component selection on a get-item source must combine the two, so that
    # density["all_electron"].bader_charge("m") integrates the all_electron
    # magnetization rather than falling back to the default source or component
    pseudo = raw_data.density("Fe3O4 collinear")
    all_electron = raw_data.density("all_electron")
    source = DictSource({"density": pseudo, ("density", "all_electron"): all_electron})
    density = Density(source)
    basins = density.bader_analysis()

    from_getitem = density["all_electron"].bader_charge("m", bader_analysis=basins)
    from_selection = density.bader_charge("all_electron(m)", bader_analysis=basins)

    assert from_getitem.keys() == from_selection.keys()
    for key in from_getitem:
        Assert.allclose(from_getitem[key], from_selection[key])
    # and it must differ from integrating the scalar of the same source
    scalar = density["all_electron"].bader_charge(bader_analysis=basins)
    assert from_getitem != scalar
    # and the get-item form must not silently fall back to the pseudo source
    pseudo_charges = density.bader_charge(bader_analysis=basins)
    assert from_getitem != pseudo_charges


def test_all_electron_read_excludes_core(raw_data, Assert):
    # the core density is too coarsely sampled to be quantitative, so read and
    # to_numpy report only the valence density (the core is not added)
    raw_density = raw_data.density("all_electron")
    density = Density.from_data(raw_density)

    actual = density.read()

    charge = np.array(raw_density.charge)
    Assert.allclose(actual["charge"], charge[0].T)
    Assert.allclose(actual["magnetization"], charge[1].T)


def test_all_electron_core_only_defines_basins(raw_data, Assert):
    raw_density = raw_data.density("all_electron")
    density = Density.from_data(raw_density)
    structure = StructureHandler.from_data(raw_density.structure)
    charge = np.array(raw_density.charge)
    core = np.array(raw_density.core)

    # the charges integrate the valence density (no core), summing to its electrons
    charges = density.bader_charge(bader_analysis=density.bader_analysis())
    valence_scalar = charge[0].T
    Assert.allclose(sum(charges.values()), valence_scalar.sum() / valence_scalar.size)

    # but the basins follow the core-augmented (peaked) density
    peaked = (charge[0] + core[0]).T
    expected_basins = BaderAnalysis(structure, peaked).basins()
    Assert.allclose(density.bader_analysis().basins(), expected_basins)


def test_print_writes_to_stdout(reference_density, capsys):
    assert reference_density.print() is None
    assert capsys.readouterr().out == str(reference_density) + "\n"


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.density("Fe3O4 collinear")
    parameters = {"to_contour": {"a": 0.3}}
    # bader_charge needs an externally supplied bader_analysis; its data access is
    # covered by the dedicated bader tests
    check_factory_methods(Density, data, parameters, skip_methods=["bader_charge"])


def test_is_available_to_quiver(raw_data):
    nonpolarized = Density.from_data(raw_data.density("Sr2TiO4"))
    collinear = Density.from_data(raw_data.density("Fe3O4 collinear"))
    noncollinear = Density.from_data(raw_data.density("Fe3O4 noncollinear"))
    # to_quiver visualizes magnetization -> needs collinear or noncollinear
    assert nonpolarized.is_available("default", method="to_quiver") is False
    assert collinear.is_available("default", method="to_quiver") is True
    assert noncollinear.is_available("default", method="to_quiver") is True
    # read / to_view work regardless of the magnetic configuration
    assert nonpolarized.is_available("default") is True
    assert nonpolarized.is_available("default", method="to_view") is True


def test_is_available_reports_sources_selected_by_item(tmp_path):
    """Density selects its source with the [] operator instead of a method argument
    (``calculation.density["tau"].read()``), so those sources are reachable and must
    be reported as available."""
    from py4vasp import demo

    density = demo.calculation(tmp_path / "example").density
    assert density.is_available(["default", "tau"]) == {"default": True, "tau": True}
    assert density["tau"].read() is not None


def test_plot_rejects_unknown_options(reference_density):
    # the error names the options the plot takes rather than an internal function
    with pytest.raises(
        exception.IncorrectUsage, match="'isolevel'.*'color'.*'opacity'"
    ):
        reference_density.plot(isovalue=0.3)


@pytest.mark.parametrize(
    "selection, expected",
    (
        ("Sr2TiO4", {"0": ["unity", "sigma_0", "scalar"]}),
        (
            "Fe3O4 collinear",
            {
                "0": ["unity", "sigma_0", "scalar"],
                "3": ["sigma_z", "z", "sigma_3", "magnetization", "mag", "m"],
            },
        ),
        (
            "Fe3O4 noncollinear",
            {
                "0": ["unity", "sigma_0", "scalar"],
                "1": ["sigma_x", "x", "sigma_1"],
                "2": ["sigma_y", "y", "sigma_2"],
                "3": ["sigma_z", "z", "sigma_3"],
            },
        ),
    ),
)
def test_components_offered_with_every_name(raw_data, selection, expected):
    density = Density.from_data(raw_data.density(selection))
    for method in ("to_view", "to_contour"):
        (axis,) = density._selection_axes(method)
        assert axis["name"] == "component"
        actual = {token["name"]: token["aliases"] for token in axis["tokens"]}
        assert actual == expected
        assert all(token["description"] for token in axis["tokens"])


@pytest.mark.parametrize("method", ("read", "to_dict", "to_quiver"))
def test_routines_taking_only_a_source_offer_no_components(raw_data, method):
    density = Density.from_data(raw_data.density("Fe3O4 collinear"))
    assert density._selection_axes(method) == []
