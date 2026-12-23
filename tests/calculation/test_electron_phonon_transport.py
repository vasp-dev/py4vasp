# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
import random
import re
import types

import numpy as np
import pytest

from py4vasp import exception
from py4vasp._calculation.electron_phonon_transport import (
    DIRECTIONS,
    SPINS,
    ElectronPhononTransport,
    TransportInstance,
)


@pytest.fixture
def raw_transport(raw_data):
    return raw_data.electron_phonon_transport("default")


@pytest.fixture
def transport(raw_transport):
    transport = ElectronPhononTransport.from_data(raw_transport)
    transport.ref = types.SimpleNamespace()
    transport.ref.temperatures = raw_transport.temperatures
    transport.ref.transport_function = raw_transport.transport_function
    transport.ref.electronic_conductivity = raw_transport.electronic_conductivity
    transport.ref.mobility = raw_transport.mobility
    transport.ref.seebeck = raw_transport.seebeck
    transport.ref.peltier = raw_transport.peltier
    transport.ref.electronic_thermal_conductivity = (
        raw_transport.electronic_thermal_conductivity
    )
    transport.ref.nbands_sum = raw_transport.nbands_sum
    transport.ref.selfen_delta = raw_transport.delta
    transport.ref.selfen_carrier_den = _make_reference_carrier_den(raw_transport)
    transport.ref.scattering_approx = raw_transport.scattering_approximation
    transport.ref.mapping_pattern = _make_reference_pattern()
    transport.ref.instance_pattern = _make_reference_pattern(raw_transport)
    return transport


@pytest.fixture
def transport_CRTA(raw_data):
    # CRTA data does not have nbands_sum and delta data
    raw_transport = raw_data.electron_phonon_transport("CRTA")
    transport = ElectronPhononTransport.from_data(raw_transport)
    transport.ref = types.SimpleNamespace()
    transport.ref.selfen_carrier_den = _make_reference_carrier_den(raw_transport)
    return transport


@pytest.fixture(params=["carrier_den", "carrier_per_cell", "mu"])
def chemical_potential(raw_data, request):
    raw_potential = raw_data.electron_phonon_chemical_potential(request.param)
    raw_potential.ref = types.SimpleNamespace()
    raw_potential.ref.param = request.param
    raw_potential.ref.expected_data = getattr(raw_potential, request.param)
    if request.param == "carrier_den":
        raw_potential.ref.xlabel = "Carrier density (cm^-3)"
    elif request.param == "carrier_per_cell":
        raw_potential.ref.xlabel = "Carrier per cell"
    elif request.param == "mu":
        raw_potential.ref.xlabel = "Chemical potential (eV)"
    return raw_potential


def _make_reference_carrier_den(raw_transport):
    chemical_potential = raw_transport.chemical_potential
    indices = raw_transport.id_index[:, 2] - 1
    return np.array([chemical_potential.carrier_den[index_] for index_ in indices])


def _make_reference_pattern(raw_transport=None):
    if raw_transport is None:
        return r"""Electron-phonon transport with 5 instance\(s\):
    selfen_carrier_den: \[.*\]
    nbands_sum: \[.*\]
    selfen_delta: \[.*\]
    scattering_approx: \[.*\]"""
    else:
        return r"""Electron-phonon transport instance 1:
    selfen_carrier_den: .*
    nbands_sum: .*
    selfen_delta: .*
    scattering_approx: .*"""


def test_len(transport):
    # Should match the number of valid indices in the raw data
    assert len(transport) == 5


def test_indexing_and_iteration(transport):
    # Indexing and iteration should yield instances
    for i, instance in enumerate(transport):
        assert isinstance(instance, TransportInstance)
        assert instance.index == i
    assert isinstance(transport[0], TransportInstance)


def test_read_mapping(transport):
    # Check that to_dict returns expected keys
    assert transport.read() == {"naccumulators": len(transport)}


def test_read_instance(transport, Assert):
    # Each instance's to_dict should match the raw data for that index
    for i, instance in enumerate(transport):
        d = instance.to_dict()
        expected_keys = {
            "temperatures",
            "transport_function",
            "electronic_conductivity",
            "mobility",
            "seebeck",
            "peltier",
            "electronic_thermal_conductivity",
            "metadata",
        }
        assert d.keys() == expected_keys
        Assert.allclose(d["temperatures"], transport.ref.temperatures[i])
        Assert.allclose(d["transport_function"], transport.ref.transport_function[i])
        Assert.allclose(
            d["electronic_conductivity"], transport.ref.electronic_conductivity[i]
        )
        Assert.allclose(d["mobility"], transport.ref.mobility[i])
        Assert.allclose(d["seebeck"], transport.ref.seebeck[i])
        Assert.allclose(d["peltier"], transport.ref.peltier[i])
        Assert.allclose(
            d["electronic_thermal_conductivity"],
            transport.ref.electronic_thermal_conductivity[i],
        )
        assert d["metadata"] == instance.read_metadata()


def test_instance_from_file(raw_transport, write_calculation, Assert):
    calculation = write_calculation(default=raw_transport)
    transport = calculation.electron_phonon.transport
    expected = ElectronPhononTransport.from_data(raw_transport)
    assert len(list(transport)) == len(expected)
    for actual_instance, expected_instance in zip(transport, expected):
        assert_instances_agree(actual_instance, expected_instance, Assert)
    (selected,) = transport.select(f"nbands_sum={raw_transport.nbands_sum[2]}")
    assert_instances_agree(selected, expected[2], Assert)


def test_select_chemical_potential_from_file(raw_transport, write_calculation):
    calculation = write_calculation(default=raw_transport)
    carrier_den = raw_transport.chemical_potential.carrier_den[0]
    selection = f"selfen_carrier_den={carrier_den}"
    selected = calculation.electron_phonon.transport.select(selection)
    assert len(selected) > 0
    for instance in selected:
        assert instance.read_metadata()["selfen_carrier_den"] == carrier_den


def assert_instances_agree(actual, expected, Assert):
    assert str(actual) == str(expected)
    actual_data = actual.to_dict()
    expected_data = expected.to_dict()
    assert actual_data.pop("metadata") == expected_data.pop("metadata")
    assert actual_data.keys() == expected_data.keys()
    for key, value in expected_data.items():
        Assert.allclose(actual_data[key], value)
    methods = (
        "temperatures",
        "electronic_conductivity",
        "mobility",
        "seebeck",
        "peltier",
        "electronic_thermal_conductivity",
        "figure_of_merit",
    )
    for method in methods:
        Assert.allclose(getattr(actual, method)(), getattr(expected, method)())
    Assert.allclose(actual.mobility("xx"), expected.mobility("xx"))
    actual_series = actual.to_graph("mobility").series[0]
    expected_series = expected.to_graph("mobility").series[0]
    Assert.allclose(actual_series.x, expected_series.x)
    Assert.allclose(actual_series.y, expected_series.y)


@pytest.mark.parametrize(
    "read",
    [
        str,
        TransportInstance.to_dict,
        TransportInstance.read_metadata,
        TransportInstance.mobility,
        TransportInstance.figure_of_merit,
        lambda instance: instance.to_graph("mobility(xx, yy)"),
    ],
)
def test_instance_opens_file_once(raw_transport, write_calculation, count_access, read):
    calculation = write_calculation(default=raw_transport)
    quantity = calculation.electron_phonon.transport
    instance = quantity[0]
    assert count_access(quantity, lambda: read(instance)) == 1


@pytest.mark.parametrize(
    "read, expected",
    [
        (lambda instance: instance.read("default"), 1),
        (lambda instance: instance.mobility("up, down"), 1),
        # the metadata and the temperatures come from the default source
        (lambda instance: instance.read("spin"), 2),
        (lambda instance: instance.to_graph("mobility(up, down)"), 2),
    ],
)
def test_instance_opens_every_source_once(
    raw_transport, raw_transport_spin, write_calculation, count_access, read, expected
):
    calculation = write_calculation(default=raw_transport, spin=raw_transport_spin)
    transport = calculation.electron_phonon.transport
    instance = transport[0]
    assert count_access(transport, lambda: read(instance)) == expected


def test_instance_reads_unknown_source(raw_transport, write_calculation):
    calculation = write_calculation(default=raw_transport)
    with pytest.raises(exception.IncorrectUsage, match="not a source"):
        calculation.electron_phonon.transport[0].read("mobility")


def test_read_instance_metadata(transport):
    for i, instance in enumerate(transport):
        assert instance.read_metadata() == {
            "nbands_sum": transport.ref.nbands_sum[i],
            "selfen_delta": transport.ref.selfen_delta[i],
            "selfen_carrier_den": transport.ref.selfen_carrier_den[i],
            "scattering_approx": transport.ref.scattering_approx[i],
        }


def test_read_instance_metadata_CRTA(transport_CRTA):
    for i, instance in enumerate(transport_CRTA):
        assert instance.read_metadata() == {
            "scattering_approx": "CRTA",
            "selfen_carrier_den": transport_CRTA.ref.selfen_carrier_den[i],
        }


def test_selections(raw_transport, chemical_potential, Assert):
    # Should return a dictionary with expected selection keys
    raw_transport.chemical_potential = chemical_potential
    transport = ElectronPhononTransport.from_data(raw_transport)
    selections = transport.selections()
    selections.pop("electron_phonon_transport")
    transport_quantities = selections.pop("transport")
    assert set(transport_quantities) == transport.units.keys()
    expected = selections.pop(f"selfen_{chemical_potential.ref.param}")
    Assert.allclose(expected, np.unique(chemical_potential.ref.expected_data))
    # the plot also takes a direction and filters the temperatures with T=...
    directions = [key for key in DIRECTIONS if key]
    assert selections.pop("direction") == directions
    temperatures = [str(value) for value in np.unique(raw_transport.temperatures)]
    assert selections.pop("T") == temperatures
    expected_keys = {"nbands_sum", "scattering_approx", "selfen_delta"}
    assert selections.keys() == expected_keys
    Assert.allclose(selections["nbands_sum"], np.unique(raw_transport.nbands_sum))
    Assert.allclose(selections["selfen_delta"], np.unique(raw_transport.delta))
    scattering_approximation = np.unique(raw_transport.scattering_approximation)
    Assert.allclose(selections["scattering_approx"], scattering_approximation)


def test_selections_CRTA(transport_CRTA):
    selections = transport_CRTA.selections()
    assert "selfen_carrier_den" in selections
    assert "nbands_sum" not in selections
    assert "selfen_delta" not in selections
    assert "scattering_approx" in selections


@pytest.mark.parametrize(
    "attribute",
    ["nbands_sum", "selfen_delta", "selfen_carrier_den", "scattering_approx"],
)
def test_select_returns_instances(transport, attribute):
    choices = getattr(transport.ref, attribute)
    choice = random.choice(list(choices))
    indices, *_ = np.where(choices == choice)
    selected = transport.select(f"{attribute}={choice.item()}")
    assert len(selected) == len(indices)
    for index_, instance in zip(indices, selected):
        assert isinstance(instance, TransportInstance)
        assert instance.index == index_


def test_select_multiple(transport):
    index_nbands_sum = 1
    index_selfen_delta = 3
    indices = [index_nbands_sum, index_selfen_delta]
    choice_nbands_sum = transport.ref.nbands_sum[index_nbands_sum]
    choice_selfen_delta = transport.ref.selfen_delta[index_selfen_delta]
    selection = f"nbands_sum={choice_nbands_sum.item()}, selfen_delta={choice_selfen_delta.item()}"
    selected = transport.select(selection)
    assert len(selected) == len(indices)
    for index_, instance in zip(indices, selected):
        assert isinstance(instance, TransportInstance)
        assert instance.index == index_


def test_select_nested(transport):
    index_ = 0
    choice_nbands_sum = transport.ref.nbands_sum[index_]
    choice_selfen_carrier_den = transport.ref.selfen_carrier_den[index_]
    count_ = sum(transport.ref.selfen_carrier_den == choice_selfen_carrier_den)
    assert count_ > 1
    selection = f"nbands_sum={choice_nbands_sum.item()}(selfen_carrier_den={choice_selfen_carrier_den.item()})"
    selected = transport.select(selection)
    assert len(selected) == 1
    instance = selected[0]
    assert isinstance(instance, TransportInstance)
    assert instance.index == index_


@pytest.mark.filterwarnings("ignore:nbands_sum")
def test_select_missing(transport, transport_CRTA):
    assert transport.select("nbands_sum=246161") == []
    assert transport_CRTA.select("nbands_sum=20") == []


@pytest.mark.parametrize(
    "selection",
    ["invalid_selection=0.01", "nbands_sum:0.01", "selfen_delta"],
)
def test_incorrect_selection(transport, selection):
    with pytest.raises(exception.IncorrectUsage):
        transport.select(selection)


@pytest.mark.parametrize(
    "selection",
    (
        "electronic_conductivity",
        "mobility",
        "seebeck",
        "peltier",
        "electronic_thermal_conductivity",
    ),
)
def test_plot_mapping(transport, selection, Assert):
    graph = transport.plot(selection)
    assert graph.xlabel == "Carrier density (cm^-3)"
    quantity = selection.replace("_", " ").capitalize()
    assert graph.ylabel == f"{quantity} ({transport.units[selection]})"
    temperatures = transport.ref.temperatures[0]
    assert len(graph) == len(temperatures)
    data = np.trace(getattr(transport.ref, selection), axis1=2, axis2=3) / 3
    for temperature, series, expected_y in zip(temperatures, graph, data.T):
        Assert.allclose(series.x, transport.ref.selfen_carrier_den)
        Assert.allclose(series.y, expected_y)
        assert series.label == f"T={temperature}K"
        Assert.allclose(series.annotations["nbands_sum"], transport.ref.nbands_sum)
        Assert.allclose(series.annotations["selfen_delta"], transport.ref.selfen_delta)
        Assert.allclose(
            series.annotations["scattering_approx"], transport.ref.scattering_approx
        )
        assert series.marker == "*"


@pytest.mark.parametrize("direction, expected", DIRECTIONS.items())
def test_plot_mapping_with_direction(transport, direction, expected, Assert):
    raw_data = transport.ref.mobility
    new_shape = *raw_data.shape[:2], 9
    flattened_data = np.reshape(raw_data, new_shape)
    expected_data = np.average(flattened_data[:, :, np.atleast_1d(expected)], axis=-1).T
    selection = "mobility" if direction is None else f"mobility({direction})"
    graph = transport.plot(selection)
    temperatures = transport.ref.temperatures[0]
    assert len(graph) == len(temperatures)
    for temperature, series, expected_y in zip(temperatures, graph, expected_data):
        Assert.allclose(series.x, transport.ref.selfen_carrier_den)
        Assert.allclose(series.y, expected_y)
        if direction in (None, "isotropic"):
            assert series.label == f"T={temperature}K"
        else:
            assert series.label == f"{direction}, T={temperature}K"


def test_plot_mapping_multiple_directions(transport, Assert):
    graph = transport.plot("mobility(xx, yy)")
    temperatures = transport.ref.temperatures[0]
    assert len(graph) == 2 * len(temperatures)
    for ii, direction in enumerate(("xx", "yy")):
        expected_data = transport.ref.mobility[:, :, ii, ii]
        for jj, temperature in enumerate(temperatures):
            series = graph[ii * len(temperatures) + jj]
            Assert.allclose(series.x, transport.ref.selfen_carrier_den)
            Assert.allclose(series.y, expected_data[:, jj])
            assert series.label == f"{direction}, T={temperature}K"


def test_plot_mapping_select_scattering_approx(transport, Assert):
    graph = transport.plot("peltier(scattering_approx=ERTA_LAMDBA)")
    temperatures = transport.ref.temperatures[0]
    assert len(graph) == len(temperatures)
    mask = transport.ref.scattering_approx == "ERTA_LAMDBA"
    data = np.trace(np.squeeze(transport.ref.peltier[mask]), axis1=1, axis2=2) / 3
    for temperature, series, expected_y in zip(temperatures, graph, data):
        Assert.allclose(series.x, transport.ref.selfen_carrier_den[mask])
        Assert.allclose(series.y, expected_y)
        assert series.label == f"T={temperature}K"
        Assert.allclose(series.annotations["scattering_approx"], ["ERTA_LAMDBA"])
        assert series.marker == None


@pytest.mark.parametrize(
    "selection", ("T=300, T=400", "temperature=300, temperature=400")
)
def test_plot_mapping_select_temperature(transport, selection, Assert):
    graph = transport.plot(f"seebeck({selection})")
    assert len(graph) == 2
    temperatures = transport.ref.temperatures[0]
    mask = np.isclose(temperatures, 300.0) | np.isclose(temperatures, 400.0)
    data = np.trace(np.squeeze(transport.ref.seebeck[:, mask]), axis1=2, axis2=3) / 3
    for series, temperature, expected_y in zip(graph, (300.0, 400.0), data.T):
        Assert.allclose(series.x, transport.ref.selfen_carrier_den)
        Assert.allclose(series.y, expected_y)
        assert series.label == f"T={temperature}K"


@pytest.mark.parametrize(
    "selection",
    (
        # order should not matter
        "mobility(zz(nbands_sum=32(T=200)))",
        "T=200(mobility(zz(nbands_sum=32)))",
        "zz(T=200(mobility(nbands_sum=32)))",
        "nbands_sum=32(zz(T=200(mobility)))",
    ),
)
def test_plot_mapping_complex_selection(transport, selection, Assert):
    graph = transport.plot(selection)
    assert len(graph) == 1
    series = graph[0]
    index_nbands_sum = np.searchsorted(transport.ref.nbands_sum, 32)
    index_temperature = np.searchsorted(transport.ref.temperatures[0], 200.0)
    x = transport.ref.selfen_carrier_den[index_nbands_sum]
    y = transport.ref.mobility[index_nbands_sum, index_temperature, 2, 2]
    Assert.allclose(series.x, x)
    Assert.allclose(series.y, y)
    assert series.label == "zz, T=200.0K"
    assert series.annotations["nbands_sum"] == 32


def test_plot_mapping_chemical_potential(raw_transport, chemical_potential, Assert):
    # Should return a dictionary with expected selection keys
    raw_transport.chemical_potential = chemical_potential
    transport = ElectronPhononTransport.from_data(raw_transport)
    graph = transport.plot("mobility")
    assert graph.xlabel == chemical_potential.ref.xlabel


def test_plot_mapping_CRTA(transport_CRTA):
    graph = transport_CRTA.plot("mobility")
    for series in graph:
        assert "nbands_sum" not in series.annotations
        assert "selfen_delta" not in series.annotations
        assert all(series.annotations["scattering_approx"] == "CRTA")


@pytest.mark.parametrize(
    "incorrect_selection",
    ("unknown_selection", "mobility(seebeck)", "seebeck, peltier", "mobility(xx(yy))"),
)
def test_plot_mapping_incorrect_selection(transport, incorrect_selection, Assert):
    with pytest.raises(exception.IncorrectUsage):
        transport.plot(incorrect_selection)


@pytest.mark.parametrize(
    "selection",
    (
        "electronic_conductivity",
        "mobility",
        "seebeck",
        "peltier",
        "electronic_thermal_conductivity",
    ),
)
def test_plot_instance(transport, selection, Assert):
    for index_, instance in enumerate(transport):
        graph = instance.plot(selection)
        assert graph.xlabel == "Temperature (K)"
        quantity = selection.replace("_", " ").capitalize()
        assert graph.ylabel == f"{quantity} ({transport.units[selection]})"
        assert len(graph) == 1
        series = graph[0]
        Assert.allclose(series.x, transport.ref.temperatures[index_])
        expected = (
            np.trace(getattr(transport.ref, selection)[index_], axis1=1, axis2=2) / 3
        )
        Assert.allclose(series.y, expected)
        assert series.label == "isotropic"


@pytest.mark.parametrize("direction, expected", DIRECTIONS.items())
def test_plot_instance_direction(transport, direction, expected, Assert):
    index_ = 3
    instance = transport[index_]
    graph = instance.plot("mobility" if direction is None else f"mobility({direction})")
    assert len(graph) == 1
    series = graph[0]
    flattened_data = transport.ref.mobility[index_].reshape(-1, 9)
    expected_data = np.average(flattened_data[:, np.atleast_1d(expected)], axis=-1).T
    Assert.allclose(series.y, expected_data)
    if direction in (None, "isotropic"):
        assert series.label == "isotropic"
    else:
        assert series.label == direction


def test_plot_instance_multiple_directions(transport, Assert):
    index_ = 2
    instance = transport[index_]
    graph = instance.plot("seebeck(xx, yy, zz)")
    assert len(graph) == 3
    for ii, (series, direction) in enumerate(zip(graph, ("xx", "yy", "zz"))):
        expected_data = transport.ref.seebeck[index_, :, ii, ii]
        Assert.allclose(series.y, expected_data)
        assert series.label == direction


@pytest.mark.parametrize(
    "incorrect_selection",
    ("unknown_selection", "seebeck(peltier)", "seebeck, peltier", "seebeck(xx(yy))"),
)
def test_plot_instance_incorrect_selection(transport, incorrect_selection, Assert):
    with pytest.raises(exception.IncorrectUsage):
        transport[0].plot(incorrect_selection)


def test_figure_of_merit(transport, Assert):
    for instance in transport:
        seebeck = instance.seebeck()
        sigma = instance.electronic_conductivity()
        kappa = instance.electronic_thermal_conductivity()
        temperature = instance.temperatures()
        expected = seebeck**2 * sigma * temperature / kappa
        Assert.allclose(instance.figure_of_merit(), expected)


@pytest.mark.parametrize("kappa_lattice", [1.0, np.linspace(1.0, 3.0, 6)])
def test_figure_of_merit_with_argument(transport, kappa_lattice, Assert):
    instance = transport[3]
    seebeck = instance.seebeck()
    sigma = instance.electronic_conductivity()
    kappa_electronic = instance.electronic_thermal_conductivity()
    temperature = instance.temperatures()
    expected = seebeck**2 * sigma * temperature / (kappa_electronic + kappa_lattice)
    Assert.allclose(instance.figure_of_merit(kappa_lattice), expected)


def test_figure_of_merit_with_wrong_size_argument(transport):
    instance = transport[0]
    kappa_lattice = np.linspace(1.0, 3.0, 5)  # Incorrect size
    with pytest.raises(exception.IncorrectUsage):
        instance.figure_of_merit(kappa_lattice)


def test_print_mapping(transport, format_):
    actual, _ = format_(transport)
    assert re.search(transport.ref.mapping_pattern, str(transport), re.MULTILINE)
    assert actual == {"text/plain": str(transport)}


def test_print_instance(transport, format_):
    instance = transport[0]
    actual, _ = format_(instance)
    # Check if the actual output matches the expected pattern
    assert re.search(transport.ref.instance_pattern, str(instance), re.MULTILINE)
    assert actual == {"text/plain": str(instance)}


def test_print_writes_to_stdout(transport, capsys):
    assert transport.print() is None
    assert capsys.readouterr().out == str(transport) + "\n"


def test_selections_without_transport_data(raw_transport):
    # a calculation without electron-phonon transport has no instances and no datasets,
    # exactly as the default demo calculation; selections is metadata and must report
    # that no spin selection exists instead of indexing the empty dataset
    raw_transport.valid_indices = []
    raw_transport.electronic_conductivity = []
    transport = ElectronPhononTransport.from_data(raw_transport)
    assert len(transport) == 0
    assert "spin" not in transport.selections()


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.electron_phonon_transport("default")
    parameters = {
        "select": {"selection": "scattering_approx=MRTA_TAU"},
        "plot": {"selection": "mobility"},
        "to_graph": {"selection": "mobility"},
        "to_frame": {"selection": "mobility"},
        "to_plotly": {"selection": "mobility"},
        "to_matplotlib": {"selection": "mobility"},
    }
    skip_methods = ["count", "access", "index"]  # inherited from Sequence
    # selections reads the data again to offer the tokens of the plot
    skip_methods.append("selections")
    check_factory_methods(ElectronPhononTransport, data, parameters, skip_methods)


# ====================== Spin-resolved transport tests ======================


@pytest.fixture
def raw_transport_spin(raw_data):
    return raw_data.electron_phonon_transport("spin")


@pytest.fixture
def transport_spin(raw_transport_spin):
    transport = ElectronPhononTransport.from_data(raw_transport_spin)
    transport.ref = types.SimpleNamespace()
    transport.ref.temperatures = raw_transport_spin.temperatures
    transport.ref.transport_function = raw_transport_spin.transport_function
    transport.ref.electronic_conductivity = raw_transport_spin.electronic_conductivity
    transport.ref.mobility = raw_transport_spin.mobility
    transport.ref.seebeck = raw_transport_spin.seebeck
    transport.ref.peltier = raw_transport_spin.peltier
    transport.ref.electronic_thermal_conductivity = (
        raw_transport_spin.electronic_thermal_conductivity
    )
    transport.ref.nbands_sum = raw_transport_spin.nbands_sum
    transport.ref.selfen_delta = raw_transport_spin.delta
    transport.ref.selfen_carrier_den = _make_reference_carrier_den(raw_transport_spin)
    transport.ref.scattering_approx = raw_transport_spin.scattering_approximation
    return transport


def test_read_instance_spin(transport_spin, Assert):
    for i, instance in enumerate(transport_spin):
        d = instance.to_dict()
        expected_keys = {
            "temperatures",
            "transport_function",
            "electronic_conductivity",
            "mobility",
            "seebeck",
            "peltier",
            "electronic_thermal_conductivity",
            "metadata",
        }
        assert d.keys() == expected_keys
        Assert.allclose(d["temperatures"], transport_spin.ref.temperatures[i])
        # spin data has extra nspin dimension
        Assert.allclose(d["seebeck"], transport_spin.ref.seebeck[i])
        assert d["seebeck"].ndim == 4  # (ntemps, nspin, 3, 3) for one instance
        Assert.allclose(d["mobility"], transport_spin.ref.mobility[i])
        assert d["mobility"].ndim == 4  # (ntemps, nspin, 3, 3) for spin-resolved


def test_read_instance_source_selection_forwarded(transport_spin):
    """transport[0].read("spin") must forward "spin" as a source selection to the
    parent data context, not silently ignore it or raise TypeError.
    With from_data, source selection is not supported and raises IncorrectUsage —
    confirming the selection was forwarded correctly rather than dropped."""
    with pytest.raises(
        exception.IncorrectUsage, match="does not allow to select a source"
    ):
        transport_spin[0].read("spin")


def test_spin_instance_from_file(
    raw_transport, raw_transport_spin, write_calculation, Assert
):
    calculation = write_calculation(default=raw_transport, spin=raw_transport_spin)
    instance = calculation.electron_phonon.transport[1]
    expected = ElectronPhononTransport.from_data(raw_transport_spin)[1]
    Assert.allclose(instance.mobility("up"), expected.mobility("up"))
    Assert.allclose(instance.seebeck("xx(down)"), expected.seebeck("xx(down)"))
    actual_series = instance.to_graph("spin(mobility(up))").series[0]
    expected_series = expected.to_graph("mobility(up)").series[0]
    Assert.allclose(actual_series.y, expected_series.y)
    for source in ("spin", "Spin"):
        mobility = instance.read(source)["mobility"]
        Assert.allclose(mobility, raw_transport_spin.mobility[1])
    # without a spin in the selection, the data comes from the default source
    Assert.allclose(instance.read()["mobility"], raw_transport.mobility[1])


def test_spin_selection_does_not_change_other_selections(
    raw_transport, raw_transport_spin, write_calculation, Assert
):
    # the sum of the Seebeck coefficients of both spins is not the total coefficient
    calculation = write_calculation(default=raw_transport, spin=raw_transport_spin)
    instance = calculation.electron_phonon.transport[0]
    actual = instance.seebeck("up, xx")
    Assert.allclose(actual["up"], instance.seebeck("up"))
    Assert.allclose(actual["xx"], instance.seebeck("xx"))


def test_spin_selection_without_spin_data_from_file(raw_transport, write_calculation):
    calculation = write_calculation(default=raw_transport)
    instance = calculation.electron_phonon.transport[0]
    message = "Spin selection is not available for data without spin resolution"
    with pytest.raises(exception.IncorrectUsage, match=message):
        instance.mobility("up")
    with pytest.raises(exception.IncorrectUsage, match=message):
        instance.to_graph("spin(mobility(up))")


def test_selections_spin(transport_spin):
    selections = transport_spin.selections()
    assert "spin" in selections
    assert set(selections["spin"]) == set(SPINS.keys())


def test_selections_no_spin(transport):
    selections = transport.selections()
    assert "spin" not in selections


@pytest.mark.parametrize(
    "selection",
    (
        "electronic_conductivity",
        "mobility",
        "seebeck",
        "peltier",
        "electronic_thermal_conductivity",
    ),
)
def test_plot_instance_spin_default_sums(transport_spin, selection, Assert):
    """Without spin selection, spin data is summed over the spin axis."""
    for index_, instance in enumerate(transport_spin):
        graph = instance.plot(selection)
        assert len(graph) == 1
        series = graph[0]
        # sum over spin (axis=1 for a single instance), then isotropic trace
        raw = getattr(transport_spin.ref, selection)[index_]  # (ntemps, nspin, 3, 3)
        spin_sum = np.sum(raw, axis=1)  # sum over nspin -> (ntemps, 3, 3)
        expected = np.trace(spin_sum, axis1=1, axis2=2) / 3
        Assert.allclose(series.y, expected)
        assert series.label == "isotropic"


@pytest.mark.parametrize("spin_name, spin_idx", SPINS.items())
def test_plot_instance_spin_selection(transport_spin, spin_name, spin_idx, Assert):
    index_ = 0
    instance = transport_spin[index_]
    graph = instance.plot(f"seebeck({spin_name})")
    assert len(graph) == 1
    series = graph[0]
    raw = transport_spin.ref.seebeck[index_]  # (ntemps, nspin, 3, 3)
    expected = np.trace(raw[:, spin_idx], axis1=1, axis2=2) / 3
    Assert.allclose(series.y, expected)
    assert series.label == spin_name


def test_plot_instance_spin_and_direction(transport_spin, Assert):
    index_ = 1
    instance = transport_spin[index_]
    graph = instance.plot("electronic_conductivity(up(xx))")
    assert len(graph) == 1
    series = graph[0]
    raw = transport_spin.ref.electronic_conductivity[index_]  # (ntemps, nspin, 3, 3)
    expected = raw[:, 0, 0, 0]  # up, xx
    Assert.allclose(series.y, expected)


def test_plot_instance_spin_both_spins(transport_spin, Assert):
    index_ = 0
    instance = transport_spin[index_]
    graph = instance.plot("seebeck(up, down)")
    assert len(graph) == 2
    raw = transport_spin.ref.seebeck[index_]  # (ntemps, nspin, 3, 3)
    for series, spin_idx in zip(graph, (0, 1)):
        expected = np.trace(raw[:, spin_idx], axis1=1, axis2=2) / 3
        Assert.allclose(series.y, expected)


@pytest.mark.parametrize(
    "selection",
    (
        "electronic_conductivity",
        "mobility",
        "seebeck",
        "peltier",
        "electronic_thermal_conductivity",
    ),
)
def test_plot_mapping_spin_default_sums(transport_spin, selection, Assert):
    """Without spin selection on mapping, spin data is summed over the spin axis."""
    graph = transport_spin.plot(selection)
    temperatures = transport_spin.ref.temperatures[0]
    assert len(graph) == len(temperatures)
    raw = getattr(transport_spin.ref, selection)  # (ninst, ntemps, nspin, 3, 3)
    spin_sum = np.sum(raw, axis=2)  # (ninst, ntemps, 3, 3)
    data = np.trace(spin_sum, axis1=2, axis2=3) / 3
    for temperature, series, expected_y in zip(temperatures, graph, data.T):
        Assert.allclose(series.x, transport_spin.ref.selfen_carrier_den)
        Assert.allclose(series.y, expected_y)
        assert series.label == f"T={temperature}K"


@pytest.mark.parametrize("spin_name, spin_idx", SPINS.items())
def test_plot_mapping_spin_selection(transport_spin, spin_name, spin_idx, Assert):
    graph = transport_spin.plot(f"seebeck({spin_name})")
    temperatures = transport_spin.ref.temperatures[0]
    assert len(graph) == len(temperatures)
    raw = transport_spin.ref.seebeck  # (ninst, ntemps, nspin, 3, 3)
    data = np.trace(raw[:, :, spin_idx], axis1=2, axis2=3) / 3
    for temperature, series, expected_y in zip(temperatures, graph, data.T):
        Assert.allclose(series.x, transport_spin.ref.selfen_carrier_den)
        Assert.allclose(series.y, expected_y)
        assert spin_name in series.label


@pytest.mark.parametrize(
    "selection",
    (
        "electronic_conductivity",
        "mobility",
        "seebeck",
        "peltier",
        "electronic_thermal_conductivity",
    ),
)
def test_plot_instance_spin_source_prefix_with_spin_data(
    transport_spin, selection, Assert
):
    """to_graph('spin(quantity(up))') should work when spin data is available.

    The original bug: transport[0].plot('spin(electronic_conductivity(up))')
    raised 'Spin selection is not available for data without spin resolution.'
    because the 'spin' source prefix in the to_graph selection was never
    forwarded to _get_data - the instance's to_graph is not decorated with
    @data_access, so no source switching happened and the default (non-spin)
    data was loaded regardless.

    The fix: _select_data retries with selection='spin' when spin keywords are
    present in the selection but the loaded data has no spin dimension.
    """
    index_ = 0
    instance = transport_spin[index_]
    graph_direct = instance.to_graph(f"{selection}(up)")
    graph_with_prefix = instance.to_graph(f"spin({selection}(up))")
    assert len(graph_direct) == len(graph_with_prefix)
    for series_direct, series_prefix in zip(graph_direct, graph_with_prefix):
        Assert.allclose(series_direct.y, series_prefix.y)
        assert series_direct.label == series_prefix.label


def test_plot_instance_spin_source_prefix_non_spin_data_raises(transport):
    """to_graph with a spin source prefix on non-spin data raises a helpful error.

    Reproduces the original reported error:
        transport[0].plot('spin(electronic_conductivity(up))')
        IncorrectUsage: Spin selection is not available for data without spin resolution.

    After the fix, _select_data tries to load from the 'spin' source first.
    With from_data (which does not support source switching), the retry fails
    gracefully and the helpful 'Spin selection is not available' message is
    raised - not a source-level IncorrectUsage leaking through.
    """
    with pytest.raises(
        exception.IncorrectUsage,
        match="Spin selection is not available for data without spin resolution",
    ):
        transport[0].to_graph("spin(electronic_conductivity(up))")


def test_plot_no_spin_data_spin_selection_raises(transport):
    """Selecting spin on non-spin data should raise an error."""
    with pytest.raises(exception.IncorrectUsage):
        transport[0].plot("seebeck(up)")


def test_plot_no_spin_data_mapping_spin_selection_raises(transport):
    """Selecting spin on non-spin mapping data should raise an error."""
    with pytest.raises(exception.IncorrectUsage):
        transport.plot("seebeck(up)")


@pytest.mark.parametrize("spin_name, spin_idx", SPINS.items())
def test_plot_instance_spin_mobility_selection(
    transport_spin, spin_name, spin_idx, Assert
):
    """Mobility with explicit spin selection should return spin-resolved data."""
    index_ = 0
    instance = transport_spin[index_]
    graph = instance.plot(f"mobility({spin_name})")
    assert len(graph) == 1
    series = graph[0]
    raw = transport_spin.ref.mobility[index_]  # (ntemps, nspin, 3, 3)
    expected = np.trace(raw[:, spin_idx], axis1=1, axis2=2) / 3
    Assert.allclose(series.y, expected)
    assert series.label == spin_name


@pytest.mark.parametrize("spin_name, spin_idx", SPINS.items())
def test_plot_mapping_spin_mobility_selection(
    transport_spin, spin_name, spin_idx, Assert
):
    """Mapping plot of mobility with spin selection should return spin-resolved data."""
    graph = transport_spin.plot(f"mobility({spin_name})")
    temperatures = transport_spin.ref.temperatures[0]
    assert len(graph) == len(temperatures)
    raw = transport_spin.ref.mobility  # (ninst, ntemps, nspin, 3, 3)
    data = np.trace(raw[:, :, spin_idx], axis1=2, axis2=3) / 3
    for temperature, series, expected_y in zip(temperatures, graph, data.T):
        Assert.allclose(series.x, transport_spin.ref.selfen_carrier_den)
        Assert.allclose(series.y, expected_y)
        assert spin_name in series.label


def test_plot_no_spin_data_mobility_spin_selection_raises(transport):
    """Selecting spin on non-spin mobility data should raise an error."""
    with pytest.raises(exception.IncorrectUsage):
        transport[0].plot("mobility(up)")


def test_selection_axes_offer_the_filters_of_the_run(transport, raw_transport):
    axes = {axis["name"]: axis for axis in transport._selection_axes("to_graph")}
    assert set(axes) == {"transport", "direction", "filter"}
    keys = axes["filter"]["keys"]
    selections = transport._filter_selections()
    filters = set(selections) - {"electron_phonon_transport", "transport"}
    assert set(keys) == filters | {"T"}
    for key in filters:
        tokens = [token["name"] for token in keys[key]["tokens"]]
        assert tokens == [str(value) for value in selections[key]]
    temperatures = [token["name"] for token in keys["T"]["tokens"]]
    assert temperatures == [
        str(value) for value in np.unique(raw_transport.temperatures)
    ]


def test_filter_matching_no_instance_names_the_selection(transport):
    with pytest.raises(exception.IncorrectUsage, match="nbands_sum=800"):
        transport.to_graph("mobility(nbands_sum=800)")


def test_available_with_a_single_doping(transport):
    assert transport.is_available() is True
    assert transport.is_available(method="to_graph") is True


def test_filters_without_values_are_not_offered(raw_transport):
    raw = dataclasses.replace(
        raw_transport, temperatures=[[] for _ in raw_transport.temperatures]
    )
    transport = ElectronPhononTransport.from_data(raw)
    filters = transport._selection_axes("to_graph")[-1]["keys"]
    assert "T" not in filters
