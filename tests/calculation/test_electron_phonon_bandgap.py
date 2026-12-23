# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import random
import re
import types

import numpy as np
import pytest

from py4vasp import exception
from py4vasp._calculation.electron_phonon_bandgap import (
    BandgapInstance,
    ElectronPhononBandgap,
)


@pytest.fixture(params=["nonpolarized", "collinear"])
def raw_band_gap(request, raw_data):
    return raw_data.electron_phonon_band_gap(request.param)


@pytest.fixture
def band_gap(raw_band_gap):
    band_gap = ElectronPhononBandgap.from_data(raw_band_gap)
    band_gap.ref = types.SimpleNamespace()
    mask = np.array(raw_band_gap.scattering_approximation) == "SERTA"
    band_gap.ref.naccumulators = 4
    band_gap.ref.indices = np.arange(5)[mask]
    band_gap.ref.fundamental = raw_band_gap.fundamental
    band_gap.ref.fundamental_renorm = raw_band_gap.fundamental_renorm
    band_gap.ref.direct = raw_band_gap.direct
    band_gap.ref.direct_renorm = raw_band_gap.direct_renorm
    band_gap.ref.temperatures = raw_band_gap.temperatures
    band_gap.ref.nbands_sum = raw_band_gap.nbands_sum
    band_gap.ref.selfen_delta = raw_band_gap.delta
    band_gap.ref.selfen_carrier_den = _make_reference_carrier_den(raw_band_gap)
    band_gap.ref.mapping_pattern = _make_reference_pattern()
    band_gap.ref.instance_pattern = _make_reference_pattern(raw_band_gap)
    return band_gap


@pytest.fixture(params=["carrier_den", "carrier_per_cell", "mu"])
def chemical_potential(raw_data, request):
    raw_potential = raw_data.electron_phonon_chemical_potential(request.param)
    raw_potential.ref = types.SimpleNamespace()
    raw_potential.ref.param = request.param
    raw_potential.ref.expected_data = getattr(raw_potential, request.param)
    return raw_potential


def _make_reference_carrier_den(raw_band_gap):
    chemical_potential = raw_band_gap.chemical_potential
    indices = raw_band_gap.id_index[:, 2] - 1
    return np.array([chemical_potential.carrier_den[index_] for index_ in indices])


def _make_reference_pattern(raw_band_gap=None):
    if raw_band_gap is None:
        return r"""Electron-phonon bandgap with 4 instance\(s\):
    selfen_carrier_den: \[.*\]
    nbands_sum: \[.*\]
    selfen_delta: \[.*\]"""
    if raw_band_gap.fundamental.shape[-1] == 1:
        return r"""Direct gap:
   Temperature \(K\)         KS gap \(eV\)         QP gap \(eV\)     KS-QP gap \(meV\)
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}

Fundamental gap:
   Temperature \(K\)         KS gap \(eV\)         QP gap \(eV\)     KS-QP gap \(meV\)
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}"""
    elif raw_band_gap.fundamental.shape[-1] == 3:
        return r"""spin independent

Direct gap:
   Temperature \(K\)         KS gap \(eV\)         QP gap \(eV\)     KS-QP gap \(meV\)
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}

Fundamental gap:
   Temperature \(K\)         KS gap \(eV\)         QP gap \(eV\)     KS-QP gap \(meV\)
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}

spin component 1

Direct gap:
   Temperature \(K\)         KS gap \(eV\)         QP gap \(eV\)     KS-QP gap \(meV\)
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}

Fundamental gap:
   Temperature \(K\)         KS gap \(eV\)         QP gap \(eV\)     KS-QP gap \(meV\)
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}

spin component 2

Direct gap:
   Temperature \(K\)         KS gap \(eV\)         QP gap \(eV\)     KS-QP gap \(meV\)
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}

Fundamental gap:
   Temperature \(K\)         KS gap \(eV\)         QP gap \(eV\)     KS-QP gap \(meV\)
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}
^\s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6} \s*[-+]?\d*\.\d{6}"""
    else:
        raise NotImplementedError


def test_len(band_gap):
    # Should match the number of valid indices in the raw data
    assert len(band_gap) == band_gap.ref.naccumulators


def test_indexing_and_iteration(band_gap):
    # Indexing and iteration should yield instances
    for i, instance in enumerate(band_gap):
        assert isinstance(instance, BandgapInstance)
        assert instance.index == band_gap.ref.indices[i]
    assert isinstance(band_gap[0], BandgapInstance)


def test_read_mapping(band_gap):
    # Check that to_dict returns expected keys
    assert band_gap.to_dict() == {"naccumulators": band_gap.ref.naccumulators}


def test_read_instance(band_gap, Assert):
    # Each instance's to_dict should match the raw data for that index
    for i, instance in enumerate(band_gap):
        d = instance.read()
        index = band_gap.ref.indices[i]
        Assert.allclose(d["fundamental"], band_gap.ref.fundamental[index])
        Assert.allclose(d["fundamental_renorm"], band_gap.ref.fundamental_renorm[index])
        Assert.allclose(d["direct"], band_gap.ref.direct[index])
        Assert.allclose(d["direct_renorm"], band_gap.ref.direct_renorm[index])
        Assert.allclose(d["temperatures"], band_gap.ref.temperatures[index])
        assert d["metadata"] == instance.read_metadata()


def test_read_instance_metadata(band_gap):
    for i, instance in enumerate(band_gap):
        index = band_gap.ref.indices[i]
        assert instance.read_metadata() == {
            "nbands_sum": band_gap.ref.nbands_sum[index],
            "selfen_delta": band_gap.ref.selfen_delta[index],
            "selfen_carrier_den": band_gap.ref.selfen_carrier_den[index],
            "scattering_approx": "SERTA",
        }


def test_instance_from_file(raw_band_gap, write_calculation, Assert):
    calculation = write_calculation(default=raw_band_gap)
    band_gap = calculation.electron_phonon.bandgap
    expected = ElectronPhononBandgap.from_data(raw_band_gap)
    assert len(list(band_gap)) == len(expected)
    for actual_instance, expected_instance in zip(band_gap, expected):
        assert_instances_agree(actual_instance, expected_instance, Assert)
    # the third instance does not use SERTA, so the indices differ from the position
    index = 3
    (selected,) = band_gap.select(f"nbands_sum={raw_band_gap.nbands_sum[index]}")
    assert selected.index == band_gap[2].index == index
    assert_instances_agree(selected, expected[2], Assert)


def test_select_chemical_potential_from_file(raw_band_gap, write_calculation):
    calculation = write_calculation(default=raw_band_gap)
    carrier_den = raw_band_gap.chemical_potential.carrier_den[0]
    selection = f"selfen_carrier_den={carrier_den}"
    selected = calculation.electron_phonon.bandgap.select(selection)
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
    actual_series = actual.to_graph("direct").series[0]
    expected_series = expected.to_graph("direct").series[0]
    Assert.allclose(actual_series.x, expected_series.x)
    Assert.allclose(actual_series.y, expected_series.y)


@pytest.mark.parametrize(
    "read",
    [
        str,
        BandgapInstance.to_dict,
        BandgapInstance.read_metadata,
        lambda instance: instance.to_graph("direct"),
    ],
)
def test_instance_opens_file_once(raw_band_gap, write_calculation, count_access, read):
    calculation = write_calculation(default=raw_band_gap)
    quantity = calculation.electron_phonon.bandgap
    instance = quantity[0]
    assert count_access(quantity, lambda: read(instance)) == 1


def test_plot_instance(band_gap, Assert):
    # Plotting should not raise an error and return a graph object
    graph = band_gap[0].plot("direct_renorm")
    assert len(graph) == 1
    Assert.allclose(graph.series[0].x, band_gap.ref.temperatures[0])
    Assert.allclose(graph.series[0].y, band_gap.ref.direct_renorm[0])
    assert graph.xlabel == "Temperature (K)"
    assert graph.ylabel == "Energy (eV)"


def test_plot_multiple_selections(band_gap, Assert):
    graph = band_gap[1].plot("fundamental, fundamental_renorm")
    assert len(graph) == 2
    Assert.allclose(graph.series[0].x, band_gap.ref.temperatures[1])
    Assert.allclose(graph.series[0].y, band_gap.ref.fundamental[1, :, np.newaxis])
    assert graph.series[0].label == "fundamental"
    Assert.allclose(graph.series[1].x, band_gap.ref.temperatures[1])
    Assert.allclose(graph.series[1].y, band_gap.ref.fundamental_renorm[1])
    assert graph.series[1].label == "fundamental_renorm"


def test_plot_direct_gap_renormalization(band_gap, Assert):
    # Plotting the direct gap should return a graph with correct data
    i = 3
    j = band_gap.ref.indices[i]
    expected = band_gap.ref.direct[j, :, np.newaxis] - band_gap.ref.direct_renorm[j]
    graph = band_gap[i].plot("direct - direct_renorm")
    assert len(graph) == 1
    Assert.allclose(graph.series[0].y, expected)


def test_selections(raw_band_gap, chemical_potential, Assert):
    # Should return a dictionary with expected selection keys
    raw_band_gap.chemical_potential = chemical_potential
    band_gap = ElectronPhononBandgap.from_data(raw_band_gap)
    selections = band_gap.selections()
    selections.pop("electron_phonon_bandgap")
    expected = selections.pop(f"selfen_{chemical_potential.ref.param}")
    Assert.allclose(expected, np.unique(chemical_potential.ref.expected_data))
    assert selections.keys() == {"nbands_sum", "selfen_delta"}
    Assert.allclose(selections["nbands_sum"], np.unique(raw_band_gap.nbands_sum))
    Assert.allclose(selections["selfen_delta"], np.unique(raw_band_gap.delta))


@pytest.mark.parametrize(
    "attribute", ["nbands_sum", "selfen_delta", "selfen_carrier_den"]
)
def test_select_returns_instances(band_gap, attribute):
    choices = getattr(band_gap.ref, attribute)
    choice = random.choice(list(choices[band_gap.ref.indices]))
    indices, *_ = np.where(choices == choice)
    selected = band_gap.select(f"{attribute}={choice.item()}")
    assert len(selected) == len(indices)
    for index_, instance in zip(indices, selected):
        assert isinstance(instance, BandgapInstance)
        assert instance.index == index_


def test_select_non_SERTA_returns_empty(band_gap):
    # Selecting an element corresponding to a scattering approximation other than SERTA
    # should return an empty list
    index_nonserta = 2
    assert index_nonserta not in band_gap.ref.indices
    choice = band_gap.ref.nbands_sum[index_nonserta]
    selected = band_gap.select(f"nbands_sum={choice.item()}")
    assert len(selected) == 0


def test_select_multiple(band_gap):
    index_nbands_sum = 1
    index_selfen_delta = 3
    indices = [index_nbands_sum, index_selfen_delta]
    choice_nbands_sum = band_gap.ref.nbands_sum[index_nbands_sum]
    choice_selfen_delta = band_gap.ref.selfen_delta[index_selfen_delta]
    selection = f"nbands_sum={choice_nbands_sum.item()}, selfen_delta={choice_selfen_delta.item()}"
    selected = band_gap.select(selection)
    assert len(selected) == len(indices)
    for index_, instance in zip(indices, selected):
        assert isinstance(instance, BandgapInstance)
        assert instance.index == index_


def test_select_nested(band_gap):
    index_ = 0
    choice_nbands_sum = band_gap.ref.nbands_sum[index_]
    choice_selfen_carrier_den = band_gap.ref.selfen_carrier_den[index_]
    count_ = sum(band_gap.ref.selfen_carrier_den == choice_selfen_carrier_den)
    assert count_ > 1
    selection = f"nbands_sum={choice_nbands_sum.item()}(selfen_carrier_den={choice_selfen_carrier_den.item()})"
    selected = band_gap.select(selection)
    assert len(selected) == 1
    instance = selected[0]
    assert isinstance(instance, BandgapInstance)
    assert instance.index == index_


@pytest.mark.parametrize(
    "selection",
    ["invalid_selection=0.01", "nbands_sum:0.01", "selfen_delta"],
)
def test_incorrect_selection(band_gap, selection):
    with pytest.raises(exception.IncorrectUsage):
        band_gap.select(selection)


def test_print_mapping(band_gap, format_):
    actual, _ = format_(band_gap)
    assert re.search(band_gap.ref.mapping_pattern, str(band_gap), re.MULTILINE)
    assert actual == {"text/plain": str(band_gap)}


def test_print_instance(band_gap, format_):
    instance = band_gap[0]
    actual, _ = format_(instance)
    # Check if the actual output matches the expected pattern
    assert re.search(band_gap.ref.instance_pattern, str(instance), re.MULTILINE)
    assert actual == {"text/plain": str(instance)}


def test_print_writes_to_stdout(band_gap, capsys):
    assert band_gap.print() is None
    assert capsys.readouterr().out == str(band_gap) + "\n"


def test_empty_scattering_approximation(raw_band_gap):
    # a calculation without electron-phonon data has no scattering approximations at
    # all; len() and str() run in display code and must not raise for it
    raw_band_gap.scattering_approximation = []
    band_gap = ElectronPhononBandgap.from_data(raw_band_gap)
    assert len(band_gap) == 0
    # the instance count comes straight from the mask that used to raise; the rest of
    # the text lists the randomized demo parameters, so only pin what matters here
    actual = str(band_gap)
    assert actual.startswith("Electron-phonon bandgap with 0 instance(s):")
    assert "scattering_approx: []" in actual


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.electron_phonon_band_gap("default")
    parameters = {"select": {"selection": "selfen_carrier_den=0.01"}}
    skip_methods = ["count", "access", "index"]  # inherited from Sequence
    check_factory_methods(ElectronPhononBandgap, data, parameters, skip_methods)
