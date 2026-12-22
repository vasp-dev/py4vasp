# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import types
from dataclasses import fields
from unittest.mock import patch

import numpy as np
import pytest

from py4vasp import exception
from py4vasp._calculation.energy import (
    _DB_KEYS,
    Energy,
    EnergyHandler,
    _detect_energy_format,
)
from py4vasp._raw.models import EnergyAfqmcModel, EnergyMDModel, EnergyRelaxationModel
from py4vasp._util import convert


@pytest.fixture
def MD_energy(raw_data):
    raw_energy = raw_data.energy("MD")
    energy = Energy.from_data(raw_energy)
    energy.ref = types.SimpleNamespace()
    energy.ref.number_steps = len(raw_energy.values)
    get_label = lambda x: convert.text_to_string(x).strip()
    energy.ref.labels = [get_label(label) for label in raw_energy.labels]
    energy.ref.values = raw_energy.values.T
    return energy


@pytest.mark.parametrize(
    "selection, labels, subset",
    [
        (None, None, slice(None)),  # default selection = all
        ("temperature", ["temperature"], slice(3, 4)),
        ("TOTEN, EKIN", ["TOTEN", "EKIN"], slice(None, 2)),
    ],
)
@pytest.mark.parametrize("steps", [slice(None), slice(1, 3), 0, -1])
def test_read(selection, labels, subset, steps, MD_energy, Assert):
    kwargs = {"selection": selection} if selection else {}
    dict_ = MD_energy[steps].read(**kwargs) if steps != -1 else MD_energy.read(**kwargs)
    reference = MD_energy.ref
    labels = labels or reference.labels[subset]
    assert len(dict_) == len(labels)
    for label, expected in zip(labels, reference.values[subset]):
        Assert.allclose(dict_[label], expected[steps])


@pytest.mark.parametrize(
    "selection, labels, subset",
    [
        (None, ["TOTEN"], slice(0, 1)),  # default selection = TOTEN
        ("temperature", ["temperature"], slice(3, 4)),
        ("ETOTAL, TEIN", ["ETOTAL", "TEIN"], [6, 3]),
    ],
)
@pytest.mark.parametrize("steps", [slice(None), slice(1, 3), 0, -1])
def test_plot(selection, labels, subset, steps, MD_energy, Assert):
    kwargs = {"selection": selection} if selection else {}
    graph = MD_energy[steps].plot(**kwargs) if steps != -1 else MD_energy.plot(**kwargs)
    assert graph.xlabel == "Step"
    ylabel = "Temperature (K)" if selection == "temperature" else "Energy (eV)"
    assert graph.ylabel == ylabel
    y2label = "Temperature (K)" if selection == "ETOTAL, TEIN" else None
    assert graph.y2label == y2label
    xx = np.arange(MD_energy.ref.number_steps) + 1
    assert len(graph.series) == len(MD_energy.ref.values[subset])
    for series, label, yy in zip(graph.series, labels, MD_energy.ref.values[subset]):
        Assert.allclose(series.x, xx[steps])
        Assert.allclose(series.y, yy[steps])
        assert series.label == label


@pytest.mark.parametrize(
    "selection, subset",
    [
        (None, slice(0, 1)),  # default selection = TOTEN
        ("nose_kinetic", slice(5, 6)),
        ("EKIN_LAT, ES", [2, 4]),
    ],
)
@pytest.mark.parametrize("steps", [slice(None), slice(1, 3), 0, -1])
def test_to_numpy(selection, subset, steps, MD_energy, Assert):
    kwargs = {"selection": selection} if selection else {}
    if steps != -1:
        actual = MD_energy[steps].to_numpy(**kwargs)
    else:
        actual = MD_energy.to_numpy(**kwargs)
    expected_ndim = isinstance(steps, slice) + (selection == "EKIN_LAT, ES")
    assert actual.ndim == expected_ndim
    Assert.allclose(actual, MD_energy.ref.values[subset, steps])


def test_incorrect_label(MD_energy):
    with pytest.raises(exception.IncorrectUsage):
        MD_energy.read("not available")
    with pytest.raises(exception.IncorrectUsage):
        MD_energy.plot("not available")
    with pytest.raises(exception.IncorrectUsage):
        number_instead_of_string = 1
        MD_energy.plot(number_instead_of_string)


@patch.object(Energy, "to_graph")
def test_energy_to_plotly(mock_plot, MD_energy):
    fig = MD_energy.to_plotly("selection")
    mock_plot.assert_called_once_with("selection")
    graph = mock_plot.return_value
    graph.to_plotly.assert_called_once()
    assert fig == graph.to_plotly.return_value


def test_to_image(MD_energy):
    check_to_image(MD_energy, None, "energy.png")
    custom_filename = "custom.jpg"
    check_to_image(MD_energy, custom_filename, custom_filename)


def check_to_image(MD_energy, filename_argument, expected_filename):
    with patch.object(Energy, "plot") as plot:
        MD_energy.to_image("args", filename=filename_argument, key="word")
        plot.assert_called_once_with("args", key="word")
        fig = plot.return_value
        fig.to_image.assert_called_once_with(
            MD_energy._path / expected_filename, backend="auto"
        )


def test_selections(MD_energy, raw_data):
    md_selections = MD_energy.selections()
    assert md_selections.pop("energy") == ["default", "afqmc"]
    components = [
        "ion_electron",
        "TOTEN",
        "kinetic_energy",
        "EKIN",
        "kinetic_lattice",
        "EKIN_LAT",
        "temperature",
        "TEIN",
        "nose_potential",
        "ES",
        "nose_kinetic",
        "EPS",
        "total_energy",
        "ETOTAL",
    ]
    assert md_selections == {"component": components}
    #
    relax_selections = Energy.from_data(raw_data.energy("relax")).selections()
    assert relax_selections.pop("energy") == ["default", "afqmc"]
    components = [
        "free_energy",
        "TOTEN",
        "without_entropy",
        "ENOENT",
        "sigma_0",
        "ESIG0",
    ]
    assert relax_selections == {"component": components}
    #
    afqmc_selections = Energy.from_data(raw_data.energy("afqmc")).selections()
    assert afqmc_selections.pop("energy") == ["default", "afqmc"]
    components = [
        "step",
        "STEP",
        "one_electron",
        "E1",
        "Hartree",
        "hartree",
        "DENC",
        "exchange",
        "EXHF",
        "free_energy",
        "TOTEN",
        "cap",
        "TOTENCAP",
        "weight",
        "WEIGHT",
    ]
    assert afqmc_selections == {"component": components}


@pytest.mark.parametrize(
    "steps, step_label",
    [
        (-1, "final step"),
        (0, "step 1"),
        (slice(None), "step 4 of range 1:4"),
        (slice(1, 3), "step 3 of range 2:3"),
        # the label and the values belong to the last step the slice selects
        (slice(0, 500), "step 4 of range 1:4"),
        (slice(0, 4, 2), "step 3 of range 1:3"),
    ],
)
def test_print(steps, step_label, MD_energy, format_):
    actual, _ = format_(MD_energy[steps]) if steps != -1 else format_(MD_energy)
    if isinstance(steps, int):
        last_step = steps
    else:
        last_step = range(MD_energy.ref.number_steps)[steps][-1]
    energies = MD_energy.ref.values[:, last_step]
    lines = [f"Energies at {step_label}:"]
    lines += [
        f"   {ll:23.23}={ee:17.6f}" for ll, ee in zip(MD_energy.ref.labels, energies)
    ]
    assert actual == {"text/plain": "\n".join(lines)}


def test_to_database_md(MD_energy, raw_data):
    raw_energy = raw_data.energy("MD")
    handler = EnergyHandler.from_data(raw_energy)
    database_data = handler.to_database()

    assert isinstance(database_data, EnergyMDModel)

    labels = MD_energy.ref.labels
    values = MD_energy.ref.values
    assert len(labels) > 0

    for label, ref in zip(labels, values):
        db_key = _DB_KEYS[label]
        assert getattr(database_data, f"{db_key}_initial") == float(ref[0])
        assert getattr(database_data, f"{db_key}_final") == float(ref[-1])
        # MD summarizes with an average instead of a (meaningless) minimum
        assert getattr(database_data, f"{db_key}_average") == float(np.mean(ref))
        assert not hasattr(database_data, f"{db_key}_min")
        assert not hasattr(database_data, f"{db_key}_step_min")

    # the MD model must not carry relaxation- or AFQMC-only fields
    assert not hasattr(database_data, "free_energy_initial")
    assert not hasattr(database_data, "weight_initial")


def test_to_database_relax(raw_data):
    raw_energy = raw_data.energy("relax")
    handler = EnergyHandler.from_data(raw_energy)
    database_data = handler.to_database()

    assert isinstance(database_data, EnergyRelaxationModel)

    get_label = lambda x: convert.text_to_string(x).strip()
    labels = [get_label(label) for label in raw_energy.labels]
    values = raw_energy.values.T
    assert len(labels) > 0

    for label, ref in zip(labels, values):
        db_key = _DB_KEYS[label]
        assert getattr(database_data, f"{db_key}_initial") == float(ref[0])
        assert getattr(database_data, f"{db_key}_final") == float(ref[-1])
        # relaxation converges, so the minimum (and the step it occurs at) is meaningful
        assert getattr(database_data, f"{db_key}_min") == float(np.min(ref))
        assert getattr(database_data, f"{db_key}_step_min") == int(np.argmin(ref))
        assert not hasattr(database_data, f"{db_key}_average")

    # the relaxation model must not carry MD- or AFQMC-only fields
    assert not hasattr(database_data, "temperature_initial")
    assert not hasattr(database_data, "weight_initial")


def test_to_database_afqmc(raw_data):
    raw_energy = raw_data.energy("afqmc")
    handler = EnergyHandler.from_data(raw_energy)
    database_data = handler.to_database()

    assert isinstance(database_data, EnergyAfqmcModel)

    get_label = lambda x: convert.text_to_string(x).strip()
    labels = [get_label(label) for label in raw_energy.labels]
    values = raw_energy.values.T
    assert len(labels) > 0

    for label, ref in zip(labels, values):
        db_key = _DB_KEYS[label]
        assert getattr(database_data, f"{db_key}_initial") == float(ref[0])
        assert getattr(database_data, f"{db_key}_final") == float(ref[-1])
        # MD/AFQMC summarize with an average instead of a (meaningless) minimum;
        # the monotonic step counter has neither.
        assert not hasattr(database_data, f"{db_key}_min")
        assert not hasattr(database_data, f"{db_key}_step_min")
        if db_key == "step":
            assert not hasattr(database_data, f"{db_key}_average")
        else:
            assert getattr(database_data, f"{db_key}_average") == float(np.mean(ref))

    # the afqmc model must not carry MD-only fields
    assert not hasattr(database_data, "temperature_initial")


def test_detect_energy_format_unknown_raises():
    # an unrecognized set of labels must raise rather than silently fall through
    with pytest.raises(exception.NotImplemented):
        _detect_energy_format({"not_a_real_energy_key"})


def test_print_writes_to_stdout(MD_energy, capsys):
    assert MD_energy.print() is None
    assert capsys.readouterr().out == str(MD_energy) + "\n"


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.energy("MD")
    check_factory_methods(Energy, data)


@pytest.mark.parametrize("steps", (slice(100, None), slice(3, 1)))
def test_print_empty_range(MD_energy, steps):
    with pytest.raises(exception.IncorrectUsage):
        str(MD_energy[steps])
