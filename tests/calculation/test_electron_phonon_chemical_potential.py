# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
import re
import types

import numpy as np
import pytest

from py4vasp import raw as raw_module
from py4vasp._calculation.electron_phonon_chemical_potential import (
    ElectronPhononChemicalPotential as ChemicalPotential,
)


@pytest.fixture(params=["carrier_den", "mu", "carrier_per_cell"])
def mu_tag(request):
    return request.param


@pytest.fixture
def chemical_potential(raw_data, mu_tag):
    raw_chemical_potential = raw_data.electron_phonon_chemical_potential(mu_tag)
    chemical_potential = ChemicalPotential.from_data(raw_chemical_potential)
    chemical_potential.ref = types.SimpleNamespace()
    chemical_potential.ref.fermi_energy = raw_chemical_potential.fermi_energy
    chemical_potential.ref.chemical_potential = (
        raw_chemical_potential.chemical_potential[:]
    )
    chemical_potential.ref.carrier_density = raw_chemical_potential.carrier_density[:]
    chemical_potential.ref.temperatures = raw_chemical_potential.temperatures[:]
    chemical_potential.ref.pattern = r"""\s*Number of electrons per cell
\s*-+
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
\s*-+
\s*Chemical potential
\s*-+
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
T=\s*\d+\.\d{8}(\s+-?\d+\.\d{8}){3}
\s*-+"""
    chemical_potential.ref.mu_tag = mu_tag
    if mu_tag == "carrier_den":
        chemical_potential.ref.mu_val = raw_chemical_potential.carrier_den[:]
        chemical_potential.ref.label = "Carrier density (cm^-3)"
    elif mu_tag == "mu":
        chemical_potential.ref.mu_val = raw_chemical_potential.mu[:]
        chemical_potential.ref.label = "Chemical potential (eV)"
    else:  # mu_tag == "carrier_per_cell"
        chemical_potential.ref.mu_val = raw_chemical_potential.carrier_per_cell[:]
        chemical_potential.ref.label = "Carrier per cell"
    return chemical_potential


def test_read(chemical_potential, Assert):
    actual = chemical_potential.read()
    mu_tag = f"selfen_{chemical_potential.ref.mu_tag}"
    expected_keys = {
        "fermi_energy",
        "chemical_potential",
        "carrier_density",
        "temperatures",
        mu_tag,
    }
    assert actual.keys() == expected_keys
    Assert.allclose(actual["fermi_energy"], chemical_potential.ref.fermi_energy)
    Assert.allclose(
        actual["chemical_potential"], chemical_potential.ref.chemical_potential
    )
    Assert.allclose(actual["carrier_density"], chemical_potential.ref.carrier_density)
    Assert.allclose(actual["temperatures"], chemical_potential.ref.temperatures)
    Assert.allclose(actual[mu_tag], chemical_potential.ref.mu_val)


def test_label(chemical_potential):
    label = chemical_potential.label()
    assert label == chemical_potential.ref.label


def test_mu_tag(chemical_potential, Assert):
    tag, val = chemical_potential.mu_tag()
    assert tag == f"selfen_{chemical_potential.ref.mu_tag}"
    Assert.allclose(val, chemical_potential.ref.mu_val)


def test_print(chemical_potential, format_):
    assert re.search(
        chemical_potential.ref.pattern, str(chemical_potential), re.MULTILINE
    )
    actual, _ = format_(chemical_potential)
    assert actual == {"text/plain": str(chemical_potential)}


def test_print_values_match_headers(chemical_potential, Assert):
    # OUTCAR lists the number of electrons first and then the chemical potential
    _, printed = str(chemical_potential).split("Number of electrons per cell")
    printed_carriers, printed_potential = printed.split("Chemical potential")
    ref = chemical_potential.ref
    check_table(printed_carriers, ref.temperatures, ref.carrier_density, Assert)
    check_table(printed_potential, ref.temperatures, ref.chemical_potential, Assert)


def check_table(table, temperatures, values, Assert):
    rows = [line[2:].split() for line in table.splitlines() if line.startswith("T=")]
    actual = np.array(rows, dtype=np.float64)
    Assert.allclose(actual[:, 0], temperatures, tolerance=1e8)
    Assert.allclose(actual[:, 1:], values.T, tolerance=1e8)


def test_print_writes_to_stdout(chemical_potential, capsys):
    assert chemical_potential.print() is None
    assert capsys.readouterr().out == str(chemical_potential) + "\n"


def test_selections(chemical_potential):
    assert chemical_potential.selections() == {
        "electron_phonon_chemical_potential": ["default"]
    }


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.electron_phonon_chemical_potential("carrier_den")
    check_factory_methods(ChemicalPotential, data, skip_methods=["selections"])


@pytest.mark.parametrize("doping", ("carrier_den", "carrier_per_cell", "mu"))
def test_available_with_the_one_doping_vasp_writes(raw_data, doping):
    # VASP writes only the doping that was set in the INCAR file
    raw = raw_data.electron_phonon_chemical_potential("carrier_den")
    values = raw.carrier_den
    others = {
        name: raw_module.VaspData(None)
        for name in ("carrier_den", "carrier_per_cell", "mu")
    }
    raw = dataclasses.replace(raw, **{**others, doping: values})
    assert ChemicalPotential.from_data(raw).is_available() is True


def test_not_available_without_any_doping(raw_data):
    raw = raw_data.electron_phonon_chemical_potential("carrier_den")
    raw = dataclasses.replace(raw, carrier_den=raw_module.VaspData(None))
    assert ChemicalPotential.from_data(raw).is_available() is False
