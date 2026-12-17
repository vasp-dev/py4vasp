# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import numpy as np
import pytest

from py4vasp import demo
from py4vasp._demo import showcase

pytest.importorskip("scipy")


@pytest.fixture(scope="module")
def effective_coulomb():
    return demo.calculation().effective_coulomb


@pytest.fixture(scope="module")
def potentials(effective_coulomb):
    "The potentials sorted by the distance between the Wannier states."
    result = {}
    for label in ("U", "u", "J", "V", "v"):
        series = effective_coulomb.plot(label, radius=...)[0]
        result[label] = series.y[np.argsort(series.x)]
    return result


def test_final_cell_is_not_a_trajectory():
    # the symmetry of the demo calculation reads the same dataset
    raw_coulomb = showcase.effective_coulomb.Sr2TiO4()
    assert raw_coulomb.cell.lattice_vectors.shape == (3, 3)


def test_states_at_the_same_site_repel_more_in_the_same_orbital(potentials):
    assert potentials["U"][0] > potentials["u"][0] > potentials["J"][0] > 0
    assert potentials["V"][0] > potentials["v"][0]


def test_screening_reduces_the_interaction(potentials):
    assert np.all(potentials["U"] < potentials["V"])
    assert np.all(potentials["u"] < potentials["v"])
    assert np.all(potentials["U"] > 0)


def test_interaction_is_rotationally_invariant_at_the_same_site(potentials):
    expected = potentials["U"][0] - 2 * potentials["J"][0]
    assert np.isclose(potentials["u"][0], expected)


def test_screening_vanishes_for_large_frequencies(effective_coulomb):
    screened, bare = effective_coulomb.plot("U V")
    assert np.all(np.diff(screened.x) > 0)
    assert np.all(np.diff(screened.y) > 0)
    assert screened.y[-1] < bare.y[-1]
    assert np.isclose(screened.y[-1], bare.y[-1], rtol=0.1)


def test_exchange_is_local(potentials):
    assert np.allclose(potentials["J"][1:], 0)


def test_orbitals_are_indistinguishable_at_large_distances(potentials):
    far = len(potentials["U"]) // 2
    assert np.allclose(potentials["U"][far:], potentials["u"][far:], rtol=0.02)


def test_dielectric_function_is_tetragonal(effective_coulomb):
    dielectric_function = effective_coulomb.read()["dielectric_function"][:, :, 0]
    xx, yy, zz = np.diag(dielectric_function).real
    assert xx == yy > zz > 1
    assert np.allclose(dielectric_function, np.diag([xx, yy, zz]))


def test_removing_screening_channels_reduces_the_dielectric_function():
    # cRPA excludes the transitions in the correlated subspace
    calculation = demo.calculation()
    crpa = calculation.effective_coulomb.read()["dielectric_function"][:, :, 0]
    all_channels = calculation.dielectric_tensor.read()["clamped_ion"]
    assert np.all(np.diag(crpa).real < np.diag(all_channels))
