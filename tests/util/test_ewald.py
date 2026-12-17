# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import numpy as np
import pytest

from py4vasp._util import convert, ewald

CUBIC = 12.0 * np.eye(3)
FCC = 12.0 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
HEXAGONAL = np.array([[18.0, 0.0, 0.0], [-9.0, 15.6, 0.0], [0.0, 0.0, 27.0]])
# the second vector is not reduced, so many more cells contribute along the first one
SKEWED = np.array([[12.0, 0.0, 0.0], [28.0, 12.0, 0.0], [0.0, 0.0, 16.0]])
CELLS = [CUBIC, FCC, HEXAGONAL, SKEWED]
POSITIONS = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.0, 5.0]])
ANISOTROPIC = np.array([6.0, 5.0, 2.0])


@pytest.mark.parametrize("cell", CELLS)
def test_image_potential_vanishes_at_the_origin(cell):
    potential = ewald.image_potential(POSITIONS, cell, ANISOTROPIC)
    assert potential.shape == (3,)
    assert np.isclose(potential[0], 0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("dielectric_constants", [None, ANISOTROPIC])
def test_image_potential_does_not_depend_on_splitting(cell, dielectric_constants):
    arguments = (POSITIONS, cell, dielectric_constants)
    reference = ewald.image_potential(*arguments)
    for scale in (0.8, 1.3):
        potential = ewald.image_potential(*arguments, splitting_scale=scale)
        assert np.allclose(potential, reference, rtol=0, atol=1e-9)


@pytest.mark.parametrize("cell", [CUBIC, FCC])
def test_image_potential_of_cubic_lattice_is_quadratic_for_small_distances(cell):
    # Only the neutralizing background contributes in this limit. The next term is of
    # fourth order in the distance.
    positions = 0.1 * np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 2.0, 1.0]])
    volume = np.abs(np.linalg.det(cell))
    expected = (
        2 * np.pi * convert.COULOMB_CONSTANT / (3 * volume) * np.sum(positions**2, 1)
    )
    potential = ewald.image_potential(positions, cell)
    assert np.allclose(potential, expected, rtol=1e-3, atol=0)


@pytest.mark.parametrize("cell", CELLS)
def test_image_potential_solves_poisson_equation(cell):
    # Without the charge in the cell, only the neutralizing background remains.
    step = 0.05
    displacements = step * np.concatenate((np.eye(3), -np.eye(3)))
    center = np.array([1.0, 2.0, 0.5])
    neighbors = ewald.image_potential(center + displacements, cell, ANISOTROPIC)
    at_center = ewald.image_potential(center[np.newaxis], cell, ANISOTROPIC)
    second_derivatives = (neighbors[:3] + neighbors[3:] - 2 * at_center) / step**2
    volume = np.abs(np.linalg.det(cell))
    expected = 4 * np.pi * convert.COULOMB_CONSTANT / volume
    assert np.isclose(ANISOTROPIC @ second_derivatives, expected, rtol=1e-3)


def test_image_potential_is_periodic_after_adding_the_charge():
    position = np.array([[1.0, 2.0, 0.5]])
    equivalent = position - HEXAGONAL[0] + HEXAGONAL[2]

    def periodic_potential(position):
        distance = np.linalg.norm(position / np.sqrt(ANISOTROPIC))
        charge = 1 / (distance * np.sqrt(np.prod(ANISOTROPIC)))
        image_potential = ewald.image_potential(position, HEXAGONAL, ANISOTROPIC)
        return image_potential + convert.COULOMB_CONSTANT * charge

    actual = periodic_potential(equivalent)
    assert np.allclose(actual, periodic_potential(position), rtol=0, atol=1e-9)


def test_image_potential_is_screened_by_dielectric_constant(Assert):
    screened = ewald.image_potential(POSITIONS, SKEWED, np.full(3, 4.0))
    Assert.allclose(screened, ewald.image_potential(POSITIONS, SKEWED) / 4)


def test_image_potential_agrees_with_known_madelung_constant():
    # At the body center, the potentials of the CsCl lattice differ by its Madelung
    # constant: the image potential is measured from the origin where the charge sits.
    length = 4.0
    corner = np.array([[0.5, 0.5, 0.5]]) * length
    distance = np.linalg.norm(corner)
    image_potential = ewald.image_potential(corner, length * np.eye(3))
    potential_difference = 1 + distance * image_potential / convert.COULOMB_CONSTANT
    assert np.allclose(potential_difference, 1.762674773, rtol=0, atol=1e-8)
