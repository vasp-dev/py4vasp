# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import itertools

import numpy as np

from py4vasp import raw
from py4vasp._calculation.cell import CellHandler
from py4vasp._calculation.effective_coulomb import (
    image_potential_at_cells,
    nearest_images,
)
from py4vasp._demo.showcase import structure
from py4vasp._util import convert

_NUMBER_WANNIER = 3  # the t2g states of Ti
_MESH = (4, 4, 4)
# Interaction in eV of two electrons on the same site: in the same orbital, and their
# exchange. Because of the rotational invariance, different orbitals have U - 2 J.
_BARE = {"U": 15.2, "J": 0.6}
_SCREENED = {"U": 3.6, "J": 0.4}
_VACUUM = np.ones(3)
# Points on the imaginary axis in eV and the plasma frequency above which the electrons
# cannot follow the potential anymore, so that they do not screen it.
_FREQUENCIES = np.linspace(0, 100, 11)
_PLASMA_FREQUENCY = 25.0
# Smaller than the clamped-ion dielectric tensor, because cRPA excludes the transitions
# within the t2g states.
_DIELECTRIC_CONSTANTS = np.array([4.1, 4.1, 3.7])


def Sr2TiO4() -> raw.EffectiveCoulomb:
    """Two-center Coulomb interaction of the t2g states of the showcase crystal.

    The interaction has an Ohno form and repeats in the supercell of the k-point mesh, as
    the one of VASP does.
    """
    trajectory = structure.Sr2TiO4().cell
    lattice_vectors = CellHandler.from_data(trajectory, steps=-1).lattice_vectors()
    positions = np.array(list(itertools.product(*map(range, _MESH))), dtype=np.float64)
    bare = _interaction(_BARE, positions, lattice_vectors, _VACUUM)
    screened = _interaction(
        _SCREENED, positions, lattice_vectors, _DIELECTRIC_CONSTANTS
    )
    return raw.EffectiveCoulomb(
        number_wannier_states=_NUMBER_WANNIER,
        spin_labels=raw.VaspData(np.array([b"total"])),
        frequencies=raw.VaspData(_complex_frequencies()),
        bare_potential_high_cutoff=raw.VaspData(bare),
        bare_potential_low_cutoff=raw.VaspData(bare[:, :, 0]),
        screened_potential=raw.VaspData(_interpolate_to_bare(screened, bare)),
        cell=raw.Cell(lattice_vectors=raw.VaspData(lattice_vectors)),
        positions=raw.VaspData(positions),
        dielectric_function=raw.VaspData(_dielectric_function()),
    )


def _interaction(onsite, positions, lattice_vectors, dielectric_constants):
    "Coulomb integrals with the shape (spin, Wannier states, cells, complex)."
    U, J = onsite["U"], onsite["J"]
    same_orbital = _density_density(U, positions, lattice_vectors, dielectric_constants)
    different_orbital = _density_density(
        U - 2 * J, positions, lattice_vectors, dielectric_constants
    )
    exchange = J * np.all(positions == 0, axis=-1)
    integrals = np.zeros(4 * (_NUMBER_WANNIER,) + positions.shape[:1])
    for i, j in itertools.product(range(_NUMBER_WANNIER), repeat=2):
        if i == j:
            integrals[i, i, i, i] = same_orbital
        else:
            integrals[i, j, j, i] = different_orbital
            integrals[i, j, i, j] = integrals[i, i, j, j] = exchange
    result = np.zeros((1, _NUMBER_WANNIER**4, len(positions), 2))
    result[0, ..., 0] = integrals.reshape(_NUMBER_WANNIER**4, len(positions))
    return result


def _density_density(onsite, positions, lattice_vectors, dielectric_constants):
    vectors = nearest_images(positions, lattice_vectors, dielectric_constants)
    distances = np.linalg.norm(vectors / np.sqrt(dielectric_constants), axis=-1)
    distances *= np.sqrt(np.prod(dielectric_constants)) / convert.COULOMB_CONSTANT
    nearest = onsite / np.hypot(1, onsite * distances)
    return nearest + image_potential_at_cells(
        positions, lattice_vectors, dielectric_constants
    )


def _complex_frequencies():
    return np.stack((np.zeros_like(_FREQUENCIES), _FREQUENCIES), axis=-1)


def _interpolate_to_bare(screened, bare):
    "Adds the frequencies as first axis; the screening decreases along it."
    return bare + np.multiply.outer(_screening_strength(), screened - bare)


def _dielectric_function():
    result = np.zeros((3, 3, len(_FREQUENCIES), 2))
    for i, constant in enumerate(_DIELECTRIC_CONSTANTS):
        result[i, i, :, 0] = 1 + (constant - 1) * _screening_strength()
    return result


def _screening_strength():
    return 1 / (1 + (_FREQUENCIES / _PLASMA_FREQUENCY) ** 2)
