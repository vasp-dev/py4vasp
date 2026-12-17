# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Electrostatic potential of the periodic images of a charge."""

import itertools
import math

import numpy as np

from py4vasp._util import convert

# scipy has faster versions of these functions but it is an optional dependency
_erf = np.vectorize(math.erf, otypes=[np.float64])
_erfc = np.vectorize(math.erfc, otypes=[np.float64])

# Both sums are cut where the terms have decayed to exp(-_DECAY**2) ~ 1e-16.
_DECAY = 6.0


def image_potential(
    positions, lattice_vectors, dielectric_constants=None, *, splitting_scale=1.0
):
    """Potential in eV of all periodic images of a unit charge, but not of itself.

    The charge sits at the origin and repeats with the lattice vectors. A uniform
    background compensates its charge. The potential is relative to the one at the
    origin, which is the constant VASP uses for the G=0 component of the interaction.

    Parameters
    ----------
    positions
        Cartesian coordinates in Å with the shape (number of positions, 3). The result
        depends on which of the equivalent positions you choose, because the potential
        excludes the charge at the origin but includes the one in all other cells.
    lattice_vectors
        The rows of this matrix are the vectors in Å by which the charge is repeated.
    dielectric_constants
        Diagonal elements of the dielectric tensor of the medium. If not set, the
        charges are in vacuum.
    splitting_scale
        Moves work between the sums in real and reciprocal space. The result does not
        depend on it.

    Returns
    -------
    -
        The potential in eV for each of the positions.
    """
    # With the coordinates x' = x / √ε, the Poisson equation of an anisotropic medium
    # takes the same form as the one in vacuum.
    if dielectric_constants is None:
        dielectric_constants = np.ones(3)
    scale = 1 / np.sqrt(dielectric_constants)
    positions = np.concatenate((np.zeros((1, 3)), positions)) * scale
    cell = lattice_vectors * scale
    volume = np.abs(np.linalg.det(cell))
    splitting = splitting_scale * np.sqrt(np.pi) / np.cbrt(volume)
    potential = (
        _sum_in_real_space(positions, cell, splitting)
        + _sum_in_reciprocal_space(positions, cell, splitting)
        - _smooth_potential_of_charge(positions, splitting)
    )
    return convert.COULOMB_CONSTANT * np.prod(scale) * (potential[1:] - potential[0])


def _sum_in_real_space(positions, cell, splitting):
    farthest = np.max(np.linalg.norm(positions, axis=-1))
    images = _lattice_points(cell, _DECAY / splitting + farthest)
    distances = np.linalg.norm(positions[:, np.newaxis] - images, axis=-1)
    return np.sum(_erfc(splitting * distances) / distances, axis=-1)


def _sum_in_reciprocal_space(positions, cell, splitting):
    reciprocal_cell = 2 * np.pi * np.linalg.inv(cell).T
    G = _lattice_points(reciprocal_cell, 2 * _DECAY * splitting)
    G_squared = np.sum(G**2, axis=-1)
    weights = np.exp(-G_squared / (4 * splitting**2)) / G_squared
    volume = np.abs(np.linalg.det(cell))
    return 4 * np.pi / volume * np.cos(positions @ G.T) @ weights


def _smooth_potential_of_charge(positions, splitting):
    "The part of the charge at the origin that the sum in reciprocal space includes."
    distances = np.linalg.norm(positions, axis=-1)
    at_origin = distances == 0
    distances[at_origin] = 1  # avoid division by zero
    limit = 2 * splitting / np.sqrt(np.pi)
    return np.where(at_origin, limit, _erf(splitting * distances) / distances)


def _lattice_points(cell, cutoff):
    "All points of the lattice up to the cutoff except for the origin."
    # 1 / |b_i| is the distance between the lattice planes stacked along a_i
    counts = np.ceil(cutoff * np.linalg.norm(np.linalg.inv(cell), axis=0)).astype(int)
    indices = itertools.product(*[range(-count, count + 1) for count in counts])
    points = np.array(list(indices)) @ cell
    distances = np.linalg.norm(points, axis=-1)
    is_origin = np.arange(len(points)) == len(points) // 2
    return points[(distances <= cutoff) & ~is_origin]
