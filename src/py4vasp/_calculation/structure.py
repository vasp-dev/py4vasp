# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import copy
import itertools
import math
import os
import pathlib
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from functools import reduce
from typing import Annotated, Union

import numpy as np
from numpy.typing import ArrayLike

from py4vasp import exception, raw
from py4vasp._calculation import _kpoints_file, _stoichiometry
from py4vasp._calculation._stoichiometry import StoichiometryHandler
from py4vasp._calculation.cell import CellHandler
from py4vasp._calculation.dispatch import (
    DataSource,
    SuppressErrorsSourceWrapper,
    _result_has_data,
    count_steps,
    is_available_raw,
    merge_default,
    merge_strings,
    quantity,
)
from py4vasp._calculation.symmetry import _SYMPREC, SymmetryHandler
from py4vasp._raw.definition import unique_selections as _schema_unique_selections
from py4vasp._raw.models import StoichiometryModel, StructureModel
from py4vasp._third_party import view
from py4vasp._util import check, import_, parse, slicing

ase = import_.optional("ase")
mdtraj = import_.optional("mdtraj")
spglib = import_.optional("spglib")

__all__ = ["Structure"]

_IonTypes = Annotated[ArrayLike, slicing.Shape(str)]

_TO_DATABASE_SUPPRESSED_EXCEPTIONS = (
    exception.Py4VaspError,
    np.linalg.LinAlgError,
    AttributeError,
    TypeError,
    ValueError,
    IndexError,
    # a source may reference datasets that are absent/malformed in the HDF5 file;
    # reading them can raise a low-level RuntimeError which we treat as "no data"
    RuntimeError,
)


@dataclass
class Wyckoff:
    """The Wyckoff positions of the atoms, consistent with the symmetry VASP found."""

    letters: list
    "The Wyckoff letter of every atom, e.g. ``['a', 'b', 'c', 'c', 'c']``."
    site_symmetries: list
    "The site-symmetry symbol of every atom in international notation, e.g. ``m-3m``."


@dataclass
class StandardizedCell:
    """The standardized (conventional) cell spglib derives from VASP's symmetry."""

    lattice_vectors: np.ndarray
    "The lattice vectors of the standardized conventional cell in Å."
    positions: np.ndarray
    "The direct coordinates of the atoms in the standardized cell."
    elements: list
    "The chemical element of every atom in the standardized cell."


class StructureHandler:
    """Processes structural data from a single raw.Structure object."""

    A_to_nm = 0.1

    def __init__(self, raw_structure: raw.Structure, steps=None):
        self._raw_structure = raw_structure
        self._steps = steps if steps is not None else -1
        self._is_slice = isinstance(self._steps, slice)
        if self._is_slice:
            self._slice = self._steps
        elif self._steps == -1:
            self._slice = slice(-1, None)
        else:
            try:
                self._slice = slice(self._steps, self._steps + 1)
            except TypeError as error:
                raise exception.IncorrectUsage(
                    f"Steps must be an integer or slice, got {type(self._steps).__name__!r}."
                ) from error
        if steps is not None:
            self._raise_error_if_steps_out_of_range()

    def _raise_error_if_steps_out_of_range(self):
        # the steps are chosen before the source, so check them against this source;
        # a single structure behaves like a trajectory with one step
        if check.is_none(self._raw_structure.positions):
            return
        number_steps = len(self._raw_structure.positions) if self._is_trajectory else 1
        if self._is_slice:
            out_of_range = not range(number_steps)[self._steps]
        else:
            out_of_range = not -number_steps <= self._steps < number_steps
        if out_of_range:
            message = (
                f"The steps {self._steps} select nothing, the selected structure has "
                f"{number_steps} step(s)."
            )
            raise exception.IncorrectUsage(message)

    @classmethod
    def from_data(cls, raw_structure: raw.Structure, steps=None) -> "StructureHandler":
        return cls(raw_structure, steps=steps)

    def to_dict(self, ion_types=None) -> dict:
        """Read the structural information into a dictionary.

        The returned dictionary contains the following keys:
        - 'lattice_vectors': The lattice vectors of the unit cell.
        - 'positions': The positions of the atoms in the unit cell.
        - 'elements': The chemical elements of the atoms in the unit cell.
        - 'names': The names of the atoms in the unit cell.

        Note that 'elements' and 'names' have the same length as the number of atoms in
        the unit cell.

        Parameters
        ----------
        ion_types : Sequence
            Overwrite the names of the ion types present in the raw data, one name per
            type (not per atom) in the order the structure lists its types. Any other
            number of names raises an error. You can use this to replace elements,
            e.g. by chemically similar ones, without modifying the underlying raw data.

        Returns
        -------
        dict
            Contains the unit cell of the crystal, as well as the position of
            all the atoms in units of the lattice vectors and the elements of
            the atoms for all selected steps.
        """
        return {
            "lattice_vectors": self.lattice_vectors(),
            "positions": self.positions(),
            "elements": self._stoichiometry().elements(ion_types),
            "names": self._stoichiometry().names(ion_types),
        }

    def __str__(self):
        """Generate a string representing the final structure usable as a POSCAR file."""
        return self._create_repr()

    def _repr_html_(self):
        format_ = _Format(
            begin_table="<table>\n<tr><td>",
            column_separator="</td><td>",
            row_separator="</td></tr>\n<tr><td>",
            end_table="</td></tr>\n</table>",
            newline="<br>",
        )
        return self._create_repr(format_)

    def to_POSCAR(self, ion_types=None, *, supercell=None) -> str:
        """Convert the structure(s) to a POSCAR format."""
        if not self._is_slice:
            return self._create_repr(ion_types=ion_types, supercell=supercell)
        else:
            message = "Converting multiple structures to a POSCAR is currently not implemented."
            raise exception.NotImplemented(message)

    def to_view(self, supercell=None, ion_types=None):
        """Generate a 3d representation of the structure(s)."""
        make_3d = lambda array: array if array.ndim == 3 else array[np.newaxis]
        positions = make_3d(self.positions())
        elements_single_step = self._stoichiometry().elements(ion_types)
        elements_all_steps = np.tile(elements_single_step, (len(positions), 1))
        return view.View(
            elements=elements_all_steps,
            lattice_vectors=make_3d(self.lattice_vectors()),
            positions=positions,
            supercell=slicing.parse_supercell(supercell, dimension=3),
            crystal_symmetry=self._crystal_symmetry(),
        )

    def _crystal_symmetry(self):
        """Assemble the crystal and atom symmetry for the viewer (best effort).

        Returns ``None`` when the symmetry cannot be determined, e.g. VASP did not
        write the symmetry (pre-6.6), the optional ``spglib`` dependency that the
        space group and Wyckoff analysis rely on is not installed, or more than one
        step is selected, because a trajectory has one symmetry per step.
        """
        try:
            space_group = SymmetryHandler.from_data(self._raw_symmetry()).space_group()
            wyckoff = self.wyckoff_positions()
            equivalent_atoms = self.equivalent_atoms()
        except (
            exception.NoData,
            exception.ModuleNotInstalled,
            exception.DataMismatch,
            exception.NotImplemented,
        ):
            return None
        return view.CrystalSymmetry(
            space_group=space_group.number,
            international_symbol=space_group.international_symbol,
            point_group=space_group.point_group,
            crystal_system=space_group.crystal_system,
            is_symmorphic=space_group.is_symmorphic,
            equivalent_atoms=np.asarray(equivalent_atoms).tolist(),
            wyckoff_letters=list(wyckoff.letters),
            wyckoff_site_symmetries=list(wyckoff.site_symmetries),
        )

    def to_ase(self, supercell=None, ion_types=None):
        """Convert the structure to an ASE Atoms object."""
        if self._is_slice:
            message = (
                "Converting multiple structures to ASE trajectories is not implemented."
            )
            raise exception.NotImplemented(message)
        data = self.to_dict(ion_types)
        structure = ase.Atoms(
            symbols=data["elements"],
            cell=data["lattice_vectors"],
            scaled_positions=data["positions"],
            pbc=True,
        )
        num_atoms_prim = len(structure)
        if supercell is not None:
            try:
                structure *= supercell
            except (TypeError, IndexError) as err:
                error_message = (
                    "Generating the supercell failed. Please make sure the requested "
                    "supercell is either an integer or a list of 3 integers."
                )
                raise exception.IncorrectUsage(error_message) from None
        num_atoms_super = len(structure)
        order = sorted(range(num_atoms_super), key=lambda n: n % num_atoms_prim)
        return structure[order]

    def to_mdtraj(self, ion_types=None):
        """Convert the trajectory to mdtraj.Trajectory."""
        if not self._is_slice:
            message = "Converting a single structure to mdtraj is not implemented."
            raise exception.NotImplemented(message)
        data = self.to_dict(ion_types)
        xyz = data["positions"] @ data["lattice_vectors"] * self.A_to_nm
        trajectory = mdtraj.Trajectory(xyz, self._stoichiometry().to_mdtraj(ion_types))
        trajectory.unitcell_vectors = data["lattice_vectors"] * self.A_to_nm
        return trajectory

    def to_lammps(self, standard_form=True) -> str:
        """Convert the structure to LAMMPS format."""
        if self._is_slice:
            message = "Converting multiple structures to LAMMPS is not implemented."
            raise exception.NotImplemented(message)
        number_ion_types = self._raw_structure.stoichiometry.number_ion_types
        cell_string, transformation = self._cell_and_transformation(standard_form)
        position_lines = self._position_lines(number_ion_types, transformation)
        return f"""\
Configuration 1: system "{self._stoichiometry()}"

{self.number_atoms()} atoms
{len(number_ion_types)} atom types

{cell_string}

Atoms # atomic

{position_lines}"""

    def lattice_vectors(self):
        """Return the lattice vectors spanning the unit cell."""
        return self._cell().lattice_vectors()

    def positions(self):
        """Return the direct coordinates of all ions in the unit cell."""
        return self._raw_structure.positions[self._get_steps()]

    def cartesian_positions(self):
        """Convert the positions from direct coordinates to cartesian ones."""
        return self.positions() @ self.lattice_vectors()

    def volume(self):
        """Return the volume of the unit cell for the selected steps."""
        return np.abs(np.linalg.det(self.lattice_vectors()))

    def number_atoms(self) -> int:
        """Return the total number of atoms in the structure."""
        if self._is_trajectory:
            return self._raw_structure.positions.shape[1]
        else:
            return self._raw_structure.positions.shape[0]

    def number_steps(self) -> int:
        """Return the number of structures in the trajectory."""
        if self._is_trajectory:
            range_ = range(len(self._raw_structure.positions))
            return len(range_[self._slice])
        else:
            return 1

    def equivalent_atoms(self) -> np.ndarray:
        """Return the orbit index of every atom under VASP's symmetry operations."""
        return self._orbit_labels()

    def wyckoff_positions(self) -> "Wyckoff":
        """Return the Wyckoff positions of the atoms consistent with VASP's symmetry."""
        dataset = self._symmetry_dataset()
        return Wyckoff(
            letters=list(dataset.wyckoffs),
            site_symmetries=list(dataset.site_symmetry_symbols),
        )

    def standardized_cell(self) -> "StandardizedCell":
        """Return the standardized conventional cell consistent with VASP's symmetry."""
        dataset = self._symmetry_dataset()
        element_of_orbit = {
            int(orbit): element
            for orbit, element in zip(
                self._orbit_labels(), self._stoichiometry().elements()
            )
        }
        elements = [element_of_orbit[int(type_)] for type_ in dataset.std_types]
        return StandardizedCell(
            lattice_vectors=np.array(dataset.std_lattice),
            positions=np.array(dataset.std_positions),
            elements=elements,
        )

    def prototype(self) -> str:
        """Return the AFLOW prototype label of the crystal, e.g. ``ABC3_cP5_221_a_b_c``.

        The label combines the reduced stoichiometry, the Pearson symbol, the space
        group number, and the Wyckoff sequence per species. The Wyckoff letters come
        from spglib's standard setting; no affine-normalizer relabeling is applied, so
        the label may use an equivalent letter choice for space groups whose normalizer
        permutes Wyckoff letters.
        """
        symmetry = SymmetryHandler.from_data(self._raw_symmetry())
        dataset = self._symmetry_dataset()
        elements = self._stoichiometry().elements()
        stoichiometry = _stoichiometry_prefix(elements)
        wyckoff = _wyckoff_sequence(
            elements, dataset.crystallographic_orbits, dataset.wyckoffs
        )
        pearson = symmetry.pearson_symbol()
        number = symmetry.space_group().number
        return f"{stoichiometry}_{pearson}_{number}_{wyckoff}"

    def _symmetry_dataset(self):
        """Classify the crystal with spglib using VASP's symmetry.

        The atoms are labeled by their orbit under VASP's operations before spglib
        analyzes the cell. This prevents spglib from relating atoms that VASP treats
        as inequivalent, so the resulting dataset reflects the symmetry VASP found
        rather than the possibly higher symmetry of the bare geometry.
        """
        orbits = self._orbit_labels()
        positions = self.positions()
        if positions.ndim == 3:
            message = "Computing the symmetry properties of multiple steps is not implemented."
            raise exception.NotImplemented(message)
        cell = (self.lattice_vectors(), positions, orbits)
        return spglib.get_symmetry_dataset(cell, symprec=_SYMPREC)

    def _raw_symmetry(self):
        """Return the raw symmetry, raising if the structure does not provide it."""
        symmetry = self._raw_structure.symmetry
        if check.is_none(symmetry):
            message = (
                "The structure does not provide symmetry information; it requires VASP "
                "6.6 or later. Symmetry-derived properties such as the Wyckoff "
                "positions or the equivalent atoms cannot be computed."
            )
            raise exception.NoData(message)
        return symmetry

    def _orbit_labels(self) -> np.ndarray:
        """Group the atoms into orbits (equivalence classes) of VASP's operations.

        Two atoms belong to the same orbit if some symmetry operation maps one onto
        the other. The classes are computed from ``atom_permutations`` with a union-find
        pass and relabeled to consecutive indices starting at 0.
        """
        symmetry = self._raw_symmetry()
        permutations = np.array(symmetry.atom_permutations) - 1  # Fortran to 0-based
        permutations = permutations.reshape(-1, permutations.shape[-1])
        number_atoms = permutations.shape[-1]
        if number_atoms != self.number_atoms():
            message = (
                f"The symmetry describes {number_atoms} atoms but the structure has "
                f"{self.number_atoms()}; the structure and its symmetry are inconsistent."
            )
            raise exception.DataMismatch(message)
        labels = np.arange(number_atoms)
        for permutation in permutations:
            for atom, image in enumerate(permutation):
                low, high = sorted((labels[atom], labels[image]))
                labels[labels == high] = low
        _, orbits = np.unique(labels, return_inverse=True)
        return orbits

    def symmetrize(self, to_primitive=False, symprec=_SYMPREC):
        """Snap the atoms onto their high-symmetry positions for a single frame.

        The symmetry is derived from the bare geometry with spglib, so this works
        even for structures that do not carry VASP's symmetry information (e.g. one
        read from a POSCAR file). With *to_primitive* the cell is reduced to its
        idealized primitive form; otherwise the input cell and the number of atoms
        are kept and the atoms are snapped onto their exact symmetric positions.
        """
        positions = self.positions()
        if positions.ndim == 3:
            message = "Symmetrizing multiple steps is not implemented."
            raise exception.NotImplemented(message)
        lattice = self.lattice_vectors()
        elements = self._stoichiometry().elements()
        numbers, element_of_number = _species_numbers(elements)
        cell = (lattice, positions, numbers)
        if to_primitive:
            lattice, positions, numbers = spglib.standardize_cell(
                cell, to_primitive=True, no_idealize=False, symprec=symprec
            )
            positions, elements = _group_by_species(
                positions, numbers, element_of_number
            )
        else:
            lattice, positions = _symmetrize_in_cell(
                lattice, positions, numbers, symprec
            )
        return raw_structure_from_parts(lattice, positions, elements)

    def generate_kpath(
        self, number_points=40, time_reversal=True, symprec=_SYMPREC
    ) -> str:
        """Write the recommended high-symmetry path of the crystal as a KPOINTS file."""
        return _kpoints_file.high_symmetry_path(
            self._spglib_cell(), number_points, time_reversal, symprec
        )

    def generate_kmesh(
        self, kspacing=None, divisions=None, shift=None, symprec=_SYMPREC
    ) -> str:
        """Write a mesh commensurate with the symmetry of the crystal as a KPOINTS file."""
        return _kpoints_file.regular_mesh(
            self._spglib_cell(), kspacing, divisions, shift, symprec
        )

    def conventional_lattice_vectors(self, symprec=_SYMPREC) -> np.ndarray:
        """Return the lattice vectors of the standardized conventional cell."""
        cell = self._spglib_cell()
        transformation = _kpoints_file.transformation_matrix(cell, symprec)
        return np.linalg.inv(transformation).T @ cell[0]

    def _spglib_cell(self):
        """Describe a single frame the way spglib and seekpath expect it."""
        positions = self.positions()
        if positions.ndim == 3:
            message = "Generating a KPOINTS file for multiple steps is not implemented."
            raise exception.NotImplemented(message)
        return (self.lattice_vectors(), positions, self._atom_labels())

    def _atom_labels(self):
        """Label the atoms such that spglib recovers the symmetry VASP used.

        If the structure carries VASP's symmetry, the atoms are labeled by their orbit
        under its operations, so spglib cannot relate atoms that VASP treats as
        inequivalent. A symmetry-lowered calculation then obtains the k points of its
        actual symmetry instead of the higher one of the bare geometry. Without VASP's
        symmetry -- for a structure read from a POSCAR file, say -- the elements decide
        which atoms are equivalent.
        """
        if check.is_none(self._raw_structure.symmetry):
            numbers, _ = _species_numbers(self._stoichiometry().elements())
            return numbers
        return self._orbit_labels()

    def to_database(self, steps=-1) -> StructureModel:
        """Return database-ready data for a single structure geometry.

        *steps* selects which geometry to describe (default ``-1``, the final step).
        The database splits a calculation into separate ``initial`` and ``final``
        structure models, so each :class:`StructureModel` holds one geometry with
        unprefixed fields.
        """
        # Temporarily override the steps used for the database
        saved_steps = self._steps
        saved_is_slice = self._is_slice
        saved_slice = self._slice
        self._steps = steps
        self._is_slice = isinstance(steps, slice)
        if self._is_slice:
            self._slice = steps
        elif steps == -1:
            self._slice = slice(-1, None)
        else:
            self._slice = slice(steps, steps + 1)

        try:
            return self._single_geometry_database()
        finally:
            self._steps = saved_steps
            self._is_slice = saved_is_slice
            self._slice = saved_slice

    def _single_geometry_database(self) -> StructureModel:
        lattice = [None, None, None]
        with suppress(*_TO_DATABASE_SUPPRESSED_EXCEPTIONS):
            lattices = self.lattice_vectors()
            lattice = lattices[-1] if lattices.ndim == 3 else lattices
            if lattice.ndim != 2:
                lattice = [None, None, None]

        volume = None
        with suppress(*_TO_DATABASE_SUPPRESSED_EXCEPTIONS):
            volumes = self.volume()
            volume = (
                volumes[-1]
                if not isinstance(volumes, (float, np.float64, np.float32))
                else volumes
            )

        lengths = angles = None
        cell_area_2d = cell_area_2d_span = None
        dimensionality = 3
        with suppress(*_TO_DATABASE_SUPPRESSED_EXCEPTIONS):
            dimensionality = self._dimensionality()

        with suppress(*_TO_DATABASE_SUPPRESSED_EXCEPTIONS):
            cell_ = self._cell()
            all_lengths = cell_.lengths()
            lengths = all_lengths[-1] if all_lengths.ndim == 2 else all_lengths
            all_angles = cell_.angles()
            angles = all_angles[-1] if all_angles.ndim == 2 else all_angles
            if dimensionality == 2:
                area, span = cell_._area_2d()
                cell_area_2d = area[-1] if isinstance(area, np.ndarray) else area
                cell_area_2d_span = span[-1] if isinstance(span, list) else span

        num_atoms = self.number_atoms() or None

        stoichiometry = StoichiometryModel()
        with suppress(*_TO_DATABASE_SUPPRESSED_EXCEPTIONS):
            stoichiometry = self._stoichiometry().to_database()

        # the prototype needs symmetry and spglib; leave it empty when unavailable
        prototype = None
        with suppress(*_TO_DATABASE_SUPPRESSED_EXCEPTIONS):
            prototype = self.prototype()

        return StructureModel(
            num_ions=num_atoms,
            dimensionality=dimensionality,
            ion_types=stoichiometry.ion_types,
            num_ion_types=stoichiometry.num_ion_types,
            num_ion_types_primitive=stoichiometry.num_ion_types_primitive,
            formula=stoichiometry.formula,
            compound=stoichiometry.compound,
            prototype=prototype,
            cell_volume=volume,
            cell_area_2d=cell_area_2d,
            cell_area_2d_span=cell_area_2d_span,
            lattice_vector_1=list(lattice[0]) if lattice[0] is not None else None,
            lattice_vector_2=list(lattice[1]) if lattice[1] is not None else None,
            lattice_vector_3=list(lattice[2]) if lattice[2] is not None else None,
            lattice_vector_1_length=lengths[0] if lengths is not None else None,
            lattice_vector_2_length=lengths[1] if lengths is not None else None,
            lattice_vector_3_length=lengths[2] if lengths is not None else None,
            angle_alpha=angles[0] if angles is not None else None,
            angle_beta=angles[1] if angles is not None else None,
            angle_gamma=angles[2] if angles is not None else None,
        )

    def _dimensionality(self) -> Union[int, np.ndarray]:
        """Heuristic check for dimensionality of system."""
        if not check.is_none(self._raw_structure.idipol):
            if self._raw_structure.idipol < 1:
                return 3
            elif self._raw_structure.idipol in [1, 2, 3]:
                return 2
            elif self._raw_structure.idipol == 4:
                return 0
        cell_ = self._cell()
        if bool(np.all(np.array(cell_.is_suspected_2d_system))):
            return 2
        return 3

    def _stoichiometry(self) -> StoichiometryHandler:
        return StoichiometryHandler.from_data(self._raw_structure.stoichiometry)

    def _cell(self) -> CellHandler:
        return CellHandler.from_data(self._raw_structure.cell, steps=self._steps)

    def _get_steps(self):
        return self._steps if self._is_trajectory else ()

    def _get_last_step(self):
        return self._last_step_in_slice if self._is_trajectory else ()

    @property
    def _last_step_in_slice(self):
        return self._selected_steps()[-1]

    def _selected_steps(self):
        return range(len(self._raw_structure.positions))[self._slice]

    def _step_string(self):
        if not self._is_trajectory:
            return ""  # a single structure has no steps to label
        if self._is_slice:
            # the printout shows the last step, so name it and the range it is from
            steps = self._selected_steps()
            first, last = steps[0] + 1, steps[-1] + 1
            return f" (step {last} of range {first}:{last})"
        elif self._steps == -1:
            return ""
        else:
            return f" (step {self._steps + 1})"

    def _create_repr(self, format_=None, ion_types=None, supercell=None):
        if format_ is None:
            format_ = _Format()
        step = self._get_last_step()
        factors = slicing.parse_supercell(supercell, dimension=3)
        stoichiometry = self._repeated_stoichiometry(factors)
        lattice_vectors = np.array(self._raw_structure.cell.lattice_vectors[step])
        lines = (
            format_.comment_line(stoichiometry, self._step_string(), ion_types),
            format_.scaling_factor(self._cell().scale()),
            format_.vectors_to_table(lattice_vectors * factors[:, np.newaxis]),
            format_.ion_list(stoichiometry, ion_types),
            format_.coordinate_system(),
            format_.vectors_to_table(
                _replicate_positions(self._raw_structure.positions[step], factors)
            ),
        )
        return "\n".join(lines)

    def _repeated_stoichiometry(self, factors) -> StoichiometryHandler:
        number_cells = int(np.prod(factors))
        stoichiometry = self._raw_structure.stoichiometry
        if number_cells == 1:
            return StoichiometryHandler.from_data(stoichiometry)
        return StoichiometryHandler.from_data(
            raw.Stoichiometry(
                number_ion_types=np.array(stoichiometry.number_ion_types)
                * number_cells,
                ion_types=stoichiometry.ion_types,
            )
        )

    def _cell_and_transformation(self, standard_form):
        if standard_form:
            cell_obj = ase.cell.Cell(self.lattice_vectors())
            cell_obj, transformation = cell_obj.standard_form()
            cell_string = f"""\
0.0 {self._format_number(cell_obj[0,0])} xlo xhi
0.0 {self._format_number(cell_obj[1,1])} ylo yhi
0.0 {self._format_number(cell_obj[2,2])} zlo zhi
{self._format_number((cell_obj[1,0], cell_obj[2,0], cell_obj[2,1]))} xy xz yz"""
        else:
            lattice_vectors = self.lattice_vectors()
            cell_string = f"""\
{self._format_number(lattice_vectors[0])} avec
{self._format_number(lattice_vectors[1])} bvec
{self._format_number(lattice_vectors[2])} cvec
0.0 0.0 0.0 abc origin"""
            transformation = np.eye(3)
        return cell_string, transformation

    def _position_lines(self, number_ion_types, transformation):
        positions = self.cartesian_positions() @ transformation.T
        ion_type_labels = [
            str(ion_type + 1)
            for ion_type, number in enumerate(number_ion_types)
            for _ in range(number)
        ]
        return "\n".join(
            f"{i + 1} {ion_type_labels[i]} {self._format_number(position)}"
            for i, position in enumerate(positions)
        )

    def _format_number(self, number):
        number = np.atleast_1d(number)
        return " ".join(f"{x:24.16E}" for x in number)

    @property
    def _is_trajectory(self):
        return self._raw_structure.positions.ndim == 3


def _replicate_positions(positions, factors):
    """Repeat the atoms of the cell, keeping the atoms of one species block together."""
    images = np.array(list(itertools.product(*(range(factor) for factor in factors))))
    positions = np.array(positions)[:, np.newaxis, :] + images
    return (positions / factors).reshape(-1, 3)


@dataclass
class _Format:
    begin_table: str = ""
    column_separator: str = " "
    row_separator: str = "\n"
    end_table: str = ""
    newline: str = ""

    def comment_line(self, stoichiometry, step_string, ion_types):
        return f"{stoichiometry.to_string(ion_types)}{step_string}{self.newline}"

    def scaling_factor(self, scale):
        return f"{self._element_to_string(scale)}{self.newline}".lstrip()

    def ion_list(self, stoichiometry, ion_types):
        return f"{stoichiometry.to_POSCAR(self.newline, ion_types)}{self.newline}"

    def coordinate_system(self):
        return f"Direct{self.newline}"

    def vectors_to_table(self, vectors):
        rows = (self._vector_to_row(vector) for vector in vectors)
        return f"{self.begin_table}{self.row_separator.join(rows)}{self.end_table}"

    def _vector_to_row(self, vector):
        elements = (self._element_to_string(element) for element in vector)
        return self.column_separator.join(elements)

    def _element_to_string(self, element):
        return f"{element:21.16f}"


@quantity("structure")
class Structure(view.Mixin):
    """The structure contains the unit cell and the position of all ions within.

    The crystal structure is the specific arrangement of ions in a three-dimensional
    repeating pattern. This spatial arrangement is characterized by the unit cell and
    the relative position of the ions. The unit cell is repeated periodically in three
    dimensions to form the crystal. The combination of unit cell and ion positions
    determines the symmetry of the crystal. This symmetry helps understanding the
    material properties because some symmetries do not allow for the presence of some
    properties, e.g., you cannot observe a ferroelectric :data:`~py4vasp.calculation.polarization`
    in a system with inversion symmetry. Therefore relaxing the crystal structure with
    VASP is an important first step in analyzing materials properties.

    When you run a relaxation or MD simulation, this class allows to access all
    individual steps of the trajectory. Typically, you would study the converged
    structure after an ionic relaxation or to visualize the changes of the structure
    along the simulation. Moreover, you could take snapshots along the trajectory
    and further process them by computing more properties.

    See Also
    --------
    calculation.neighbor_list :
        How far apart the atoms of this structure are, with the periodic images resolved
        for you.

    Examples
    --------
    Let us create some example data so that we can illustrate how to use this class.
    Of course you can also use your own VASP calculation data if you have it available.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()

    If you access the structure, the result will depend on the steps that you selected
    with the [] operator. Without selected steps the results from the final step will be
    used.

    >>> calculation.structure.number_steps()
    1

    To select the results for all steps, you don't specify the array boundaries.

    >>> calculation.structure[:].number_steps()
    12

    You can also select specific steps or a subset of steps as follows

    >>> calculation.structure[3].number_steps()
    1
    >>> calculation.structure[1:4].number_steps()
    3

    A single structure, e.g., read from a POSCAR file, has no other steps: ``[0]``,
    ``[-1]``, and ``[:]`` all select the structure itself, and any other step raises an
    error. Unlike for a trajectory, a range of steps then adds no axis for the steps,
    so the volume is a single number and the lattice vectors a 3x3 matrix.
    """

    A_to_nm = 0.1
    "Converting Å to nm used for mdtraj trajectories."

    def __init__(self, source, quantity_name="structure", steps=None):
        self._source = source
        self._quantity_name = quantity_name
        self._steps = steps

    @classmethod
    def from_data(cls, raw_structure) -> "Structure":
        return cls(source=DataSource(raw_structure))

    def __repr__(self):
        return f"{type(self).__name__}.from_path({self._path!r})"

    def _handler_factory(self, raw):
        return StructureHandler.from_data(raw, steps=self._steps)

    def _is_available(self, raw_data, selection=None, method=None) -> bool:
        # the symmetry-derived methods need the optional symmetry link that VASP
        # only writes for newer versions; all other methods need only the required
        # structural data.
        symmetry_methods = (
            "equivalent_atoms",
            "wyckoff_positions",
            "standardized_cell",
            "prototype",
        )
        enforce_optional = ("symmetry",) if method in symmetry_methods else ()
        return is_available_raw(
            self._quantity_name,
            raw_data,
            selection=selection,
            enforce_optional=enforce_optional,
        )

    def __getitem__(self, steps) -> "Structure":
        # the handler checks the steps against the source it reads; a single structure
        # behaves like a trajectory with one step
        new = copy.copy(self)
        new._steps = steps
        return new

    @classmethod
    def from_POSCAR(cls, poscar, *, elements=None):
        """Generate a structure from string in POSCAR format.

        The POSCAR format is the standard format to represent crystal structures in
        VASP. This method allows to create a structure from a POSCAR string. It does not
        open a file, so if you have one, pass the text it contains.
        To read more about the POSCAR format, please refer to the `VASP manual <https://vasp.at/wiki/POSCAR>`_.

        Parameters
        ----------
        poscar : str
            The content of a POSCAR file and not the name of the file.
        elements : list[str]
            Name of the elements in the order they appear in the POSCAR file. If the
            elements are specified in the POSCAR file, this argument is optional and
            if set it will overwrite the choice in the POSCAR file. Old POSCAR files
            do not specify the name of the elements; in that case this argument is
            required.

        Returns
        -------
        Structure
            The structure described by the POSCAR.

        Examples
        --------
        We can create a GaAs structure from a POSCAR string as follows

        >>> import py4vasp
        >>> poscar = '''\\
        ... GaAs
        ... 5.65325
        ... 0.0 0.5 0.5
        ... 0.5 0.0 0.5
        ... 0.5 0.5 0.0
        ... 1 1
        ... fractional
        ... 0.0 0.0 0.0
        ... 0.25 0.25 0.25'''
        >>> structure = py4vasp.calculation.structure.from_POSCAR(poscar, elements=['Ga', 'As'])
        >>> print(structure.to_POSCAR())
        GaAs
        5.6532...
        0.0... 0.5... 0.5...
        0.5... 0.0... 0.5...
        0.5... 0.5... 0.0...
        Ga As
        1 1
        Direct
        0.00... 0.00... 0.00...
        0.25... 0.25... 0.25...

        If the structure is in a file, read the text of the file first. Here, we write
        the file ourselves so that you can follow along.

        >>> import pathlib, tempfile
        >>> file = pathlib.Path(tempfile.mkdtemp()) / "POSCAR"
        >>> _ = file.write_text(structure.to_POSCAR())
        >>> structure = py4vasp.calculation.structure.from_POSCAR(file.read_text())
        >>> structure.read()["elements"]
        ['Ga', 'As']
        """
        _raise_error_if_filename(poscar)
        poscar = _replace_or_set_elements(str(poscar), elements)
        poscar = parse.POSCAR(poscar)
        return cls.from_data(poscar.structure)

    @classmethod
    def from_ase(cls, structure):
        """Generate a structure from the ase Atoms class."""
        structure = raw.Structure(
            stoichiometry=_stoichiometry.raw_stoichiometry_from_ase(structure),
            cell=_cell_from_ase(structure),
            positions=structure.get_scaled_positions()[np.newaxis],
        )
        return cls.from_data(structure)

    def print(self, selection: str | None = None) -> None:
        """Print a string representation of this quantity.

        Parameters
        ----------
        selection : str | None
            Select which source of the quantity is printed. If you select multiple
            sources, py4vasp prints one block per source.
        """
        print(self.__str__(selection))

    def selections(self) -> dict:
        """Returns possible alternatives for this particular quantity VASP can produce.

        The returned dictionary contains a single item with the name of the quantity
        mapping to all possible selections. Each of these selections may be passed to
        the other methods of this quantity to choose which output of VASP is used.
        Not every calculation contains every source; use :py:meth:`is_available` to
        check which ones this calculation contains.

        Returns
        -------
        dict
            The key indicates this quantity and the value lists the possible choices
            for the selection argument of its other methods.
        """
        from py4vasp._raw import definition as raw_module

        return {self._quantity_name: list(raw_module.selections(self._quantity_name))}

    def __str__(self, selection: str | None = None) -> str:
        "Generate a string representing the final structure usable as a POSCAR file."
        return merge_strings(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self) if not cycle else "...")

    def _repr_html_(self):
        return merge_strings(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            StructureHandler._repr_html_,
        )

    def read(
        self, ion_types: _IonTypes | None = None, selection: str | None = None
    ) -> dict:
        """Read the structural information into a dictionary.

        The returned dictionary contains the following keys:
        - 'lattice_vectors': The lattice vectors of the unit cell.
        - 'positions': The positions of the atoms in the unit cell.
        - 'elements': The chemical elements of the atoms in the unit cell.
        - 'names': The names of the atoms in the unit cell.

        Note that 'elements' and 'names' have the same length as the number of atoms in
        the unit cell.

        Parameters
        ----------
        ion_types : ArrayLike | None
            Overwrite the names of the ion types present in the raw data, one name per
            type (not per atom) in the order the structure lists its types. Any other
            number of names raises an error. You can use this to replace elements,
            e.g. by chemically similar ones, without modifying the underlying raw data.

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        dict
            Contains the unit cell of the crystal, as well as the position of
            all the atoms in units of the lattice vectors and the elements of
            the atoms for all selected steps.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `read` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> calculation.structure.read()
        {'lattice_vectors': array([[...]]), 'positions': array([[...]]),
            'elements': [...], 'names': [...]}

        To select the results for all steps, you don't specify the array boundaries.
        Notice that in this case the lattice vectors and positions contain an additional
        dimension for the different steps.

        >>> calculation.structure[:].read()
        {'lattice_vectors': array([[[...]]]), 'positions': array([[[...]]]),
            'elements': [...], 'names': [...]}

        You can also select specific steps or a subset of steps as follows

        >>> calculation.structure[1].read()
        {'lattice_vectors': array([[...]]), 'positions': array([[...]]),
            'elements': [...], 'names': [...]}
        >>> calculation.structure[0:2].read()
        {'lattice_vectors': array([[[...]]]), 'positions': array([[[...]]]),
            'elements': [...], 'names': [...]}
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.to_dict,
            ion_types,
        )

    def to_dict(
        self, ion_types: _IonTypes | None = None, selection: str | None = None
    ) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(ion_types=ion_types, selection=selection)

    def to_view(
        self,
        supercell: slicing.Supercell | None = None,
        ion_types: _IonTypes | None = None,
        selection: str | None = None,
    ) -> view.View:
        """Generate a 3d representation of the structure(s).

        This method uses the `View` class to create a 3d visualization of the atomic
        structure(s) in the unit cell.

        Parameters
        ----------
        supercell : int | ArrayLike | None
            If present the structure is replicated the specified number of times
            along each direction: one integer for all three lattice vectors or three
            integers, one for each.
        ion_types : ArrayLike | None
            Overwrite the names of the ion types present in the raw data, one name per
            type (not per atom) in the order the structure lists its types. Any other
            number of names raises an error. You can use this to replace elements,
            e.g. by chemically similar ones, without modifying the underlying raw data.

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        View
            Visualize the structure(s) as a 3d figure.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `to_view` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> calculation.structure.to_view()
        View(elements=array([[...]], dtype=...), lattice_vectors=array([[[...]]]),
            positions=array([[[...]]]), ...)

        To select the results for all steps, you don't specify the array boundaries.
        Notice that in this case the lattice vectors and positions contain an additional
        dimension for the different steps.

        >>> calculation.structure[:].to_view()
        View(elements=array([[...], ..., [...]], dtype=...), lattice_vectors=array([[[...]], ..., [[...]]]),
            positions=array([[[...]], ..., [[...]]]), ...)

        You can also select specific steps or a subset of steps as follows

        >>> calculation.structure[1].to_view()
        View(elements=array([[...]], dtype=...), lattice_vectors=array([[[...]]]),
            positions=array([[[...]]]), ...)
        >>> calculation.structure[0:2].to_view()
        View(elements=array([[...], [...]], dtype=...), lattice_vectors=array([[[...]], [[...]]]),
            positions=array([[[...]], [[...]]]), ...)

        You may also replicate the structure by specifying a supercell.

        >>> calculation.structure.to_view(supercell=2)
        View(..., supercell=array([2, 2, 2]), ...)

        The supercell size can also be different for the different directions.

        >>> calculation.structure.to_view(supercell=[2,3,1])
        View(..., supercell=array([2, 3, 1]), ...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.to_view,
            supercell,
            ion_types,
        )

    def to_ase(self, supercell=None, ion_types=None, selection: str | None = None):
        """Convert the structure to an ASE Atoms object.

        ASE (the Atomic Simulation Environment) is a popular Python package for atomistic
        simulations. This method converts the VASP structure to an ASE Atoms object,
        which can be used for further analysis and visualization.

        Parameters
        ----------
        supercell : int or np.ndarray
            If present the structure is replicated the specified number of times
            along each direction.
        ion_types : Sequence
            Overwrite the names of the ion types present in the raw data, one name per
            type (not per atom) in the order the structure lists its types. Any other
            number of names raises an error. You can use this to replace elements,
            e.g. by chemically similar ones, without modifying the underlying raw data.

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        Atoms
            Structural information for ASE package. Read more about ASE `here <https://ase-lib.org>`_.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `to_ase` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> calculation.structure.to_ase()
        Atoms(symbols='...', pbc=True, cell=[[...]])

        You can also select specific steps as follows

        >>> calculation.structure[1].to_ase()
        Atoms(symbols='...', pbc=True, cell=[[...]])

        Notice that converting multiple steps to ASE trajectories is not implemented.

        You may also replicate the structure by specifying a supercell. If you compare
        the cell size with the previous example, you will see that it is doubled in all
        directions.

        >>> calculation.structure.to_ase(supercell=2)
        Atoms(symbols='...', pbc=True, cell=[[...]])

        The supercell size can also be different for the different directions. The three
        lattice vectors will be scaled accordingly.

        >>> calculation.structure.to_ase(supercell=[2,3,1])
        Atoms(symbols='...', pbc=True, cell=[[...]])
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.to_ase,
            supercell,
            ion_types,
        )

    def to_mdtraj(self, ion_types=None, selection: str | None = None):
        """Convert the trajectory to mdtraj.Trajectory

        mdtraj is a popular Python package to analyze molecular dynamics trajectories.
        This method converts the VASP structure trajectory to an mdtraj.Trajectory
        object, which can be used for further analysis and visualization.

        Parameters
        ----------
        ion_types : Sequence
            Overwrite the names of the ion types present in the raw data, one name per
            type (not per atom) in the order the structure lists its types. Any other
            number of names raises an error. You can use this to replace elements,
            e.g. by chemically similar ones, without modifying the underlying raw data.

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        mdtraj.Trajectory
            The mdtraj package offers many functionalities to analyze a MD
            trajectory. By converting the VASP data to their format, we facilitate
            using all functions of that package.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        To convert the whole trajectory (all steps), you don't specify the array boundaries.

        >>> calculation.structure[:].to_mdtraj()
        <mdtraj.Trajectory with ... frames, ... atoms, ...>

        You can also select a subset of steps as follows

        >>> calculation.structure[0:2].to_mdtraj()
        <mdtraj.Trajectory with 2 frames, ... atoms, ...>

        You cannot convert a single structure to mdtraj.Trajectory.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.to_mdtraj,
            ion_types,
        )

    def to_POSCAR(
        self, ion_types=None, selection: str | None = None, *, supercell=None
    ):
        """Convert the structure(s) to a POSCAR format.

        Use this method to generate a string in POSCAR format representing the
        structure(s). You can use this string to write a POSCAR file for VASP. This
        can be useful if you want to use the relaxed structure from a VASP calculation
        or a snapshot from an MD simulation as input for a new VASP calculation.

        Parameters
        ----------
        ion_types : Sequence
            Overwrite the names of the ion types present in the raw data, one name per
            type (not per atom) in the order the structure lists its types. Any other
            number of names raises an error. You can use this to replace elements,
            e.g. by chemically similar ones, without modifying the underlying raw data.
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.
        supercell : int or array_like of 3 int
            If present the structure is replicated the specified number of times along
            each direction. Use this to set up a calculation that needs a larger cell
            than the one VASP ran, such as the finite differences from which the force
            constants are obtained. Only supercells along the lattice vectors are
            supported, so a general 3x3 supercell matrix is not accepted.

        Returns
        -------
        str
            Returns the POSCAR of the selected steps.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `to_POSCAR` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> poscar = calculation.structure.to_POSCAR()
        >>> assert poscar == str(calculation.structure)

        You can also select specific steps as follows

        >>> poscar = calculation.structure[1].to_POSCAR()
        >>> assert poscar == str(calculation.structure[1])

        Replicate the cell to obtain the POSCAR of a supercell. Pass a single number
        to scale all three directions or one number per direction

        >>> poscar = calculation.structure.to_POSCAR(supercell=2)
        >>> poscar.splitlines()[6]
        '16 8 32'
        >>> calculation.structure.to_POSCAR(supercell=(2, 2, 1)).splitlines()[6]
        '8 4 16'

        Replace the elements to set up a calculation for a similar material. The example
        contains Sr, Ti, and O, so pass three names in this order. Only the names change,
        so relax the structure afterwards to adapt the cell to the new elements

        >>> substituted = calculation.structure.to_POSCAR(ion_types=["Ba", "Zr", "S"])
        >>> print("\\n".join(substituted.splitlines()[5:7]))
        Ba Zr S
        2 1 4

        The result is a string, so write it where VASP expects the file. Here, that is
        the directory of the example data

        >>> from py4vasp import control
        >>> _ = control.POSCAR.from_string(poscar, path=calculation.path())
        >>> print("The POSCAR is in", calculation.path())
        The POSCAR is in ...

        Notice that converting multiple steps to POSCAR format is not implemented.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.to_POSCAR,
            ion_types,
            # keyword, because the handler takes the supercell keyword-only so that a
            # number cannot land in ion_types by accident
            supercell=supercell,
        )

    def to_lammps(self, standard_form=True, selection: str | None = None):
        """Convert the structure to LAMMPS format.

        LAMMPS is a popular molecular dynamics simulation software. This method
        converts the structure to a string in LAMMPS format, which can be used as
        input for LAMMPS simulations.

        Parameters
        ----------
        standard_form : bool
            Determines whether the structure is standardize, i.e., the lattice vectors
            are a triagonal matrix.

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        str
            Returns a string describing the structure for LAMMPS

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `to_lammps` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> print(calculation.structure.to_lammps())
        Configuration 1: system "..."
        ... atoms
        ... atom types
        ... xlo xhi
        ... ylo yhi
        ... zlo zhi
        ... xy xz yz
        Atoms # atomic
        1 1 ...

        You can also select specific steps as follows

        >>> print(calculation.structure[1].to_lammps())
        Configuration 1: system "..."
        ... atoms
        ... atom types
        ... xlo xhi
        ... ylo yhi
        ... zlo zhi
        ... xy xz yz
        Atoms # atomic
        1 1 ...

        Notice that converting multiple steps to LAMMPS format is not implemented.

        LAMMPS requires either a standard form of the unit cell or the transformation
        from the original cell to the standard form. By default, the standard form is
        used. You can disable this behavior as follows

        >>> print(calculation.structure.to_lammps(standard_form=False))
        Configuration 1: system "..."
        ... atoms
        ... atom types
        ... avec
        ... bvec
        ... cvec
        ... abc origin
        Atoms # atomic
        1 1 ...

        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.to_lammps,
            standard_form,
        )

    def lattice_vectors(self, selection: str | None = None):
        """Return the lattice vectors spanning the unit cell

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        np.ndarray
            Lattice vectors of the unit cell in Å.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `lattice_vectors` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> calculation.structure.lattice_vectors()
        array([[...], [...], [...]])

        To select the results for all steps, you don't specify the array boundaries.

        >>> calculation.structure[:].lattice_vectors()
        array([[[...]], [[...]], [[...]], [[...]]])
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.lattice_vectors,
        )

    def positions(self, selection: str | None = None):
        """Return the direct coordinates of all ions in the unit cell.

        Direct or fractional coordinates measure the position of the ions in terms of
        the lattice vectors. Hence they are dimensionless quantities.

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        np.ndarray
            Positions of all ions in terms of the lattice vectors.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `positions` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> calculation.structure.positions()
        array([[...]])

        To select the results for all steps, you don't specify the array boundaries.

        >>> calculation.structure[:].positions()
        array([[[...]]])
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.positions,
        )

    def cartesian_positions(self, selection: str | None = None):
        """Convert the positions from direct coordinates to cartesian ones.

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        np.ndarray
            Position of all atoms in cartesian coordinates in Å.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `cartesian_positions` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> calculation.structure.cartesian_positions()
        array([[...]])

        To select the results for all steps, you don't specify the array boundaries.

        >>> calculation.structure[:].cartesian_positions()
        array([[[...]]])
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.cartesian_positions,
        )

    def volume(self, selection: str | None = None):
        """Return the volume of the unit cell for the selected steps.

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        float or np.ndarray
            The volume(s) of the selected step(s) in Å³.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this method.
        You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        If you use the `volume` method, the result will depend on the steps that you
        selected with the [] operator. Without selected steps the results from the final
        step will be used.

        >>> calculation.structure.volume()
        np.float...

        To select the results for all steps, you don't specify the array boundaries.

        >>> calculation.structure[:].volume()
        array([...])
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.volume,
        )

    def number_atoms(self, selection: str | None = None):
        """Return the total number of atoms in the structure.

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.number_atoms,
        )

    def number_steps(self, selection: str | None = None) -> int:
        """Return the number of structures in the trajectory.

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.number_steps,
        )

    def equivalent_atoms(self, selection: str | None = None):
        """Group the atoms into orbits of the symmetry operations VASP determined.

        Atoms that some symmetry operation maps onto each other are equivalent and
        share an orbit index. This uses the symmetry VASP recognized for the crystal,
        so any symmetry lowering (e.g. from magnetic order) is reflected here. It
        requires the structure to carry symmetry information (VASP 6.6 or later).

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        np.ndarray
            The orbit index of every atom. Atoms with the same index are equivalent
            under the symmetry operations.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="perovskite")

        In cubic perovskite SrTiO3 the strontium and titanium atoms each sit on their
        own site while the three oxygen atoms are equivalent.

        >>> calculation.structure.equivalent_atoms()
        array([0, 1, 2, 2, 2]...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.equivalent_atoms,
        )

    def wyckoff_positions(self, selection: str | None = None):
        """Determine the Wyckoff positions of the atoms in the crystal.

        The atoms are classified into Wyckoff positions using the symmetry VASP
        recognized for the crystal. Each atom is labeled by its orbit before the
        classification, so the assignment reflects VASP's symmetry rather than the
        possibly higher symmetry the geometry alone would suggest. This requires the
        structure to carry symmetry information (VASP 6.6 or later) and the spglib
        package to be installed.

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        Wyckoff
            The Wyckoff letter and the site-symmetry symbol of every atom.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="perovskite")

        In cubic perovskite SrTiO3 strontium occupies the Wyckoff position a,
        titanium the position b, and the three oxygen atoms the position c.

        >>> calculation.structure.wyckoff_positions()
        Wyckoff(letters=['a', 'b', 'c', 'c', 'c'], site_symmetries=['m-3m', 'm-3m', '4/mm.m', '4/mm.m', '4/mm.m'])
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.wyckoff_positions,
        )

    def standardized_cell(self, selection: str | None = None):
        """Determine the standardized conventional cell of the crystal.

        spglib maps the crystal onto a standardized conventional cell. The atoms are
        labeled by their orbit under VASP's operations first, so the standardization
        respects the symmetry VASP recognized. This requires the structure to carry
        symmetry information (VASP 6.6 or later) and the spglib package.

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        StandardizedCell
            The lattice vectors, direct coordinates, and elements of the atoms in the
            standardized conventional cell.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="perovskite")

        For cubic perovskite SrTiO3 the conventional cell coincides with the primitive
        cell, so it contains one strontium, one titanium, and three oxygen atoms.

        >>> cell = calculation.structure.standardized_cell()
        >>> cell.elements
        ['Sr', 'Ti', 'O', 'O', 'O']
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.standardized_cell,
        )

    def symmetrize(
        self, to_primitive=False, symprec=_SYMPREC, selection: str | None = None
    ):
        """Symmetrize the structure and return it as a new :class:`Structure`.

        spglib derives the symmetry from the bare geometry, so this works for any
        single structure, including one read from a POSCAR file that carries no
        symmetry information. Reading the returned structure yields the same result
        you would obtain from a VASP calculation on the symmetrized structure.

        Parameters
        ----------
        to_primitive : bool
            If False (default) the input cell and the number of atoms are kept and
            only the atoms are snapped onto their exact high-symmetry positions. If
            True the cell is reduced to its idealized primitive form, which may
            change the number of atoms.
        symprec : float
            Distance tolerance (in Å) spglib uses to detect the symmetry. Increase
            it to symmetrize structures that deviate more strongly from the ideal
            positions.

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        Structure
            A new structure with the atoms on their high-symmetry positions.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="perovskite")

        Symmetrizing the cubic perovskite and reducing it to the primitive cell
        leaves the five atoms of the SrTiO3 formula unit.

        >>> symmetrized = calculation.structure.symmetrize(to_primitive=True)
        >>> symmetrized.read()["elements"]
        ['Sr', 'Ti', 'O', 'O', 'O']
        """
        raw_structure = merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.symmetrize,
            to_primitive,
            symprec,
        )
        return Structure.from_data(raw_structure)

    def generate_kpath(
        self,
        number_points=40,
        time_reversal=True,
        symprec=_SYMPREC,
        selection: str | None = None,
    ):
        r"""Generate a KPOINTS file for a band structure along the recommended path.

        seekpath determines the high-symmetry path of the crystal following the
        convention of Hinuma et al. The path is written in VASP's line mode with the
        label of every special point *behind* its coordinates, so that VASP reads the
        labels and py4vasp puts them on the axis of the band structure. Note that many
        other tools hide the labels behind a comment character, which makes VASP ignore
        them. The symmetry is derived from the bare geometry, so this works for any
        single structure including one read from a POSCAR file. This requires the
        seekpath and the spglib package.

        The k points refer to the reciprocal lattice vectors of the cell of this
        structure, even when that is not the standardized primitive cell seekpath uses
        internally. If the cell contains more than one primitive cell, the band
        structure is folded; the comment line of the file reports how many primitive
        cells the cell contains. For a supercell of the conventional cell, the path is
        meaningless and py4vasp raises an error.

        Parameters
        ----------
        number_points : int
            Number of k points VASP generates along every line of the path.
        time_reversal : bool
            If True (default) the band structure at k and -k agrees. Set it to False
            for a magnetic system without inversion symmetry; then the path also
            covers the primed images of the special points.
        symprec : float
            Distance in Å within which spglib considers two atoms symmetry
            equivalent. The default is tighter than a POSCAR written with four
            decimals, so a cell that is only approximately symmetric may come out
            with a lower space group than it should -- and then the k points follow
            from the wrong symmetry. The space group is stated in the first line of
            the generated file; if it is not the one you expect, write more digits or
            raise this tolerance (1e-3 is a common choice).

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        str
            The content of a KPOINTS file describing the path. py4vasp does not write
            the file; store the string as KPOINTS or KPOINTS_OPT yourself.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this
        method. You can also use your own VASP calculation data if you have it
        available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="perovskite")

        For cubic perovskite the recommended path connects Γ, X, M, and R. The label
        of a special point is the fourth field of its line, which is where VASP expects
        it.

        >>> kpoints = calculation.structure.generate_kpath(number_points=20)
        >>> print("\n".join(kpoints.splitlines()[:6]))
        k points along high symmetry lines: Pm-3m (cP2), 1 primitive cell per unit cell
        20
        line mode
        reciprocal
          0.00000000   0.00000000   0.00000000  Γ
          0.00000000   0.50000000   0.00000000  X

        Writing the file is up to you. The labels are not ASCII, so store the file
        as UTF-8 -- VASP reads the labels back unchanged. Here, it is written to the
        directory of the example data.

        >>> filename = calculation.path() / "KPOINTS_OPT"
        >>> _ = filename.write_text(kpoints, encoding="utf-8")
        >>> print("The k-point path is written to", filename)
        The k-point path is written to ...KPOINTS_OPT
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.generate_kpath,
            number_points,
            time_reversal,
            symprec,
        )

    def generate_kmesh(
        self,
        kspacing=None,
        divisions=None,
        shift=None,
        symprec=_SYMPREC,
        selection: str | None = None,
    ):
        """Generate a KPOINTS file with a mesh adapted to the symmetry of the crystal.

        The mesh subdivides the reciprocal lattice vectors of the *conventional* cell,
        so it retains the full symmetry of the lattice even when the calculation runs
        in the primitive cell. A regular grid of the primitive cell would break that
        symmetry, so VASP could not reduce the k points as far. py4vasp writes the
        mesh as the three basis vectors VASP generates it from, expressed in the
        reciprocal basis of the cell of this structure. The symmetry is derived from
        the bare geometry, so this works for any single structure including one read
        from a POSCAR file. This requires the spglib package.

        Parameters
        ----------
        kspacing : float
            Density of the mesh in Å⁻¹, following the convention of VASP's KSPACING
            tag: the number of divisions along direction i is 2π|b_i| / kspacing
            rounded to the nearest integer, and at least one. Because that rounds
            down as readily as up, the resulting distance between k points may exceed
            *kspacing* somewhat. Specify either this or the *divisions*.
        divisions : Sequence[int]
            The number of k points along the three directions of the conventional
            cell, which is *not* necessarily the cell of this structure -- use
            :meth:`conventional_lattice_vectors` to see which axis is which. Specify
            either this or the *kspacing*.
        shift : array-like
            Shift of the mesh as fractions of its basis vectors. By default the mesh
            contains the Γ point.
        symprec : float
            Distance in Å within which spglib considers two atoms symmetry
            equivalent. The default is tighter than a POSCAR written with four
            decimals, so a cell that is only approximately symmetric may come out
            with a lower space group than it should -- and then the k points follow
            from the wrong symmetry. The space group is stated in the first line of
            the generated file; if it is not the one you expect, write more digits or
            raise this tolerance (1e-3 is a common choice).

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        str
            The content of a KPOINTS file describing the mesh. py4vasp does not write
            the file; store the string as KPOINTS yourself.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this
        method. You can also use your own VASP calculation data if you have it
        available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="perovskite")

        The cubic perovskite has a lattice constant of 4 Å, so a spacing of 0.3 Å⁻¹
        amounts to five divisions along every direction.

        >>> print(calculation.structure.generate_kmesh(kspacing=0.3))
        k mesh of the conventional cell: divisions 5 5 5, kspacing 0.3
        0
        Reduced
          0.20000000   0.00000000   0.00000000
          0.00000000   0.20000000   0.00000000
          0.00000000   0.00000000   0.20000000
          0.00000000   0.00000000   0.00000000

        Alternatively, you set the number of divisions yourself

        >>> kpoints = calculation.structure.generate_kmesh(divisions=[6, 6, 6])
        >>> print(kpoints.splitlines()[0])
        k mesh of the conventional cell: divisions 6 6 6
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.generate_kmesh,
            kspacing,
            divisions,
            shift,
            symprec,
        )

    def conventional_lattice_vectors(
        self, symprec=_SYMPREC, selection: str | None = None
    ):
        """Determine the lattice vectors of the standardized conventional cell.

        Every crystal has a conventional cell that carries the full symmetry of its
        lattice. py4vasp derives it with spglib from the bare geometry, so this works
        for any single structure including one read from a POSCAR file -- unlike
        :meth:`standardized_cell`, which reports the cell VASP's own symmetry implies
        and therefore requires a calculation. Only the lattice vectors are returned;
        the atoms are not mapped onto the conventional cell.

        This is the cell that :meth:`generate_kmesh` subdivides, so use it to find out
        which direction a particular number of divisions belongs to. For a slab, the
        vector of length ~20 Å is the vacuum, and it usually wants a single k point.

        Parameters
        ----------
        symprec : float
            Distance in Å within which spglib considers two atoms symmetry
            equivalent. The default is tighter than a POSCAR written with four
            decimals, so a cell that is only approximately symmetric may come out
            with a lower space group than it should -- and then the k points follow
            from the wrong symmetry. The space group is stated in the first line of
            the generated file; if it is not the one you expect, write more digits or
            raise this tolerance (1e-3 is a common choice).

        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        np.ndarray
            The three lattice vectors of the conventional cell as rows, in Å.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this
        method. You can also use your own VASP calculation data if you have it
        available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="perovskite")

        For cubic perovskite the conventional cell is the cell of the calculation

        >>> calculation.structure.conventional_lattice_vectors()
        array([[4., 0., 0.],
               [0., 4., 0.],
               [0., 0., 4.]])
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.conventional_lattice_vectors,
            symprec,
        )

    def prototype(self, selection: str | None = None):
        """Determine the AFLOW prototype label of the crystal.

        The prototype label is a compact fingerprint of the structure type combining
        the reduced stoichiometry, the Pearson symbol, the space group number, and the
        Wyckoff positions occupied by each species, e.g. ``ABC3_cP5_221_a_b_c`` for
        cubic perovskite. It is derived from the symmetry VASP recognized, so any
        symmetry lowering is reflected. This requires the structure to carry symmetry
        information (VASP 6.6 or later) and the spglib package.

        The Wyckoff letters follow spglib's standard setting. For space groups whose
        affine normalizer permutes Wyckoff letters, the label may use an equivalent
        letter choice rather than the AFLOW-canonical one (e.g. zinc blende comes out
        as ``AB_cF8_216_a_d`` instead of ``a_c``).

        Parameters
        ----------
        selection : str | None
            Select the source of the structure, e.g. ``"final"`` for the structure at
            the end of the run. :py:meth:`selections` lists all sources and
            :py:meth:`is_available` the ones this calculation contains.

        Returns
        -------
        str
            The AFLOW prototype label of the crystal.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="perovskite")

        Cubic perovskite SrTiO3 has one strontium (Wyckoff a), one titanium (b), and
        three oxygen atoms (c) in a primitive cubic cell of five atoms.

        >>> calculation.structure.prototype()
        'ABC3_cP5_221_a_b_c'
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            StructureHandler.prototype,
        )

    def _to_database(self) -> dict:
        """Return ``{"structure": {selection: StructureModel}}`` for the database.

        Uses a custom merge instead of the generic :func:`merge_to_database`: the
        final structure is always stored, the initial structure (first ionic step
        of the ``default`` trajectory) only when it differs from the final one, and
        any additional source only when it differs from both.
        """
        models = _collect_structure_database(self._source, self._quantity_name)
        return {"structure": models} if models else {}

    def _number_steps(self, source: str) -> int:
        "How many steps the given source holds; data without steps holds one."
        return merge_default(
            self._source,
            self._quantity_name,
            source,
            lambda raw: raw,
            lambda raw: count_steps(raw.positions, 2),
        )


def _collect_structure_database(source, quantity_name):
    """Build ``{selection: StructureModel}`` from the available structure sources.

    The ``final`` source (or, when absent, the last step of the ``default``
    trajectory) provides the final structure, which is always included. The first
    ionic step of the ``default`` trajectory provides the initial structure, kept
    only when it differs from the final one. Every other source is kept only when
    it differs from both.
    """
    entries = _read_structure_entries(source, quantity_name)
    return _assemble_structure_models(entries)


def _read_structure_entries(source, quantity_name):
    """Materialize ``{source: {step: (model, geometry)}}`` for every schema source.

    The reads happen while the source's access context is open (raw data holds
    lazy references that become invalid once the file is closed) and the arrays
    are copied so they survive after the context exits. The ``default`` trajectory
    is read at both its first (``0``) and last (``-1``) step; every other source
    only at its final step (``-1``).
    """
    wrapped = SuppressErrorsSourceWrapper(source)
    entries = {}
    for name in _schema_unique_selections(quantity_name.lstrip("_")):
        selection = None if name == "default" else name
        steps = (-1, 0) if name == "default" else (-1,)
        with wrapped.access(quantity_name, selection=selection) as raw_structure:
            if raw_structure is None:
                continue
            per_step = {}
            for step in steps:
                entry = _build_structure_entry(raw_structure, step)
                if entry is not None:
                    per_step[step] = entry
            if per_step:
                entries[name] = per_step
    return entries


def _build_structure_entry(raw_structure, step):
    """Return ``(StructureModel, (lattice, positions))`` for a single step, or None."""
    with suppress(*_TO_DATABASE_SUPPRESSED_EXCEPTIONS):
        handler = StructureHandler.from_data(raw_structure, steps=step)
        geometry = (np.array(handler.lattice_vectors()), np.array(handler.positions()))
        model = StructureHandler.from_data(raw_structure).to_database(steps=step)
        if not _result_has_data(model):
            return None
        return model, geometry
    return None


def _assemble_structure_models(entries):
    """Apply the final/initial/other rules to the collected per-source entries."""
    models, geometries = {}, {}
    final = entries.get("final", {}).get(-1) or entries.get("default", {}).get(-1)
    if final is not None:
        models["final"], geometries["final"] = final
    initial = entries.get("default", {}).get(0)
    if initial is not None and not _duplicate_geometry(initial[1], geometries):
        models["initial"], geometries["initial"] = initial
    for name, per_step in entries.items():
        if name in ("default", "final") or -1 not in per_step:
            continue
        model, geometry = per_step[-1]
        if _duplicate_geometry(geometry, geometries):
            continue
        models[name], geometries[name] = model, geometry
    return models


def _duplicate_geometry(geometry, geometries):
    """Whether *geometry* matches any already-collected geometry."""
    return any(_same_geometry(geometry, other) for other in geometries.values())


def _same_geometry(first, second):
    """Two geometries are equal when both lattice vectors and positions match."""
    return all(
        np.shape(a) == np.shape(b) and np.allclose(a, b) for a, b in zip(first, second)
    )


def _cell_from_ase(structure):
    lattice_vectors = np.array([structure.get_cell()])
    return raw.Cell(lattice_vectors, scale=raw.VaspData(1.0))


def _species_numbers(elements):
    """Map each atom's element to a consecutive integer species number for spglib."""
    number_of_element = {
        element: number for number, element in enumerate(dict.fromkeys(elements))
    }
    numbers = [number_of_element[element] for element in elements]
    element_of_number = {
        number: element for element, number in number_of_element.items()
    }
    return numbers, element_of_number


def _group_by_species(positions, numbers, element_of_number):
    """Group atoms of the same species contiguously, keeping the input species order."""
    order = np.argsort(numbers, kind="stable")
    positions = np.array(positions)[order]
    elements = [element_of_number[int(numbers[index])] for index in order]
    return positions, elements


def _symmetrize_in_cell(lattice, positions, numbers, symprec):
    """Snap the atoms onto their high-symmetry positions keeping the cell.

    spglib only idealizes the positions in its standardized setting. Following
    ``ase.spacegroup.symmetrize``, the idealized standard positions are rotated
    back into the input orientation and mapped onto the original atoms via the
    primitive-cell correspondence. This preserves the input number of atoms and
    their ordering while idealizing the cell to be exactly consistent with the
    detected symmetry.
    """
    cell = (lattice, positions, numbers)
    dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
    primitive_lattice = spglib.find_primitive(cell, symprec=symprec)[0]
    rotation = dataset.std_rotation_matrix
    ideal_cartesian = dataset.std_positions @ (dataset.std_lattice @ rotation)
    cartesian = positions @ lattice
    atom_to_primitive = list(dataset.mapping_to_primitive)
    ideal_to_primitive = list(dataset.std_mapping_to_primitive)
    reference = ideal_cartesian[ideal_to_primitive.index(0)]
    aligned = ideal_cartesian + (cartesian[atom_to_primitive.index(0)] - reference)
    primitive = primitive_lattice @ rotation
    inverse_primitive = np.linalg.inv(primitive)
    symmetrized = np.zeros_like(cartesian)
    for atom, primitive_index in enumerate(atom_to_primitive):
        ideal = aligned[ideal_to_primitive.index(primitive_index)]
        shift = np.rint((ideal - cartesian[atom]) @ inverse_primitive)
        symmetrized[atom] = ideal - shift @ primitive
    new_lattice = dataset.transformation_matrix.T @ dataset.std_lattice @ rotation
    new_positions = np.remainder(symmetrized @ np.linalg.inv(new_lattice), 1)
    return new_lattice, new_positions


def raw_structure_from_parts(lattice_vectors, positions, elements):
    """Assemble a single-frame raw.Structure from lattice, positions, and elements.

    Every array is copied, so the result does not reference the HDF5 file a quantity
    was read from and remains valid after py4vasp closed that file.
    """
    return raw.Structure(
        stoichiometry=_stoichiometry.raw_stoichiometry_from_elements(elements),
        cell=raw.Cell(np.array(lattice_vectors), scale=raw.VaspData(1.0)),
        positions=np.array(positions),
    )


def _stoichiometry_prefix(elements):
    """Build the stoichiometry part of the prototype label, e.g. ``ABC3`` for SrTiO3."""
    order = list(dict.fromkeys(elements))
    counts = [elements.count(element) for element in order]
    divisor = reduce(math.gcd, counts)
    return "".join(
        chr(ord("A") + index) + ("" if count // divisor == 1 else str(count // divisor))
        for index, count in enumerate(counts)
    )


def _wyckoff_sequence(elements, orbits, letters):
    """Build the Wyckoff part of the prototype label, one group per species.

    Each species contributes its occupied Wyckoff letters (one per orbit), sorted and
    prefixed with the count when a letter is occupied by more than one orbit. Groups
    for the different species are separated by an underscore, e.g. ``a_b_c``.
    """
    parts = []
    for species in dict.fromkeys(elements):
        letter_of_orbit = {
            int(orbit): letter
            for element, orbit, letter in zip(elements, orbits, letters)
            if element == species
        }
        counts = Counter(letter_of_orbit.values())
        parts.append(
            "".join(
                (str(count) if count > 1 else "") + letter
                for letter, count in sorted(counts.items())
            )
        )
    return "_".join(parts)


def _raise_error_if_filename(poscar):
    if isinstance(poscar, os.PathLike):
        path = pathlib.Path(poscar).as_posix()
        reason = f"from_POSCAR needs the content of a POSCAR but got the path {path}."
        hint = ""
    elif isinstance(poscar, str) and len(poscar.strip().splitlines()) == 1:
        path = poscar.strip()
        reason = f'"{path}" is a single line and not the content of a POSCAR.'
        # the command line passes the content of a file, so this may not be a name
        hint = "\nIf this is the content of your file, please check that the file is complete."
    else:
        return
    message = f"""\
{reason} To use the structure in a file, please pass the text of the file, e.g.
from_POSCAR(Path({path!r}).read_text()) with Path imported from pathlib.{hint}"""
    raise exception.IncorrectUsage(message)


def _replace_or_set_elements(poscar, elements):
    line_with_elements = 5
    elements = "" if not elements else " ".join(elements)
    lines = poscar.split("\n")
    if len(lines) <= line_with_elements:
        # too short to contain that line; the parser reports the incomplete POSCAR
        return poscar
    if _elements_not_in_poscar(lines[line_with_elements]):
        _raise_error_if_elements_not_set(elements)
        lines.insert(line_with_elements, elements)
    elif elements:
        lines[line_with_elements] = elements
    return "\n".join(lines)


def _elements_not_in_poscar(elements):
    elements = elements.split()
    return any(element.isdecimal() for element in elements)


def _raise_error_if_elements_not_set(elements):
    if not elements:
        message = """\
The POSCAR does not name the elements of the ions; old POSCAR files leave that line
out. Please provide them in the same order as the ion counts, either by passing
elements=["Si", "O"] to from_POSCAR, by using --elements Si,O on the command line, or
by adding a line with the element names above the line with the ion counts."""
        raise exception.IncorrectUsage(message)


class Mixin:
    @property
    def _structure(self):
        return Structure.from_data(self._raw_data.structure)
