# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
from collections.abc import Mapping

import numpy as np

from py4vasp import exception, raw
from py4vasp._calculation.dispatch import (
    DataSource,
    _dispatch,
    merge_default,
    merge_strings,
    merge_to_database,
    quantity,
    selections_with_axes,
)
from py4vasp._calculation.kpoint import Kpoint
from py4vasp._calculation.structure import (
    Structure,
    StructureHandler,
    raw_structure_from_parts,
)
from py4vasp._raw.models import PhononModeModel
from py4vasp._third_party import numeric, view
from py4vasp._util import check, convert, form
from py4vasp._util import masses as mass_table
from py4vasp._util import select, slicing

# Default below which a mode carries no meaningful scale. VASP does not report the
# translations as exactly zero and how far above zero they come out depends on the
# calculation — a BaTiO3 linear response run puts them at 1.3e-4 eV — so the default
# sits above that while staying far under any vibration of a crystal: 1e-3 eV is
# 8 cm⁻¹, where the soft mode of that same BaTiO3 is 200 cm⁻¹. A calculation with a
# genuinely softer mode lowers it, which is why displace takes it as a parameter.
_MINIMUM_FREQUENCY = 1e-3  # eV
# Two modes closer than this are treated as one degenerate level.
_DEGENERACY_TOLERANCE = numeric.DEFAULT_DEGENERACY_TOLERANCE  # eV


class PhononModeHandler:
    """Handler for phonon mode data — performs all data access and transformation logic."""

    def __init__(self, raw_phonon_mode: raw.PhononMode):
        self._raw_phonon_mode = raw_phonon_mode

    @classmethod
    def from_data(cls, raw_phonon_mode: raw.PhononMode) -> "PhononModeHandler":
        return cls(raw_phonon_mode)

    def __str__(self) -> str:
        if self._has_qpoints():
            return self._summary_of_dispersion()
        phonon_frequencies = "\n".join(
            self._frequency_to_string(index, frequency)
            for index, frequency in enumerate(self.frequencies())
        )
        return f"""\
 Eigenvalues of the dynamical matrix
 -----------------------------------
{phonon_frequencies}
"""

    def _summary_of_dispersion(self) -> str:
        # listing every mode of every q point would run to thousands of lines, so
        # report the extent of the data the way the phonon band does
        number_qpoints, number_modes = np.shape(self._raw_phonon_mode.frequencies)
        return f"""phonon dispersion:
    {number_qpoints} q-points
    {number_modes} modes
    {self._structure()._stoichiometry()}"""

    def to_dict(self) -> dict:
        result = {
            "structure": self._structure().to_dict(),
            "frequencies": self.frequencies(),
            "eigenvectors": self._raw_phonon_mode.eigenvectors[:],
        }
        if not self._has_qpoints():
            return result
        # the eigenvectors of a dispersion are complex, stored as pairs of reals, and
        # every mode belongs to the q point VASP evaluated it at
        result["eigenvectors"] = convert.to_complex(np.array(result["eigenvectors"]))
        result["qpoints"] = np.array(self._raw_phonon_mode.qpoints.coordinates[:])
        return result

    def to_database(self) -> dict:
        frequencies = (
            self.frequencies()
            if not check.is_none(self._raw_phonon_mode.frequencies)
            else None
        )
        frequencies_real_max = (
            float(np.max(frequencies.real)) if frequencies is not None else None
        )
        frequencies_imag_max = (
            float(np.max(frequencies.imag)) if frequencies is not None else None
        )
        return PhononModeModel(
            frequencies_real_max=frequencies_real_max,
            frequencies_imag_max=frequencies_imag_max,
            method=_text(self._raw_phonon_mode.method),
            num_modes=_integer(self._raw_phonon_mode.num_modes),
        )

    def frequencies(self) -> np.ndarray:
        """Read the phonon frequencies as a numpy array."""
        if self._has_qpoints():
            return self._energies_of_dispersion()
        return convert.to_complex(self._raw_phonon_mode.frequencies[:])

    def degenerate_groups(self, tolerance: float = _DEGENERACY_TOLERANCE) -> list:
        """Group the modes that share a frequency."""
        self._raise_error_if_tolerance_is_negative(tolerance)
        self._raise_error_if_modes_are_a_dispersion()
        return numeric.degenerate_groups(self.frequencies(), tolerance)

    def _raise_error_if_tolerance_is_negative(self, tolerance):
        if tolerance >= 0:
            return
        message = (
            f"The tolerance {tolerance} is negative, but it is compared to the "
            "distance between two frequencies, which is never negative. Use "
            "tolerance=0 to group only the modes that agree exactly."
        )
        raise exception.IncorrectUsage(message)

    def _raise_error_if_modes_are_a_dispersion(self):
        if not self._has_qpoints():
            return
        message = (
            "Grouping degenerate modes is implemented only for the modes at the zone "
            "centre. A dispersion carries a q point as a leading dimension, and which "
            "branches are degenerate changes along the path."
        )
        raise exception.NotImplemented(message)

    def _energies_of_dispersion(self) -> np.ndarray:
        # a dispersion stores a real frequency in THz, where an unstable mode is
        # negative; both sources report the energy ħω as a complex number in eV
        frequencies = np.array(self._raw_phonon_mode.frequencies[:]) / convert.EV_TO_THZ
        return np.where(frequencies < 0, -1j * frequencies, frequencies + 0j)

    def _has_qpoints(self) -> bool:
        """Whether the modes are resolved along a path instead of at the zone centre."""
        return not check.is_none(self._raw_phonon_mode.qpoints)

    def displacements(self, masses=None) -> np.ndarray:
        """Undo the mass weighting of the eigenvectors.

        Parameters
        ----------
        masses : Mapping[str, float] | None
            A dictionary with the mass in atomic mass units of only the atoms it
            replaces, keyed by element, by the index of a single atom counted from 1,
            or by a range of atoms that includes both ends, e.g. ``{"O": 17.999}``,
            ``{"4": 17.999}`` or ``{"4:5": 17.999}``. Defaults to the standard atomic weight of the
            element.

        Returns
        -------
        np.ndarray
            How far every atom moves along every direction for every mode, with the
            **q** point as a leading dimension for a dispersion. Each pattern is scaled
            to a normal coordinate of 1, i.e. the sum of m |u|² over all atoms and
            directions is 1.
        """
        return self._undo_mass_weighting(self._eigenvectors(), self._masses(masses))

    def displace(
        self,
        selection=None,
        amplitude=1.0,
        masses=None,
        minimum_frequency=_MINIMUM_FREQUENCY,
    ):
        """Displace the structure along one or several phonon modes.

        Parameters
        ----------
        selection : str | None
            Which modes to displace along, by the number with which :py:meth:`print`
            labels them, i.e. counting from 1. Separate several modes by commas. If you
            do not select any, py4vasp displaces along every mode that has a frequency.
        amplitude : float
            The normal coordinate of the displacement in units of the one at which the
            harmonic energy ½ω²Q² of the mode equals ħω.
        masses : Mapping[str, float] | None
            A dictionary with the mass in atomic mass units of only the atoms it
            replaces, keyed by element, by the index of a single atom counted from 1,
            or by a range of atoms that includes both ends, e.g. ``{"O": 17.999}``,
            ``{"4": 17.999}`` or ``{"4:5": 17.999}``. Defaults to the standard atomic weight of the
            element.
        minimum_frequency : float
            The frequency ħω in eV below which a mode counts as a translation.

        Returns
        -------
        raw.Structure | dict
            The equilibrium structure with every atom moved along the mode. If you
            select more than one mode, the structures are returned in a dictionary
            using the selected modes as keys.
        """
        self._raise_error_if_modes_are_resolved_by_qpoint()
        masses = self._masses(masses)
        modes = self._select_modes(selection, minimum_frequency)
        structures = {
            label: self._displace_single_mode(index, amplitude, masses)
            for label, index in modes
        }
        if selection is not None and len(structures) == 1:
            return next(iter(structures.values()))
        return structures

    def to_view(self, selection=None, supercell=None, masses=None) -> view.View:
        """Visualize the modes as an animation of the crystal."""
        viewer = self._structure().to_view(supercell)
        viewer.phonon = self._phonon_dispersion(selection, masses)
        return viewer

    def _phonon_dispersion(self, selection, masses) -> view.PhononDispersion:
        # the viewer animates the displacement of an atom, so it needs the eigenvectors
        # of the force constants and not the mass weighted ones VASP reports
        indices = self._indices_of_modes(selection)
        displacements = self._per_qpoint(self.displacements(masses))
        frequencies = self._per_qpoint(self._signed_frequencies())
        return view.PhononDispersion(
            displacements=displacements[:, indices],
            frequencies=frequencies[:, indices],
            qpoints=self._qpoint_coordinates(),
            supercell_matrix=np.eye(3),
            primitive_index=np.arange(self._structure().number_atoms()),
            path_labels=self._path_labels(),
        )

    def _per_qpoint(self, array) -> np.ndarray:
        """Add the leading q axis the viewer expects to the modes of the zone centre."""
        return array if self._has_qpoints() else array[np.newaxis]

    def _qpoint_coordinates(self) -> np.ndarray:
        if not self._has_qpoints():
            # a linear response calculation describes the modes of the zone centre
            return np.zeros((1, 3))
        return np.array(self._raw_phonon_mode.qpoints.coordinates[:])

    def _path_labels(self):
        if not self._has_qpoints():
            return [[0, "\u0393"]]
        labels = Kpoint.from_data(self._raw_phonon_mode.qpoints).labels()
        if labels is None:
            return None
        path_labels = [[index, label] for index, label in enumerate(labels) if label]
        return path_labels or None

    def _signed_frequencies(self) -> np.ndarray:
        # the viewer plots a real frequency and an unstable mode belongs below zero,
        # where VASP reports it as an imaginary energy; the magnitude stays in eV
        frequencies = self.frequencies()
        return np.where(
            frequencies.imag != 0, -np.abs(frequencies.imag), frequencies.real
        )

    def _displace_single_mode(self, index, amplitude, masses) -> raw.Structure:
        # ½ω²Q² = ħω is solved by Q = sqrt(2ħ/ω); the sign of the frequency does not
        # enter the energy, so an unstable mode uses the magnitude of its imaginary one
        frequency = np.abs(self.frequencies()[index])
        normal_coordinate = amplitude * np.sqrt(2 * convert.HBAR_SQUARED / frequency)
        pattern = self._undo_mass_weighting(self._eigenvectors()[index], masses)
        structure = self._structure()
        lattice_vectors = structure.lattice_vectors()
        inverse_lattice = np.linalg.inv(lattice_vectors)
        positions = (
            structure.positions() + normal_coordinate * pattern @ inverse_lattice
        )
        # the raw structure must not reference the HDF5 file, because py4vasp closes it
        # as soon as the displacement is computed
        return raw_structure_from_parts(
            lattice_vectors, positions, structure._stoichiometry().elements()
        )

    def _undo_mass_weighting(self, eigenvectors, masses) -> np.ndarray:
        # VASP reports the eigenvectors of the dynamical matrix, which is the force
        # constant matrix divided by the masses, so the displacement of an atom is the
        # eigenvector divided by the square root of its mass. The two trailing axes are
        # the atom and the direction; whatever comes before them is a mode or a q point
        masses = masses[:, np.newaxis]
        displacement = eigenvectors / np.sqrt(masses)
        # VASP normalizes the eigenvectors, so this is a no-op on its output; it makes
        # the normal coordinate exactly 1 for any other input, too. A mode at a finite
        # q point is complex, which is why the magnitude enters rather than the square
        normal_coordinate = np.sqrt(
            np.sum(masses * np.abs(displacement) ** 2, axis=(-2, -1), keepdims=True)
        )
        return displacement / normal_coordinate

    def _select_modes(self, selection, minimum_frequency):
        self._raise_error_if_frequency_is_negative(minimum_frequency)
        if selection is None:
            return list(self._modes_with_frequency(minimum_frequency))
        labels = self._labels_of_selection(selection)
        return [self._single_mode(label, minimum_frequency) for label in labels]

    def _indices_of_modes(self, selection) -> np.ndarray:
        # an animation needs no energy scale, so every mode can be shown, including the
        # ones that merely translate the crystal
        if selection is None:
            return np.arange(self._number_modes())
        labels = self._labels_of_selection(selection)
        return np.array([self._index_of_mode(label) for label in labels])

    def _labels_of_selection(self, selection):
        tree = select.Tree.from_selection(selection)
        return [self._label_of_mode(sel) for sel in tree.selections()]

    def _modes_with_frequency(self, minimum_frequency):
        for index, frequency in enumerate(np.abs(self.frequencies())):
            if frequency > minimum_frequency:
                yield str(index + 1), index

    def _single_mode(self, label, minimum_frequency):
        index = self._index_of_mode(label)
        self._raise_error_if_mode_has_no_frequency(label, index, minimum_frequency)
        return label, index

    def _label_of_mode(self, selection) -> str:
        if len(selection) == 1 and isinstance(selection[0], str):
            return selection[0]
        message = (
            f"py4vasp cannot select '{select.selections_to_string([list(selection)])}' "
            "because it does not describe a single mode. Ranges like '1:3' and "
            "combinations like '1 + 2' are not implemented; please select the modes "
            "one by one, e.g. '1, 2, 3'."
        )
        raise exception.IncorrectUsage(message, field="selection")

    def _number_modes(self) -> int:
        # a dispersion reports the modes of every q point, so they are the last axis
        return np.shape(self.frequencies())[-1]

    def _index_of_mode(self, label) -> int:
        number_modes = self._number_modes()
        try:
            number = int(label)
        except ValueError:
            number = 0
        if not 1 <= number <= number_modes:
            message = (
                f"'{label}' is not a phonon mode of this structure. Please select a "
                f"mode by the number print labels it with, from 1 to {number_modes}."
            )
            raise exception.IncorrectUsage(message, field="selection")
        return number - 1

    def _raise_error_if_modes_are_resolved_by_qpoint(self):
        if not self._has_qpoints():
            return
        message = (
            "py4vasp cannot displace the structure along the modes of a phonon "
            "dispersion. Only a mode at the zone centre displaces the unit cell; at "
            "any other q point the atoms move out of phase from one cell to the next, "
            "which requires a supercell commensurate with that q point. Use `plot` to "
            "look at these modes, or leave the selection out to displace along the "
            "modes a linear response calculation reports."
        )
        raise exception.NotImplemented(message)

    def _raise_error_if_frequency_is_negative(self, minimum_frequency):
        if minimum_frequency >= 0:
            return
        message = (
            f"The minimum frequency {minimum_frequency} is negative, but it is "
            "compared to the magnitude of the frequency of a mode, which never is. "
            "Please pass the energy ħω in eV under which you consider a mode to be a "
            "translation of the crystal, or 0 to accept every mode VASP did not report "
            "as exactly zero."
        )
        raise exception.IncorrectUsage(message)

    def _raise_error_if_mode_has_no_frequency(self, label, index, minimum_frequency):
        if np.abs(self.frequencies()[index]) > minimum_frequency:
            return
        message = (
            f"The phonon mode {label} has a frequency of zero, so moving the atoms "
            "along it does not change the energy of the system and the amplitude "
            "has no scale to refer to. The modes of zero frequency translate the "
            "whole crystal; if you want a mode of small but nonzero frequency "
            "instead, lower minimum_frequency and keep in mind that the displacement "
            "grows like 1/sqrt(ħω)."
        )
        raise exception.IncorrectUsage(message)

    def _eigenvectors(self) -> np.ndarray:
        """The eigenvectors shaped (mode, atom, direction).

        VASP uses that shape, the demo data flattens the two trailing axes, and both
        list the three directions of an atom next to each other.
        """
        eigenvectors = np.array(self._raw_phonon_mode.eigenvectors[:])
        if self._has_qpoints():
            # VASP stores the complex eigenvectors of a dispersion as pairs of reals
            return convert.to_complex(eigenvectors)
        number_atoms = self._structure().number_atoms()
        return eigenvectors.reshape(len(eigenvectors), number_atoms, 3)

    def _masses(self, masses) -> np.ndarray:
        return mass_table.resolve(masses, self._structure()._stoichiometry())

    def _structure(self) -> StructureHandler:
        return StructureHandler.from_data(self._raw_phonon_mode.structure)

    def _frequency_to_string(self, index, frequency) -> str:
        if frequency.real >= frequency.imag:
            label = f"{index + 1:4} f  "
        else:
            label = f"{index + 1:4} f/i"
        frequency = np.abs(frequency)
        freq_meV = f"{frequency * convert.EV_TO_MEV:12.6f} meV"
        freq_THz = f"{frequency * convert.EV_TO_THZ:11.6f} THz"
        freq_2PiTHz = f"{2 * np.pi * frequency * convert.EV_TO_THZ:12.6f} 2PiTHz"
        freq_cm1 = f"{frequency * convert.EV_TO_CM1:12.6f} cm-1"
        return f"{label}= {freq_THz} {freq_2PiTHz}{freq_cm1} {freq_meV}"


@quantity("mode", group="phonon")
class PhononMode(view.Mixin):
    """Describes a collective vibration of atoms in a crystal.

    A phonon mode represents a specific way in which atoms in a solid oscillate
    around their equilibrium positions. Each mode is characterized by a frequency
    and a displacement pattern that shows how atoms move relative to each other.
    Low-frequency modes correspond to long-wavelength vibrations, while
    high-frequency modes involve more localized atomic motion.

    Every frequency this class reports is the energy ħω in eV, as a complex number so
    that an unstable mode can come back as an imaginary energy. The printed table adds
    the units a phonon calculation is conventionally quoted in.

    See Also
    --------
    py4vasp._calculation.phonon_band.PhononBand :
        Plots the frequencies of these modes along a path through the Brillouin zone,
        where an unstable mode is drawn as a negative energy instead.

    Examples
    --------
    First, we create some example data so that you can follow along. Alternatively, use
    your own data if you have run VASP.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()

    Printing the modes lists every frequency in the units a phonon calculation is
    usually reported in. The first three vanish because they translate the whole
    crystal, which costs no energy

    >>> print(calculation.phonon.mode)
     Eigenvalues of the dynamical matrix
     -----------------------------------
       1 f  =    0.000000 THz     0.000000 2PiTHz    0.000000 cm-1     0.000000 meV
       2 f  =    0.000000 THz...

    A mode marked "f/i" instead of "f" has an imaginary frequency and describes a
    displacement that lowers the energy, so the structure is not at a minimum. The
    example data is stable and has none.

    Note that the eigenvectors VASP reports are the ones of the dynamical matrix, so
    they are weighted with the square root of the mass of the atom and are *not* the
    pattern in which the atoms move. Use :py:meth:`displace` to obtain a structure
    displaced along a mode; it undoes the weighting for you.
    """

    def __init__(self, source, quantity_name: str = "phonon_mode"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(cls, raw_phonon_mode: raw.PhononMode) -> "PhononMode":
        return cls(source=DataSource(raw_phonon_mode))

    def _handler_factory(self, raw):
        return PhononModeHandler.from_data(raw)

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

        The returned dictionary maps the name of the quantity to all its sources; each
        may be passed to the other methods of this quantity to choose which output of
        VASP is used. The other items list the tokens the selection of those methods
        combines, provided this calculation contains the data they are read from.
        Not every calculation contains every source; use :py:meth:`is_available` to
        check which ones this calculation contains.

        Returns
        -------
        dict
            The key indicates this quantity and the value lists the possible choices
            for the selection argument of its other methods.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        >>> calculation.phonon.mode.selections()
        {'phonon_mode': ['default', 'dispersion'], 'mode': [...]}

        The default modes are the ones a linear response calculation reports at the
        zone centre. "dispersion" selects the modes VASP evaluates along a path when it
        postprocesses the force constants.
        """
        from py4vasp._raw import definition as raw_module

        sources = {
            self._quantity_name: list(raw_module.selections(self._quantity_name))
        }
        return selections_with_axes(self, sources)

    def __str__(self, selection: str | None = None) -> str:
        return merge_strings(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PhononModeHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    def read(self, selection: str | None = None) -> dict:
        """Read structure data and properties of the phonon mode into a dictionary.

        The frequency and eigenvector describe with how atoms move under the influence
        of a particular phonon mode. Structural information is added to understand
        what the displacement correspond to.

        Returns
        -------
        dict
            Structural information, the phonon frequencies as the complex energy ħω in
            eV, and the eigenvectors. An unstable mode is purely imaginary, so use
            ``np.abs`` rather than ``np.real`` to drop the complex dtype -- the real
            part of such a mode is zero.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> import numpy as np
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        >>> sorted(calculation.phonon.mode.read())
        ['eigenvectors', 'frequencies', 'structure']

        The eigenvectors give the displacement of every atom along every direction,
        one entry per mode

        >>> calculation.phonon.mode.read()["eigenvectors"].shape
        (21, 7, 3)

        These are the eigenvectors of the dynamical matrix, which is the force constant
        matrix divided by the masses, so every atom enters weighted with the square root
        of its mass. They are therefore not the pattern in which the atoms move: an
        acoustic mode translates the whole crystal, moving every atom equally far, and
        yet its eigenvector is largest for the heaviest atom

        >>> acoustic = calculation.phonon.mode.read()["eigenvectors"][0]
        >>> int(np.argmax(np.linalg.norm(acoustic, axis=1)))
        0

        Dividing by the square root of the mass recovers the displacement, which is the
        same for every atom of that mode

        >>> mass = np.array([87.62, 87.62, 47.867, 15.999, 15.999, 15.999, 15.999])
        >>> distance = np.linalg.norm(acoustic, axis=1) / np.sqrt(mass)
        >>> bool(np.allclose(distance, distance[0]))
        True

        Rather than doing this yourself, use :py:meth:`displace`, which undoes the
        weighting and returns the displaced structure.

        Selecting the dispersion reads the modes VASP evaluates along a path instead.
        They come with the **q** point at which each one is defined, so every array has
        that as its leading dimension

        >>> dispersion = calculation.phonon.mode.read("dispersion")
        >>> dispersion["frequencies"].shape
        (164, 21)
        >>> dispersion["qpoints"].shape
        (164, 3)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PhononModeHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`."""
        return self.read(selection)

    def frequencies(self, selection: str | None = None) -> np.ndarray:
        """Read the phonon frequencies as a numpy array.

        These are the frequencies VASP computed with the masses of the POTCAR, so they
        cannot be changed afterwards. To see how another isotope shifts them, recompute
        them from the force constants with
        :py:meth:`~py4vasp._calculation.force_constant.ForceConstant.frequencies`,
        which takes the masses, e.g. ``masses={"O": 17.999}`` for ¹⁸O.

        Parameters
        ----------
        selection : str | None
            The source, i.e. which modes VASP computed to read. Defaults to the modes
            of a linear response calculation at the zone centre; pass "dispersion" for
            the ones evaluated along a path.

        Returns
        -------
        np.ndarray
            The eigenvalues of the dynamical matrix as complex numbers in eV. An
            imaginary part marks an unstable mode. The dispersion adds the **q** point
            as a leading dimension.

            Take ``np.abs`` and not ``np.real`` if you want to drop the complex dtype:
            an unstable mode is *purely* imaginary, so its real part is zero and taking
            it silently turns the mode you were looking for into a mode of zero
            frequency. :py:class:`~py4vasp._calculation.phonon_band.PhononBand` uses
            the opposite convention and reports such a mode as a negative real energy.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> import numpy as np
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        >>> calculation.phonon.mode.frequencies().shape
        (21,)

        The three modes that translate the crystal have zero frequency, and none of
        the others is imaginary

        >>> frequencies = calculation.phonon.mode.frequencies()
        >>> int(np.count_nonzero(frequencies == 0))
        3
        >>> bool(np.all(frequencies.imag == 0))
        True

        The frequencies of a dispersion carry a **q** point as their first dimension

        >>> calculation.phonon.mode.frequencies("dispersion").shape
        (164, 21)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PhononModeHandler.frequencies,
        )

    def degenerate_groups(
        self,
        selection: str | None = None,
        *,
        tolerance: float = _DEGENERACY_TOLERANCE,
    ) -> list:
        """Group the modes that share a frequency.

        Symmetry forces some vibrations of a crystal to cost exactly the same energy,
        so they appear as one line in a spectrum rather than as several. Which modes
        those are follows from the frequencies alone, which is what this reports.

        Parameters
        ----------
        selection : str | None
            The source, i.e. which modes VASP computed to use. Defaults to the modes at
            the zone centre.
        tolerance : float
            Two modes closer than this energy in eV form one group. The default of
            0.1 meV is below what a vibrational experiment resolves and above the
            noise a diagonalization leaves behind. Modes are chained, so a group may
            be wider than the tolerance if its members overlap in sequence.

        Returns
        -------
        list
            One list of mode indices per group, ordered by frequency, with the indices
            counting from zero so that they index the array
            :py:meth:`frequencies` returns. Note that :py:meth:`print` labels the same
            modes counting from one.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        The three modes that translate the crystal all cost no energy, so they form one
        group; every vibration of this crystal has a frequency of its own

        >>> groups = calculation.phonon.mode.degenerate_groups()
        >>> groups[0]
        [0, 1, 2]
        >>> len(groups)
        19

        Use the indices to average a quantity over the modes of one level

        >>> import numpy as np
        >>> frequencies = calculation.phonon.mode.frequencies()
        >>> bool(np.isclose(np.mean(frequencies[groups[0]]), 0))
        True
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PhononModeHandler.degenerate_groups,
            tolerance=tolerance,
        )

    def displace(
        self,
        selection=None,
        amplitude=1.0,
        masses=None,
        minimum_frequency=_MINIMUM_FREQUENCY,
    ):
        """Displace the atoms of the structure along one or several phonon modes.

        Use this to set up a frozen-phonon calculation: displace the structure, write
        the result with :py:meth:`~py4vasp._calculation.structure.Structure.to_POSCAR`
        and run VASP on it. Do not build the displacement from the eigenvectors
        yourself; they are weighted with the square root of the mass of the atom (see
        :py:meth:`read`) and this method undoes that weighting for you.

        Parameters
        ----------
        selection : str | None
            Which modes to displace along. Select a mode by the number with which
            :py:meth:`print` labels it, so the modes count from 1. Separate several
            modes by commas, e.g. "1, 2". If you do not select any mode, py4vasp
            displaces along every mode whose frequency exceeds `minimum_frequency`,
            which leaves out the modes that translate the whole crystal because they
            have no energy scale.
        amplitude : float
            How far to displace the structure along the mode. The unit is the one in
            which the harmonic energy of the mode is its own ħω, so an amplitude of 1
            excites the mode by that energy and one of 2 by four times as much. A
            negative amplitude moves the atoms to the other side of the equilibrium,
            which is what the double well of an unstable mode requires.
        masses : Mapping[str, float] | None
            A dictionary that replaces the mass in atomic mass units of only the atoms
            it names. Each key names atoms like a single selection of the DOS: an
            element, the index of one atom counted from 1, or a range such as
            ``"1:3"`` that includes both ends. For example, ``{"O": 17.999}`` changes every oxygen and ``{"4": 17.999}``
            only the fourth atom. A single atom takes precedence over a range and a
            range over an element, whatever the order of the dictionary. By default
            py4vasp uses the standard atomic weight of the element listed in
            :py:attr:`~py4vasp._calculation.mass.Mass.STANDARD_ATOMIC_WEIGHTS`. Set
            this to the POMASS of your POTCAR if you overwrote it, e.g. ``{"H": 2.014}``
            if you replaced hydrogen by deuterium; it must be the mass VASP used,
            because that is the one the eigenvectors are weighted with. Any other mass
            does not give the modes of another isotope but a pattern that is no normal
            mode at all. To study an isotope without rerunning VASP, recompute the
            modes from the force constants with
            :py:meth:`~py4vasp._calculation.force_constant.ForceConstant.frequencies`
            and
            :py:meth:`~py4vasp._calculation.force_constant.ForceConstant.displacements`.
        minimum_frequency : float
            The frequency ħω in eV under which py4vasp considers a mode to translate
            the crystal rather than vibrate it. Such a mode stores no energy, so the
            amplitude has nothing to refer to and the displacement grows without bound;
            py4vasp skips these modes if you did not select any and reports an error if
            you did. VASP writes the translations with a small numerical frequency
            rather than exactly zero, and how small depends on the calculation, so
            raise this if translations slip through (they show up as every atom moving
            by the same large distance) and lower it to reach a genuinely soft mode.
            The default of 1e-3 eV is 8 cm⁻¹, above the 1.3e-4 eV at which a BaTiO3
            linear response run puts its translations and far below its soft mode at
            200 cm⁻¹.

        Returns
        -------
        Structure | dict[str, Structure]
            The equilibrium structure with every atom moved along the mode. Selecting
            more than one mode returns the structures in a dictionary with the selected
            modes as keys.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> import numpy as np
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Printing the modes tells you which number to select; here we take the fourth
        one, the lowest that does not merely translate the crystal. The result behaves
        like any other structure, so `displaced.to_POSCAR()` writes the input of the
        next calculation

        >>> displaced = calculation.phonon.mode.displace("4", amplitude=0.5)
        >>> displaced.read()["elements"]
        ['Sr', 'Sr', 'Ti', 'O', 'O', 'O', 'O']

        The atoms move away from their equilibrium position by the amount the amplitude
        sets. Check how far that is before you spend time on a calculation

        >>> equilibrium = calculation.structure.cartesian_positions()
        >>> shift = displaced.cartesian_positions() - equilibrium
        >>> round(float(np.max(np.linalg.norm(shift, axis=1))), 3)
        0.047

        The displacement is proportional to the amplitude, so scale it if you want a
        particular distance in Å. Here we ask the atom that moves furthest to move by
        0.05 Å

        >>> scale = 0.05 / np.max(np.linalg.norm(shift, axis=1))
        >>> rescaled = calculation.phonon.mode.displace("4", amplitude=0.5 * scale)
        >>> shift = rescaled.cartesian_positions() - equilibrium
        >>> round(float(np.max(np.linalg.norm(shift, axis=1))), 3)
        0.05

        If you overwrote the POMASS of an element in the POTCAR, pass the mass VASP
        used, e.g. ``masses={"O": 17.999}`` for a calculation with ¹⁸O, so that py4vasp
        undoes the weighting of the eigenvectors with it. Passing a mass VASP did not
        use does *not* give you the modes of another isotope. To study an isotope
        without rerunning VASP, recompute the modes from the force constants; they
        come in the same shape, one pattern per mode, with ¹⁸O in place of oxygen here

        >>> heavy_oxygen = calculation.force_constant.displacements({"O": 17.999})
        >>> heavy_oxygen.shape
        (21, 7, 3)

        A frozen-phonon scan needs both sides of the minimum, and selecting several
        modes at once gives you a dictionary of structures

        >>> both_sides = calculation.phonon.mode.displace("4, 5", amplitude=-0.5)
        >>> sorted(both_sides)
        ['4', '5']

        The first three modes of this example translate the whole crystal, which costs
        no energy, so there is no amplitude that corresponds to an energy of ħω and
        py4vasp reports an error if you select one of them. Leaving the selection out
        skips them instead

        >>> sorted(calculation.phonon.mode.displace(amplitude=0.5), key=int)[:3]
        ['4', '5', '6']

        VASP reports the translations with a small numerical frequency rather than
        exactly zero. If some of them slip through, raise `minimum_frequency` until
        they do not; it is the energy ħω in eV under which a mode counts as one

        >>> modes = calculation.phonon.mode.displace(amplitude=0.5, minimum_frequency=0.014)
        >>> sorted(modes, key=int)[:3]
        ['5', '6', '7']
        """
        result = merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PhononModeHandler.displace,
            # keyword arguments, because the dispatcher only passes the selection on
            # when the user made one and would otherwise shift the positional arguments
            amplitude=amplitude,
            masses=masses,
            minimum_frequency=minimum_frequency,
        )
        return _wrap_structures(result)

    def to_view(
        self,
        selection: str | None = None,
        supercell: slicing.Supercell | None = None,
        masses: Mapping[str, float] | None = None,
    ) -> view.View:
        """Visualize the modes as an animation of the vibrating crystal.

        VASP reports the eigenvectors of the dynamical matrix, which are weighted with
        the square root of the mass. py4vasp undoes that weighting, so the viewer
        animates how far the atoms actually move. Every pattern is scaled to a normal
        coordinate of 1 and the viewer adjusts the amplitude of the animation itself.

        Animating a mode requires the VASP Viewer, which VASP distributes separately;
        NGLView cannot show it and says so.

        Parameters
        ----------
        selection : str | None
            Which modes to show. Select a mode by the number with which :py:meth:`print`
            labels it, so the modes count from 1. Separate several modes by commas, e.g.
            "1, 2"; the viewer then offers exactly those. If you do not select any mode,
            py4vasp shows all of them, including the ones that translate the crystal.

            A calculation that evaluated the modes along a path stores them under the
            source "dispersion", which you select the same way: "dispersion" shows all
            of its modes and "dispersion(4)" the fourth one at every **q** point. Use
            :py:meth:`selections` to see which of the two your calculation contains.
        supercell : int | ArrayLike | None
            If present the structure is replicated the specified number of times
            along each direction: one integer for all three lattice vectors or three
            integers, one for each. A mode away from the zone centre moves the atoms
            out of phase from one cell to the next, so pass a supercell to see that
            wave; in a single cell every cell moves alike and the animation looks like
            a mode of the zone centre.
        masses : Mapping[str, float] | None
            A dictionary that replaces the mass in atomic mass units of only the atoms
            it names. Each key names atoms like a single selection of the DOS: an
            element, the index of one atom counted from 1, or a range such as
            ``"1:3"`` that includes both ends. For example, ``{"O": 17.999}`` changes every oxygen and ``{"4": 17.999}``
            only the fourth atom. A single atom takes precedence over a range and a
            range over an element, whatever the order of the dictionary. By default
            py4vasp uses the standard atomic weight of the element listed in
            :py:attr:`~py4vasp._calculation.mass.Mass.STANDARD_ATOMIC_WEIGHTS`. Set
            this to the POMASS of your POTCAR if you overwrote it, e.g. ``{"H": 2.014}``
            if you replaced hydrogen by deuterium; it must be the mass VASP used,
            because that is the one the eigenvectors are weighted with. Any other mass
            does not give the modes of another isotope but a pattern that is no normal
            mode at all. To study an isotope without rerunning VASP, recompute the
            modes from the force constants with
            :py:meth:`~py4vasp._calculation.force_constant.ForceConstant.frequencies`
            and
            :py:meth:`~py4vasp._calculation.force_constant.ForceConstant.displacements`.

        Returns
        -------
        View
            The crystal with the modes it can vibrate in.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        The view contains every mode of the crystal and the viewer lets you pick the
        one you want to watch

        >>> view = calculation.phonon.mode.plot()
        >>> view.phonon.displacements.shape
        (1, 21, 7, 3)

        The frequencies label the modes with their energy ħω in eV. An unstable mode
        is negative here, because that is how such a mode is conventionally plotted,
        whereas :py:meth:`frequencies` reports it as an imaginary energy

        >>> round(float(view.phonon.frequencies[0, 3]), 4)
        0.0132

        Selecting a mode narrows the animation down to it, so you do not have to find
        it in the viewer. Pass several modes to compare them

        >>> calculation.phonon.mode.plot("4").phonon.displacements.shape
        (1, 1, 7, 3)
        >>> calculation.phonon.mode.plot("4, 5").phonon.displacements.shape
        (1, 2, 7, 3)

        The modes of a dispersion are selected the same way, with the **q** point as
        the leading dimension. Replicate the cell to watch the wave run through it

        >>> calculation.phonon.mode.plot("dispersion").phonon.displacements.shape
        (164, 21, 7, 3)
        >>> calculation.phonon.mode.plot("dispersion(4)", supercell=2).phonon.displacements.shape
        (164, 1, 7, 3)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PhononModeHandler.to_view,
            supercell=supercell,
            masses=masses,
        )

    def _to_database(self) -> dict:
        """Return {quantity[_selection]: handler_result} for database storage."""
        return merge_to_database(
            self._source,
            self._quantity_name,
            PhononModeHandler.from_data,
            PhononModeHandler.to_database,
        )

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method != "to_view":
            return []
        number_modes = merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            lambda handler: np.shape(handler._raw_phonon_mode.frequencies)[-1],
        )
        return [form.index_axis("mode", number_modes)]


def _wrap_structures(result):
    """Turn the raw structures the handler produced into Structure instances."""
    if isinstance(result, dict):
        return {key: _wrap_structures(value) for key, value in result.items()}
    return Structure.from_data(result)


def _text(data):
    "VASP pads fixed-length strings with blanks."
    return None if check.is_none(data) else convert.fortran_text_to_string(_unwrap(data))


def _integer(data):
    return None if check.is_none(data) else int(_unwrap(data))


def _unwrap(data):
    return data[()] if isinstance(data, raw.VaspData) else data
