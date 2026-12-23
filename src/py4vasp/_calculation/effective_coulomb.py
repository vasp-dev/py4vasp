# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import itertools
from dataclasses import asdict, dataclass
from types import EllipsisType
from typing import Annotated

import numpy as np
from numpy.typing import ArrayLike

from py4vasp import exception, interpolate, raw
from py4vasp._calculation.cell import CellHandler
from py4vasp._calculation.dispatch import (
    DataSource,
    _dispatch,
    is_available_raw,
    merge_default,
    merge_graphs,
    merge_strings,
    merge_to_database,
    quantity,
)
from py4vasp._calculation.neighbor_list import _replica_counts
from py4vasp._raw.models import EffectiveCoulombModel
from py4vasp._third_party import graph, numeric
from py4vasp._util import (
    check,
    convert,
    ewald,
    form,
    index,
    select,
    slicing,
    suggest,
)

_RADIUS_TOLERANCE = 1e-6  # Å
_IMAGE_CORRECTIONS = ("auto", "file", "fit", "none")
ImageCorrection = Annotated[str, slicing.Choices(*_IMAGE_CORRECTIONS)]


class EffectiveCoulombHandler:
    """Handler for the effective_coulomb quantity. Works with exactly one raw.EffectiveCoulomb object."""

    def __init__(self, raw_coulomb: raw.EffectiveCoulomb):
        self._raw_coulomb = raw_coulomb

    @classmethod
    def from_data(cls, raw_coulomb: raw.EffectiveCoulomb) -> "EffectiveCoulombHandler":
        return cls(raw_coulomb)

    def __str__(self) -> str:
        data = asdict(self.to_database())
        return f"""\
averaged bare interaction
bare Hubbard U = {data["bare_V_uppercase"].real:8.4f} {data["bare_V_uppercase"].imag:8.4f}
bare Hubbard u = {data["bare_v_lowercase"].real:8.4f} {data["bare_v_lowercase"].imag:8.4f}
bare Hubbard J = {data["bare_J_uppercase"].real:8.4f} {data["bare_J_uppercase"].imag:8.4f}

averaged interaction parameter
screened Hubbard U = {data["screened_U_uppercase"].real:8.4f} {data["screened_U_uppercase"].imag:8.4f}
screened Hubbard u = {data["screened_u_lowercase"].real:8.4f} {data["screened_u_lowercase"].imag:8.4f}
screened Hubbard J = {data["screened_J_uppercase"].real:8.4f} {data["screened_J_uppercase"].imag:8.4f}
"""

    def to_database(self) -> EffectiveCoulombModel:
        """Serialize effective Coulomb data for database storage."""
        wannier_iiii = self._wannier_indices_iiii()
        wannier_ijji = self._wannier_indices_ijji()
        wannier_ijij = self._wannier_indices_ijij()
        spin_diagonal = slice(None, 2)
        omega_0 = origin = 0
        complex_ = slice(None)
        if self._has_positions and self._has_frequencies:
            access_U = (omega_0, spin_diagonal, wannier_iiii, origin, complex_)
            access_u = (omega_0, spin_diagonal, wannier_ijji, origin, complex_)
            access_J = (omega_0, spin_diagonal, wannier_ijij, origin, complex_)
            access_V = (spin_diagonal, wannier_iiii, origin, complex_)
            access_v = (spin_diagonal, wannier_ijji, origin, complex_)
            access_Vj = (spin_diagonal, wannier_ijij, origin, complex_)
        elif self._has_frequencies:
            access_U = (omega_0, spin_diagonal, wannier_iiii, complex_)
            access_u = (omega_0, spin_diagonal, wannier_ijji, complex_)
            access_J = (omega_0, spin_diagonal, wannier_ijij, complex_)
            access_V = (spin_diagonal, wannier_iiii, complex_)
            access_v = (spin_diagonal, wannier_ijji, complex_)
            access_Vj = (spin_diagonal, wannier_ijij, complex_)
        elif self._has_positions:
            access_U = access_V = (spin_diagonal, wannier_iiii, origin, complex_)
            access_u = access_v = (spin_diagonal, wannier_ijji, origin, complex_)
            access_J = access_Vj = (spin_diagonal, wannier_ijij, origin, complex_)
        else:
            access_U = access_V = (spin_diagonal, wannier_iiii, complex_)
            access_u = access_v = (spin_diagonal, wannier_ijji, complex_)
            access_J = access_Vj = (spin_diagonal, wannier_ijij, complex_)
        U = convert.to_complex(self._raw_coulomb.screened_potential[access_U])
        u = convert.to_complex(self._raw_coulomb.screened_potential[access_u])
        J = convert.to_complex(self._raw_coulomb.screened_potential[access_J])
        V = convert.to_complex(self._raw_coulomb.bare_potential_high_cutoff[access_V])
        v = convert.to_complex(self._raw_coulomb.bare_potential_high_cutoff[access_v])
        Vj = convert.to_complex(self._raw_coulomb.bare_potential_high_cutoff[access_Vj])
        # Only the real part is stored in the database; the imaginary part of the
        # frequency-averaged interaction is not physically meaningful here.
        return EffectiveCoulombModel(
            screened_U_uppercase=float(np.average(U).real),
            screened_u_lowercase=float(np.average(u).real),
            screened_J_uppercase=float(np.average(J).real),
            bare_V_uppercase=float(np.average(V).real),
            bare_v_lowercase=float(np.average(v).real),
            bare_J_uppercase=float(np.average(Vj).real),
        )

    def _wannier_indices_iiii(self):
        n = self._raw_coulomb.number_wannier_states
        step = n**3 + n**2 + n + 1
        stop = n**4
        return slice(0, stop, step)

    def _wannier_indices_ijij(self):
        n = self._raw_coulomb.number_wannier_states
        stop = n**4
        slice_included = slice(0, stop, n**2 + 1)
        slice_excluded = slice(0, stop, n**3 + n**2 + n + 1)
        indices = np.arange(stop)
        return np.setdiff1d(indices[slice_included], indices[slice_excluded])

    def _wannier_indices_ijji(self):
        n = self._raw_coulomb.number_wannier_states
        stop = n**4
        indices_included = np.concatenate(
            [i * (n**3 + 1) + np.arange(0, n**3, n**2 + n) for i in range(n)]
        )
        slice_excluded = slice(0, stop, n**3 + n**2 + n + 1)
        indices = np.arange(stop)
        return np.setdiff1d(indices_included, indices[slice_excluded])

    def to_dict(self) -> dict[str, np.ndarray]:
        """Convert the effective Coulomb object to a dictionary representation.

        The integrals are evaluated over 4 Wannier functions. For the bare Coulomb
        interaction, these integrals can be computed with either a high :tag:`ENCUT`
        or low cutoff :tag:`ENCUTGW` that you set in the INCAR file. The screened Coulomb
        interaction is evaluated with the dielectric function and will have smaller
        values than the bare Coulomb potential. If you set :tag:`LTWO_CENTRE` = `.TRUE.`
        in the INCAR file, the Coulomb interactions are evaluated also at neighboring
        cells.

        Returns
        -------
        -
            A dictionary containing the effective Coulomb interaction data. In particular,
            it includes the bare Coulomb interaction with high and low cutoffs, the screened
            Coulomb interaction, and optionally the frequencies and positions at which the
            interactions are evaluated. If VASP wrote it to the HDF5 file, the dictionary
            also contains the macroscopic dielectric function that screens the interaction
            at large distances. It excludes the screening in the correlated subspace.
        """
        return {
            "bare_high_cutoff": self._read_high_cutoff(),
            "bare_low_cutoff": self._read_low_cutoff(),
            "screened": self._read_screened(),
            **self._read_frequencies(),
            **self._read_positions(),
            **self._read_dielectric_function(),
        }

    @property
    def _has_frequencies(self):
        return len(self._raw_coulomb.frequencies) > 1

    @property
    def _has_positions(self):
        return not check.is_none(self._raw_coulomb.positions)

    @property
    def _is_collinear(self):
        return len(self._raw_coulomb.bare_potential_low_cutoff) == 3

    def _read_high_cutoff(self):
        V = convert.to_complex(self._raw_coulomb.bare_potential_high_cutoff[:])
        if self._has_positions:
            V = np.moveaxis(V, -1, 0)
        V = self._unpack_wannier_indices(V)
        if self._has_frequencies:
            V = V[..., np.newaxis]
        return V

    def _read_low_cutoff(self):
        C = convert.to_complex(self._raw_coulomb.bare_potential_low_cutoff[:])
        C = self._unpack_wannier_indices(C)
        if self._has_frequencies:
            C = C[..., np.newaxis]
        return C

    def _read_screened(self):
        U = convert.to_complex(self._raw_coulomb.screened_potential[:])
        if self._has_positions:
            U = np.moveaxis(U, -1, 0)
        U = self._unpack_wannier_indices(U)
        if self._has_frequencies:
            U = np.moveaxis(U, 1 if self._has_positions else 0, -1)
        return U

    def _unpack_wannier_indices(self, data):
        num_wannier = self._raw_coulomb.number_wannier_states
        new_shape = data.shape[:-1] + 4 * (num_wannier,)
        return data.reshape(new_shape)

    def _read_frequencies(self):
        if not self._has_frequencies:
            return {}
        return {"frequencies": convert.to_complex(self._raw_coulomb.frequencies[:])}

    def _read_positions(self):
        if not self._has_positions:
            return {}
        return {
            "lattice_vectors": self._cell().lattice_vectors(),
            "positions": self._raw_coulomb.positions[:],
        }

    def _read_dielectric_function(self):
        if check.is_none(self._raw_coulomb.dielectric_function):
            return {}
        dielectric_function = convert.to_complex(
            self._raw_coulomb.dielectric_function[:]
        )
        if not self._has_frequencies:
            dielectric_function = dielectric_function[..., 0]
        return {"dielectric_function": dielectric_function}

    def _cell(self):
        return CellHandler.from_data(self._raw_coulomb.cell, steps=-1)

    def to_graph(
        self,
        selection: str = "U J V",
        omega: None | EllipsisType | np.ndarray = None,
        radius: None | EllipsisType | np.ndarray = None,
        radius_max: float | None = None,
        config=None,
        image_correction: str = "auto",
    ) -> graph.Graph:
        """Generate a graph representation of the effective Coulomb interaction.

        The method automatically determines the plot type based on which parameters
        are provided:

        - If neither is given: creates a frequency-dependent plot at r=0, which is only
          possible if VASP computed more than one frequency
        - If only omega is given: creates a frequency-dependent plot
        - If only radius/radius_max is given: creates a radial-dependent plot
        - If both omega and radius/radius_max are given: creates a frequency plot for all radii

        Parameters
        ----------
        selection
            Specifies which data to plot. Default is "U", "V", and "J". You can also
            select "u" or "v". For collinear calculations, you select a specific spin
            coupling with "up~up" or "up~down". Different choices can be combined, e.g.,
            "U(up~up)" or "J(up~down)". You may prefix the selection with "bare" or
            "screened" to select the bare or screened potential, e.g., "bare(U)". If no
            prefix is given, it is deduced from the selection, e.g., "U" is interpreted
            as "screened(U)".

        omega
            Frequency values for frequency-dependent plots. If not set, or set to
            ellipsis (...), the frequency points along the imaginary axis are used.
            You can also provide specific frequencies on the real axis, then the data
            will be analytically continued and plotted for the selected frequencies.

        radius
            Radial distance values for radial-dependent plots. If not set, the plot
            will be for r=0. If set to ellipsis (...), the radial points used in VASP
            are used. These are the distances to the nearest periodic image, because the
            data repeats in the supercell spanned by the k-point mesh. You can also
            provide specific radii in Å, then the Ohno potential
            U(r) = U(0) / √(1 + (r/δ)²) is fitted to the data and evaluated at the
            selected radii. The graph contains only this curve; add the graph for the
            ellipsis to compare it to the data. By default, the curve does not include
            the interaction with the periodic images but the data of VASP does. Hence,
            the data exceeds the curve more and more toward the boundary of the supercell
            even if the fit is excellent. Use :py:meth:`fit_ohno` to obtain δ and the
            quality of the fit.

        radius_max
            Maximum radius in Å for radial-dependent plots. If set, all data for radii
            greater than this value will be ignored. In particular, if you provide
            specific radii, only the remaining data enters the fit. For frequency plots,
            the labels show the cells as VASP numbers them from 0 to N - 1, so the last
            cell is a neighbor of the first one.

        config
            Configuration for the analytic continuation of the frequency-dependent data.
            Use this if you need to adjust the parameters of the analytic continuation.

        image_correction
            Select how the fit of the Ohno potential accounts for the periodic images of
            the charge: "auto", "file", "fit", or "none". Please read the documentation
            of :py:meth:`fit_ohno` for their meaning. It only affects the curve for
            specific radii but never the data that you obtain with the ellipsis. The
            exchange J does not interact with the periodic images, so it is not corrected.

        Returns
        -------
        -
            A graph object containing the visualization of the effective Coulomb
            interaction data.
        """
        if config is None:
            config = interpolate.AAAConfig()
        # a list of values, e.g. from a form, is used like an array
        omega = omega if omega is None or omega is Ellipsis else np.atleast_1d(omega)
        radius = (
            radius if radius is None or radius is Ellipsis else np.atleast_1d(radius)
        )
        tree = select.Tree.from_selection(selection)
        _raise_error_if_unknown_image_correction(image_correction)
        plotter = self._make_plotter(
            omega, radius, radius_max, config, image_correction
        )
        potentials = self._get_effective_potentials(tree, plotter)
        series = plotter.make_all_series(potentials)
        return graph.Graph(
            series, xlabel=plotter.xlabel, ylabel="Coulomb potential (eV)"
        )

    def fit_ohno(
        self,
        selection: str = "U",
        radius_max: float | None = None,
        image_correction: str = "auto",
    ) -> dict[str, dict[str, float | None]]:
        tree = select.Tree.from_selection(selection)
        fitter = self._make_fitter(radius_max, image_correction)
        potentials = self._get_effective_potentials(tree, _RadialPlotter(fitter))
        for potential in potentials:
            _raise_error_if_no_coulomb_tail(potential)
        return {
            potential.label: asdict(fitter.fit(potential)) for potential in potentials
        }

    def _make_fitter(self, radius_max, image_correction):
        return _OhnoFitter(
            self._read_positions(),
            radius_max,
            image_correction,
            self._dielectric_constants(),
        )

    def _dielectric_constants(self):
        "Diagonal of the static dielectric tensor; VASP ignores the other elements."
        if check.is_none(self._raw_coulomb.dielectric_function):
            return None
        static = real_part = 0
        dielectric_function = self._raw_coulomb.dielectric_function
        return np.diag(dielectric_function[:, :, static, real_part])

    def _make_plotter(self, omega, radius, radius_max, config, image_correction):
        radius_set = radius is not None or radius_max is not None
        if omega is not None and radius_set:
            if radius is not ... and radius is not None:
                raise exception.NotImplemented(
                    "Interpolating radial data for frequency plots is not implemented."
                )
            omega_in = self._read_frequencies().get("frequencies")
            positions = self._read_positions()
            return _OmegaPlotter(omega_in, omega, config, positions, radius_max)
        if radius_set:
            fitter = self._make_fitter(radius_max, image_correction)
            return _RadialPlotter(fitter, radius)
        else:
            omega_in = self._read_frequencies().get("frequencies")
            if omega_in is None and self._has_positions:
                raise exception.DataMismatch(
                    "The output does not contain frequency data. Set radius=... to plot "
                    "the static interaction against the distance."
                )
            return _OmegaPlotter(omega_in, omega, config)

    def _get_effective_potentials(self, tree, plotter):
        return [
            self._get_effective_potential(selection, plotter)
            for selection in tree.selections()
        ]

    def _get_effective_potential(self, selection, plotter):
        if self._bare_potential_selected(selection):
            return self._get_bare_potential(selection, plotter)
        else:
            return self._get_screened_potential(selection, plotter)

    def _bare_potential_selected(self, selection):
        if select.contains(selection, "bare"):
            return True
        if select.contains(selection, "screened"):
            return False
        return select.contains(selection, "V") or select.contains(selection, "v")

    def _get_bare_potential(self, selection, plotter):
        selection = self._filter_component_from_selection(selection)
        maps = self._create_map("bare")
        potential = self._raw_coulomb.bare_potential_high_cutoff
        selector = index.Selector(maps, potential, reduction=np.average)
        V = convert.to_complex(selector[selection])
        V = plotter.interpolate_bare_if_necessary(V)
        tail = _coulomb_tail(selection)
        return _CoulombPotential("bare", selector.label(selection), V, tail)

    def _get_screened_potential(self, selection, plotter):
        selection = self._filter_component_from_selection(selection)
        maps = self._create_map("screened")
        potential = self._raw_coulomb.screened_potential
        selector = index.Selector(maps, potential, reduction=np.average)
        U = convert.to_complex(selector[selection])
        U = plotter.interpolate_screened_if_necessary(U)
        tail = _coulomb_tail(selection)
        return _CoulombPotential("screened", selector.label(selection), U, tail)

    def _filter_component_from_selection(self, selection):
        return tuple(part for part in selection if part not in {"bare", "screened"})

    def _create_map(self, component):
        spin_map = self._create_spin_map()
        component_map = self._create_component_map()
        if component == "bare" or not self._has_frequencies:
            return {0: spin_map, 1: component_map}
        else:
            return {1: spin_map, 2: component_map}

    def _create_spin_map(self):
        if self._is_collinear:
            spin_map = {
                convert.text_to_string(label): slice(i, i + 1)
                for i, label in enumerate(self._raw_coulomb.spin_labels[:])
            }
            spin_map[None] = spin_map["total"] = slice(0, 2)
        else:
            spin_map = {None: slice(None), "total": slice(None)}
        return spin_map

    def _create_component_map(self):
        wannier_iiii = self._wannier_indices_iiii()
        wannier_ijij = self._wannier_indices_ijij()
        wannier_ijji = self._wannier_indices_ijji()
        return {
            None: wannier_iiii,
            "U": wannier_iiii,
            "u": wannier_ijji,
            "J": wannier_ijij,
            "V": wannier_iiii,
            "v": wannier_ijji,
        }

    def selections(self) -> dict[str, list[str]]:
        """Return a dictionary describing what kind of data are available."""
        spin_map = self._create_spin_map()
        component_map = self._create_component_map()
        return {
            "spin": [str(key) for key in spin_map if key is not None],
            "screening": ["screened", "bare"],
            "potential": [str(key) for key in component_map if key is not None],
        }


@quantity("effective_coulomb")
class EffectiveCoulomb(graph.Mixin):
    """Effective Coulomb interaction U obtained with the constrained random phase approximation (cRPA).

    This class provides post-processing routines to read and visualize first-principles
    results from constrained Random Phase Approximation (cRPA) calculations. After you
    have performed a cRPA calculation using VASP this class can visualize the effective
    Coulomb interaction *U* along the radial or frequency axis. You can use this *U* in
    mean-field theories like DFT+*U* and Dynamical Mean Field Theory (DMFT).

    The cRPA method is essential for strongly correlated materials, where standard Density
    Functional Theory (DFT) often incorrectly predicts a metallic ground state or fails to
    capture magnetic order. You can activate the cRPA calculation in VASP by setting
    :tag:`ALGO` = `CRPAR` in the INCAR file. The method computes the effective Coulomb
    interaction *U* in real space by excluding screening processes within a predefined
    correlated subspace, typically associated with localized orbitals such as *d* or *f*
    states.

    While different flavors of cRPA exist, we recommend using the spectral cRPA (s-cRPA)
    method that you activate by setting :tag:`LSCRPA` = `.TRUE.`. in the INCAR file. This
    approach overcomes significant limitations of earlier cRPA formulations [1]_, in
    particular numerical instabilities for highly occupied correlated shells or unphysical
    results like negative *U* values.

    Set :tag:`LTWO_CENTRE` = `.TRUE.` in the INCAR file to compute the interaction between
    neighboring sites, e.g., for an extended Hubbard model. Use :py:meth:`fit_ohno` to
    describe how it decays with the distance by the Ohno potential and to remove the
    interaction with the periodic images caused by the finite **k**-point mesh. VASP writes
    the dielectric function that this correction uses only for :tag:`ALGO` = `CRPA`. For
    the low-scaling algorithm `CRPAR`, py4vasp estimates it from the decay of *U*.

    References
    ----------
    .. [1] Kaltak, M., *et al.*, Constrained Random Phase Approximation: the spectral
        method, Phys. Rev. B 112, 245102 (2025), https://doi.org/10.1103/m3gh-g6r6
    """

    def __init__(self, source, quantity_name: str = "effective_coulomb"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(cls, raw_coulomb: raw.EffectiveCoulomb) -> "EffectiveCoulomb":
        """Create an EffectiveCoulomb dispatcher from raw data (convenience for testing)."""
        return cls(source=DataSource(raw_coulomb))

    def _handler_factory(self, raw_data):
        return EffectiveCoulombHandler.from_data(raw_data)

    def _is_available(self, raw_data, selection=None, method=None) -> bool:
        # the default to_graph plots the interaction against frequency and needs more
        # than one frequency; a single-frequency calculation cannot be plotted that
        # way. Reading the data works regardless.
        if not is_available_raw(self._quantity_name, raw_data, selection=selection):
            return False
        if method == "to_graph":
            return len(raw_data.frequencies) > 1
        if method == "fit_ohno":
            return not check.is_none(raw_data.positions)
        return True

    def read(self, selection: str | None = None) -> dict[str, np.ndarray]:
        """Convert the effective Coulomb object to a dictionary representation.

        The integrals are evaluated over 4 Wannier functions. For the bare Coulomb
        interaction, these integrals can be computed with either a high :tag:`ENCUT`
        or low cutoff :tag:`ENCUTGW` that you set in the INCAR file. The screened Coulomb
        interaction is evaluated with the dielectric function and will have smaller
        values than the bare Coulomb potential. If you set :tag:`LTWO_CENTRE` = `.TRUE.`
        in the INCAR file, the Coulomb interactions are evaluated also at neighboring
        cells.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.

        Returns
        -------
        -
            A dictionary containing the effective Coulomb interaction data. In particular,
            it includes the bare Coulomb interaction with high and low cutoffs, the screened
            Coulomb interaction, and optionally the frequencies and positions at which the
            interactions are evaluated. If VASP wrote it to the HDF5 file, the dictionary
            also contains the macroscopic dielectric function that screens the interaction
            at large distances. It excludes the screening in the correlated subspace.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            EffectiveCoulombHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict[str, np.ndarray]:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection)

    def to_graph(
        self,
        selection: str = "U J V",
        omega: EllipsisType | Annotated[ArrayLike, slicing.Shape(float)] | None = None,
        radius: EllipsisType | Annotated[ArrayLike, slicing.Shape(float)] | None = None,
        radius_max: float | None = None,
        config: interpolate.AAAConfig | None = None,
        image_correction: ImageCorrection = "auto",
    ) -> graph.Graph:
        """Generate a graph representation of the effective Coulomb interaction.

        The method automatically determines the plot type based on which parameters
        are provided:

        - If neither is given: creates a frequency-dependent plot at r=0, which is only
          possible if VASP computed more than one frequency
        - If only omega is given: creates a frequency-dependent plot
        - If only radius/radius_max is given: creates a radial-dependent plot
        - If both omega and radius/radius_max are given: creates a frequency plot for all radii

        Parameters
        ----------
        selection : str
            Specifies which data to plot. Default is "U", "V", and "J". You can also
            select "u" or "v". For collinear calculations, you select a specific spin
            coupling with "up~up" or "up~down". Different choices can be combined, e.g.,
            "U(up~up)" or "J(up~down)". You may prefix the selection with "bare" or
            "screened" to select the bare or screened potential, e.g., "bare(U)". If no
            prefix is given, it is deduced from the selection, e.g., "U" is interpreted
            as "screened(U)".

        omega : ellipsis | ArrayLike | None
            Frequency values for frequency-dependent plots. If not set, or set to
            ellipsis (...), the frequency points along the imaginary axis are used.
            You can also provide specific frequencies on the real axis, then the data
            will be analytically continued and plotted for the selected frequencies.

        radius : ellipsis | ArrayLike | None
            Radial distance values for radial-dependent plots. If not set, the plot
            will be for r=0. If set to ellipsis (...), the radial points used in VASP
            are used. These are the distances to the nearest periodic image, because the
            data repeats in the supercell spanned by the k-point mesh. You can also
            provide specific radii in Å, then the Ohno potential
            U(r) = U(0) / √(1 + (r/δ)²) is fitted to the data and evaluated at the
            selected radii. The graph contains only this curve; add the graph for the
            ellipsis to compare it to the data. By default, the curve does not include
            the interaction with the periodic images but the data of VASP does. Hence,
            the data exceeds the curve more and more toward the boundary of the supercell
            even if the fit is excellent. Use :py:meth:`fit_ohno` to obtain δ and the
            quality of the fit.

        radius_max : float | None
            Maximum radius in Å for radial-dependent plots. If set, all data for radii
            greater than this value will be ignored. In particular, if you provide
            specific radii, only the remaining data enters the fit. For frequency plots,
            the labels show the cells as VASP numbers them from 0 to N - 1, so the last
            cell is a neighbor of the first one.

        config : AAAConfig | None
            Configuration for the analytic continuation of the frequency-dependent data.
            Use this if you need to adjust the parameters of the analytic continuation.

        image_correction : str
            Select how the fit of the Ohno potential accounts for the periodic images of
            the charge: "auto", "file", "fit", or "none". Please read the documentation
            of :py:meth:`fit_ohno` for their meaning. It only affects the curve for
            specific radii but never the data that you obtain with the ellipsis. The
            exchange J does not interact with the periodic images, so it is not corrected.

        Returns
        -------
        -
            A graph object containing the visualization of the effective Coulomb
            interaction data.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this
        method. You can also use your own VASP calculation data if you have it available.

        >>> import numpy as np
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Plot the interaction U and the bare interaction V against the frequency

        >>> calculation.effective_coulomb.plot("U V")
        Graph(series=[Series(x=array(...), y=array(...), label='screened U', ...

        Compare the static interaction at the neighboring cells with the fitted Ohno
        potential. Every call creates one set of data, so add the graphs to combine them

        >>> data = calculation.effective_coulomb.plot("U", radius=...).label("cRPA")
        >>> radius = np.linspace(0, 15)
        >>> fit = calculation.effective_coulomb.plot("U", radius=radius).label("Ohno")
        >>> graph = data + fit
        >>> [series.label for series in graph]
        ['cRPA', 'Ohno']
        """
        return merge_graphs(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            EffectiveCoulombHandler.to_graph,
            omega=omega,
            radius=radius,
            radius_max=radius_max,
            config=config,
            image_correction=image_correction,
        )

    def fit_ohno(
        self,
        selection: str = "U",
        radius_max: float | None = None,
        image_correction: ImageCorrection = "auto",
    ) -> dict[str, dict[str, float | None]]:
        """Fit the Ohno potential to the static effective Coulomb interaction.

        The Ohno potential U(r) = U(0) / √(1 + (r/δ)²) connects the interaction U(0) of
        two electrons at the same site with the screened Coulomb potential e²/(ε r) at
        large distances r. U(0) is taken from the data so that the distance δ is the only
        parameter. The fit needs the interaction at neighboring cells; please set
        :tag:`LTWO_CENTRE` = `.TRUE.` in the INCAR file to compute it.

        VASP evaluates the interaction with a charge that repeats in the supercell spanned
        by the **k**-point mesh. The potential of these periodic images increases the
        interaction, in particular near the boundary of the supercell, and biases the
        fit. Therefore, this method removes it. To this end, it needs to know how strongly
        the material screens the periodic images. The interaction U(0) at the same site
        needs no correction, because VASP already removes the potential of the periodic
        images there.

        Parameters
        ----------
        selection : str
            Specifies which interactions are fitted: the screened "U" or "u" and the bare
            "V" or "v". You can select a spin and combine multiple choices in the same way
            as for :py:meth:`to_graph`. The exchange "J" vanishes at large distances
            instead of decaying like the Coulomb potential, so you cannot select it.

        radius_max : float | None
            Maximum radius in Å. If set, the fit ignores all data for larger radii.

        image_correction : str
            Select how the fit accounts for the periodic images. For the bare interaction,
            "auto" and "file" use that there is no screening (ε = 1).

            - "auto" uses the dielectric function that VASP wrote to the HDF5 file. If it
              is missing, this is the same as "fit".
            - "file" is like "auto" but raises an error if the dielectric function is
              missing. VASP writes it for :tag:`ALGO` = `CRPA` but not for the low-scaling
              algorithms `CRPAR` and `CRPARK`.
            - "fit" assumes an isotropic material and that the same dielectric constant
              e²/(U(0) δ) describes the decay of the Ohno potential and the screening of
              the periodic images. For the bare interaction, you can test whether the
              resulting dielectric constant is close to 1.
            - "none" fits the data as computed by VASP including the periodic images.

            The correction is not valid if you set :tag:`HFRCUT` in the INCAR file,
            because it replaces the treatment of the long-range interaction in VASP.

        Returns
        -------
        -
            For every selected interaction, a dictionary with the results of the fit:

            - "U0" is the interaction U(0) in eV
            - "delta" is the distance δ in Å
            - "epsilon" is the dielectric constant from the HDF5 file that screens the
              periodic images. It is None if it was not given but fitted or if there is no
              correction. For an anisotropic material, it is the inverse of the average of
              1/ε. Because cRPA excludes the screening in the correlated subspace, it is
              smaller than the dielectric constant that an experiment measures.
            - "epsilon_fit" is the dielectric constant e²/(U(0) δ) with which the fitted
              potential decays. Both values agree for a good fit; then "epsilon" is the
              more reliable one because VASP computes it directly.
            - "rms" is the root-mean-square deviation of the fit from the data in eV.

            Not every interaction has the form of the Ohno potential and there is no
            warning if it does not. Do not use the parameters if the two dielectric
            constants deviate from each other or if "rms" is not much smaller than the
            interaction between neighboring sites.

        Examples
        --------
        First, we create some example data so that we can illustrate how to use this
        method. You can also use your own VASP calculation data if you have it available.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Fit the screened interaction to obtain the distance δ and compare the two
        dielectric constants

        >>> fit = calculation.effective_coulomb.fit_ohno()["screened U"]
        >>> print(f"U(0) = {fit['U0']:.2f} eV, δ = {fit['delta']:.2f} Å")
        U(0) = 3.60 eV, δ = 1.01 Å
        >>> print(f"ε = {fit['epsilon']:.2f} (VASP), {fit['epsilon_fit']:.2f} (fit)")
        ε = 3.96 (VASP), 3.97 (fit)

        Without the correction, the periodic images lead to a worse fit

        >>> uncorrected = calculation.effective_coulomb.fit_ohno(image_correction="none")
        >>> print(f"{fit['rms']:.3f} eV < {uncorrected['screened U']['rms']:.3f} eV")
        0.008 eV < 0.057 eV

        Evaluate the fitted potential at any distance, e.g., 20 Å

        >>> potential = calculation.effective_coulomb.ohno_potential(20, fit["delta"])
        >>> print(f"U(20 Å) = {fit['U0'] * potential:.2f} eV")
        U(20 Å) = 0.18 eV

        Select multiple interactions to fit all of them

        >>> fits = calculation.effective_coulomb.fit_ohno("U u V")
        >>> list(fits)
        ['screened U', 'screened u', 'bare V']
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            EffectiveCoulombHandler.fit_ohno,
            radius_max=radius_max,
            image_correction=image_correction,
        )

    def selections(self) -> dict[str, list[str]]:
        """Return a dictionary describing what kind of data are available.

        Returns
        -------
        -
            Dictionary containing available selection options with their possible values.
            Keys include the selection criteria "spin", "screening", and "potential".
        """
        result = merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            EffectiveCoulombHandler.selections,
        )
        return {"effective_coulomb": ["default"], **result}

    def print(self, selection: str | None = None) -> None:
        """Print a string representation of this quantity.

        Parameters
        ----------
        selection : str | None
            Select which source of the quantity is printed. If you select multiple
            sources, py4vasp prints one block per source.
        """
        print(self.__str__(selection))

    def __str__(self, selection: str | None = None) -> str:
        return merge_strings(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            EffectiveCoulombHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    @staticmethod
    def ohno_potential(radius: ArrayLike, delta: float) -> np.ndarray:
        """Ohno potential for given radius/radii and delta.

        The potential is 1 / √(1 + (r/δ)²) so that it is 1 at r=0 and decays like the
        Coulomb potential δ/r for large radii. It is fitted to the effective Coulomb
        interaction to evaluate it at other radii.

        Parameters
        ----------
        radius
            The radial distance(s) in Å at which to evaluate the potential.
        delta
            The distance in Å at which the potential changes from the on-site value to the
            Coulomb potential. The sign is ignored. Use :py:meth:`fit_ohno` to determine
            it for your material.

        Returns
        -------
        -
            The Ohno potential evaluated at the given radius/radii.
        """
        delta = np.abs(delta)
        return delta / np.hypot(radius, delta)

    def _to_database(self) -> dict:
        """Return {quantity[_selection]: handler_result} for database storage."""
        return merge_to_database(
            self._source,
            self._quantity_name,
            EffectiveCoulombHandler.from_data,
            EffectiveCoulombHandler.to_database,
        )

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method not in ("to_graph", "fit_ohno"):
            return []
        selections = self.selections()
        if method == "fit_ohno":
            selections["potential"].remove("J")
        names = ("potential", "screening", "spin")
        return form.axes_from_selections(selections, names)


@dataclass
class _CoulombPotential:
    component: str
    selector_label: str
    strength: ArrayLike
    tail: int
    "The potential decays like this multiple of the one between two charges."

    @property
    def label(self):
        return f"{self.component} {self.selector_label}"

    @property
    def is_bare(self):
        return self.component == "bare"

    @property
    def static_strength(self):
        # if multiple frequencies are present, take only omega = 0
        return self.strength if self.strength.ndim == 1 else self.strength[0]


@dataclass
class _OhnoFit:
    U0: float
    delta: float
    epsilon: float | None
    epsilon_fit: float
    rms: float


class _OhnoFitter:
    """Fits the Ohno potential to the Coulomb interaction at the cells within a cutoff.

    The correction for the periodic images determines where the dielectric constants
    come from that screen the potential of these images."""

    def __init__(self, positions, radius_max, image_correction, dielectric_constants):
        _raise_error_if_unknown_image_correction(image_correction)
        self.radius, self.mask = transform_positions_to_radial(positions, radius_max)
        self._positions = positions
        self._image_correction = image_correction
        self._dielectric_constants = dielectric_constants

    def fit(self, potential):
        self._raise_error_if_no_neighbors()
        U0 = potential.static_strength[0]
        if not np.isfinite(U0) or U0 == 0:
            raise exception.DataMismatch(
                f"The Ohno potential cannot describe '{potential.label}', because there "
                "is no interaction of electrons at the same site."
            )
        constants = self._select_dielectric_constants(potential)
        # VASP takes the average of the inverse dielectric tensor
        epsilon = None if constants is None else float(1 / np.mean(1 / constants))
        images = np.zeros_like(self.radius)
        images_per_delta = np.zeros_like(self.radius)
        if constants is not None:
            images = potential.tail * self._image_potential(constants)
        elif self._has_images(potential):
            # At large distances, the Ohno potential is U0 δ / r and the one of a charge
            # e² / ε r. Hence, δ also determines how strongly the images are screened.
            images_per_delta = self._image_potential() / convert.COULOMB_CONSTANT

        def model(radius, delta):
            ohno_potential = EffectiveCoulomb.ohno_potential(radius, delta)
            return ohno_potential + np.abs(delta) * images_per_delta

        strength = potential.static_strength - images
        (delta,) = numeric.fit_function(model, self.radius, strength / U0)
        residual = U0 * model(self.radius, delta) - strength
        return _OhnoFit(
            U0=float(U0),
            delta=float(np.abs(delta)),
            epsilon=epsilon,
            epsilon_fit=float(
                potential.tail * convert.COULOMB_CONSTANT / (U0 * np.abs(delta))
            ),
            rms=float(np.sqrt(np.mean(residual**2))),
        )

    def _raise_error_if_no_neighbors(self):
        if np.any(self.radius > _RADIUS_TOLERANCE):
            return
        all_radii, _ = transform_positions_to_radial(self._positions, radius_max=None)
        neighbors = all_radii[all_radii > _RADIUS_TOLERANCE]
        if len(neighbors) == 0:
            raise exception.DataMismatch(
                "The fit needs the interaction at neighboring cells but the k-point mesh "
                "contains only a single point."
            )
        raise exception.IncorrectUsage(
            "The fit needs the interaction at neighboring cells. Please set radius_max "
            f"to at least the distance of the nearest one: {np.min(neighbors):.2f} Å.",
            field="radius_max",
        )

    def _has_images(self, potential):
        # without a Coulomb tail, the interaction does not reach the periodic images
        return self._image_correction != "none" and potential.tail != 0

    def _select_dielectric_constants(self, potential):
        "Returns None if the fit does not use any given dielectric constants."
        if not self._has_images(potential) or self._image_correction == "fit":
            return None
        if potential.is_bare:
            return np.ones(3)
        if self._image_correction == "file" and self._dielectric_constants is None:
            raise exception.DataMismatch(
                "The output does not contain the dielectric function that screens the "
                'periodic images. Set image_correction="fit" to determine the dielectric '
                "constant from the decay of the interaction instead."
            )
        constants = self._dielectric_constants
        if constants is not None and not np.all(
            np.isfinite(constants) & (constants > 0)
        ):
            raise exception.DataMismatch(
                f"The dielectric function {constants} cannot screen the periodic images, "
                'because it is not positive. Set image_correction="fit" to determine the '
                "dielectric constant from the decay of the interaction instead."
            )
        return constants

    def _image_potential(self, dielectric_constants=None):
        image_potential = image_potential_at_cells(
            self._positions["positions"],
            self._positions["lattice_vectors"],
            dielectric_constants,
        )
        return image_potential[self.mask]


class _OmegaPlotter:
    def __init__(self, omega_in, omega_out, config, positions=None, radius_max=None):
        self.omega_in = omega_in
        self.interpolate = omega_out is not None and omega_out is not ...
        if omega_in is None:
            raise exception.DataMismatch("The output does not contain frequency data.")
        if positions is not None and not positions:
            raise exception.DataMismatch("The output does not contain position data.")
        self.omega_out = omega_out if self.interpolate else omega_in
        self.xlabel = "ω (eV)" if self.interpolate else "Im(ω) (eV)"
        self.config = config
        if positions is not None:
            self.positions = positions["positions"]
            _, self.mask = transform_positions_to_radial(positions, radius_max)

    def interpolate_bare_if_necessary(self, potential):
        num_omega = len(self.omega_out)
        return np.broadcast_to(potential, (num_omega,) + potential.shape)

    def interpolate_screened_if_necessary(self, potential):
        if not self.interpolate:
            return potential
        return numeric.analytic_continuation(
            self.omega_in,
            potential.T,
            self.omega_out,
            config=self.config,
        ).T

    def make_all_series(self, potentials):
        if hasattr(self, "positions"):
            return [
                self._make_one_series(potential, position=position)
                for potential in potentials
                for position in self.positions[self.mask]
            ]
        else:
            return [self._make_one_series(potential) for potential in potentials]

    def _make_one_series(self, potential, position=None):
        if position is None:
            position_index = 0
            suffix = ""
        else:
            lookup = np.all(self.positions == position, axis=1)
            position_index = np.squeeze(np.where(lookup))
            suffix = f" @ {position}"
        omega = self.omega_out.real if self.interpolate else self.omega_out.imag
        label = f"{potential.label}{suffix}"
        if potential.strength.ndim == 1:
            strength = potential.strength
        else:
            strength = potential.strength[:, position_index]
        return graph.Series(omega, strength.real, label=label)


class _RadialPlotter:
    xlabel = "Radius (Å)"

    def __init__(self, fitter, radius=...):
        self._fitter = fitter
        self._draw_fit = radius is not None and radius is not ...
        self._radius = radius

    def interpolate_bare_if_necessary(self, potential):
        return self._select_cells(potential)

    def interpolate_screened_if_necessary(self, potential):
        return self._select_cells(potential)

    def _select_cells(self, potential):
        return potential.real[..., self._fitter.mask]

    def make_all_series(self, potentials):
        return [self._make_one_series(potential) for potential in potentials]

    def _make_one_series(self, potential):
        if not self._draw_fit:
            radius = self._fitter.radius
            strength = potential.static_strength
            return graph.Series(radius, strength, label=potential.label, marker="*")
        fit = self._fitter.fit(potential)
        strength = fit.U0 * EffectiveCoulomb.ohno_potential(self._radius, fit.delta)
        return graph.Series(self._radius, strength, label=potential.label)


def _coulomb_tail(selection, sign=1):
    """Number of charge pairs that interact at large distances.

    U, u, V, and v are interactions of two charge densities. In contrast, the exchange J
    is the one of two overlaps of different Wannier states. Because these are orthogonal,
    the overlaps have no charge and J vanishes instead of decaying like 1/r."""
    if any(part == "J" for part in selection):
        return 0
    operations = (part for part in selection if isinstance(part, select.Operation))
    operation = next(operations, None)
    if operation is None:
        return sign
    # The right operand contains all remaining operations but the operator only applies
    # to the first of them, because index.Selector evaluates them from left to right.
    left = 0 if operation.unary() else _coulomb_tail(operation.left_operand, sign)
    right_sign = -1 if operation.operator == "-" else 1
    return left + _coulomb_tail(operation.right_operand, right_sign)


def _raise_error_if_no_coulomb_tail(potential):
    if potential.tail != 0:
        return
    raise exception.IncorrectUsage(
        f"The Ohno potential does not describe '{potential.label}', because it decays "
        "faster than the Coulomb interaction of two charges. Select U, u, V, or v.",
        field="selection",
    )


def _raise_error_if_unknown_image_correction(image_correction):
    if image_correction in _IMAGE_CORRECTIONS:
        return
    choices = ", ".join(f'"{choice}"' for choice in _IMAGE_CORRECTIONS)
    raise exception.IncorrectUsage(
        f"The image correction {image_correction!r} is not implemented. "
        f"{suggest.did_you_mean(image_correction, _IMAGE_CORRECTIONS)}"
        f"Please select one of {choices}.",
        field="image_correction",
    )


def transform_positions_to_radial(positions, radius_max):
    if not positions:
        raise exception.DataMismatch("The output does not contain position data.")
    radius = _nearest_image_distance(
        positions["positions"], positions["lattice_vectors"]
    )
    if radius_max is None:
        return radius, slice(None)
    # equivalent cells have the same distance only up to rounding errors
    mask = radius <= radius_max + _RADIUS_TOLERANCE
    return radius[mask], mask


def image_potential_at_cells(positions, lattice_vectors, dielectric_constants=None):
    """Potential in eV that the periodic images of a unit charge create in every cell.

    VASP evaluates the Coulomb interaction with a charge that repeats in the supercell
    spanned by the k-point mesh. This is the contribution of all but the nearest one.
    """
    nearest = nearest_images(positions, lattice_vectors, dielectric_constants)
    supercell = _supercell(positions, lattice_vectors)
    return ewald.image_potential(nearest, supercell, dielectric_constants)


def nearest_images(positions, lattice_vectors, dielectric_constants=None):
    "Vectors in Å to every cell from the closest periodic image of the origin."
    candidates = _periodic_images(positions, lattice_vectors)
    distances = np.linalg.norm(candidates, axis=-1)
    if dielectric_constants is None:
        screened_distances = distances
    else:
        screened_distances = np.linalg.norm(
            candidates / np.sqrt(dielectric_constants), axis=-1
        )
    # If several images are at the same distance, the one with the strongest interaction
    # is the one that is closest in the metric of the dielectric tensor.
    is_nearest = distances <= np.min(distances, axis=0) + _RADIUS_TOLERANCE
    index = np.argmin(np.where(is_nearest, screened_distances, np.inf), axis=0)
    return candidates[index, np.arange(len(index))]


def _nearest_image_distance(positions, lattice_vectors):
    "Distance of every cell to the closest periodic image of the origin."
    candidates = _periodic_images(positions, lattice_vectors)
    return np.min(np.linalg.norm(candidates, axis=-1), axis=0)


def _supercell(positions, lattice_vectors):
    """The Wannier functions repeat in the supercell spanned by the k-point mesh.

    VASP numbers the cells from 0 to N - 1 along each lattice vector, where N is the
    number of k points in that direction.
    """
    mesh = np.max(positions, axis=0) + 1
    return mesh[:, np.newaxis] * lattice_vectors


def _periodic_images(positions, lattice_vectors):
    """Vectors to every cell from all the images of the origin that may be the nearest.

    The last cell is adjacent to the first one, because the supercell is periodic. The
    result has the shape (number of images, number of positions, 3).
    """
    mesh = np.max(positions, axis=0) + 1
    supercell = _supercell(positions, lattice_vectors)
    fractional = positions / mesh
    fractional = fractional - np.rint(fractional)
    # Wrapping the coordinates finds the nearest image only for orthogonal cells, but
    # no image farther away than the wrapped one needs to be considered.
    farthest = np.max(np.linalg.norm(fractional @ supercell, axis=-1))
    counts = _replica_counts(supercell, farthest)
    shifts = itertools.product(*[range(-count, count + 1) for count in counts])
    return np.array([(fractional + shift) @ supercell for shift in shifts])
