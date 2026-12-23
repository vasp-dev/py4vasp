# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
from __future__ import annotations

import copy
import dataclasses
from typing import Any, Iterable, List

import numpy as np
from numpy.typing import ArrayLike

from py4vasp import exception
from py4vasp._calculation import projector
from py4vasp._calculation._dispersion import DispersionHandler
from py4vasp._calculation.dispatch import (
    DataSource,
    check_single_step,
    count_steps,
    is_available_raw,
    merge_default,
    merge_strings,
    merge_to_database,
    quantity,
    selections_with_axes,
    slice_steps,
)
from py4vasp._calculation.kpoint import KpointHandler
from py4vasp._calculation.projector import ProjectorHandler
from py4vasp._raw import data as raw
from py4vasp._raw.models import BandModel
from py4vasp._third_party import graph
from py4vasp._util import (
    check,
    documentation,
    form,
    import_,
    index,
    select,
    slicing,
)

pd = import_.optional("pandas")

_OCCUPATION_CUTOFF = 1e-2

# Cartesian axis (x=0, y=1, z=2) corresponding to each accepted spin-component token.
_SPIN_TOKEN_TO_CARTESIAN_AXIS = {
    "x": 0,
    "sigma_x": 0,
    "sigma_1": 0,
    "y": 1,
    "sigma_y": 1,
    "sigma_2": 1,
    "z": 2,
    "sigma_z": 2,
    "sigma_3": 2,
}
_SPIN_COMPONENT_AXIS = form.choice_axis(
    "spin_component",
    [
        form.token(f"sigma_{axis}", [axis, f"sigma_{index}"])
        for index, axis in enumerate("xyz", start=1)
    ],
)


class BandHandler:
    """Handler for electronic band structure data."""

    def __init__(self, raw_band: raw.Band):
        self._raw_band = raw_band

    @classmethod
    def from_data(cls, raw_band: raw.Band) -> "BandHandler":
        return cls(raw_band)

    def __str__(self) -> str:
        return f"""
{"spin polarized" if self._is_collinear() else ""} band data:
    {self._raw_band.dispersion.eigenvalues.shape[1]} k-points
    {self._raw_band.dispersion.eigenvalues.shape[2]} bands
{str(self._projector())}
    """.strip()

    def to_dict(self, selection=None, fermi_energy=None) -> dict[str, Any]:
        dispersion = self._dispersion().to_dict()
        eigenvalues = dispersion.pop("eigenvalues")
        return {
            **dispersion,
            "fermi_energy": self._raw_band.fermi_energy,
            **self._shift_dispersion_by_fermi_energy(eigenvalues, fermi_energy),
            **self._read_occupations(),
            **self._read_projections(selection),
        }

    def to_database(self, selection=None, fermi_energy=None) -> BandModel:
        occupations = self._read_occupations()
        num_total_occupied = occupations.get("occupations", None)
        num_checked_bands = None
        if num_total_occupied is not None:
            num_checked_bands = np.shape(num_total_occupied)[-1]
            num_total_occupied = int(
                np.max(np.sum(num_total_occupied > _OCCUPATION_CUTOFF, axis=-1))
            )
        num_occupied_up = occupations.get("occupations_up", None)
        num_occupied_down = occupations.get("occupations_down", None)
        if num_occupied_up is not None:
            num_checked_bands = np.shape(num_occupied_up)[-1]
            num_occupied_up = int(
                np.max(np.sum(num_occupied_up > _OCCUPATION_CUTOFF, axis=-1))
            )
        if num_occupied_down is not None:
            num_occupied_down = int(
                np.max(np.sum(num_occupied_down > _OCCUPATION_CUTOFF, axis=-1))
            )

        raw_fermi_energy = (
            self._raw_band.fermi_energy
            if not check.is_none(self._raw_band.fermi_energy)
            else None
        )

        dispersion = self._dispersion().to_database()

        return BandModel(
            num_considered_bands=num_checked_bands,
            num_occupied_bands=num_total_occupied,
            num_occupied_bands_up=num_occupied_up,
            num_occupied_bands_down=num_occupied_down,
            fermi_energy_raw=raw_fermi_energy,
            fermi_energy=fermi_energy or raw_fermi_energy,
            eigenvalue_min=dispersion.eigenvalue_min,
            eigenvalue_max=dispersion.eigenvalue_max,
            eigenvalue_min_up=dispersion.eigenvalue_min_up,
            eigenvalue_max_up=dispersion.eigenvalue_max_up,
            eigenvalue_min_down=dispersion.eigenvalue_min_down,
            eigenvalue_max_down=dispersion.eigenvalue_max_down,
        )

    def to_graph(self, selection=None, fermi_energy=None, width=0.5) -> graph.Graph:
        projections = self._projections(selection, width)
        result = self._dispersion().plot(projections)
        result = self._shift_series_by_fermi_energy(result, fermi_energy)
        result.ylabel = "Energy (eV)"
        return result

    def to_frame(self, selection=None, fermi_energy=None):
        return pd.DataFrame(self._extract_relevant_data(selection, fermi_energy))

    def to_quiver(self, selection, normal=None, supercell=None) -> graph.Graph:
        reciprocal_lattice_vectors = self._kpoint()._reciprocal_lattice_vectors()
        nkp1, nkp2, cut = self._kmesh()
        plot_plane = slicing.plane(
            reciprocal_lattice_vectors, cut, normal, axis_labels=("b1", "b2", "b3")
        )
        options = {
            "lattice": plot_plane,
            "supercell": slicing.parse_supercell(supercell, dimension=2),
        }
        self._projector().raise_error_if_orbitals_mislabeled(selection)
        selector = self._make_selector(self._raw_band.projections)
        tree = select.Tree.from_selection(selection)
        quiver_plots = [
            graph.Contour(
                **self._quiver_plot(selector, sel, nkp1, nkp2, plot_plane), **options
            )
            for sel in tree.selections()
        ]
        return graph.Graph(quiver_plots, title="Spin Texture")

    def selections(self) -> dict:
        return self._projector().selections()

    def _is_collinear(self):
        return len(self._raw_band.dispersion.eigenvalues) == 2

    def _is_noncollinear(self):
        assert not check.is_none(self._raw_band.projections)
        return len(self._raw_band.projections) == 4

    def _dispersion(self):
        return DispersionHandler.from_data(self._raw_band.dispersion)

    def _projector(self):
        return ProjectorHandler.from_data(self._raw_band.projectors)

    def _kpoint(self):
        return KpointHandler.from_data(self._raw_band.dispersion.kpoints)

    def _projections(self, selection, width):
        if selection is None:
            return None
        check.raise_error_if_not_number(
            width, "Width of fat band structure must be a number."
        )
        projections = self._read_projections(selection)
        spin_projections = projections.get(projector.SPIN_PROJECTION, [])
        for label, weight in projections.items():
            if label == projector.SPIN_PROJECTION or label in spin_projections:
                continue
            weight *= width
        return projections

    def _read_projections(self, selection):
        return self._projector().project(selection, self._raw_band.projections)

    def _read_occupations(self):
        if self._is_collinear():
            return {
                "occupations_up": self._raw_band.occupations[0],
                "occupations_down": self._raw_band.occupations[1],
            }
        else:
            return {"occupations": self._raw_band.occupations[0]}

    def _shift_dispersion_by_fermi_energy(self, eigenvalues, fermi_energy):
        shifted = self._shift_array_by_fermi_energy(eigenvalues, fermi_energy)
        if len(shifted) == 2:
            return {"bands_up": shifted[0], "bands_down": shifted[1]}
        else:
            return {"bands": shifted[0]}

    def _shift_series_by_fermi_energy(self, g, fermi_energy):
        for series in g.series:
            series.y = self._shift_array_by_fermi_energy(series.y, fermi_energy)
        return g

    def _shift_array_by_fermi_energy(self, array, fermi_energy):
        if fermi_energy is None:
            fermi_energy = self._raw_band.fermi_energy
        else:
            check.raise_error_if_not_fermi_energy(fermi_energy)
        return array - fermi_energy

    def _extract_relevant_data(self, selection, fermi_energy):
        need_to_be_repeated = ("kpoint_distances", "kpoint_labels")
        relevant_keys = (
            "bands",
            "bands_up",
            "bands_down",
            "occupations",
            "occupations_up",
            "occupations_down",
        )
        data = {}
        for key, value in self.to_dict(selection, fermi_energy).items():
            if key in need_to_be_repeated:
                data[key] = np.repeat(value, self._raw_band.occupations[0].shape[-1])
            if key in relevant_keys:
                data[key] = _to_series(value)
        for key, value in self._read_projections(selection).items():
            if key == projector.SPIN_PROJECTION:
                continue
            data[key] = _to_series(value)
        return data

    def _kmesh(self):
        try:
            nkpx = self._raw_band.dispersion.kpoints.number_x
            nkpy = self._raw_band.dispersion.kpoints.number_y
            nkpz = self._raw_band.dispersion.kpoints.number_z
            if nkpx == 1:
                return (nkpy, nkpz, "a")
            elif nkpy == 1:
                return (nkpx, nkpz, "b")
            elif nkpz == 1:
                return (nkpx, nkpy, "c")
            else:
                raise exception.DataMismatch(
                    f"For spin texture visualisation, the plane normal (a,b,c) to the desired cutting plane must have exactly 1 k-point, but the k-point mesh is {nkpx},{nkpy},{nkpz}. Please adjust the KPOINTS file and re-run VASP."
                )
        except exception.NoData:
            raise exception.DataMismatch(
                "For spin texture visualisation, a k-point grid is assumed, but could not be found for this VASP run."
            )

    def _quiver_plot(self, selector, selection, nkp1, nkp2, plot_plane):
        data = selector[selection]
        axes = _spin_axes_from_selection(selection)
        # Embed the two selected spin components into a 3D Cartesian vector so
        # that _project_vectors_to_plane can rotate them into the plot frame.
        embedded = np.zeros((3, data.shape[1]), dtype=data.dtype)
        embedded[list(axes)] = data
        # VASP stores k-points with kx as the fastest-varying (innermost) index.
        # Reshape in VASP storage order (slow, fast) then transpose to align with
        # the (grid_a, grid_b) layout expected by the plot pipeline.
        embedded = embedded.reshape(3, nkp2, nkp1).transpose(0, 2, 1)
        projected = slicing._project_vectors_to_plane(plot_plane, embedded)
        return {"data": projected, "label": selector.label(selection)}

    def _make_selector(self, projections):
        maps = self._projector().to_dict()
        maps = {
            1: maps["atom"],
            2: maps.get("orbital", {}),
            0: self._spin_map(maps["spin"]),
            4: self._band_map(projections.shape[-1]),
        }
        return index.Selector(
            maps, projections, reduction=_ToQuiverReduction, use_number_labels=True
        )

    def _spin_map(self, spin_map):
        if "sigma_x" not in spin_map:
            raise exception.DataMismatch(
                "System is not noncollinear which is required to visualize spin texture."
            )
        return {
            "sigma_x~sigma_y": slice(1, 3),
            "sigma_x~sigma_z": slice(1, 4, 2),
            "sigma_y~sigma_z": slice(2, 4),
            "x~y": slice(1, 3),
            "x~z": slice(1, 4, 2),
            "y~z": slice(2, 4),
            "sigma_1~sigma_2": slice(1, 3),
            "sigma_1~sigma_3": slice(1, 4, 2),
            "sigma_2~sigma_3": slice(2, 4),
        }

    def _band_map(self, num_bands):
        return {"band": {i + 1: i for i in range(num_bands)}}


@quantity("band")
class Band(graph.Mixin):
    """The band structure contains the **k** point resolved eigenvalues.

    The most common use case of this class is to produce the electronic band
    structure along a path in the Brillouin zone used in a non self consistent
    VASP calculation. In some cases you may want to use the `to_dict` function
    just to obtain the eigenvalue and projection data though in that case the
    **k**-point distances that are calculated are meaningless.

    Examples
    --------
    First, we create some example data so that you can follow along. Alternatively, you
    can use your own data if you have run VASP and construct `calculation` from it.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()

    To produce band structure plot use, please check the `to_graph` function for
    a more detailed documentation.

    >>> calculation.band.plot()
    Graph(series=[Series(x=array(...), y=array(...), label='bands', ...)],
        ..., xticks={...}, ..., ylabel='Energy (eV)', ...)

    For your own postprocessing, you can read the band data into a Python dictionary

    >>> calculation.band.read()
    {'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': np.float64(1.3), 'bands': array(...),
        'occupations': array(...)}

    These methods take additional selections, if you used VASP with :tag:`LORBIT`.
    You can inspect possible choices with

    >>> calculation.band.selections()
    {'band': ['default', 'kpoints_opt', 'kpoints_wan', 'qp', 'qp_linearized', 'qp_zeros'],
        'atom': [...], 'orbital': [...], 'spin': [...]}
    """

    _step_selection = "single"
    "Indexing selects one step of a history, e.g. of a GW run; see __getitem__."

    def __init__(self, source, quantity_name="band"):
        self._source = source
        self._quantity_name = quantity_name
        self._steps = None

    @classmethod
    def from_data(cls, raw_band):
        return cls(source=DataSource(raw_band))

    def __getitem__(self, steps) -> "Band":
        """Select one step of data written as a history.

        The "qp" sources store the quasiparticle energies of every GW iteration, so
        they have the steps as an additional dimension. Sources without a history are
        not affected. Without a selection, the last step is used.

        Parameters
        ----------
        steps : int
            The GW iteration you want to read, 0 being the energies the run started
            from. Only a single step can be selected, because the band structure of
            one step is what the methods of this class report.

        Returns
        -------
        -
            A band structure reporting the selected step.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Without a selection you obtain the last iteration, where the conduction band
        minimum sits half the quasiparticle gap above the Fermi energy

        >>> final = calculation.band.read("qp")
        >>> round(min(final["bands"][final["occupations"] < 0.5]), 1)
        np.float64(1.7)

        Step 0 holds the eigenvalues the GW run started from, so it still shows the
        smaller gap of the underlying DFT calculation

        >>> start = calculation.band[0].read("qp")
        >>> round(min(start["bands"][start["occupations"] < 0.5]), 1)
        np.float64(1.3)
        """
        new = copy.copy(self)
        new._steps = check_single_step(steps)
        return new

    def _handler_factory(self, raw):
        return BandHandler.from_data(_select_step(raw, self._steps))

    def _is_available(self, raw_data, selection=None, method=None) -> bool:
        # to_quiver plots the spin texture, which needs the optional projections and
        # a noncollinear calculation (projections has a leading dimension of 4). It
        # selects the components via the projector information, so that has to be
        # present too. The other methods work without any projector data; they only
        # require it when the user asks for a projection with their selection.
        if not is_available_raw(self._quantity_name, raw_data, selection=selection):
            return False
        if method == "to_quiver":
            return (
                not check.is_none(raw_data.projections)
                and len(raw_data.projections) == 4
                and projector.has_projector_data(raw_data.projectors)
            )
        return True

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
            BandHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    @documentation.format(
        selection_doc=projector.selection_doc,
        selections_example=projector.selections_example,
    )
    def read(
        self, selection: str | None = None, fermi_energy: float | None = None
    ) -> dict:
        """Read the data into a dictionary.

        You may use this data for your own postprocessing tools. Sometimes you may
        want to choose different representations of the electronic band structure or
        you want to use the electronic eigenvalues and occupations to compute integrals
        over the Brillouin zone.

        Parameters
        ----------
        {selection_doc}
        fermi_energy : float | None
            Overwrite the Fermi energy of the band structure calculation with a more
            accurate one from a different calculation. This is recommended for metallic
            systems where the Fermi energy may be significantly different.

        Returns
        -------
        dict
            Contains the **k**-point path for plotting band structures with the
            eigenvalues shifted to bring the Fermi energy to 0. If available
            and a selection is passed, the projections of these bands on the
            selected projectors are included. If you specified **k**-point labels
            in the KPOINTS file, these are returned as well.

        Examples
        --------
        We create some example data so that you can follow along. Alternatively, you can
        use your own data if you have run VASP and construct `calculation` from it.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> collinear_calculation = demo.calculation(selection="collinear")
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        {selections_example}
        Return the **k** points, the electronic eigenvalues, and the Fermi energy as
        a Python dictionary

        >>> calculation.band.read()
        {{'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': np.float64(1.3), 'bands': array(...),
            'occupations': array(...)}}

        Select the p orbitals of the first atom in the POSCAR file:

        >>> calculation.band.read(selection="1(p)")
        {{'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': np.float64(1.3), 'bands': array(...),
            'occupations': array(...), 'Sr_1_p': array(...)}}

        Select the d orbitals of Sr and Ti:

        >>> calculation.band.read("d(Sr, Ti)")
        {{'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': np.float64(1.3), 'bands': array(...),
            'occupations': array(...), 'Sr_d': array(...), 'Ti_d': array(...)}}

        For collinear calculations, the spin channels are treated separately

        >>> collinear_calculation.band.read()
        {{'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': ..., 'bands_up': array(...),
            'bands_down': array(...), 'occupations_up': array(...),
            'occupations_down': array(...)}}

        You can also select particular spin channels, for example the spin-up contribution
        of the first three atoms combined

        >>> collinear_calculation.band.read("up(1:3)")
        {{'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': ..., 'bands_up': array(...),
            'bands_down': array(...), 'occupations_up': array(...),
            'occupations_down': array(...), '1:3_up': array(...)}}

        For noncollinear calculations, the resulting dictionary has the same structure
        as for the nonpolarized case

        >>> noncollinear_calculation.band.read()
        {{'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': ..., 'bands': array(...),
            'occupations': array(...)}}

        If you want to investigate the spin projection of the bands, you can select
        particular spin components. Here, we select the x and z components of the spin

        >>> noncollinear_calculation.band.read("sigma_x, sigma_z")
        {{'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': ..., 'bands': array(...),
            'occupations': array(...), 'sigma_x': array(...), 'sigma_z': array(...),
            'is_spin_projection': ['sigma_x', 'sigma_z']}}

        Add the contribution of three d orbitals

        >>> calculation.band.read("dxy + dxz + dyz")
        {{'kpoint_distances': array(...), 'kpoint_labels': [...],
            'fermi_energy': np.float64(1.3), 'bands': array(...),
            'occupations': array(...), 'dxy + dxz + dyz': array(...)}}

        Read the band structure generated by the **k**-point mesh in the KPOINTS_OPT
        file

        >>> calculation.band.read("kpoints_opt")  # doctest: +SKIP
        {{'kpoint_distances': array(...), 'kpoint_labels': ..., 'fermi_energy': ...,
            'bands': array(...), 'occupations': array(...)}}
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            BandHandler.to_dict,
            fermi_energy=fermi_energy,
        )

    def to_dict(
        self, selection: str | None = None, fermi_energy: float | None = None
    ) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection=selection, fermi_energy=fermi_energy)

    @documentation.format(
        selection_doc=projector.selection_doc,
        selections_example=projector.selections_example,
    )
    def to_graph(
        self,
        selection: str | None = None,
        fermi_energy: float | None = None,
        width: float = 0.5,
    ) -> graph.Graph:
        """Read the data and generate a graph.

        On the x axis, we show the **k** points as distances from the previous ones.
        This representation makes sense, if you selected a line mode in the KPOINTS
        file. When you provide labels for the **k** points those will be added in the
        plot. We show all bands included in the calculation :tag:`NBANDS`.

        If you used the code with :tag:`LORBIT`, you can also plot the projected band
        structure. Here, each band will have a linewidth proportional to the projection
        of the band on reference orbitals. The maximum width is adjustable with an
        argument.

        Parameters
        ----------
        {selection_doc}
        fermi_energy : float | None
            Overwrite the Fermi energy of the band structure calculation with a more
            accurate one from a different calculation. This is recommended for metallic
            systems where the Fermi energy may be significantly different.
        width : float
            Specifies the width (in eV) of the fatbands if a selection of projections is
            specified. If the projection amounts to 100%, the line will be drawn with
            this width.

        Returns
        -------
        Graph
            Figure containing the spin-up and spin-down bands. If a selection
            is provided the width of the bands represents the projections of the
            bands onto the specified projectors.

        Examples
        --------
        We create some example data so that you can follow along. Alternatively, you can
        use your own data if you have run VASP and construct `calculation` from it.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> collinear_calculation = demo.calculation(selection="collinear")
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        {selections_example}
        Plot the band structure with possible **k** point labels if they have been
        provided in the KPOINTS file

        >>> calculation.band.to_graph()
        Graph(series=[Series(x=array(...), y=array(...), label='bands', ...)],
            ..., xticks={{...}}, ..., ylabel='Energy (eV)', ...)

        Select the p orbitals of the first atom in the POSCAR file:

        >>> calculation.band.to_graph(selection="1(p)")
        Graph(series=[Series(..., label='Sr_1_p', weight=array(...), ...)], ...)

        Select the d orbitals of Sr and Ti:

        >>> calculation.band.to_graph("d(Sr, Ti)")
        Graph(series=[Series(..., label='Sr_d', ...), Series(..., label='Ti_d', ...)], ...)

        For collinear calculations, the spin channels are treated separately

        >>> collinear_calculation.band.to_graph()
        Graph(series=[Series(..., label='up', ...), Series(..., label='down', ...)], ...)

        You can also select particular spin channels, for example the spin-up contribution
        of the first three atoms combined

        >>> collinear_calculation.band.to_graph("up(1:3)")
        Graph(series=[Series(..., label='1:3_up', ...)], ...)

        For noncollinear calculations, the resulting dictionary has the same structure
        as for the nonpolarized case

        >>> noncollinear_calculation.band.to_graph()
        Graph(series=[Series(..., label='bands', ...)], ...)

        If you want to investigate the spin projection of the bands, you can select
        particular spin components. Here, we select the x component of the spin

        >>> noncollinear_calculation.band.to_graph("sigma_x")
        Graph(series=[Series(..., label='sigma_x', ...)], ...)

        Add the contribution of three d orbitals

        >>> calculation.band.to_graph("dxy + dxz + dyz")
        Graph(series=[Series(..., label='dxy + dxz + dyz', ...)], ...)

        Read the band structure generated by the **k**-point mesh in the KPOINTS_OPT
        file

        >>> calculation.band.to_graph("kpoints_opt")  # doctest: +SKIP
        Graph(series=[Series(..., label='bands', ...)], ...)

        If you use projections, you can also adjust the width of the lines. Passing
        the argument `width=1.0` increases the maximum linewidth to 1 eV

        >>> calculation.band.to_graph("d", width=1.0)
        Graph(series=[Series(..., label='d', weight=array(...), ...)], ...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            BandHandler.to_graph,
            fermi_energy=fermi_energy,
            width=width,
        )

    @documentation.format(
        selection_doc=projector.selection_doc,
        selections_example=projector.selections_example,
    )
    def to_frame(self, selection=None, fermi_energy=None):
        """Read the data into a DataFrame.

        Each row describes one band at one **k** point. The rows are ordered by **k**
        point: first all bands of the first **k** point, then all bands of the second one,
        and so on. A high-symmetry point that the path visits twice occurs twice.

        Parameters
        ----------
        {selection_doc}
        fermi_energy : float
            Overwrite the Fermi energy of the band structure calculation with a more
            accurate one from a different calculation. This is recommended for metallic
            systems where the Fermi energy may be significantly different.

        Returns
        -------
        pd.DataFrame
            Contains the eigenvalues and corresponding occupations for all k-points and
            bands. The eigenvalues are in eV and shifted to bring the Fermi energy to 0;
            pass ``fermi_energy=0`` to obtain the values without this shift. If a selection string is given, in addition the orbital projections
            on these bands are returned.

        Examples
        --------
        We create some example data so that you can follow along. Alternatively, you can
        use your own data if you have run VASP and construct `calculation` from it.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> collinear_calculation = demo.calculation(selection="collinear")
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        {selections_example}
        Get the band structure of all bands without projections

        >>> calculation.band.to_frame()
           kpoint_distances kpoint_labels  bands  occupations
        0  ...

        The first rows contain the lowest bands at the first **k** point

        >>> calculation.band.to_frame().head(3)
           kpoint_distances kpoint_labels  bands  occupations
        0               0.0             Γ  -5.30          1.0
        1               0.0             Γ  -4.71          1.0
        2               0.0             Γ  -3.82          1.0

        Select the p orbitals of the first atom in the POSCAR file:

        >>> calculation.band.to_frame(selection="1(p)")
           kpoint_distances kpoint_labels  bands  occupations  Sr_1_p
        0  ...

        Select the d orbitals of Sr and Ti:

        >>> calculation.band.to_frame("d(Sr, Ti)")
           kpoint_distances kpoint_labels  bands  occupations  Sr_d  Ti_d
        0  ...

        For collinear calculations, the spin channels are treated separately

        >>> collinear_calculation.band.to_frame()
           kpoint_distances kpoint_labels  ...  occupations_up  occupations_down
        0  ...

        You can also select particular spin channels, for example the spin-up contribution
        of the first three atoms combined

        >>> collinear_calculation.band.to_frame("up(1:3)")
           kpoint_distances kpoint_labels  ...  occupations_down  1:3_up
        0  ...

        For noncollinear calculations, the resulting DataFrame has the same structure
        as for the nonpolarized case

        >>> noncollinear_calculation.band.to_frame()
           kpoint_distances kpoint_labels  bands  occupations
        0  ...

        If you want to investigate the spin projection of the bands, you can select
        particular spin components. Here, we select the x and z components of the spin

        >>> noncollinear_calculation.band.to_frame("sigma_x, sigma_z")
           kpoint_distances kpoint_labels  bands  occupations  sigma_x  sigma_z
        0  ...

        Add the contribution of three d orbitals

        >>> calculation.band.to_frame("dxy + dxz + dyz")
           kpoint_distances kpoint_labels  bands  occupations  dxy + dxz + dyz
        0  ...
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            BandHandler.to_frame,
            fermi_energy=fermi_energy,
        )

    @documentation.format(selections_example=projector.selections_example)
    def to_quiver(
        self,
        selection: str,
        normal: slicing.Normal | None = None,
        supercell: slicing.PlaneSupercell | None = None,
    ) -> graph.Graph:
        """Generate a quiver plot of spin texture.

        Note that plotting the spin texture requires a special setup of the VASP
        calculation. You need to run a noncollinear calculation and a suitable
        **k**-point mesh. The **k**-point mesh must be a regular two-dimensional grid,
        i.e. one of the three reciprocal lattice directions must not be sampled
        (1 in that direction). py4vasp will check this condition and raise an error if
        it is not fulfilled.

        The spin texture is represented by arrows in a plane in reciprocal space. The
        plane is defined by the two reciprocal lattice vectors that are sampled by the
        **k**-point mesh. The normal of this plane can be rotated to align with a
        Cartesian axis if desired. The arrows represent the spin expectation value
        at each **k** point. You can select which components of the spin are shown
        and which bands are included. You can also select particular atoms and orbitals.

        Parameters
        ----------
        selection : str
            A string specifying the components of the spin and the bands to be included
            in the plot. This must be provided and py4vasp will raise an error if it is
            not in the correct format. The selection string has the following structure:

               <spin_component>~<spin_component>(band=<band_index>)

            where <spin_component> is one of "sigma_x", "sigma_y", or "sigma_z", and
            <band_index> is the index of the band to be included (1-based). For the
            spin component, you can also use the alias "x", "y", or "z" and "sigma_1",
            "sigma_2", or "sigma_3".

            In addition, you can project onto particular atoms and orbitals similar to
            the other methods in this class:

            -   To specify the **atom**, you can either use its element name (Si, Al, ...)
                or its index as given in the input file (1, 2, ...). For the latter
                option it is also possible to specify ranges (e.g. 1:4).
            -   To select a particular **orbital** you can give a string (s, px, dxz, ...)
                or select multiple orbitals by their angular momentum (s, p, d, f).
            -   To select a **source** other than the default mesh specified in the
                KPOINTS file, choose "kpoints_opt" or "kpoints_wan" if you used a
                different **k**-point mesh.
            -   After a GW calculation choose the source "qp" (or "qp_linearized") for
                the quasiparticle energies of the linearized QP equation or "qp_zeros"
                for the zeros of the QP equation, which only the low-scaling GW
                algorithms provide.

            You separate multiple selections by commas or whitespace and can nest them using
            parenthesis, e.g. `Sr(s, p)` or `s(up), p(down)`. The order of the selections
            does not matter, but it is case sensitive to distinguish p (angular momentum
            l = 1) from P (phosphorus).

            It is possible to add or subtract different components, e.g., a selection of
            "Ti(d) - O(p)" would project onto the d orbitals of Ti and the p orbitals of O
            and then compute the difference of these two selections.

            If you are unsure which selections are available, :py:meth:`selections`
            lists the pairs of spin components under the key "spin_components", the
            bands under "band_index", and the atoms and orbitals under "atom" and
            "orbital".
        normal : str | None
            Set the Cartesian direction "x", "y", or "z" parallel to which the normal of
            the plane is rotated. Alteratively, set it to "auto" to rotate to the closest
            Cartesian axis. If you set it to None, the normal will not be considered and
            the first remaining lattice vector will be aligned with the x axis instead.
        supercell : int | ArrayLike | None
            Replicate the contour plot periodically a given number of times: one
            integer for both lattice vectors of the plane or two integers, one for each.
            If you provide two different numbers, the resulting cell will be the two
            remaining lattice vectors multiplied by the specific number.

        Returns
        -------
        Graph
            A quiver plot for the spin texture in the plane spanned by the 2 remaining
            lattice vectors. The arrows represent the spin expectation value at each
            **k** point. The plot is replicated periodically according to the specified
            supercell.

        Examples
        --------
        Let us generate some example data so that you can follow along. Alternatively,
        you can use your own data if you have run VASP with an appropriate k-point mesh.

        >>> import numpy as np
        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="spin_texture")

        {selections_example}
        Plot a projection of the spin texture in reciprocal space, summed over all atoms
        and orbitals, for the first band and the x and y components.

        >>> calculation.band.to_quiver("x~y(band=1)")
        Graph(series=[Contour(data=array([[[...]]]), ..., label='x~y_band=1', ...)], ...,
            title='Spin Texture')

        Select the Ba atom, the third band, the x and z spin components, then sum
        over all orbitals:

        >>> calculation.band.to_quiver("Ba(sigma_1~sigma_3(band=3))")
        Graph(series=[Contour(..., label='Ba_sigma_1~sigma_3_band=3', ...)], ...)

        Select the Pb atom, s orbital, second band and the x and y spin components:

        >>> calculation.band.to_quiver("Pb(s(band=2(sigma_x~sigma_y)))")
        Graph(series=[Contour(..., label='Pb_s_sigma_x~sigma_y_band=2', ...)], ...)

        To plot a 3x3 supercell of the reciprocal lattice plane:

        >>> calculation.band.to_quiver(selection="band=1(x~y)", supercell=3)
        Graph(series=[Contour(..., supercell=array([3, 3]), ...)], ...)

        You can also provide different replication numbers for the two remaining
        lattice vectors:

        >>> calculation.band.to_quiver(selection="band=1(x~y)", supercell=np.array([2, 4]))
        Graph(series=[Contour(..., supercell=array([2, 4]), ...)], ...)

        We can also use KPOINTS_OPT to specify a different mesh. We can use the normal
        argument to rotate the plane normal to align with the nearest coordinate axis.

        >>> calculation.band.to_quiver(selection="kpoints_opt(band=1(x~y))", normal="auto")  # doctest: +SKIP
        Graph(series=[Contour(data=array([[[...]]]), ...)], ...)

        The automatic rotation will only work if one of the reciprocal lattice vectors is
        sufficiently close to a Cartesian axis. If this is not the case, you can manually
        specify the desired axis. For example, to rotate the plane normal to align with
        the x coordinate axis:

        >>> calculation.band.to_quiver(selection="band=1(x~y)", normal="x")
        Graph(series=[Contour(data=array([[[...]]]), ...)], ...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            BandHandler.to_quiver,
            normal=normal,
            supercell=supercell,
        )

    def selections(self, selection: str | None = None) -> dict:
        return selections_with_axes(
            self, self._projection_selections(selection), methods=("to_quiver",)
        )

    def _projection_selections(self, selection=None):
        from py4vasp._raw import definition as raw_module

        handler_selections = merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            BandHandler.selections,
        )
        sources = list(raw_module.selections(self._quantity_name))
        return {self._quantity_name: sources, **handler_selections}

    def _to_database(self) -> dict:
        """Return {quantity[_selection]: handler_result} for database storage."""
        return merge_to_database(
            self._source,
            self._quantity_name,
            self._handler_factory,
            BandHandler.to_database,
        )

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method in ("read", "to_dict", "to_graph", "to_frame"):
            return projector.projection_axes(self._projection_selections())
        if method != "to_quiver":
            return []
        number_bands = merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            lambda handler: handler._raw_band.dispersion.eigenvalues.shape[2],
        )
        projections = projector.projection_axes(self._projection_selections())
        return [
            form.pair_axis("spin_components", _SPIN_COMPONENT_AXIS),
            form.assignment_axis(
                "band", {"band": form.index_axis("band_index", number_bands)}
            ),
            *(axis for axis in projections if axis["name"] in ("atom", "orbital")),
        ]

    def _number_steps(self, source: str) -> int:
        "How many steps the given source holds; data without steps holds one."
        return merge_default(
            self._source,
            self._quantity_name,
            source,
            lambda raw: raw,
            lambda raw: count_steps(raw.dispersion.eigenvalues, 3),
        )


def _to_series(array):
    return array.flatten()


def _spin_axes_from_selection(selection):
    """Determine which Cartesian axes the spin pair in *selection* corresponds to."""
    for token in selection:
        if (
            not isinstance(token, select.Group)
            or token.separator != select.pair_separator
        ):
            continue
        if len(token.group) != 2:
            continue
        axes = [
            _SPIN_TOKEN_TO_CARTESIAN_AXIS.get(str(member)) for member in token.group
        ]
        if all(a is not None for a in axes):
            return tuple(sorted(axes))
    raise exception.IncorrectUsage(
        "Spin Elements must be chosen, but none are given. Please adapt your "
        "`selection` argument to include, e.g., `x~y`. You can combine arguments "
        "by `arg1(arg2(arg3(...)))`."
    )


class _ToQuiverReduction(index.Reduction):
    def __init__(self, keys: List):
        if not (keys[0]):
            raise exception.IncorrectUsage(
                "Spin Elements must be chosen, but none are given. Please adapt your `selection` argument to include, e.g., `x~y`. You can combine arguments by `arg1(arg2(arg3(...)))`."
            )
        if not (keys[4]):
            raise exception.IncorrectUsage(
                "A band must be chosen, but none are given. Please adapt your `selection` argument to include, e.g., `band[1]`. You can combine arguments by `arg1(arg2(arg3(...)))`."
            )
        super().__init__(keys)

    def __call__(self, array: ArrayLike, axis: Iterable):
        axis = tuple(filter(None, axis))
        return np.sum(array, axis=axis)


def _select_step(raw_band, step):
    """The "qp" sources store the bands of every GW iteration, so their data has the
    steps as additional first dimension (step, spin, k point, band); pick one step.
    Every field decides on its own whether it is written as a history, because VASP
    writes some of them only once; those are returned unchanged."""
    take = lambda data, ndim: (
        data if check.is_none(data) else slice_steps(data, step, ndim)
    )
    dispersion = dataclasses.replace(
        raw_band.dispersion, eigenvalues=take(raw_band.dispersion.eigenvalues, 3)
    )
    return dataclasses.replace(
        raw_band,
        dispersion=dispersion,
        fermi_energy=take(raw_band.fermi_energy, 0),
        occupations=take(raw_band.occupations, 3),
    )
