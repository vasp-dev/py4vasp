# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import copy
import dataclasses
import warnings
from typing import Any, Optional, Union

import numpy as np

from py4vasp import exception
from py4vasp._calculation import _stoichiometry, bader
from py4vasp._calculation.dispatch import (
    DataSource,
    merge_default,
    merge_strings,
    quantity,
    selections_with_axes,
)
from py4vasp._calculation.structure import StructureHandler
from py4vasp._raw import data as raw
from py4vasp._third_party import view
from py4vasp._third_party.graph import Graph
from py4vasp._third_party.graph.contour import Contour
from py4vasp._util import check, form, import_, select, slicing
from py4vasp._util.slicing import plane

_OPTIONS = ("isolevel", "color", "opacity")

interpolate = import_.optional("scipy.interpolate")
ndimage = import_.optional("scipy.ndimage")

_STM_MODES = {
    "constant_height": ["constant_height", "ch", "height"],
    "constant_current": ["constant_current", "cc", "current"],
}
_SPINS = ("up", "down", "total")


class PartialDensityHandler:
    """Handler for partial density data — performs all data access and transformation."""

    @dataclasses.dataclass
    class STM_settings:
        """Settings for the STM simulation.

        Parameters
        ----------
        sigma_z : float
            The standard deviation of the Gaussian filter in the z-direction.
            The default is 4.0.
        sigma_xy : float
            The standard deviation of the Gaussian filter in the xy-plane.
            The default is 4.0.
        truncate : float
            The truncation of the Gaussian filter.
            The default is 3.0.
        enhancement_factor : float
            The enhancement factor for the output of the constant height STM image.
            The default is 1000.
        interpolation_factor : int
            The interpolation factor for the z-direction in case of constant current mode.
            The default is 10.
        """

        sigma_z: float = 4.0
        sigma_xy: float = 4.0
        truncate: float = 3.0
        enhancement_factor: float = 1000
        interpolation_factor: int = 10

    def __init__(self, raw_partial_density: raw.PartialDensity):
        self._raw_partial_density = raw_partial_density

    @classmethod
    def from_data(
        cls, raw_partial_density: raw.PartialDensity
    ) -> "PartialDensityHandler":
        return cls(raw_partial_density)

    def __str__(self) -> str:
        return f"""
        {"spin polarized" if self._spin_polarized() else ""} partial charge density of {self._stoichiometry()}:
        on fine FFT grid: {self.grid()}
        {"summed over all contributing bands" if 0 in self.bands() else f" separated for bands: {self.bands()}"}
        {"summed over all contributing k-points" if 0 in self.kpoints() else f" separated for k-points: {self.kpoints()}"}
        """.strip()

    def to_dict(self) -> dict:
        parchg = np.squeeze(self._raw_partial_density.partial_charge[:].T)
        return {
            "structure": self._structure().to_dict(),
            "grid": self.grid(),
            "bands": self.bands(),
            "kpoints": self.kpoints(),
            "partial_density": parchg,
        }

    def grid(self):
        return self._raw_partial_density.grid[:]

    def bands(self):
        return self._raw_partial_density.bands[:]

    def kpoints(self):
        return self._raw_partial_density.kpoints[:]

    def to_numpy(self, selection: str = "total", band: int = 0, kpoint: int = 0):
        band = self._check_band_index(band)
        kpoint = self._check_kpoint_index(kpoint)
        parchg = self._raw_partial_density.partial_charge[:].T
        if not self._spin_polarized() or selection == "total":
            return parchg[:, :, :, 0, band, kpoint]
        if selection == "up":
            return parchg[:, :, :, :, band, kpoint] @ np.array([0.5, 0.5])
        if selection == "down":
            return parchg[:, :, :, :, band, kpoint] @ np.array([0.5, -0.5])
        message = f"Spin '{selection}' not understood. Use 'up', 'down' or 'total'."
        raise exception.IncorrectUsage(message, field="selection")

    def to_view(
        self,
        selection: str = "total",
        supercell: Optional[Union[int, np.ndarray]] = None,
        **user_options,
    ):
        check.raise_error_if_options_unknown(
            user_options, _OPTIONS, "partial density plot"
        )
        viewer = self._structure().to_view(supercell)
        partial_charge = self.to_numpy(selection)
        isosurface = self._setup_isosurface(**user_options)
        grid_quantity = view.GridQuantity(
            quantity=partial_charge[np.newaxis],
            label=selection,
            isosurfaces=[isosurface],
            scheme="positive",
        )
        viewer.grid_scalars = [grid_quantity]
        return viewer

    def to_stm(
        self,
        selection: str = "constant_height",
        *,
        tip_height: float = 2.0,
        current: float = 1.0,
        supercell: Union[int, np.ndarray] = 2,
        stm_settings=None,
    ) -> Graph:
        if stm_settings is None:
            stm_settings = self.STM_settings()
        _raise_error_if_vacuum_too_small(self._estimate_vacuum())
        tree = select.Tree.from_selection(selection)
        for index, selection in enumerate(tree.selections()):
            if index > 0:
                message = "Selecting more than one STM is not implemented."
                raise exception.NotImplemented(message)
            contour = self._make_contour(selection, tip_height, current, stm_settings)
        contour.supercell = self._parse_supercell(supercell)
        contour.settings = stm_settings
        return Graph(series=contour, title=contour.label)

    def _stoichiometry(self) -> str:
        return str(self._structure()._stoichiometry())

    def _estimate_vacuum(self):
        structure = self._structure()
        _raise_error_if_vacuum_not_along_z(structure)
        slab_thickness = self._get_highest_z_coord() - self._get_lowest_z_coord()
        return self._out_of_plane_vector() - slab_thickness

    @staticmethod
    def _smooth_stm_data(data, stm_settings):
        sigma = (
            stm_settings.sigma_xy,
            stm_settings.sigma_xy,
            stm_settings.sigma_z,
        )
        return ndimage.gaussian_filter(
            data, sigma=sigma, truncate=stm_settings.truncate, mode="wrap"
        )

    def _structure(self):
        return StructureHandler.from_data(self._raw_partial_density.structure)

    def _bader_grid(self, selection):
        selection = selection or "total"
        return {selection: self.to_numpy(selection)}

    def _spin_polarized(self):
        return self._raw_partial_density.partial_charge.shape[2] == 2

    def _setup_isosurface(self, isolevel=0.2, color=None, opacity=None):
        # the backend picks color and opacity unless the user did
        return view.Isosurface(isolevel=isolevel, color=color, opacity=opacity)

    def _check_band_index(self, band):
        bands = self.bands()
        if band in bands:
            return np.where(bands == band)[0][0]
        elif 0 in bands:
            message = f"""The band index {band} is not available.
            The summed partial charge density is returned instead."""
            warnings.warn(message, UserWarning)
            return 0
        else:
            message = f"""Band {band} not found in the bands array.
            Make sure to set IBAND, EINT, and LSEPB correctly in the INCAR file."""
            raise exception.NoData(message)

    def _check_kpoint_index(self, kpoint):
        kpoints = self.kpoints()
        if kpoint in kpoints:
            return np.where(kpoints == kpoint)[0][0]
        elif 0 in kpoints:
            message = f"""The k-point index {kpoint} is not available.
            The summed partial charge density is returned instead."""
            warnings.warn(message, UserWarning)
            return 0
        else:
            message = f"""K-point {kpoint} not found in the kpoints array.
            Make sure to set KPUSE and LSEPK correctly in the INCAR file."""
            raise exception.NoData(message)

    def _parse_supercell(self, supercell):
        if isinstance(supercell, int):
            return np.asarray([supercell, supercell])
        if len(supercell) == 2:
            return np.asarray(supercell)
        message = """The supercell has to be a single number or a 2D array.         The supercell is used to multiply the x and y directions of the lattice."""
        raise exception.IncorrectUsage(message)

    def _make_contour(self, selection, tip_height, current, stm_settings):
        self._raise_error_if_tip_too_far_away(tip_height)
        mode = self._parse_mode(selection)
        spin = self._parse_spin(selection)
        self._raise_error_if_selection_not_understood(selection, mode, spin)
        smoothed_charge = self._get_stm_data(spin, stm_settings)
        if mode == "constant_height" or mode is None:
            return self._constant_height_stm(
                smoothed_charge, tip_height, spin, stm_settings
            )
        current = current * 1e-09
        return self._constant_current_stm(smoothed_charge, current, spin, stm_settings)

    def _parse_mode(self, selection):
        for mode, aliases in _STM_MODES.items():
            for alias in aliases:
                if select.contains(selection, alias, ignore_case=True):
                    return mode
        return None

    def _parse_spin(self, selection):
        for spin in _SPINS:
            if select.contains(selection, spin, ignore_case=True):
                return spin
        return None

    def _raise_error_if_selection_not_understood(self, selection, mode, spin):
        if len(selection) != int(mode is not None) + int(spin is not None):
            message = f"STM mode '{selection}' was parsed as mode='{mode}' and spin='{spin}' which could not be used. Please use 'constant_height' or 'constant_current' as mode and 'up', 'down', or 'total' as spin."
            raise exception.IncorrectUsage(message, field="selection")

    def _get_stm_data(self, spin, stm_settings):
        if 0 not in self.bands() or 0 not in self.kpoints():
            massage = """Simulated STM images are only supported for non-separated bands and k-points.
            Please set LSEPK and LSEPB to .FALSE. in the INCAR file."""
            raise exception.NotImplemented(massage)
        chg = self._correct_units(self.to_numpy(spin or "total", band=0, kpoint=0))
        return self._smooth_stm_data(chg, stm_settings)

    def _correct_units(self, charge_data):
        grid_volume = np.prod(self.grid())
        cell_volume = self._structure().volume()
        return charge_data / (grid_volume * cell_volume)

    def _constant_height_stm(self, smoothed_charge, tip_height, spin, stm_settings):
        zz = self._z_index_for_height(tip_height + self._get_highest_z_coord())
        height_scan = smoothed_charge[:, :, zz] * stm_settings.enhancement_factor
        spin_label = "both spin channels" if spin in ("total", None) else f"spin {spin}"
        stoichiometry = self._stoichiometry()
        label = f"STM of {stoichiometry} for {spin_label} at constant height={float(tip_height):.2f} Angstrom"
        return Contour(data=height_scan, lattice=self._get_stm_plane(), label=label)

    def _constant_current_stm(self, smoothed_charge, current, spin, stm_settings):
        z_start = _min_of_z_charge(
            self._get_stm_data(spin, stm_settings),
            sigma=stm_settings.sigma_z,
            truncate=stm_settings.truncate,
        )
        grid = self.grid()
        z_step = 1 / stm_settings.interpolation_factor
        smoothed_charge = np.roll(smoothed_charge, -z_start, axis=2)
        z_grid = np.arange(grid[2], 0, -z_step)
        splines = interpolate.CubicSpline(range(grid[2]), smoothed_charge, axis=-1)
        scan = z_grid[np.argmax(splines(z_grid) >= current, axis=-1)]
        scan = z_step * (scan - scan.min())
        spin_label = "both spin channels" if spin in ("total", None) else f"spin {spin}"
        stoichiometry = self._stoichiometry()
        label = f"STM of {stoichiometry} for {spin_label} at constant current={current*1e9:.2f} nA"
        return Contour(
            data=scan,
            lattice=self._get_stm_plane(),
            label=label,
            color_scheme="monochrome",
        )

    def _z_index_for_height(self, tip_height):
        return round(
            np.mod(
                tip_height / self._out_of_plane_vector() * self.grid()[2],
                self.grid()[2],
            )
        )

    def _height_from_z_index(self, z_index):
        return z_index * self._out_of_plane_vector() / self.grid()[2]

    def _get_highest_z_coord(self):
        return np.max(_get_sanitized_cartesian_positions(self._structure())[:, 2])

    def _get_lowest_z_coord(self):
        return np.min(_get_sanitized_cartesian_positions(self._structure())[:, 2])

    def _get_stm_plane(self):
        return plane(
            cell=self._structure().lattice_vectors(),
            cut="c",
            normal="z",
        )

    def _out_of_plane_vector(self):
        lattice_vectors = self._structure().lattice_vectors()
        _raise_error_if_vacuum_not_along_z(self._structure())
        return lattice_vectors[2, 2]

    def _raise_error_if_tip_too_far_away(self, tip_height):
        if tip_height > self._estimate_vacuum() / 2:
            message = f"""The tip position at {tip_height:.2f} is above half of the
             estimated vacuum thickness {self._estimate_vacuum():.2f} Angstrom.
            You would be sampling the bottom of your slab, which is not supported."""
            raise exception.IncorrectUsage(message)


@quantity("partial_density")
class PartialDensity(view.Mixin):
    """Partial charges describe the fraction of the charge density in a certain energy,
    band, or k-point range.

    Partial charges are produced by a post-processing VASP run after self-consistent
    convergence is achieved. They are stored in an array of shape
    (ngxf, ngyf, ngzf, ispin, nbands, nkpts). The first three dimensions are the
    FFT grid dimensions, the fourth dimension is the spin index, the fifth dimension
    is the band index, and the sixth dimension is the k-point index. Both band and
    k-point arrays are also saved and accessible in the .bands() and kpoints() methods.
    If ispin=2, the second spin index is the magnetization density (up-down),
    not the down-spin density.
    Since this is postprocessing data for a fixed density, there are no ionic steps
    to separate the data.

    Examples
    --------
    First, we create some example data so that you can follow along. Alternatively, use
    your own data if you have run VASP.

    The partial charge of the example data describes a graphite surface, because that
    is what a partial charge is usually used for: only a cell with a vacuum region
    above the surface can be scanned with a simulated microscope.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation(selection="surface")

    For your own postprocessing, you can read the data into a Python dictionary:

    >>> calculation.partial_density.read()
    {'structure': {...}, 'grid': array([ 21,  21, 239]), 'bands': array([0]),
     'kpoints': array([0]), 'partial_density': array([[[...]]]...)}

    Alternatively, obtain the density as a numpy array directly:

    >>> calculation.partial_density.to_numpy().shape
    (21, 21, 239)

    You can also visualize a 3d isosurface of the density:

    >>> calculation.partial_density.plot()
    View(..., grid_scalars=[GridQuantity(quantity=array([[[[...]]]]...), label='total',
        isosurfaces=[Isosurface(...)], ...)], ...)

    It is also possible to access the contributing bands ([0] means all bands
    contribute), grid, and contributing k-points:

    >>> calculation.partial_density.bands()
    array([0])
    >>> calculation.partial_density.grid()
    array([ 21,  21, 239])
    >>> calculation.partial_density.kpoints()
    array([0])

    Finally, you can inspect possible selections with:

    >>> calculation.partial_density.selections()
    {'partial_density': ['default'...]...}

    Please check the documentation of these methods for more details on how to use
    them and which options they provide.
    """

    STM_settings = PartialDensityHandler.STM_settings

    def __init__(self, source, quantity_name="partial_density"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(cls, raw_partial_density):
        return cls(source=DataSource(raw_partial_density))

    def _handler_factory(self, raw):
        return PartialDensityHandler.from_data(raw)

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
            PartialDensityHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    @property
    def stm_settings(self):
        """Return the default STM settings."""
        return self.STM_settings()

    def read(self, selection: str | None = None) -> dict:
        """Store the partial charges in a dictionary.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.

        Returns
        -------
        dict
            The dictionary contains the partial charges as well as the structural
            information for reference.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PartialDensityHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection)

    def grid(self, selection: str | None = None):
        """Return the number of grid points along each lattice vector.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.

        Returns
        -------
        np.ndarray
            The three numbers of grid points the partial density is stored on.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> calculation.partial_density.grid()
        array([10, 12, 14])
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PartialDensityHandler.grid,
        )

    def bands(self, selection: str | None = None):
        """Return the band array listing the contributing bands.

        [2,4,5] means that the 2nd, 4th, and 5th bands are contributing while
        [0] means that all bands are contributing.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PartialDensityHandler.bands,
        )

    def kpoints(self, selection: str | None = None):
        """Return the k-points array listing the contributing k-points.

        [2,4,5] means that the 2nd, 4th, and 5th k-points are contributing with
        all weights = 1. [0] means that all k-points are contributing.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PartialDensityHandler.kpoints,
        )

    def to_numpy(self, selection: str = "total", band: int = 0, kpoint: int = 0):
        """Return the partial charge density as a 3D array.

        Parameters
        ----------
        selection : str
            The spin channel to be used. The default is "total".
            The other options are "up" and "down".
        band : int
            The band index. The default is 0, which means that all bands are summed.
        kpoint : int
            The k-point index. The default is 0, which means that all k-points are summed.

        Returns
        -------
        np.array
            The partial charge density as a 3D array.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="surface")

        >>> calculation.partial_density.to_numpy().shape
        (21, 21, 239)

        A band or k point can only be selected if VASP separated them, which requires
        LSEPB and LSEPK in the INCAR file. The example data sums them, which is what
        `bands()` reporting [0] means, so asking for one warns and returns the sum.

        >>> import warnings
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     summed = calculation.partial_density.to_numpy(band=2)
        >>> [str(w.message).splitlines()[0] for w in caught if w.category is UserWarning]
        ['The band index 2 is not available.']
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PartialDensityHandler.to_numpy,
            band=band,
            kpoint=kpoint,
        )

    def to_view(
        self,
        selection: str = "total",
        supercell: slicing.Supercell | None = None,
        **user_options: Any,
    ) -> view.View:
        """Plot the selected partial density as a 3d isosurface within the structure.

        Parameters
        ----------
        selection : str
            Can be *"total"*, *"up"* or *"down"*.
        supercell : int | ArrayLike | None
            If present the data is replicated the specified number of times along each
            direction: one integer for all three lattice vectors or three integers,
            one for each.
        user_options : Any
            Settings of the isosurface; any other keyword raises an error:

            - *isolevel* (default 0.2): the value at which the isosurface is
              drawn.
            - *color*: the color of the isosurface, e.g. "red" or "#2FB5AB".
            - *opacity*: from 0 (transparent) to 1 (opaque).

            Without color and opacity, NGL draws the isosurface cyan with an opacity
            of 0.6, while VASP Viewer picks a color that fits the data and draws it
            opaque.

        Returns
        -------
        View
            Visualize an isosurface of the density within the 3d structure.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="surface")

        >>> calculation.partial_density.to_view()
        View(..., grid_scalars=[GridQuantity(..., label='total', ...)], ...)

        The isosurface is drawn at a fixed value of the density. Raise it to see a
        surface that hugs the atoms more closely, and replicate the cell to show more
        than one surface unit

        >>> calculation.partial_density.to_view(supercell=2, isolevel=0.4)
        View(..., supercell=array([2, 2, 2]), ...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PartialDensityHandler.to_view,
            supercell=supercell,
            **user_options,
        )

    def to_stm(
        self,
        selection: str = "constant_height",
        *,
        tip_height: float = 2.0,
        current: float = 1.0,
        supercell: slicing.PlaneSupercell = 2,
        stm_settings: PartialDensityHandler.STM_settings | None = None,
    ) -> Graph:
        """Generate STM image data from the partial charge density.

        Parameters
        ----------
        selection : str
            The mode in which the STM is operated and the spin channel to be used.
            Possible modes are "constant_height" (default) and "constant_current".
            Possible spin selections are "total" (default), "up", and "down".
        tip_height : float
            The height of the STM tip above the surface in Angstrom.
            The default is 2.0 Angstrom. Only used in "constant_height" mode.
        current : float
            The tunneling current in nA. The default is 1.
            Only used in "constant_current" mode.
        supercell : int | ArrayLike
            The supercell to be used for plotting the STM: one integer for both
            lattice vectors of the plane or two integers, one for each. The default
            is 2.
        stm_settings : STM_settings | None
            Settings for the STM simulation concerning smoothening parameters
            and interpolation. The default is STM_settings().

        Returns
        -------
        Graph
            The STM image as a graph object.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="surface")

        The image of the graphite surface in the example data shows one maximum per
        surface cell rather than the honeycomb of its atoms. That is what a microscope
        sees of graphite: the stacking makes the two atoms of a layer inequivalent, and
        only one of them carries weight at the Fermi energy.

        >>> calculation.partial_density.to_stm().series.label
        'STM of C8 for both spin channels at constant height=2.00 Angstrom'

        In `constant_height` mode, you can specify how far above the surface the tip is

        >>> calculation.partial_density.to_stm(selection="constant_height", tip_height=3.0)
        Graph(series=Contour(data=array([[...]]), ...), ...)

        In `constant_current` mode, the tip follows a contour of the tunneling current
        instead, so the image is a height rather than a current

        >>> calculation.partial_density.to_stm(selection="constant_current", current=0.5)
        Graph(series=Contour(..., color_scheme='monochrome', ...), ...)

        You may also wish to specify a larger supercell for better visualization:

        >>> calculation.partial_density.to_stm(supercell=3).series.supercell
        array([3, 3])
        """
        if stm_settings is None:
            stm_settings = self.STM_settings()
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PartialDensityHandler.to_stm,
            tip_height=tip_height,
            current=current,
            supercell=supercell,
            stm_settings=stm_settings,
        )

    def bader_charge(self, selection=None, *, bader_analysis=None):
        """Integrate the selected partial density within Bader basins.

        Bader basins follow the topology of the charge density, so supply them
        through ``bader_analysis`` obtained from :meth:`Density.bader_analysis`.

        Parameters
        ----------
        selection : str
            Select which partial density to integrate. Defaults to the total
            partial charge density.
        bader_analysis : BaderAnalysis
            The basins to integrate in, obtained from a
            :meth:`Density.bader_analysis` call.

        Returns
        -------
        dict
            ``{atom: charge}`` for a single selection, or
            ``{selection: {atom: charge}}`` for several.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> basins = calculation.density.bader_analysis()
        >>> calculation.partial_density.bader_charge(bader_analysis=basins)
        {...}
        """
        return bader.charge(self, selection, bader_analysis=bader_analysis)

    def _stoichiometry(self):
        return merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            PartialDensityHandler._stoichiometry,
        )

    def _estimate_vacuum(self):
        return merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            PartialDensityHandler._estimate_vacuum,
        )

    @staticmethod
    def _smooth_stm_data(data, stm_settings):
        return PartialDensityHandler._smooth_stm_data(data, stm_settings)

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method not in ("to_view", "to_stm"):
            return []
        spin_polarized = merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            lambda handler: handler._spin_polarized(),
        )
        spins = form.choice_axis("spin", _SPINS if spin_polarized else ("total",))
        if method == "to_view":
            return [spins]
        modes = [form.token(names[0], names[1:]) for names in _STM_MODES.values()]
        return [form.choice_axis("mode", modes), spins]


def _raise_error_if_vacuum_too_small(vacuum_thickness, min_vacuum=5.0):
    if vacuum_thickness < min_vacuum:
        message = f"""The vacuum region in your cell is too small for STM simulations.
        The minimum vacuum thickness for STM simulations is {min_vacuum} Angstrom."""
        raise exception.IncorrectUsage(message)


def _raise_error_if_vacuum_not_along_z(structure):
    frac_pos = _get_sanitized_fractional_positions(structure)
    delta_x = np.max(frac_pos[:, 0]) - np.min(frac_pos[:, 0])
    delta_y = np.max(frac_pos[:, 1]) - np.min(frac_pos[:, 1])
    delta_z = np.max(frac_pos[:, 2]) - np.min(frac_pos[:, 2])
    if delta_z > delta_x or delta_z > delta_y:
        message = """The vacuum region in your cell is not located along
        the third lattice vector.
        STM simulations for such cells are not implemented.
        Please make sure that your vacuum is along the z-direction
        and the surface you want to sample is facing 'upwards'."""
        raise exception.NotImplemented(message)


def _get_sanitized_fractional_positions(structure):
    frac_pos = structure.positions()
    while np.any(frac_pos < 0.0) or np.any(frac_pos >= 1.0):
        frac_pos = np.where(frac_pos < 0.0, frac_pos + 1.0, frac_pos)
        frac_pos = np.where(frac_pos >= 1.0, frac_pos - 1.0, frac_pos)
    return frac_pos


def _get_sanitized_cartesian_positions(structure):
    frac_pos = _get_sanitized_fractional_positions(structure)
    return np.dot(frac_pos, structure.lattice_vectors())


def _min_of_z_charge(charge, sigma=4, truncate=3.0):
    z_charge = np.mean(charge, axis=(0, 1))
    z_charge = ndimage.gaussian_filter1d(
        z_charge, sigma=sigma, truncate=truncate, mode="wrap"
    )
    return np.argmin(z_charge)
