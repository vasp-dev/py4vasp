# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import copy
from typing import Any, Optional, Union

import numpy as np

from py4vasp import _config, exception
from py4vasp._calculation import _stoichiometry, bader
from py4vasp._calculation.dispatch import (
    DataSource,
    _dispatch,
    is_available_raw,
    merge_default,
    merge_strings,
    merge_to_database,
    quantity,
    selections_with_axes,
)
from py4vasp._calculation.structure import StructureHandler
from py4vasp._raw import data as raw
from py4vasp._raw.models import NicsModel
from py4vasp._third_party import graph, view
from py4vasp._util import check, documentation, form, import_, index, select, slicing

_DEFAULT_SELECTION: str = "isotropic"
_NEVER_NEGATIVE = ("span", "asymmetry")
_OPTIONS = ("isolevel", "opacity")


class NicsHandler:
    """Handler for NICS data — performs all data access and transformation."""

    def __init__(self, raw_nics: raw.Nics):
        self._raw_nics = raw_nics

    @classmethod
    def from_data(cls, raw_nics: raw.Nics) -> "NicsHandler":
        return cls(raw_nics)

    def __str__(self) -> str:
        raw_stoichiometry = self._raw_nics.structure.stoichiometry
        stoichiometry = _stoichiometry.Stoichiometry.from_data(raw_stoichiometry)
        if self._data_is_on_grid:
            data_string = self._grid_to_string()
        else:
            data_string = self._points_to_string()
        return f"""\
nucleus-independent chemical shift:
    structure: {stoichiometry}
{data_string}"""

    def to_dict(self) -> dict:
        """Read NICS into a dictionary.

        Returns
        -------
        dict
            Contains the structure information as well as the nucleus-independent
            chemical shift represented on a grid in the unit cell.
        """
        result = {
            "structure": self._structure().to_dict(),
            "nics": self.to_numpy(),
            **self._get_method_and_positions(),
        }
        return result

    def to_database(self) -> dict:
        method = "grid" if self._data_is_on_grid else "positions"
        return NicsModel(method=method)

    def to_numpy(self, selection: Optional[str] = None):
        selected_data = self._read_selected_data(selection)
        return np.squeeze(list(selected_data.values()))

    def to_view(
        self,
        selection: Optional[str] = None,
        supercell: Optional[Union[int, np.ndarray]] = None,
        **user_options,
    ):
        self._raise_error_if_used_in_points_mode()
        check.raise_error_if_options_unknown(user_options, _OPTIONS, "NICS plot")
        selection = selection or _DEFAULT_SELECTION
        viewer = self._structure().to_view(supercell)
        viewer.grid_scalars = [
            self._make_grid_quantity(*item, user_options)
            for item in self._read_selected_data(selection).items()
        ]
        return viewer

    def to_contour(
        self,
        selection: Optional[str] = None,
        *,
        a: Optional[float] = None,
        b: Optional[float] = None,
        c: Optional[float] = None,
        normal: Optional[str] = None,
        supercell: Optional[Union[int, np.ndarray]] = None,
    ):
        self._raise_error_if_used_in_points_mode()
        selection = selection or _DEFAULT_SELECTION
        cut, fraction = slicing.get_cut(a, b, c)
        plane = slicing.plane(self._structure().lattice_vectors(), cut, normal)
        contour_plots = [
            self._make_contour(*item, plane, fraction, supercell)
            for item in self._read_selected_data(selection).items()
        ]
        return graph.Graph(contour_plots)

    def _structure(self):
        return StructureHandler.from_data(self._raw_nics.structure)

    def _bader_grid(self, selection):
        self._raise_error_if_used_in_points_mode()
        return self._read_selected_data(selection or _DEFAULT_SELECTION)

    @property
    def _data_is_on_grid(self):
        return check.is_none(self._raw_nics.positions)

    def _read_selected_data(self, selection: Optional[str]):
        if self._data_is_on_grid:
            nics_data = np.array(self._raw_nics.nics_grid).T
        else:
            nics_data = np.array(self._raw_nics.nics_points)
            nics_data = nics_data.reshape((len(nics_data), 9))
        if selection is None:
            new_shape = (*nics_data.shape[:-1], 3, 3)
            return {None: nics_data.reshape(new_shape)}
        tree = select.Tree.from_selection(selection)
        maps = {nics_data.ndim - 1: self._init_directions_dict()}
        selector = index.Selector(maps, nics_data, reduction=_TensorReduction)
        return {
            selector.label(selection): selector[selection]
            for selection in tree.selections()
        }

    @staticmethod
    def _init_directions_dict():
        return {
            "isotropic": [0, 4, 8],
            "xx": 0,
            "xy": 1,
            "xz": 2,
            "yx": 3,
            "yy": 4,
            "yz": 5,
            "zx": 6,
            "zy": 7,
            "zz": 8,
            "11": slice(None),
            "22": slice(None),
            "33": slice(None),
            "span": slice(None),
            "skew": slice(None),
            "anisotropy": slice(None),
            "asymmetry": slice(None),
        }

    def _get_method_and_positions(self):
        if self._data_is_on_grid:
            return {"method": "grid"}
        else:
            return {"method": "positions", "positions": self._raw_nics.positions[:].T}

    def _grid_to_string(self):
        grid = self._raw_nics.nics_grid.shape[1:]
        return f"""    grid: {grid[2]}, {grid[1]}, {grid[0]}
    tensor shape: 3x3"""

    def _points_to_string(self):
        positions = self._raw_nics.positions[:].T
        tensors = self.to_numpy()
        return "\n\n".join(self._format_nics(*item) for item in zip(positions, tensors))

    def _format_nics(self, position, tensor):
        position_string = " ".join(f"{x:10.6f}" for x in position)
        newline_with_indent = "\n        "
        tensor = np.round(tensor, 14)
        tensor_string = newline_with_indent.join(
            "   ".join(f"{x:+.6e}" for x in column) for column in tensor
        )
        return f"""\
    NICS at {position_string}: |
        {tensor_string}"""

    def _make_grid_quantity(self, key, quantity, user_options):
        # Shielding and deshielding are opposite phenomena, so each isolevel is drawn
        # at +isolevel and -isolevel and the colors are left to the backend. Span and
        # asymmetry are never negative; NGL keeps drawing the blue and red pair it
        # always drew for them.
        never_negative = key in _NEVER_NEGATIVE
        return view.GridQuantity(
            quantity=quantity[np.newaxis],
            label=f"{key} NICS",
            isosurfaces=self._isosurfaces(never_negative, **user_options),
            scheme="positive" if never_negative else "symmetric",
        )

    def _isosurfaces(self, never_negative, isolevel=1.0, opacity=None):
        if not never_negative:
            return [view.Isosurface(isolevel, opacity=opacity)]
        blue, red = _config.VASP_COLORS["blue"], _config.VASP_COLORS["red"]
        return [
            view.Isosurface(isolevel, blue, opacity),
            view.Isosurface(-isolevel, red, opacity),
        ]

    def _make_contour(self, key, data, plane, fraction, supercell):
        grid_scalar = slicing.grid_scalar(data, plane, fraction)
        label = f"{key} NICS contour ({plane.cut})"
        contour_plot = graph.Contour(grid_scalar, plane, label, isolevels=True)
        contour_plot.supercell = slicing.parse_supercell(supercell, dimension=2)
        return contour_plot

    def _raise_error_if_used_in_points_mode(self):
        if self._data_is_on_grid:
            return
        raise exception.IncorrectUsage(
            "You set LNICSALL = .FALSE. in the INCAR file. This mode is incompatible with the plotting routines."
        )


@quantity("nics")
class Nics(view.Mixin):
    """This class accesses information on the nucleus-independent chemical shift (NICS).

    Because the NICS is a shielding field rather than a density, its Bader basins
    are not physically meaningful on their own. Use ``bader_charge`` with an
    external ``bader_analysis`` built from the charge density to integrate the NICS
    within charge-density basins.

    Examples
    --------

    First, we create some example data so that you can follow along. Alternatively, you
    can use your own data if you have run VASP and construct `calculation` from it.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()

    See some basic information about NICS by printing the object:

    >>> print(calculation.nics)
    nucleus-independent chemical shift:...

    For your own postprocessing, you can read the chemical shift into a Python
    dictionary:

    >>> calculation.nics.read()
    {'structure': {...}, 'nics': array([[[[[...]]]]]...), 'method': ...}

    You can also obtain the NICS as a numpy array directly:

    >>> calculation.nics.to_numpy()
    array([[[[[...]]]]]...)

    You can also visualize a 3d isosurface of the chemical shift:

    >>> calculation.nics.plot()
    View(elements=array([[...]]...), lattice_vectors=array([[[...]]]...), positions=array([[[...]]]...), grid_scalars=[GridQuantity(quantity=array([[[[...]]]]...), label='isotropic NICS', isosurfaces=[Isosurface(...)], scheme='symmetric', ...)], ...)

    Alternatively, you can visualize a contour plot of the chemical shift in a plane:

    >>> calculation.nics.to_contour(c=0)
    Graph(series=[Contour(data=array([[...]]...), ..., cut='c', ...)], ...)

    Please check the documentation of each of these methods for more details on how to
    use them and which options they provide.
    """

    def __init__(self, source, quantity_name="nics"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(cls, raw_nics):
        return cls(source=DataSource(raw_nics))

    def _handler_factory(self, raw):
        return NicsHandler.from_data(raw)

    def _is_available(self, raw_data, selection=None, method=None) -> bool:
        # Only structure is required by the schema, but NICS is meaningless without
        # its (schema-optional) payload, stored either on a grid (nics_grid) or at
        # explicit points (nics_points with positions). to_view/to_contour need grid.
        if not is_available_raw(self._quantity_name, raw_data, selection=selection):
            return False  # the required structure is missing
        on_grid = check.is_none(raw_data.positions)
        has_grid = not check.is_none(raw_data.nics_grid)
        has_points = not check.is_none(raw_data.nics_points)
        if method in ("to_view", "to_contour"):
            return on_grid and has_grid
        return has_grid if on_grid else has_points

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
            NicsHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    def read(self, selection: str | None = None) -> dict:
        """Read NICS into a dictionary.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.

        Returns
        -------
        dict
            Contains the structure information as well as the nucleus-independent
            chemical shift represented on a grid in the unit cell.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            NicsHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection)

    def to_numpy(self, selection: Optional[str] = None):
        """Convert NICS to a numpy array.

        The resulting shape will be the NICS grid data with respect to the selection.

        Parameters
        ----------
        selection : str or None
            The tensor element(s) to extract.
            Can be None (in which case the whole tensor is returned), isotropic, or
            one of "xx", "xy", ...

        Returns
        -------
        np.ndarray
            All components of NICS.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            NicsHandler.to_numpy,
        )

    def to_view(
        self,
        selection: Optional[str] = None,
        supercell: slicing.Supercell | None = None,
        **user_options: Any,
    ) -> view.View:
        """Plot the selected chemical shift as a 3d isosurface within the structure.

        Parameters
        ----------
        selection : str | None
            Axis along which to plot.
            Can be one of "xx", "xy", ...
            Can also be "isotropic" to plot one third of the trace.
            If selection is None, it defaults to "isotropic".
        supercell : int | ArrayLike | None
            If present the data is replicated the specified number of times along each
            direction: one integer for all three lattice vectors or three integers,
            one for each.
        user_options : Any
            Settings of the isosurfaces; any other keyword raises an error:

            - *isolevel* (default 1.0): the isosurfaces are drawn at +isolevel and
              -isolevel, so the sign of the isolevel does not matter.
            - *opacity*: from 0 (transparent) to 1 (opaque).

            NGL draws the surface at +isolevel blue and the one at -isolevel red, with
            an opacity of 0.6 unless you set one. VASP Viewer picks colors that fit the
            data, except for span and asymmetry, which keep blue and red, and draws
            them opaque unless you set an opacity.

        Returns
        -------
        View
            Visualize an isosurface of the selected chemical shift within the 3d
            structure.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Plot the isotropic chemical shift as a 3d isosurface.

        >>> calculation.nics.plot()
        View(...)

        Plot the chemical shift with "xx" selection as a 3d isosurface.

        >>> calculation.nics.plot(selection="xx")
        View(...)

        Plot the isotropic chemical shift with specified isolevel as a 3d isosurface.

        >>> calculation.nics.plot(isolevel=0.6)
        View(...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            NicsHandler.to_view,
            supercell=supercell,
            **user_options,
        )

    @documentation.format(plane=slicing.PLANE, parameters=slicing.PARAMETERS)
    def to_contour(
        self,
        selection: Optional[str] = None,
        *,
        a: slicing.CutFraction = None,
        b: slicing.CutFraction = None,
        c: slicing.CutFraction = None,
        normal: slicing.Normal | None = None,
        supercell: slicing.PlaneSupercell | None = None,
    ) -> graph.Graph:
        """Generate a contour plot of chemical shift.

        {plane}

        Parameters
        ----------
        {parameters}
        selection : str | None
            Axis along which to plot.
            Can be one of "xx", "xy", ...
            Can also be "isotropic" to plot one third of the trace.
            If selection is None, it defaults to "isotropic".
        supercell : int | ArrayLike | None
            If present the data is replicated the specified number of times along each
            direction: one integer for both lattice vectors of the plane or two
            integers, one for each.

        Returns
        -------
        graph
            A chemical shift plot in the plane spanned by the 2 remaining lattice
            vectors.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Cut a plane through the isotropic chemical shift at the origin of the third
        lattice vector.

        >>> calculation.nics.to_contour(c=0)
        Graph(...)

        Replicate a plane in the middle of the second lattice vector 2 times in each
        direction.

        >>> calculation.nics.to_contour(b=0.5, supercell=2)
        Graph(...)

        Take a slice of the chemical shift with "xy" selection along the first lattice
        vector and rotate it such that the plane normal aligns with the x axis.

        >>> calculation.nics.to_contour(a=0.3, selection="xy", normal="x")
        Graph(...)

        Cut a plane through the isotropic chemical shift at the origin of the third
        lattice vector, then show isosurface level values along contour lines.

        >>> graph = calculation.nics.to_contour(c=0)
        >>> graph.series[0].show_contour_values = True
        >>> graph
        Graph(...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            NicsHandler.to_contour,
            a=a,
            b=b,
            c=c,
            normal=normal,
            supercell=supercell,
        )

    def bader_charge(self, selection=None, *, bader_analysis=None):
        """Integrate the selected chemical shift within Bader basins.

        The NICS is a shielding field rather than a density, so its own Bader
        basins are not physically meaningful. Supply the basins through
        ``bader_analysis`` obtained from :meth:`Density.bader_analysis` to
        integrate the NICS within charge-density basins.

        Parameters
        ----------
        selection : str
            Select which tensor element to integrate, e.g. "isotropic" or "xx".
            Defaults to the isotropic shift.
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
        >>> calculation.nics.bader_charge(bader_analysis=basins)
        {...}
        """
        return bader.charge(self, selection, bader_analysis=bader_analysis)

    def _to_database(self) -> dict:
        """Return {quantity[_selection]: handler_result} for database storage."""
        return merge_to_database(
            self._source,
            self._quantity_name,
            NicsHandler.from_data,
            NicsHandler.to_database,
        )

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method not in ("to_view", "to_contour"):
            return []
        return [form.choice_axis("element", list(NicsHandler._init_directions_dict()))]


class _TensorReduction(index.Reduction):
    def __init__(self, keys):
        keys_using_average = "isotropic xx xy xz yx yy yz zx zy zz"
        self._use_average = keys[-1] in keys_using_average
        self._selection = keys[-1]

    def __call__(self, array, axis):
        if self._use_average:
            return np.average(array, axis=axis)
        else:
            return self._reduce(array, axis)

    def _reduce(self, array, axis):
        array = array.reshape((*array.shape[:-1], 3, 3))
        symmetric_array = 0.5 * (array + np.moveaxis(array, -2, -1))
        eigenvalues = np.linalg.eigvalsh(array)
        if self._selection == "11":
            return eigenvalues[..., 2]
        if self._selection == "22":
            return eigenvalues[..., 1]
        if self._selection == "33":
            return eigenvalues[..., 0]
        if self._selection == "span":
            return eigenvalues[..., 2] - eigenvalues[..., 0]
        if self._selection == "skew":
            span = eigenvalues[..., 2] - eigenvalues[..., 0]
            return (3 * eigenvalues[..., 1] - np.sum(eigenvalues, axis=-1)) / span
        if self._selection in ("anisotropy", "asymmetry"):
            return self._haeberlen_mehring(eigenvalues)[self._selection]
        message = f"The reduction for selection '{self._selection}' is not implemented."
        raise exception.NotImplemented(message)

    def _haeberlen_mehring(self, eigenvalues):
        delta_iso = np.average(eigenvalues, axis=-1)
        mask = delta_iso < eigenvalues[..., 1]
        delta_xx = np.where(mask, eigenvalues[..., 2], eigenvalues[..., 0])
        delta_zz = np.where(mask, eigenvalues[..., 0], eigenvalues[..., 2])
        anisotropy = delta_zz - delta_iso
        asymmetry = (eigenvalues[..., 1] - delta_xx) / anisotropy
        return {"anisotropy": anisotropy, "asymmetry": asymmetry}
