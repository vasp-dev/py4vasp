# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import copy
import itertools
from typing import Any, Optional, Union

import numpy as np

from py4vasp import exception
from py4vasp import raw as raw_module
from py4vasp._calculation import _stoichiometry, bader
from py4vasp._calculation.dispatch import (
    DataSource,
    _parse_selections,
    is_available_raw,
    merge_default,
    merge_strings,
    quantity,
)
from py4vasp._calculation.structure import StructureHandler
from py4vasp._raw import data as raw
from py4vasp._raw.schema import DEFAULT_SELECTION
from py4vasp._third_party import graph, view
from py4vasp._util import check
from py4vasp._util import density as _density
from py4vasp._util import documentation, form, import_, index, select, slicing
from py4vasp._util.density import SliceArguments, Visualizer

_DEFAULT = 0
_INTERNAL = "_density"
_COMPONENTS = {
    0: ["0", "unity", "sigma_0", "scalar", _INTERNAL],
    1: ["1", "sigma_x", "x", "sigma_1"],
    2: ["2", "sigma_y", "y", "sigma_2"],
    3: ["3", "sigma_z", "z", "sigma_3"],
}
_MAGNETIZATION = ("magnetization", "mag", "m")
_OPTIONS = ("isolevel", "color", "opacity")
_COMMON_PARAMETERS = f"""\
{slicing.PARAMETERS}
supercell : int | ArrayLike | None = None
    Replicate the contour plot periodically a given number of times: one integer for
    both lattice vectors of the plane or two integers, one for each. If you provide two
    different numbers, the resulting cell will be the two remaining lattice vectors
    multiplied by the specific number.
"""


def _join_with_emphasis(data):
    emph_data = [f"*{x}*" for x in filter(lambda key: key != _INTERNAL, data)]
    if len(data) < 3:
        return " and ".join(emph_data)
    emph_data.insert(-1, "and")
    return ", ".join(emph_data)


class DensityHandler:
    """Handler for density data — performs all data access and transformation."""

    def __init__(self, raw_density: raw.Density, selection_name=None):
        self._raw_density = raw_density
        self._selection_name = selection_name

    @classmethod
    def from_data(
        cls, raw_density: raw.Density, selection_name=None
    ) -> "DensityHandler":
        return cls(raw_density, selection_name=selection_name)

    def __str__(self) -> str:
        _raise_error_if_no_data(self._raw_density.charge, self._selection_name)
        grid = self._raw_density.charge.shape[1:]
        raw_stoichiometry = self._raw_density.structure.stoichiometry
        stoichiometry = _stoichiometry.Stoichiometry.from_data(raw_stoichiometry)
        if self._selection == "kinetic_energy":
            name = "Kinetic energy"
        elif self.is_nonpolarized():
            name = "Nonpolarized"
        elif self.is_collinear():
            name = "Collinear"
        else:
            name = "Noncollinear"
        return f"""{name} density:
    structure: {stoichiometry}
    grid: {grid[2]}, {grid[1]}, {grid[0]}"""

    def to_dict(self) -> dict:
        _raise_error_if_no_data(self._raw_density.charge, self._selection_name)
        result = {"structure": self._structure().to_dict()}
        result.update(self._read_density())
        return result

    def selections(self) -> dict:
        if self._raw_density.charge.is_none():
            return {}
        if self.is_nonpolarized():
            components = [_COMPONENTS[0][_DEFAULT]]
        elif self.is_collinear():
            components = [_COMPONENTS[0][_DEFAULT], _COMPONENTS[3][_DEFAULT]]
        else:
            components = [_COMPONENTS[i][_DEFAULT] for i in range(4)]
        return {"component": components}

    def to_numpy(self):
        return np.moveaxis(self._raw_density.charge, 0, -1).T

    def to_view(
        self,
        selection: Optional[str] = None,
        supercell: Optional[Union[int, np.ndarray]] = None,
        **user_options,
    ) -> view.View:
        _raise_error_if_no_data(self._raw_density.charge, self._selection_name)
        check.raise_error_if_options_unknown(user_options, _OPTIONS, "density plot")
        map_, selector, selections = self._select_components(selection)
        structure_handler = self._structure()
        viewer = structure_handler.to_view(supercell)
        viewer.grid_scalars = [
            self._grid_quantity(selector, sel, map_, user_options) for sel in selections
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
    ) -> graph.Graph:
        _, selector, selections = self._select_components(selection)
        visualizer = Visualizer(self._structure())
        dataDict = {
            (self._label(selector.label(sel)) or "charge"): selector[sel].T
            for sel in selections
        }
        return visualizer.to_contour(
            dataDict, SliceArguments(a, b, c, normal, supercell)
        )

    def to_quiver(
        self,
        *,
        a: Optional[float] = None,
        b: Optional[float] = None,
        c: Optional[float] = None,
        normal: Optional[str] = None,
        supercell: Optional[Union[int, np.ndarray]] = None,
    ) -> graph.Graph:
        if self.is_nonpolarized():
            message = (
                "A quiver plot shows the magnetization, but the density is not spin "
                "polarized. Run VASP with ISPIN = 2 or a noncollinear calculation, or "
                "use to_contour to plot the density."
            )
            raise exception.NoData(message)
        if self.is_collinear():
            data = self._raw_density.charge[1].T
        else:
            data = self.to_numpy()[1:]
        visualizer = Visualizer(self._structure())
        dataDict = {(self._selection or "magnetization"): data}
        return visualizer.to_quiver(
            dataDict, SliceArguments(a, b, c, normal, supercell)
        )

    def is_nonpolarized(self):
        return len(self._raw_density.charge) == 1

    def is_collinear(self):
        return len(self._raw_density.charge) == 2

    def is_noncollinear(self):
        return len(self._raw_density.charge) == 4

    @property
    def _selection(self):
        selection_map = {
            "tau": "kinetic_energy",
            "kinetic_energy": "kinetic_energy",
            "kinetic_energy_density": "kinetic_energy",
        }
        return selection_map.get(self._selection_name)

    def _structure(self):
        return StructureHandler.from_data(self._raw_density.structure)

    def _bader_grid(self, selection):
        _, selector, selections = self._select_components(selection)
        return {self._label(selector.label(sel)): selector[sel].T for sel in selections}

    def _bader_reference(self, selection):
        "Peaked scalar density (valence + core) used only to define the basins."
        if self._raw_density.core.is_none():
            return None
        charge = np.asarray(self._raw_density.charge)
        core = np.asarray(self._raw_density.core)[0]
        return (charge[0] + core).T

    def _read_density(self):
        density = self.to_numpy()
        if self._selection:
            yield self._selection, density
        else:
            yield "charge", density[0]
            if self.is_collinear():
                yield "magnetization", density[1]
            elif self.is_noncollinear():
                yield "magnetization", density[1:]

    def _select_components(self, selection):
        map_ = self._create_map()
        selector = index.Selector({0: map_}, self._raw_density.charge)
        tree = select.Tree.from_selection(selection or _INTERNAL)
        selections = list(self._filter_noncollinear_magnetization_from_selections(tree))
        self._raise_error_if_component_missing(selections, map_)
        return map_, selector, selections

    def _raise_error_if_component_missing(self, selections, map_):
        # indexing a component beyond the last one would silently select nothing
        number_components = len(self._raw_density.charge)
        missing = [name for name, index_ in map_.items() if index_ >= number_components]
        for selection, name in itertools.product(selections, missing):
            if not select.contains(selection, name):
                continue
            if self.is_nonpolarized():
                _raise_is_nonpolarized_error()
            else:
                _raise_is_collinear_error()

    def _filter_noncollinear_magnetization_from_selections(self, tree):
        if self._selection or not self.is_noncollinear():
            yield from tree.selections()
        else:
            filtered_selections = tree.selections(filter=set(_MAGNETIZATION))
            for filtered, unfiltered in zip(filtered_selections, tree.selections()):
                if filtered != unfiltered and len(filtered) != 1:
                    _raise_component_not_specified_error(unfiltered)
                yield filtered

    def _create_map(self):
        map_ = {
            choice: self._index_component(component)
            for component, choices in _COMPONENTS.items()
            for choice in choices
        }
        self._add_magnetization_for_charge(map_)
        return map_

    def _index_component(self, component):
        if self.is_collinear():
            component = (0, 2, 3, 1)[component]
        return component

    def _add_magnetization_for_charge(self, map_):
        # Without spin polarization, the names are known but the component is missing.
        # For a noncollinear density, they are not a component but contain three of them.
        if self._selection or self.is_noncollinear():
            return
        for key in _MAGNETIZATION:
            map_[key] = 1

    def _grid_quantity(self, selector, selection, map_, user_options):
        # The colors are left to the backend unless the user picked one.
        component_label = selector.label(selection)
        component = map_.get(component_label, -1)
        return view.GridQuantity(
            quantity=selector[selection].T[np.newaxis],
            label=self._label(component_label),
            isosurfaces=self._isosurfaces(component, **user_options),
            scheme=self._scheme(component),
        )

    def _scheme(self, component):
        # Spin up and down are opposite phenomena, so a magnetization component is
        # symmetric and drawn at +isolevel and -isolevel. The density itself is
        # positive, and a sum of components may have either sign.
        if component > 0:
            return "symmetric"
        return "positive" if component == 0 else "auto"

    def _label(self, component_label):
        if component_label == _INTERNAL:
            return self._selection or "charge"
        elif self._selection:
            return f"{self._selection}({component_label})"
        else:
            return component_label

    def _isosurfaces(self, component, isolevel=0.2, color=None, opacity=None):
        if component > 0:
            _raise_error_if_color_is_specified(color)
        return [view.Isosurface(isolevel, color, opacity)]


@quantity("density")
class Density(view.Mixin):
    """This class accesses various densities (charge, magnetization, ...) of VASP.

    The charge density is one key quantity optimized by VASP. With this class you
    can extract the final density and visualize it within the structure of the
    system. For collinear calculations, one can also consider the magnetization
    density. For noncollinear calculations, the magnetization density has three
    components. One may also be interested in the kinetic energy density for
    metaGGA calculations.

    Examples
    --------

    First, we create some example data so that you can follow along. Alternatively, you
    can use your own data if you have run VASP and construct `calculation` from it.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()

    To produce density plots, please check the `to_contour` and `to_quiver` functions for
    a more detailed documentation.

    To produce a contour plot:

    >>> calculation.density.to_contour(a=0)
    Graph(series=[Contour(data=array([[...]]), ..., cut='a', ...)], ...)

    You can also visualize a 3d isosurface of the density:

    >>> calculation.density.plot()
    View(elements=array([[...]]...), lattice_vectors=array([[[...]]]...), positions=array([[[...]]]...), grid_scalars=[GridQuantity(quantity=array([[[[...]]]]...), label='charge', isosurfaces=[Isosurface(...)], scheme='positive', ...)], ...)

    For your own postprocessing, you can read the density into a Python dictionary:

    >>> calculation.density.read()
    {'structure': ..., 'charge': array([[[...]]]...)}

    Alternatively, obtain the density as a numpy array directly:

    >>> calculation.density.to_numpy()
    array([[[[...]]]]...)

    It is also possible to test for non-polarized, collinear, and noncollinear calculations
    with:

    >>> calculation.density.is_nonpolarized()
    True
    >>> calculation.density.is_collinear()
    False
    >>> calculation.density.is_noncollinear()
    False

    You can inspect possible selections with:

    >>> calculation.density.selections()
    {'component': ['0'], 'density': [...]}

    To produce a quiver plot for a noncollinear calculation:

    >>> from py4vasp import demo
    >>> calculation_nc = demo.calculation(selection="noncollinear")
    >>> calculation_nc.density.is_noncollinear()
    True
    >>> calculation_nc.density.to_quiver(c=0, supercell=2)
    Graph(series=[Contour(data=array([[[...]]]), ..., cut='c', ...)], ...)

    Please check the documentation of these methods for more details on how to use them
    and which options they provide.
    """

    def __init__(self, source, quantity_name="density", selection_name=None):
        self._source = source
        self._quantity_name = quantity_name
        self._selection_name = selection_name

    @classmethod
    def from_data(cls, raw_density):
        return cls(source=DataSource(raw_density))

    def __getitem__(self, selection_name) -> "Density":
        new = copy.copy(self)
        new._selection_name = selection_name
        return new

    def _handler_factory(self, raw):
        return DensityHandler.from_data(raw, selection_name=self._selection_name)

    def _merge_by_source(self, selection, method, **kwargs):
        # The handler labels the density by its source, so dispatch every selected
        # source through self[source] instead of passing the selection on directly.
        # A selection naming only components keeps the source chosen by indexing.
        results = {}
        for context in _parse_selections(self._quantity_name, selection):
            source = context.selection_name or self._selection_name
            selection_of_source = source
            if context.remaining_selection is not None:
                remaining = context.remaining_selection
                selection_of_source = f"{source}({remaining})" if source else remaining
            density = self[source]
            results[source or DEFAULT_SELECTION] = merge_default(
                density._source,
                density._quantity_name,
                selection_of_source,
                density._handler_factory,
                method,
                **kwargs,
            )
        if len(results) == 1:
            return next(iter(results.values()))
        return results

    def _is_available(self, raw_data, selection=None, method=None) -> bool:
        # to_quiver visualizes the magnetization, which only exists for collinear or
        # noncollinear calculations (the leading dimension of charge is 2 or 4).
        if not is_available_raw(self._quantity_name, raw_data, selection=selection):
            return False
        if method == "to_quiver":
            return len(raw_data.charge) in (2, 4)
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
            selection or self._selection_name,
            self._handler_factory,
            DensityHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    def read(self, selection: str | None = None) -> dict:
        """Read the density into a dictionary.

        Parameters
        ----------
        selection : str | None
            VASP computes different densities depending on the INCAR settings. With this
            parameter, you can control which one of them is returned, e.g.
            ``"kinetic_energy"``; it takes precedence over a source chosen by indexing
            like ``density["tau"]``. Please use the `selections` routine to get a list
            of all possible choices.

        Returns
        -------
        dict
            Contains the structure information as well as the density represented
            on a grid in the unit cell.
        """
        return self._merge_by_source(selection, DensityHandler.to_dict)

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`."""
        return self.read(selection)

    @documentation.format(
        component0=_join_with_emphasis(_COMPONENTS[0]),
        component1=_join_with_emphasis(_COMPONENTS[1]),
        component2=_join_with_emphasis(_COMPONENTS[2]),
        component3=_join_with_emphasis(_COMPONENTS[3]),
    )
    def selections(self) -> dict:
        """Returns possible densities VASP can produce along with all available components.

        In the dictionary, the key *density* lists all different densities you can access
        from the VASP output provided you set the relevant INCAR tags. You can combine
        any of these with any possible choice from the key *component* to further
        specify the particular output you will receive. If you do not specify a *density*
        or a *component* the other routines will default to the electronic charge and
        the 0-th component.

        To nest density and component, please use parentheses, e.g. ``charge(1, 2)`` or
        ``3(kinetic_energy)``.

        For convenience, py4vasp accepts the following aliases

        electronic charge density
            *charge*, *n*, *charge_density*, and *electronic_charge_density*

        kinetic energy density
            *tau*, *kinetic_energy*, and *kinetic_energy_density*

        0th component
            {component0}

        1st component
            {component1}

        2nd component
            {component2}

        3rd component
            {component3}

        Returns
        -------
        dict
            Possible densities and components to pass as selection in other functions
            on density.

        Notes
        -----
        In the special case of collinear calculations, *magnetization*, *mag*, and *m*
        are another alias for the 3rd component of the charge density.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> calculation.density.selections()
        {{'component': ['0'], 'density': [...]}}

        A nonpolarized calculation has only one component. A noncollinear one also
        contains the magnetization. Select the charge density to read both

        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")
        >>> noncollinear_calculation.density.to_dict("n")
        {{'structure': {{...}}, 'charge': array([[[...]]]...), 'magnetization': array([[[[...]]]]...)}}

        or plot one component of the magnetization

        >>> noncollinear_calculation.density.plot("magnetization(3)")
        View(...)

        Using synonyms and nesting

        >>> noncollinear_calculation.density.plot("m(1,2) mag(sigma_z)")
        View(...)
        """
        result = merge_default(
            self._source,
            self._quantity_name,
            self._selection_name,
            self._handler_factory,
            DensityHandler.selections,
        )
        result["density"] = list(raw_module.selections(self._quantity_name))
        return result

    def to_numpy(self, selection: str | None = None):
        """Convert the density to a numpy array.

        The number of components is 1 for nonpolarized calculations, 2 for collinear
        calculations, and 4 for noncollinear calculations. Each component is 3
        dimensional according to the grid VASP uses for the FFTs.

        Parameters
        ----------
        selection : str | None
            Select which density VASP computed is converted, e.g. ``"kinetic_energy"``.
            It takes precedence over a source chosen by indexing like ``density["tau"]``.

        Returns
        -------
        np.ndarray
            All components of the selected density.
        """
        return self._merge_by_source(selection, DensityHandler.to_numpy)

    def to_view(
        self,
        selection: Optional[str] = None,
        supercell: slicing.Supercell | None = None,
        **user_options: Any,
    ) -> view.View:
        """Plot the selected density as a 3d isosurface within the structure.

        Parameters
        ----------
        selection : str | None
            Can be either *charge* or *magnetization*, depending on which quantity
            should be visualized.  For a noncollinear calculation, the density has
            4 components which can be represented in a 2x2 matrix. Specify the
            component of the density in terms of the Pauli matrices: sigma_1,
            sigma_2, sigma_3. You can also select the source, i.e. which density VASP
            computed, e.g. ``"kinetic_energy"``, or both at once like
            ``"kinetic_energy(3)"``.

        supercell : int | ArrayLike | None
            If present the data is replicated the specified number of times along each
            direction: one integer for all three lattice vectors or three integers,
            one for each.

        user_options : Any
            Settings of the isosurface; any other keyword raises an error:

            - *isolevel* (default 0.2): the value at which the isosurface is drawn. A
              magnetization is drawn at +isolevel and -isolevel, so there the sign of
              the isolevel does not matter.
            - *color*: the color of the isosurface, e.g. "red" or "#2FB5AB". A
              magnetization does not take a color.
            - *opacity*: from 0 (transparent) to 1 (opaque).

            Without color and opacity, NGL draws the density cyan and a magnetization
            blue at +isolevel and red at -isolevel, with an opacity of 0.6. VASP Viewer
            picks colors that fit the data and draws them opaque.

        Returns
        -------
        View
            Visualize an isosurface of the density within the 3d structure.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> collinear_calculation = demo.calculation(selection="collinear")
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        Plot an isosurface of the electronic charge density

        >>> calculation.density.plot()
        View(...)

        Plot isosurfaces for positive (blue) and negative (red) magnetization
        of a spin-polarized calculation (ISPIN=2)

        >>> collinear_calculation.density.plot("m")
        View(...)

        Plot the isosurface for the third component of a noncollinear magnetization

        >>> noncollinear_calculation.density.plot("m(3)")
        View(...)
        """
        return self._merge_by_source(
            selection, DensityHandler.to_view, supercell=supercell, **user_options
        )

    @documentation.format(plane=slicing.PLANE, common_parameters=_COMMON_PARAMETERS)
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
        """Generate a contour plot of the selected component of the density.

        {plane}

        Parameters
        ----------
        selection : str | None
            Select which component of the density you want to visualize, the source,
            i.e. which density VASP computed, e.g. ``"kinetic_energy"``, or both at
            once like ``"kinetic_energy(3)"``. Please use the `selections` method to
            get all available choices.

        {common_parameters}

        Returns
        -------
        Graph
            A contour plot in the plane spanned by the 2 remaining lattice vectors.


        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        Cut a plane through the magnetization density at the origin of the third lattice
        vector.

        >>> noncollinear_calculation.density.to_contour("3", c=0)
        Graph(...)

        Replicate a plane in the middle of the second lattice vector 2 times in each
        direction.

        >>> calculation.density.to_contour(b=0.5, supercell=2)
        Graph(...)

        Take a slice of the kinetic energy density along the first lattice vector and
        rotate it such that the normal of the plane aligns with the x axis.

        >>> calculation.density.to_contour("kinetic_energy", a=0.3, normal="x")
        Graph(...)
        """
        return self._merge_by_source(
            selection,
            DensityHandler.to_contour,
            a=a,
            b=b,
            c=c,
            normal=normal,
            supercell=supercell,
        )

    @documentation.format(plane=slicing.PLANE, common_parameters=_COMMON_PARAMETERS)
    def to_quiver(
        self,
        selection: Optional[str] = None,
        *,
        a: slicing.CutFraction = None,
        b: slicing.CutFraction = None,
        c: slicing.CutFraction = None,
        normal: slicing.Normal | None = None,
        supercell: slicing.PlaneSupercell | None = None,
    ) -> graph.Graph:
        """Generate a quiver plot of magnetization density.

        {plane}

        For a collinear calculation, the magnetization density will be aligned with the
        y axis of the plane. For noncollinear calculations, the magnetization density
        is projected into the plane.

        Parameters
        ----------
        selection : str | None
            Select which density VASP computed is shown, e.g. ``"kinetic_energy"``.
            It takes precedence over a source chosen by indexing like ``density["tau"]``.

        {common_parameters}

        Returns
        -------
        Graph
            A quiver plot in the plane spanned by the 2 remaining lattice vectors.


        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data of a noncollinear calculation. In a collinear one, all arrows
        are aligned with the y axis of the figure.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="noncollinear")

        Cut a plane at the origin of the third lattice vector.

        >>> calculation.density.to_quiver(c=0)
        Graph(...)

        Replicate a plane in the middle of the second lattice vector 2 times in each
        direction.

        >>> calculation.density.to_quiver(b=0.5, supercell=2)
        Graph(...)

        Take a slice of the spin components of the kinetic energy density along the
        first lattice vector and rotate it such that the normal of the plane aligns with
        the x axis.

        >>> calculation.density.to_quiver("kinetic_energy", a=0.3, normal="x")
        Graph(...)
        """
        return self._merge_by_source(
            selection,
            DensityHandler.to_quiver,
            a=a,
            b=b,
            c=c,
            normal=normal,
            supercell=supercell,
        )

    def is_nonpolarized(self, selection=None):
        "Returns whether the density is not spin polarized."
        return self._merge_by_source(selection, DensityHandler.is_nonpolarized)

    def is_collinear(self, selection=None):
        "Returns whether the density has a collinear magnetization."
        return self._merge_by_source(selection, DensityHandler.is_collinear)

    def is_noncollinear(self, selection=None):
        "Returns whether the density has a noncollinear magnetization."
        return self._merge_by_source(selection, DensityHandler.is_noncollinear)

    def bader_analysis(self, selection=None, *, snap_to_atoms=True):
        """Partition the selected density into atomic Bader basins.

        Bader basins follow the topology of the charge density, which is why only
        the density exposes this method. The resulting analysis can be reused to
        integrate any other grid quantity via its ``bader_charge`` method.

        Parameters
        ----------
        selection : str
            Select a single density component to partition. Defaults to the
            default charge density.
        snap_to_atoms : bool
            Snap every density maximum to its nearest atom (default). Disable to
            label basins by the raw maxima instead.

        Returns
        -------
        BaderAnalysis
            An analysis object whose basins can be visualized with ``plot`` and
            whose Bader charges are available via ``charges``.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> analysis = calculation.density.bader_analysis()
        >>> analysis.charges()
        {...}
        """
        return bader.analysis(self, selection, snap_to_atoms=snap_to_atoms)

    def bader_charge(self, selection=None, *, bader_analysis=None):
        """Integrate the selected density within Bader basins.

        Parameters
        ----------
        selection : str
            Select which density component to integrate. Defaults to the default
            charge density.
        bader_analysis : BaderAnalysis
            The basins to integrate in, obtained from :meth:`bader_analysis`. This
            argument is required because the basins are defined by the density
            topology rather than reconstructed on the fly.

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
        >>> calculation.density.bader_charge(bader_analysis=basins)
        {...}
        """
        return bader.charge(self, selection, bader_analysis=bader_analysis)

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method not in ("to_view", "to_contour"):
            return []
        number_components = merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            lambda handler: len(handler._raw_density.charge),
        )
        magnetization = {3: list(_MAGNETIZATION)} if number_components == 2 else {}
        return [_density.component_axis(_COMPONENTS, number_components, magnetization)]


def _raise_error_if_color_is_specified(color):
    if color is not None:
        msg = "Specifying the color of a magnetic isosurface is not implemented."
        raise exception.NotImplemented(msg)


def _raise_component_not_specified_error(selec_tuple):
    msg = (
        "Invalid selection: selection='"
        + ", ".join(selec_tuple)
        + "'. For a noncollinear calculation, the density has 4 components which can be represented in a 2x2 matrix. Specify the component of the density in terms of the Pauli matrices: sigma_1, sigma_2, sigma_3. E.g.: m(sigma_1)."
    )
    raise exception.IncorrectUsage(msg)


def _raise_is_nonpolarized_error():
    msg = "Density does not contain magnetization. Please rerun VASP with ISPIN = 2 or LNONCOLLINEAR = T to obtain it."
    raise exception.NoData(msg)


def _raise_is_collinear_error():
    msg = "Density does not contain noncollinear magnetization. Please rerun VASP with LNONCOLLINEAR = T to obtain it."
    raise exception.NoData(msg)


def _raise_error_if_no_data(data, selection_name=None):
    if not data.is_none():
        return
    if selection_name == "all_electron":
        # unlike the other densities, the all-electron density is in vaspout.h5
        raise exception.NoData(
            "The all-electron density was not found in vaspout.h5. Please use "
            "`is_available` to check which densities this calculation contains."
        )
    raise exception.NoData(
        "Density data was not found. Note that the density information is written "
        "on the demand to a different file (vaspwave.h5). Please make sure that "
        "this file exists and LCHARGH5 = T is set in the INCAR file. Another "
        'common issue is when you create `Calculation.from_file("vaspout.h5")` '
        "because this will overwrite the default file behavior."
    )
