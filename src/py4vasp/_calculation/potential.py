# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import copy
import itertools
from typing import Any, Optional, Union

import numpy as np

from py4vasp import exception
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
from py4vasp._raw.models import PotentialModel
from py4vasp._third_party import graph, view
from py4vasp._util import (
    check,
    density,
    documentation,
    form,
    index,
    select,
    slicing,
    suggest,
)

VALID_KINDS = ("total", "ionic", "xc", "hartree")
_OPTIONS = ("isolevel", "color", "opacity")
_COMPONENTS = {
    0: ["0", "unity", "sigma_0", "scalar"],
    1: ["1", "sigma_x", "x", "sigma_1"],
    2: ["2", "sigma_y", "y", "sigma_2"],
    3: ["3", "sigma_z", "z", "sigma_3"],
}
_MAGNETIC_COMPONENTS = {choice for key in (1, 2, 3) for choice in _COMPONENTS[key]}
_COMMON_PARAMETERS = f"""\
{slicing.PARAMETERS}
supercell : int | ArrayLike | None
    Replicate the contour plot periodically a given number of times: one integer for
    both lattice vectors of the plane or two integers, one for each. If you provide two
    different numbers, the resulting cell will be the two remaining lattice vectors
    multiplied by the specific number.
"""


class PotentialHandler:
    """Handler for potential data — performs all data access and transformation."""

    def __init__(self, raw_potential: raw.Potential):
        self._raw_potential = raw_potential

    @classmethod
    def from_data(cls, raw_potential: raw.Potential) -> "PotentialHandler":
        return cls(raw_potential)

    def __str__(self) -> str:
        potential = self._raw_potential.total_potential
        if _is_collinear(potential):
            description = "collinear potential:"
        elif _is_noncollinear(potential):
            description = "noncollinear potential:"
        else:
            description = "nonpolarized potential:"
        stoichiometry = _stoichiometry.Stoichiometry.from_data(
            self._raw_potential.structure.stoichiometry
        )
        structure = f"structure: {stoichiometry}"
        grid = f"grid: {potential.shape[3]}, {potential.shape[2]}, {potential.shape[1]}"
        available = "available: " + ", ".join(
            kind for kind in VALID_KINDS if not self._get_potential(kind).is_none()
        )
        return "\n    ".join([description, structure, grid, available])

    def to_dict(self) -> dict:
        result = {"structure": self._structure().to_dict()}
        items = [self._generate_items(kind) for kind in VALID_KINDS]
        result.update(itertools.chain(*items))
        return result

    def to_database(self) -> PotentialModel:
        total_potential_mean = None
        total_potential_mean_up = None
        total_potential_mean_down = None
        total_potential_mean_magnetization = None
        total_potential = self._get_potential("total")
        if not check.is_none(total_potential):
            total_potential = np.moveaxis(total_potential, 0, -1).T
            total_potential_mean = float(np.mean(total_potential[0]))
            total_potential_mean_up = (
                float(np.mean(total_potential[0] + total_potential[1]))
                if _is_collinear(total_potential)
                else total_potential_mean / 2.0
            )
            total_potential_mean_down = (
                float(np.mean(total_potential[0] - total_potential[1]))
                if _is_collinear(total_potential)
                else total_potential_mean / 2.0
            )
            total_potential_mean_magnetization = (
                float(np.mean(np.linalg.norm(total_potential[1:], axis=-1)))
                if _is_noncollinear(total_potential)
                else None
            )

        has_potential_dict = {
            f"has_{kind}_potential": not check.is_none(self._get_potential(kind))
            for kind in VALID_KINDS
        }

        return PotentialModel(
            **has_potential_dict,
            total_potential_mean=total_potential_mean,
            total_potential_mean_up=total_potential_mean_up,
            total_potential_mean_down=total_potential_mean_down,
            total_potential_mean_magnetization=total_potential_mean_magnetization,
        )

    def to_view(
        self,
        selection: str = "total",
        supercell: Optional[Union[int, np.ndarray]] = None,
        **user_options,
    ):
        check.raise_error_if_options_unknown(user_options, _OPTIONS, "potential plot")
        potentials = {
            label: (component, data)
            for label, component, data in self._select_potentials(selection)
        }
        isosurface = self._create_isosurface(**user_options)
        viewer = self._structure().to_view(supercell)
        viewer.grid_scalars = [
            view.GridQuantity(
                quantity=data[np.newaxis],
                label=label,
                isosurfaces=[isosurface],
                scheme=_scheme(component),
            )
            for label, (component, data) in potentials.items()
        ]
        return viewer

    def to_contour(
        self,
        selection: str = "total",
        *,
        a: Optional[float] = None,
        b: Optional[float] = None,
        c: Optional[float] = None,
        normal: Optional[str] = None,
        supercell: Optional[Union[int, np.ndarray]] = None,
    ):
        potentials = dict(self._get_potentials(selection))
        visualizer = density.Visualizer(self._structure())
        slice_arguments = density.SliceArguments(a, b, c, normal, supercell)
        return visualizer.to_contour(potentials, slice_arguments, isolevels=False)

    def to_quiver(
        self, selection="total", *, a=None, b=None, c=None, normal=None, supercell=None
    ):
        potentials = dict(self._get_potentials(selection, is_magnetic=True))
        visualizer = density.Visualizer(self._structure())
        slice_arguments = density.SliceArguments(a, b, c, normal, supercell)
        return visualizer.to_quiver(potentials, slice_arguments)

    def _structure(self):
        return StructureHandler.from_data(self._raw_potential.structure)

    def _bader_grid(self, selection):
        return dict(self._get_potentials(selection or "total"))

    def _get_potentials(self, selection, is_magnetic=False):
        for label, _, data in self._select_potentials(selection, is_magnetic):
            yield label, data

    def _select_potentials(self, selection, is_magnetic=False):
        tree = select.Tree.from_selection(selection)
        for selection in tree.selections():
            kind, component = self._determine_kind_and_component(selection)
            selector = self._create_selector(kind, component, is_magnetic)
            component_label = component[0] if component else ""
            label = self._get_label(kind, component_label)
            yield label, component_label, selector[component].T

    def _determine_kind_and_component(self, selection):
        for kind in VALID_KINDS:
            if kind in selection:
                remaining = list(selection)
                remaining.remove(kind)
                return kind, tuple(remaining)
        return "total", selection

    def _get_label(self, kind, component):
        return f"{kind} potential" + (f"({component})" if component else "")

    def _create_selector(self, kind, component, is_magnetic):
        if is_magnetic:
            return self._create_magnetic_selector(kind, component)
        else:
            return self._create_nonmagnetic_selector(kind)

    def _create_magnetic_selector(self, kind, component):
        _raise_error_if_kind_incorrect(kind, ("total", "xc"))
        _raise_error_if_component_selected(component)
        potential = self._get_potential(kind)
        _raise_error_if_nonpolarized_potential(potential)
        return index.Selector(maps={}, data=potential, reduction=_PotentialReduction)

    def _create_nonmagnetic_selector(self, kind):
        potential = self._get_potential(kind)
        maps = {0: self._create_map(potential)}
        return index.Selector(maps, potential, reduction=_PotentialReduction)

    def _get_potential(self, kind):
        return getattr(self._raw_potential, f"{kind}_potential")

    def _kinds_and_components(self):
        kinds = [
            kind for kind in VALID_KINDS if not check.is_none(self._get_potential(kind))
        ]
        return kinds, len(self._raw_potential.total_potential)

    def _create_map(self, potential):
        if _is_nonpolarized(potential):
            return {choice: 0 for choice in _COMPONENTS[0]}
        elif _is_collinear(potential):
            return {
                **{choice: 0 for choice in _COMPONENTS[0]},
                **{choice: 1 for choice in _COMPONENTS[3]},
                **{"up": slice(None), "down": slice(None)},
            }
        return {
            choice: component
            for component, choices in _COMPONENTS.items()
            for choice in choices
        }

    def _create_isosurface(self, isolevel=0, color=None, opacity=None):
        # the backend picks color and opacity unless the user did
        return view.Isosurface(isolevel, color, opacity)

    def _generate_items(self, kind):
        potential = self._get_potential(kind)
        if check.is_none(potential):
            return
        potential = np.moveaxis(potential, 0, -1).T
        yield kind, potential[0]
        if _is_collinear(potential):
            yield f"{kind}_up", potential[0] + potential[1]
            yield f"{kind}_down", potential[0] - potential[1]
        elif _is_noncollinear(potential):
            yield f"{kind}_magnetization", potential[1:]


@quantity("potential")
class Potential(view.Mixin):
    """The local potential describes the interactions between electrons and ions.

    In DFT calculations, the local potential consists of various contributions, each
    representing different aspects of the electron-electron and electron-ion
    interactions. The ionic potential arises from the attraction between electrons and
    the atomic nuclei. The Hartree potential accounts for the repulsion between
    electrons resulting from the electron density itself. Additionally, the
    exchange-correlation (xc) potential approximates the effects of electron exchange
    and correlation. The accuracy of this approximation directly influences the
    accuracy of the calculated properties.

    In VASP, the local potential is defined in real space on the FFT grid. You control
    which potentials are written with the :tag:`WRT_POTENTIAL` tag. This class provides
    the methods to read and visualize the potential. If you are interested in the
    average potential, you may also look at the
    :data:`~py4vasp.calculation.workfunction`.

    Examples
    --------
    First, we create some example data so that you can follow along. Alternatively, you
    can use your own data if you have run VASP and construct `calculation` from it.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()

    See some basic information about the Potential by printing the object:

    >>> print(calculation.potential)
    nonpolarized potential:...

    For your own postprocessing, you can read the potential data into a Python dictionary:

    >>> calculation.potential.read()
    {'structure': {...}, 'total': array([[[...]]]...), 'ionic': array([[[...]]]...), 'xc': array([[[...]]]...), 'hartree': array([[[...]]]...)}

    You can also plot the 3d isosurface of the selected potential:

    >>> calculation.potential.plot()
    View(...)

    Alternatively, you can visualize a contour plot of the potential in a plane:

    >>> calculation.potential.to_contour(c=0)
    Graph(series=[Contour(data=array([[...]]...), ..., cut='c', ...)], ...)

    You can check possible selections for the potential:

    >>> calculation.potential.selections()
    {'potential': ['default'...]...}

    Please check the documentation of each of these methods for more details on
    how to use them and which options they provide.
    """

    def __init__(self, source, quantity_name="potential"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(cls, raw_potential):
        return cls(source=DataSource(raw_potential))

    def _handler_factory(self, raw):
        return PotentialHandler.from_data(raw)

    def _is_available(self, raw_data, selection=None, method=None) -> bool:
        # VASP writes only the potentials selected in the INCAR, so all four kinds
        # (total/hartree/ionic/xc) are optional. Reading needs the structure plus at
        # least one potential; to_view/to_contour visualize the default total
        # potential; to_quiver needs a magnetic (collinear/noncollinear) total or xc.
        if not is_available_raw(self._quantity_name, raw_data, selection=selection):
            return False  # the required structure is missing
        present = {
            kind: not check.is_none(getattr(raw_data, f"{kind}_potential"))
            for kind in VALID_KINDS
        }
        if method in ("to_view", "to_contour"):
            return present["total"]
        if method == "to_quiver":
            if present["total"]:
                potential = raw_data.total_potential
            elif present["xc"]:
                potential = raw_data.xc_potential
            else:
                return False
            return _is_collinear(potential) or _is_noncollinear(potential)
        return any(present.values())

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
            PotentialHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    def read(self, selection: str | None = None) -> dict:
        """Store all available contributions to the potential in a dictionary.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.

        Returns
        -------
        dict
            The dictionary contains the total potential as well as the potential
            differences between up and down for collinear or the directional potential
            for noncollinear calculations. If individual contributions to the potential
            are available, these are returned, too. Structural information is given for
            reference.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PotentialHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection)

    def to_view(
        self,
        selection: str = "total",
        supercell: slicing.Supercell | None = None,
        **user_options: Any,
    ) -> view.View:
        """Plot an isosurface of a selected potential.

        Parameters
        ----------
        selection : str
            Select the kind of potential of which you want the isosurface.
        supercell : int | ArrayLike | None
            If present the data is replicated the specified number of times along each
            direction: one integer for all three lattice vectors or three integers,
            one for each.
        user_options : Any
            Settings of the isosurface; any other keyword raises an error:

            - *isolevel* (default 0): the value in eV at which the isosurface is
              drawn.
            - *color*: the color of the isosurface, e.g. "red" or "#2FB5AB".
            - *opacity*: from 0 (transparent) to 1 (opaque).

            Without color and opacity, NGL draws the isosurface cyan with an opacity
            of 0.6, while VASP Viewer picks a color that fits the data and draws it
            opaque.

        Returns
        -------
        View
            A visualization of the potential isosurface within the crystal structure.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PotentialHandler.to_view,
            supercell=supercell,
            **user_options,
        )

    @documentation.format(plane=slicing.PLANE, parameters=_COMMON_PARAMETERS)
    def to_contour(
        self,
        selection: str = "total",
        *,
        a: slicing.CutFraction = None,
        b: slicing.CutFraction = None,
        c: slicing.CutFraction = None,
        normal: slicing.Normal | None = None,
        supercell: slicing.PlaneSupercell | None = None,
    ) -> graph.Graph:
        """Generate a 2D contour plot of the selected potential on a slice through the cell.

        {plane}

        Parameters
        ----------
        selection : str, optional
            Specifies which potential to plot. Can be any of the valid kinds
            ("total", "ionic", "xc", "hartree"). For "total" and "xc" potentials
            in spin-polarized calculations, you can select "up" or "down" components
            (e.g., "total(up)"). For noncollinear calculations, you can select
            spin components ("x", "y", "z").

        {parameters}

        Returns
        -------
        Graph
            A Graph object containing the contour plot. The plot shows the selected
            potential component on the specified 2D slice.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        Cut a plane through the potential at the origin of the third lattice vector.

        >>> calculation.potential.to_contour(c=0)
        Graph(...)

        Plot the Hartree potential in the (100) plane crossing at 0.5 fractional coordinate

        >>> calculation.potential.to_contour(selection="hartree", a=0.5)
        Graph(...)

        Plot the sigma_z-component of the xc potential in a 2x2 supercell in the plane
        defined by the first two lattice vectors.

        >>> noncollinear_calculation.potential.to_contour("xc(sigma_z)", c=0.2, supercell=2)
        Graph(...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PotentialHandler.to_contour,
            a=a,
            b=b,
            c=c,
            normal=normal,
            supercell=supercell,
        )

    @documentation.format(plane=slicing.PLANE, parameters=_COMMON_PARAMETERS)
    def to_quiver(
        self,
        selection: str = "total",
        *,
        a: slicing.CutFraction = None,
        b: slicing.CutFraction = None,
        c: slicing.CutFraction = None,
        normal: slicing.Normal | None = None,
        supercell: slicing.PlaneSupercell | None = None,
    ) -> graph.Graph:
        """Generate a 2D quiver plot of the magnetic part of the potential on a slice.

        This method visualizes the vector field of the magnetization potential
        (difference between spin-up and spin-down potentials for collinear cases,
        or the vector components for noncollinear cases) as arrows on a 2D slice
        through the simulation cell.

        {plane}

        Parameters
        ----------
        selection : str, optional
            Specifies which magnetic potential to plot. It must be a kind that
            can have a magnetic component, i.e., "total" or "xc".
            Component selection is not allowed for quiver plots as it inherently plots
            the vector nature of the magnetization.

        {parameters}

        Returns
        -------
        Graph
            A Graph object containing the quiver plot. The plot shows
            arrows representing the magnitude and direction of the magnetic
            potential in the specified 2D slice.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run a magnetic calculation with VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="noncollinear")

        Plot the magnetization of the total potential in the a-b plane

        >>> calculation.potential.to_quiver(c=0)
        Graph(...)

        Plot the magnetization of the xc potential in the (010) plane
        crossing at 0.25 fractional coordinate, using a 2x2 supercell.

        >>> calculation.potential.to_quiver(selection="xc", b=0.25, supercell=2)
        Graph(...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            PotentialHandler.to_quiver,
            a=a,
            b=b,
            c=c,
            normal=normal,
            supercell=supercell,
        )

    def bader_charge(self, selection=None, *, bader_analysis=None):
        """Integrate the selected potential within Bader basins.

        The local potential is minimal rather than maximal at the nuclei, so it
        cannot define its own basins. You therefore supply the basins through
        ``bader_analysis``, obtained from :meth:`Density.bader_analysis`.

        Parameters
        ----------
        selection : str
            Select which potential to integrate. Defaults to the total potential.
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
        >>> calculation.potential.bader_charge(bader_analysis=basins)
        {...}
        """
        return bader.charge(self, selection, bader_analysis=bader_analysis)

    def _to_database(self) -> dict:
        """Return {quantity[_selection]: handler_result} for database storage."""
        return merge_to_database(
            self._source,
            self._quantity_name,
            PotentialHandler.from_data,
            PotentialHandler.to_database,
        )

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method not in ("to_view", "to_contour", "to_quiver"):
            return []
        kinds, number_components = merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            lambda handler: handler._kinds_and_components(),
        )
        if method == "to_quiver":
            magnetic = [kind for kind in kinds if kind in ("total", "xc")]
            return [form.choice_axis("kind", magnetic)] if number_components > 1 else []
        components = density.component_axis(_COMPONENTS, number_components)
        if number_components == 2:
            components["tokens"] += [
                form.token("up", description="the spin-up channel"),
                form.token("down", description="the spin-down channel"),
            ]
        return [form.choice_axis("kind", kinds), components]


class _PotentialReduction(index.Reduction):
    def __init__(self, keys):
        self._selection = keys[0]

    def __call__(self, array, axis):
        if self._is_magnetic_potential(axis):
            return np.moveaxis(array[1:], 0, -1)
        if self._selection == "up":
            return array[0] + array[1]
        if self._selection == "down":
            return array[0] - array[1]
        return array[0]

    def _is_magnetic_potential(self, axis):
        return axis == ()


def _is_nonpolarized(potential):
    return potential.shape[0] == 1


def _is_collinear(potential):
    return potential.shape[0] == 2


def _is_noncollinear(potential):
    return potential.shape[0] == 4


def _raise_error_if_kind_incorrect(kind, valid_kinds=VALID_KINDS):
    if kind in valid_kinds:
        return
    message = f"""\
The selection "{kind}" is not a selection for the potential. Only the following \
selections are allowed: "{'", "'.join(VALID_KINDS)}". \
{suggest.did_you_mean(kind, valid_kinds)}Please check for spelling errors."""
    raise exception.IncorrectUsage(message, field="selection")


def _raise_error_if_component_selected(component):
    if not component:
        return
    message = f"Selecting a component {component} is not implemented for quiver plots."
    raise exception.NotImplemented(message, field="selection")


def _raise_error_if_no_data(data, kind="total"):
    if data.is_none():
        message = f"Cannot find the {kind} potential data. "
        if kind == "total":
            message += (
                "Did you set LVTOT = T or WRT_POTENTIAL = total in the INCAR file?"
            )
        else:
            message += f"Did you set WRT_POTENTIAL = {kind} in the INCAR file?"
        raise exception.NoData(message)


def _raise_error_if_nonpolarized_potential(potential):
    if _is_nonpolarized(potential):
        message = "Cannot visualize nonpolarized potential as quiver plot."
        raise exception.DataMismatch(message)


def _scheme(component):
    # A magnetic component is the difference of the spin channels, so its zero means
    # that up and down feel the same potential. Every other potential is only fixed
    # up to a constant, so its zero means nothing.
    is_magnetic = isinstance(component, str) and component in _MAGNETIC_COMPONENTS
    return "diverging" if is_magnetic else "sequential"
