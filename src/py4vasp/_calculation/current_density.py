# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
from typing import Optional, Union

import numpy as np

from py4vasp import exception
from py4vasp._calculation import _stoichiometry
from py4vasp._calculation.dispatch import (
    DataSource,
    _dispatch,
    merge_default,
    merge_strings,
    merge_to_database,
    quantity,
    selections_with_axes,
)
from py4vasp._calculation.structure import StructureHandler
from py4vasp._raw import data as raw
from py4vasp._raw.models import CurrentDensityModel
from py4vasp._third_party import graph
from py4vasp._util import check, convert, documentation, form, import_, slicing
from py4vasp._util.density import SliceArguments, Visualizer

_COMMON_PARAMETERS = f"""selection : str | None = None
    Selects which of the possible available currents is used. Check the
    `selections` method for all available choices.

{slicing.PARAMETERS}
supercell : int | ArrayLike | None = None
    Replicate the contour plot periodically a given number of times: one integer for
    both lattice vectors of the plane or two integers, one for each. If you provide two
    different numbers, the resulting cell will be the two remaining lattice vectors
    multiplied by the specific number."""


class CurrentDensityHandler:
    """Handler for current density data — performs all data access and transformation."""

    def __init__(self, raw_current_density: raw.CurrentDensity):
        self._raw_current_density = raw_current_density

    @classmethod
    def from_data(
        cls, raw_current_density: raw.CurrentDensity
    ) -> "CurrentDensityHandler":
        return cls(raw_current_density)

    def __str__(self) -> str:
        raw_stoichiometry = self._raw_current_density.structure.stoichiometry
        stoichiometry = _stoichiometry.Stoichiometry.from_data(raw_stoichiometry)
        key = self._raw_current_density.valid_indices[-1]
        grid = self._raw_current_density[key].current_density.shape[1:]
        return f"""current density:
    structure: {stoichiometry}
    grid: {grid[2]}, {grid[1]}, {grid[0]}
    selections: {", ".join(str(index) for index in self._raw_current_density.valid_indices)}"""

    def to_dict(self) -> dict:
        """Read the current density and structural information into a Python dictionary."""
        return {
            "structure": self._structure().to_dict(),
            **self._read_current_densities(),
        }

    def to_database(self) -> "CurrentDensityModel":
        """Serialize a scalar summary of the current density for database storage."""
        grid_shape, magnitudes = None, []
        for key in self._raw_current_density.valid_indices:
            current_density = self._raw_current_density[key].current_density
            if check.is_none(current_density):
                continue
            # current_density has shape (3, nz, ny, nx); |j| is the norm over the
            # vector component axis, leaving the grid.
            vector_field = np.array(current_density[:])
            magnitudes.append(np.linalg.norm(vector_field, axis=0).ravel())
            if grid_shape is None:
                nz, ny, nx = vector_field.shape[1:]
                grid_shape = [nx, ny, nz]
        if not magnitudes:
            return CurrentDensityModel()
        magnitude = np.concatenate(magnitudes)
        return CurrentDensityModel(
            grid_shape=grid_shape,
            magnitude_min=float(np.min(magnitude)),
            magnitude_max=float(np.max(magnitude)),
            magnitude_mean=float(np.mean(magnitude)),
        )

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
        """Generate a contour plot of current density."""
        label, grid_vector = self._read_current_density(selection)
        grid_scalar = np.linalg.norm(grid_vector, axis=-1)
        visualizer = Visualizer(self._structure())
        return visualizer.to_contour(
            {label: grid_scalar},
            SliceArguments(a, b, c, normal, supercell),
            isolevels=False,
        )

    def to_quiver(
        self,
        selection: Optional[str] = None,
        *,
        a: Optional[float] = None,
        b: Optional[float] = None,
        c: Optional[float] = None,
        normal: Optional[str] = None,
        supercell: Optional[Union[int, np.ndarray]] = None,
    ) -> graph.Graph:
        """Generate a quiver plot of current density."""
        label, data = self._read_current_density(selection)
        sel_data = np.moveaxis(data, -1, 0)
        visualizer = Visualizer(self._structure())
        return visualizer.to_quiver(
            {label: sel_data}, SliceArguments(a, b, c, normal, supercell)
        )

    def _structure(self):
        return StructureHandler.from_data(self._raw_current_density.structure)

    def _read_current_densities(self):
        return dict(
            self._read_current_density(key) for key in self._raw_current_density
        )

    def _read_current_density(self, key=None):
        key = key or self._raw_current_density.valid_indices[-1]
        if key not in self._raw_current_density.valid_indices:
            raise exception.IncorrectUsage(
                f"Selection {key!r} is not available. "
                f"Please use one of {list(self._raw_current_density.valid_indices)}.",
                field="selection",
            )
        return f"current_{key}", self._raw_current_density[key].current_density[:].T


@quantity("current_density")
class CurrentDensity:
    """Represents current density on the grid in the unit cell.

    A current density j is a vectorial quantity (j_x, j_y, j_z) on every grid point.
    It describes how the current flows at every point in space.

    For nuclear magnetic resonance ("nmr"), VASP computes the current that a magnetic
    field induces. There is one vector field for every direction of the magnetic field:
    *current_x* is the current for a field along x and contains all three components of
    this current. Select the direction of the magnetic field with, e.g., ``"nmr(x)"``.
    Without it, the plots show the last direction VASP computed, usually z.

    Examples
    --------

    First, we create some example data that you can follow along. Alternatively, you can
    use your own data if you have run VASP and construct `calculation` from it.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()

    To produce current density plots, please check the `to_contour` and `to_quiver`
    functions for a more detailed documentation.

    To produce a contour plot:

    >>> calculation.current_density.to_contour("nmr", a=0)
    Graph(series=[Contour(data=array([[...]]), ..., cut='a', ...)], ...)

    To produce a quiver plot:

    >>> calculation.current_density.to_quiver("nmr", c=0)
    Graph(series=[Contour(data=array([[[...]]]), ..., cut='c', ...)], ...)

    For your own postprocessing, you can read the current density data into a Python dict:

    >>> calculation.current_density.read("nmr")
    {'structure': {...}, 'current_x': array([[[[...]]]]...), 'current_y': array([[[[...]]]]...), 'current_z': array([[[[...]]]]...)}

    You can inspect possible choices with:

    >>> calculation.current_density.selections()
    {'current_density': ['nmr'], 'direction': [...]}

    Please check the documentation of these methods for more details on how to use them
    and which options they provide."""

    def __init__(self, source, quantity_name="current_density"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(cls, raw_current_density):
        return cls(source=DataSource(raw_current_density))

    def _handler_factory(self, raw):
        return CurrentDensityHandler.from_data(raw)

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
            CurrentDensityHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    def read(self, selection: str | None = None) -> dict:
        """Read the current density and structural information into a Python dictionary.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. VASP writes the current density of an NMR
            calculation to the ``"nmr"`` source, which is also used when you do not
            pass a selection.

        Returns
        -------
        dict
            Contains all available current density data as well as structural information.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> current_density = calculation.current_density.read("nmr")
        >>> current_density["structure"]["elements"]
        ['Sr', 'Sr', 'Ti', 'O', 'O', 'O', 'O']
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            CurrentDensityHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection)

    @documentation.format(plane=slicing.PLANE, parameters=_COMMON_PARAMETERS)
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
        """Generate a contour plot of current density.

        The plot shows the magnitude of the current, i.e., the length of the vector with
        all three components.

        {plane}

        Parameters
        ----------
        {parameters}

        Returns
        -------
        Graph
            A current density plot in the plane spanned by the 2 remaining lattice
            vectors.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Cut a plane at the origin of the third lattice vector.

        >>> calculation.current_density.to_contour("nmr", c=0)
        Graph(...)

        Replicate a plane in the middle of the second lattice vector 2 times in each
        direction.

        >>> calculation.current_density.to_contour("nmr", b=0.5, supercell=2)
        Graph(...)

        Take a slice along the first lattice vector and rotate it such that the normal
        of the plane aligns with the x axis.

        >>> calculation.current_density.to_contour("nmr", a=0.3, normal="x")
        Graph(...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            CurrentDensityHandler.to_contour,
            a=a,
            b=b,
            c=c,
            normal=normal,
            supercell=supercell,
        )

    @documentation.format(plane=slicing.PLANE, parameters=_COMMON_PARAMETERS)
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
        """Generate a quiver plot of current density.

        {plane}

        Parameters
        ----------
        {parameters}

        Returns
        -------
        Graph
            A quiver plot in the plane spanned by the 2 remaining lattice vectors.

        Examples
        --------
        First, we create some example data so that you can follow along. Alternatively,
        use your own data if you have run VASP.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Cut a plane at the origin of the third lattice vector.

        >>> calculation.current_density.to_quiver("nmr", c=0)
        Graph(...)

        Replicate a plane in the middle of the second lattice vector 2 times in each
        direction.

        >>> calculation.current_density.to_quiver("nmr", b=0.5, supercell=2)
        Graph(...)

        Take a slice along the first lattice vector and rotate it such that the normal
        of the plane aligns with the x axis.

        >>> calculation.current_density.to_quiver("nmr", a=0.3, normal="x")
        Graph(...)
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            CurrentDensityHandler.to_quiver,
            a=a,
            b=b,
            c=c,
            normal=normal,
            supercell=supercell,
        )

    def _to_database(self) -> dict:
        """Return {quantity[_selection]: handler_result} for database storage."""
        return merge_to_database(
            self._source,
            self._quantity_name,
            CurrentDensityHandler.from_data,
            CurrentDensityHandler.to_database,
        )

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method not in ("to_contour", "to_quiver"):
            return []
        directions = merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            lambda handler: list(handler._raw_current_density.valid_indices),
        )
        return [form.choice_axis("direction", map(convert.text_to_string, directions))]
