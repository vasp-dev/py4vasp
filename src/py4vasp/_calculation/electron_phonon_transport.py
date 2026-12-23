# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import contextlib
import pathlib
from collections import abc
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from py4vasp import exception, raw
from py4vasp._calculation.dispatch import (
    DataSource,
    is_available_raw,
    merge_default,
    merge_strings,
    quantity,
    selections_with_axes,
)
from py4vasp._calculation.electron_phonon_accumulator import ElectronPhononAccumulator
from py4vasp._calculation.electron_phonon_instance import (
    ElectronPhononInstance,
    InstancesOfHandler,
    InstancesOfSource,
    open_once,
)
from py4vasp._third_party import graph
from py4vasp._util import convert, form, index, select

DIRECTIONS = {
    None: [0, 4, 8],
    "isotropic": [0, 4, 8],
    "xx": 0,
    "yy": 4,
    "zz": 8,
    "xy": [1, 3],
    "xz": [2, 6],
    "yz": [5, 7],
}

SPINS = {
    "up": 0,
    "down": 1,
}

UNITS = {
    "electronic_conductivity": "S/m",
    "mobility": "cm^2/(V.s)",
    "seebeck": "V/K",
    "peltier": "V",
    "electronic_thermal_conductivity": "W/(m.K)",
}


class _SpinDirectionReduction(index.Reduction):
    """Custom reduction that sums over spin and averages over direction."""

    def __init__(self, keys):
        pass

    def __call__(self, array, axis):
        # axis = (spin_axis, direction_axis); reduce higher axis first to
        # keep indices stable.
        result = np.average(array, axis=axis[-1])
        return np.sum(result, axis=axis[0])


def _build_label(direction, spins=None):
    parts = []
    if direction not in ("isotropic", None):
        parts.append(direction)
    if spins:
        parts.extend(spins)
    if not parts:
        parts.append("isotropic")
    return ", ".join(parts)


class TransportInstance(ElectronPhononInstance, graph.Mixin):
    """
    Represents a single instance of electron-phonon transport calculations.

    This class provides access to various transport properties computed from
    electron-phonon interactions, such as conductivity, mobility, Seebeck and Peltier
    coefficients, and thermal conductivity. It allows for data extraction, selection,
    and visualization of transport properties for a given calculation index.
    """

    def __str__(self):
        """
        Returns a string representation of the transport instance, including chemical
        potential and scattering approximation information.
        """
        return f"Electron-phonon transport instance {self.index + 1}:\n{self._metadata_string()}"

    @open_once
    def read(self, selection=None) -> Dict[str, Any]:
        """Returns a dictionary with selected transport properties for this instance.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. Use "spin" to read the transport coefficients
            resolved by spin, which VASP writes for spin-polarized calculations. The
            metadata always comes from the default source.

        Returns
        -------
        dict
            A dictionary containing:
            - "metadata": Metadata about the instance, including chemical potential, number of bands summed, delta, and scattering approximation.
            - "temperatures": Array of temperatures at which transport properties are computed.
            - "transport_function": The transport function data.
            - "electronic_conductivity": Electronic conductivity values.
            - "mobility": Mobility values.
            - "seebeck": Seebeck coefficient values.
            - "peltier": Peltier coefficient values.
            - "electronic_thermal_conductivity": Electronic thermal conductivity values.
        """
        names = [
            "temperatures",
            "transport_function",
            "electronic_conductivity",
            "mobility",
            "seebeck",
            "peltier",
            "electronic_thermal_conductivity",
        ]
        result = {name: self._get_data(name, selection=selection) for name in names}
        result["metadata"] = self.read_metadata()
        return result

    def to_dict(self, selection=None) -> Dict[str, Any]:
        """Convenient alias for :py:meth:`read`."""
        return self.read(selection=selection)

    def temperatures(self) -> np.ndarray:
        """Returns the temperatures at which transport properties are computed.

        Returns
        -------
        -
            A numpy array of temperatures in Kelvin.
        """
        return self._get_data("temperatures")

    def electronic_conductivity(
        self, selection=""
    ) -> np.ndarray | Dict[str, np.ndarray]:
        """Returns the electronic conductivity for the selected direction.

        Parameters
        ----------
        selection
            A string specifying the direction for which to retrieve the electronic
            conductivity. Options include "xx", "yy", "zz", "xy", "xz", "yz", or
            "isotropic". If no direction is specified, the isotropic average is returned.

        Returns
        -------
        -
            A numpy array of electronic conductivity values in S/m for the specified
            direction, or a dictionary of arrays if multiple directions are selected.

        Examples
        --------
        To get the isotropic average of the electronic conductivity of the first instance:

        >>> from py4vasp import calculation
        >>> calculation.electron_phonon.transport[0].electronic_conductivity()

        To get the electronic conductivity in the xx direction of all instances

        >>> [
        ...     instance.electronic_conductivity("xx")
        ...     for instance in calculation.electron_phonon.transport
        ... ]
        """
        return self._select_data("electronic_conductivity", selection)

    def mobility(self, selection="") -> np.ndarray | Dict[str, np.ndarray]:
        """Returns the mobility for the selected direction.

        Parameters
        ----------
        selection
            A string specifying the direction for which to retrieve the mobility. Options
            include "xx", "yy", "zz", "xy", "xz", "yz", or "isotropic". If no direction
            is specified, the isotropic average is returned.

        Returns
        -------
        -
            A numpy array of mobility values in cm^2/(V.s) for the specified direction,
            or a dictionary of arrays if multiple directions are selected.

        Examples
        --------
        To get the isotropic average of the mobility of the first instance:

        >>> from py4vasp import calculation
        >>> calculation.electron_phonon.transport[0].mobility()

        To get the mobility in the xx direction of all instances

        >>> [
        ...     instance.mobility("xx")
        ...     for instance in calculation.electron_phonon.transport
        ... ]
        """
        return self._select_data("mobility", selection)

    def seebeck(self, selection="") -> np.ndarray | Dict[str, np.ndarray]:
        """Returns the Seebeck coefficient for the selected direction.

        Parameters
        ----------
        selection
            A string specifying the direction for which to retrieve the Seebeck
            coefficient. Options include "xx", "yy", "zz", "xy", "xz", "yz", or
            "isotropic". If no direction is specified, the isotropic average is returned.

        Returns
        -------
        -
            A numpy array of Seebeck coefficient values in V/K for the specified direction,
            or a dictionary of arrays if multiple directions are selected.

        Examples
        --------
        To get the isotropic average of the Seebeck coefficient of the first instance:

        >>> from py4vasp import calculation
        >>> calculation.electron_phonon.transport[0].seebeck()

        To get the Seebeck coefficient in the xx direction of all instances

        >>> [
        ...     instance.seebeck("xx")
        ...     for instance in calculation.electron_phonon.transport
        ... ]
        """
        return self._select_data("seebeck", selection)

    def peltier(self, selection="") -> np.ndarray | Dict[str, np.ndarray]:
        """Returns the Peltier coefficient for the selected direction.

        Parameters
        ----------
        selection
            A string specifying the direction for which to retrieve the Peltier
            coefficient. Options include "xx", "yy", "zz", "xy", "xz", "yz", or
            "isotropic". If no direction is specified, the isotropic average is returned.

        Returns
        -------
        -
            A numpy array of Peltier coefficient values in V for the specified direction,
            or a dictionary of arrays if multiple directions are selected.

        Examples
        --------
        To get the isotropic average of the Peltier coefficient of the first instance:

        >>> from py4vasp import calculation
        >>> calculation.electron_phonon.transport[0].peltier()

        To get the Peltier coefficient in the xx direction of all instances

        >>> [
        ...     instance.peltier("xx")
        ...     for instance in calculation.electron_phonon.transport
        ... ]
        """
        return self._select_data("peltier", selection)

    def electronic_thermal_conductivity(
        self, selection=""
    ) -> np.ndarray | Dict[str, np.ndarray]:
        """Returns the electronic thermal conductivity for the selected direction.

        Parameters
        ----------
        selection
            A string specifying the direction for which to retrieve the electronic
            thermal conductivity. Options include "xx", "yy", "zz", "xy", "xz", "yz",
            or "isotropic". If no direction is specified, the isotropic average is returned.

        Returns
        -------
        -
            A numpy array of electronic thermal conductivity values in W/(m.K) for the
            specified direction, or a dictionary of arrays if multiple directions are selected.

        Examples
        --------
        To get the isotropic average of the electronic thermal conductivity of the
        first instance:

        >>> from py4vasp import calculation
        >>> calculation.electron_phonon.transport[0].electronic_thermal_conductivity()

        To get the electronic thermal conductivity in the xx direction of all instances

        >>> [
        ...     instance.electronic_thermal_conductivity("xx")
        ...     for instance in calculation.electron_phonon.transport
        ... ]
        """
        return self._select_data("electronic_thermal_conductivity", selection)

    @open_once
    def figure_of_merit(
        self, kappa_lattice: Optional[float | ArrayLike] = None
    ) -> np.ndarray:
        """Returns the dimensionless figure of merit ZT for this instance.

        The figure of merit is calculated as ZT = S^2 * σ * T / κ, where S is the
        Seebeck coefficient, σ is the electronic conductivity, T is the temperature,
        and κ is the electronic thermal conductivity.

        Parameters
        ----------
        kappa_lattice
            The lattice thermal conductivity in W/(m.K). This can be a single float
            value or an array-like object with the same length as the number of
            temperatures. If an array is provided, it allows for temperature-dependent
            calculations. If None, only the electronic contribution to the figure of
            merit is considered.

        Returns
        -------
        -
            A numpy array of dimensionless figure of merit values at each temperature.

        Examples
        --------
        To get the figure of merit of the first instance:

        >>> from py4vasp import calculation
        >>> calculation.electron_phonon.transport[0].figure_of_merit()
        """
        seebeck = self.seebeck()
        sigma = self.electronic_conductivity()
        kappa = self._thermal_conductivity(kappa_lattice)
        temperature = self.temperatures()
        return seebeck**2 * sigma * temperature / kappa

    def _thermal_conductivity(self, kappa_lattice):
        kappa_electronic = self.electronic_thermal_conductivity()
        if kappa_lattice is None:
            return kappa_electronic
        try:
            return kappa_electronic + kappa_lattice
        except ValueError:
            message = (
                "The provided lattice thermal conductivity has an incompatible shape. "
                "It must be a single float value or an array-like object with the same "
                "length as the number of temperatures."
            )
            raise exception.IncorrectUsage(message)

    @open_once
    def _select_data(self, quantity, selection):
        result = {}
        for part in select.Tree.from_selection(selection).selections():
            # every part has its own source: the coefficients without spin are not the sum
            # of the spin-resolved ones, so "up, xx" needs both sources
            selector = self._make_selector(quantity, part)
            result[selector.label(part)] = selector[part]
        return result if len(result) > 1 else next(iter(result.values()))

    def _make_selector(self, quantity, selection):
        spin_selected = any(select.contains(selection, spin) for spin in SPINS)
        data = self._get_spin_data(quantity) if spin_selected else None
        if data is None:
            data = self._get_data(quantity)
        has_spin = data.ndim == 4  # (ntemps, nspin, 3, 3) vs (ntemps, 3, 3)
        if spin_selected and not has_spin:
            raise exception.IncorrectUsage(
                "Spin selection is not available for data without spin resolution."
            )
        if has_spin:
            data = data.reshape(data.shape[0], data.shape[1], 9)
            maps = {1: {None: slice(None), **SPINS}, 2: DIRECTIONS}
            return index.Selector(maps, data, reduction=_SpinDirectionReduction)
        data = data.reshape(-1, 9)
        return index.Selector({1: DIRECTIONS}, data, reduction=np.average)

    def _get_spin_data(self, quantity):
        "The data is None if VASP did not write the spin source."
        try:
            return self._get_data(quantity, selection="spin")
        except exception.IncorrectUsage:
            # from_data does not support source switching; the spin data may
            # already be present in the default source (e.g. in tests).
            return None

    def _has_spin(self):
        """Check if this instance has spin-resolved data."""
        data = self._get_data("electronic_conductivity")
        return data.ndim == 4  # (ntemps, nspin, 3, 3)

    def selections(self):
        """Returns the available property names that can be selected for this instance."""
        return UNITS.keys()

    @open_once
    def to_graph(self, selection):
        builder = _SeriesBuilderInstance()
        tree = select.Tree.from_selection(selection)
        series = [builder.build(selection, self) for selection in tree.selections()]
        return graph.Graph(series, xlabel="Temperature (K)", ylabel=builder.ylabel)


class ElectronPhononTransportHandler(InstancesOfHandler, abc.Sequence):
    """Handler for electron-phonon transport data."""

    def __init__(self, raw_data: raw.ElectronPhononTransport):
        self._raw_data = raw_data

    @classmethod
    def from_data(
        cls, raw_data: raw.ElectronPhononTransport
    ) -> "ElectronPhononTransportHandler":
        return cls(raw_data)

    def _accumulator(self):
        return ElectronPhononAccumulator(self, self._raw_data)

    def __str__(self):
        return str(self._accumulator())

    def to_dict(self) -> Dict[str, Any]:
        return self._accumulator().to_dict()

    def selections(self) -> Dict[str, Any]:
        base_selections = {
            convert.quantity_name(self.__class__.__name__.replace("Handler", "")): [
                "default"
            ],
            "transport": list(UNITS.keys()),
        }
        if self._has_spin_data():
            base_selections["spin"] = list(SPINS.keys())
        return self._accumulator().selections(base_selections)

    def _has_spin_data(self):
        """Check if any instance has spin-resolved data."""
        if len(self) == 0:
            # a calculation without transport data has no instance to inspect, and
            # indexing the empty dataset would raise an IndexError
            return False
        first_instance = TransportInstance(self, 0)
        return first_instance._has_spin()

    @property
    def units(self) -> Dict[str, str]:
        """Return a dictionary with the physical units for each transport quantity."""
        return UNITS

    def chemical_potential_mu_tag(self) -> tuple[str, np.ndarray]:
        return self._accumulator().chemical_potential_mu_tag()

    @contextlib.contextmanager
    def _open_handler(self, selection=None):
        if selection is not None:
            raise exception.IncorrectUsage(
                "The handler of the transport cannot switch to a different source."
            )
        yield self

    def _get_data(self, name, index):
        return self._accumulator().get_data(name, index)

    def select(self, selection: str) -> List[TransportInstance]:
        return self._select_instances(selection)

    def _select_instances(self, selection, filter_keys=()):
        indices = self._accumulator().select_indices(selection, *filter_keys)
        return [TransportInstance(self, index) for index in indices]

    def to_graph(self, selection: str) -> graph.Graph:
        builder = _SeriesBuilderMapping()
        series_list = [
            series
            for sel in select.Tree.from_selection(selection).selections()
            for series in builder.build(sel, self._get_matching_instances(sel))
        ]
        xlabel = self._accumulator().chemical_potential_label()
        return graph.Graph(series_list, xlabel=xlabel, ylabel=builder.ylabel)

    def _get_matching_instances(self, selection):
        instances = self._get_instances(selection)
        if not instances:
            text = select.selections_to_string((selection,))
            message = (
                f"No instance of the transport calculation matches the selection "
                f"'{text}'. Use `selections` to see which values this run contains."
            )
            raise exception.IncorrectUsage(message)
        return instances

    def _get_instances(self, selection):
        selection_string = select.selections_to_string((selection,))
        filter_keys = (
            UNITS.keys() | DIRECTIONS.keys() | SPINS.keys() | {"T", "temperature"}
        )
        return self._select_instances(selection_string, filter_keys)

    def __getitem__(self, key):
        if 0 <= key < len(self._raw_data.valid_indices):
            return TransportInstance(self, key)
        raise IndexError("Index out of range for electron-phonon transport instance.")

    def __len__(self):
        return len(self._raw_data.valid_indices)


@quantity("transport", group="electron_phonon")
class ElectronPhononTransport(InstancesOfSource, abc.Sequence, graph.Mixin):
    """
    Provides access to electron-phonon transport data and selection utilities.
    This class serves as an interface to electron-phonon transport calculations,
    allowing users to query and select transport coefficients and related properties.
    It supports selection based on various criteria such as
    the number of bands, scattering approximation, broadening parameter (delta),
    and chemical potential.
    """

    def __init__(self, source, quantity_name: str = "electron_phonon_transport"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(
        cls, raw_data: raw.ElectronPhononTransport
    ) -> "ElectronPhononTransport":
        return cls(source=DataSource(raw_data))

    def _handler_factory(self, raw):
        return ElectronPhononTransportHandler.from_data(raw)

    @contextlib.contextmanager
    def _open_handler(self, selection=None):
        if selection is not None:
            selection = str(selection).lower()  # as for the source of any quantity
            self._raise_error_if_source_not_available(selection)
        with super()._open_handler(selection) as handler:
            yield handler

    def _raise_error_if_source_not_available(self, selection):
        if isinstance(self._source, DataSource):
            raise exception.IncorrectUsage(
                "Creating ElectronPhononTransport.from_data does not allow to select a source."
            )
        sources = raw.selections(self._quantity_name)
        if selection not in sources:
            raise exception.IncorrectUsage(
                f"The selection '{selection}' is not a source of the transport "
                f"coefficients. Please choose one of {', '.join(sources)}.",
                field="selection",
            )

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
            ElectronPhononTransportHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    def read(self, selection: str | None = None) -> Dict[str, Any]:
        """Return a dictionary that lists how many accumulators are available

        Returns
        -------
        -
            Dictionary containing information about the available accumulators.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ElectronPhononTransportHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> Dict[str, Any]:
        """Convenient alias for :py:meth:`read`."""
        return self.read(selection=selection)

    def selections(self, selection: str | None = None) -> Dict[str, Any]:
        """Return a dictionary describing what options are available to read the transport.

        Returns
        -------
        -
            Dictionary containing available selection options with their possible values.
            Keys include selection criteria like "nbands_sum", "scattering_approx", and
            "selfen_delta".
        """
        return selections_with_axes(
            self, self._filter_selections(selection), methods=("to_graph",)
        )

    def _filter_selections(self, selection=None):
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ElectronPhononTransportHandler.selections,
        )

    @property
    def units(self) -> Dict[str, str]:
        """Return a dictionary with the physical units for each transport quantity.

        Returns
        -------
        -
            Dictionary containing transport quantities as keys and their corresponding
            physical units as values.
        """
        return UNITS

    def chemical_potential_mu_tag(self, selection=None) -> tuple[str, np.ndarray]:
        """Retrieves the INCAR tag that was used to set the chemical potential as well
        as its values.

        Returns
        -------
        -
            The INCAR tag name and its corresponding value as set in the calculation.
            Possible tags are 'selfen_carrier_den', 'selfen_mu', or 'selfen_carrier_per_cell'.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ElectronPhononTransportHandler.chemical_potential_mu_tag,
        )

    def select(self, selection: str) -> List[TransportInstance]:
        """Return a list of ElectronPhononSelfEnergyInstance objects matching the selection.

        Parameters
        ----------
        selection
            A string specifying which instances we would like to select. You specify a
            particular string like "nbands_sum=800" to select all instances that were
            run with that setup. If you provide multiple selections the results will be
            merged. The instances always come from the default source.

        Returns
        -------
        -
            Instances that match the selection criteria.

        Examples
        --------
        To select all instances with a sum of 800 bands, you can use:

        >>> from py4vasp import calculation
        >>> calculation.electron_phonon.transport.select("nbands_sum=800")

        To select instances with a specific scattering approximation, such as SERTA:

        >>> calculation.electron_phonon.transport.select("scattering_approx=SERTA")

        You can also combine multiple selection criteria. For example, to select instances
        with a sum of 800 bands and a delta value of 0.1:

        >>> calculation.electron_phonon.transport.select("nbands_sum=800(selfen_delta=0.1)")
        """
        with self._source.access(self._quantity_name) as raw:
            instances = self._handler_factory(raw).select(selection)
        return [self._attach(instance) for instance in instances]

    def to_graph(self, selection: str) -> graph.Graph:
        """
        Plot a particular transport coefficient as a function of the chemical potential tag.

        Parameters
        ----------
        selection : str
            Use this string to specify what you want to plot. You must always specify
            a transport quantity like "mobility" or "seebeck". You can optionally also
            specify a direction like "xx" or "isotropic". If you do not specify a
            direction, the isotropic average will be used. You can also specify a
            particular temperature by adding "T=300" to the selection. If you do not
            specify a temperature, results for all temperatures will be plotted.
            Finally, you can also filter the instances that are used for plotting by
            adding criteria like "nbands_sum=800" or "selfen_delta=0.1". The data
            always comes from the default source.

        Returns
        -------
        -
            A graph object containing the requested data. Each series corresponds to one
            temperature and plots the requested transport quantity as a function of the
            chemical potential tag. If the instances share the same metadata, the series
            is connected with a line.

        Examples
        --------
        To plot the mobility as a function of the chemical potential tag for all
        available temperatures, you can use:

        >>> from py4vasp import calculation
        >>> calculation.electron_phonon.transport.to_graph("mobility")

        To plot the Seebeck coefficient in the xx direction at a specific temperature
        of 300K, you can use:

        >>> calculation.electron_phonon.transport.to_graph("seebeck(xx(T=300))")

        You can also filter the instances used for plotting. For example, to plot the
        electronic conductivity for instances with a sum of 800 bands and a delta
        value of 0.1, you can use:

        >>> calculation.electron_phonon.transport.to_graph("electronic_conductivity(nbands_sum=800(selfen_delta=0.1))")
        """
        with self._source.access(self._quantity_name) as raw:
            return self._handler_factory(raw).to_graph(selection)

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method != "to_graph":
            return []
        # the instances are filtered by their setup, e.g. "nbands_sum=800", with the
        # values this run contains, and the temperatures by "T=300"
        selections = self._filter_selections()
        not_filters = {self._quantity_name, "transport"}
        filters = {
            key: form.choice_axis(key, [str(value) for value in values])
            for key, values in selections.items()
            if key not in not_filters and len(values) > 0
        }
        temperatures = merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            lambda handler: np.unique(handler._raw_data.temperatures),
        )
        if len(temperatures) > 0:
            filters["T"] = form.choice_axis("T", [str(value) for value in temperatures])
        return [
            form.choice_axis("transport", list(UNITS)),
            form.choice_axis("direction", [key for key in DIRECTIONS if key]),
            form.assignment_axis("filter", filters),
        ]


class _SeriesBuilderBase:
    def __init__(self):
        self.quantity = None

    @property
    def ylabel(self) -> str:
        """Return a label for the y-axis based on the selected quantity."""
        quantity = self.quantity.replace("_", " ").capitalize()
        return f"{quantity} ({UNITS[self.quantity]})"

    def _get_and_check_quantity(self, selection):
        selected_quantities = self._get_quantities_from_selection(selection)
        self._raise_error_if_not_exactly_one_quantity(selection, selected_quantities)
        self._raise_error_if_quantity_inconsistent(selected_quantities)
        return selected_quantities[0]

    def _raise_error_if_quantity_inconsistent(self, selected_quantities):
        if self.quantity and self.quantity != selected_quantities[0]:
            raise exception.IncorrectUsage(
                f"Selections must contain exactly one transport quantity, but got {self.quantity} and {selected_quantities[0]}"
            )

    def _get_quantities_from_selection(self, selection):
        return [
            quantity
            for quantity in UNITS.keys()
            if select.contains(selection, quantity)
        ]

    def _raise_error_if_not_exactly_one_quantity(self, selection, selected_quantities):
        if len(selected_quantities) != 1:
            raise exception.IncorrectUsage(
                f"Selection must contain exactly one transport quantity, but '{select.selections_to_string((selection,))}' contains {selected_quantities}."
            )

    def _get_and_check_direction(self, selection):
        selected_directions = self._get_direction_from_selection(selection)
        self._raise_error_if_more_than_one_direction(selection, selected_directions)
        return selected_directions[0] if selected_directions else None

    def _get_direction_from_selection(self, selection):
        return [
            direction
            for direction in DIRECTIONS.keys()
            if select.contains(selection, direction)
        ]

    def _raise_error_if_more_than_one_direction(self, selection, selected_directions):
        if len(selected_directions) > 1:
            raise exception.IncorrectUsage(
                f"Selection must contain exactly one transport direction, but '{select.selections_to_string((selection,))}' contains {selected_directions}."
            )

    def _get_spin_from_selection(self, selection):
        return [item for item in selection if isinstance(item, str) and item in SPINS]

    def _get_data_from_instance(self, direction, instance, spins=None):
        parts = [s for s in (direction, *(spins or [])) if s]
        if not parts:
            combined = ""
        elif len(parts) == 1:
            combined = parts[0]
        else:
            combined = "(".join(parts) + ")" * (len(parts) - 1)
        get_quantity = getattr(instance, self.quantity)
        return get_quantity(selection=combined)


class _SeriesBuilderInstance(_SeriesBuilderBase):
    def build(self, selection: Tuple, instance: TransportInstance) -> graph.Series:
        """Build a graph series for a single instance based on the selection.

        This will plot selected quantity over temperature."""
        self.quantity = self._get_and_check_quantity(selection)
        direction = self._get_and_check_direction(selection)
        spins = self._get_spin_from_selection(selection)
        x = instance.temperatures()
        y = self._get_data_from_instance(direction, instance, spins)
        label = _build_label(direction, spins)
        return graph.Series(x, y, label=label)


class _SeriesBuilderMapping(_SeriesBuilderBase):
    def build(
        self, selection: Tuple, instances: List[TransportInstance]
    ) -> Generator[graph.Series, None, None]:
        """Build graph series for multiple instances based on the selection.
        This will plot selected quantity over chemical potential tag for each temperature.
        """
        self.quantity = self._get_and_check_quantity(selection)
        direction = self._get_and_check_direction(selection)
        spins = self._get_spin_from_selection(selection)
        x, annotations = self._get_metadata(instances)
        temperatures, mask = self._get_temperature(selection, instances)
        data = self._get_transport_data(direction, instances, mask, spins)
        common_label = self._assign_common_label(direction, spins)
        marker = self._use_marker_if_metadata_is_different(annotations)
        assert len(temperatures) == len(data)
        for T, y in zip(temperatures, data):
            label = f"{common_label}T={T}K"
            yield graph.Series(x, y, label, annotations=annotations, marker=marker)

    def _get_metadata(self, instances):
        chemical_potential = np.empty(len(instances))
        nbands_sum = np.empty(len(instances), dtype=int)
        selfen_delta = np.empty(len(instances))
        scattering_approx = np.empty(len(instances), dtype="<U20")
        for ii, instance in enumerate(instances):
            metadata = instance.read_metadata()
            nbands_sum[ii] = metadata.pop("nbands_sum", -1)
            selfen_delta[ii] = metadata.pop("selfen_delta", np.inf)
            scattering_approx[ii] = metadata.pop("scattering_approx")
            _, chemical_potential[ii] = metadata.popitem()
        annotations = {"scattering_approx": scattering_approx}
        if any(nbands_sum != -1):
            annotations["nbands_sum"] = nbands_sum
        if any(selfen_delta != np.inf):
            annotations["selfen_delta"] = selfen_delta
        return chemical_potential, annotations

    def _get_temperature(self, selection, instances):
        selected_temperatures = self._get_temperature_from_selection(selection)
        all_temperatures = self._get_temperature_from_instances(instances)
        mask = self._find_selected_temperature(selected_temperatures, all_temperatures)
        return all_temperatures[mask], mask

    def _get_temperature_from_selection(self, selection):
        return [
            float(item.right_operand)
            for item in selection
            if isinstance(item, select.Assignment)
            and item.left_operand in {"T", "temperature"}
        ]

    def _get_temperature_from_instances(self, instances):
        all_temperatures = instances[0].temperatures()
        for instance in instances:
            assert np.allclose(all_temperatures, instance.temperatures())
        return all_temperatures

    def _find_selected_temperature(self, selected_temperatures, all_temperatures):
        if selected_temperatures:
            return np.isclose(all_temperatures, selected_temperatures[0])
        else:
            return np.full_like(all_temperatures, True, dtype=bool)

    def _get_transport_data(self, direction, instances, mask, spins=None):
        joint_data = []
        for instance in instances:
            transport_data = self._get_data_from_instance(direction, instance, spins)
            joint_data.append(transport_data[mask])
        return np.array(joint_data).T

    def _assign_common_label(self, direction, spins=None):
        parts = []
        if direction not in ("isotropic", None):
            parts.append(direction)
        if spins:
            parts.extend(spins)
        return ", ".join(parts) + ", " if parts else ""

    def _use_marker_if_metadata_is_different(self, annotations):
        for value in annotations.values():
            if len(np.unique(value)) > 1:
                return "*"
        return None
