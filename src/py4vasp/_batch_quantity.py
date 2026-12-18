# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import enum
import inspect
import operator

from py4vasp import exception
from py4vasp._calculation import GROUPS
from py4vasp._calculation.dispatch import (
    _REGISTRY,
    UNAVAILABLE_EXCEPTIONS,
    _availability_quantity_of,
    _parse_selections,
    count_steps_of_source,
)


class _Steps(enum.Enum):
    # None is different, because the user could pass it. An Enum member is unique even
    # after copying or pickling, unlike a plain object().
    LAST = "last"

    def __repr__(self):
        return "<last step>"


_DEFAULT_STEPS = _Steps.LAST
_HOW_TO_SKIP = "Set skip_unavailable=True to leave out calculations without this data."


class BatchQuantity:
    """Access the same quantity for all calculations of a batch.

    You obtain an instance of this class from the attributes of a :class:`py4vasp.Batch`,
    e.g. *batch.energy*. The data is read at the moment when you call one of the methods.

    Use the [] operator in the same way as for the quantity of a single calculation, e.g.
    *batch.energy[:]* accesses all steps and *batch.energy[0]* the first one. Without it,
    you obtain the last step of every calculation.

    All other methods, e.g. to plot the data, are only available for a single calculation.

    Examples
    --------
    Let's create two example calculations, where the second one has no output file as if
    VASP did not start.

    >>> import pathlib, tempfile
    >>> import py4vasp
    >>> path = pathlib.Path(tempfile.mkdtemp())
    >>> _ = py4vasp.demo.calculation(path / "run_1")
    >>> (path / "run_2").mkdir()
    >>> batch = py4vasp.Batch.from_many_paths(good=path / "run_1", failed=path / "run_2")

    Check which of the calculations contain the energy and read it for those

    >>> batch.energy.is_available()
    {'good': True, 'failed': False}
    >>> batch.energy.read("TOTEN", skip_unavailable=True)
    {'good': {'TOTEN': ...}}

    Use the [] operator to read all steps

    >>> batch.energy[:].read("TOTEN", skip_unavailable=True)
    {'good': {'TOTEN': array(...)}}
    """

    __iter__ = None  # otherwise Python iterates by calling [] with 0, 1, 2, ... forever

    def __init__(self, batch, name, steps=_DEFAULT_STEPS):
        self._batch = batch
        self._name = name
        self._steps = steps

    def __getitem__(self, steps) -> "BatchQuantity":
        """Select the steps of all calculations in the same way as for a single one.

        Parameters
        ----------
        steps : int | slice
            The steps you want to access, e.g. *0* for the first and *:* for all steps.

        Returns
        -------
        BatchQuantity
            The same quantity restricted to the selected steps.
        """
        return BatchQuantity(self._batch, self._name, steps)

    def read(self, *args, skip_unavailable=False, **kwargs):
        """Read the quantity for every calculation of the batch.

        Parameters
        ----------
        *args, **kwargs
            All other arguments are passed on to the *read* method of the quantity,
            please check the documentation there.
        skip_unavailable : bool
            By default, py4vasp raises an error if any calculation does not contain the
            data. Set this to True to leave out these calculations instead. If you
            select several sources, a calculation is left out unless it contains all of
            them. Other errors, e.g. a typo in the selection, are always raised.

        Returns
        -------
        dict
            The names of the calculations are the keys and the results of *read* are
            the values. Use :meth:`is_available` to find out which calculations are
            left out if you set *skip_unavailable*.
        """
        result = {}
        for name in self._batch.selections():
            try:
                if skip_unavailable and not self._can_read(name, args, kwargs):
                    continue
                result[name] = self._read(name, args, kwargs)
            except UNAVAILABLE_EXCEPTIONS as error:
                if skip_unavailable:
                    continue
                _explain(error, _HOW_TO_SKIP)
                raise
        return result

    def is_available(self, selection=None, method=None):
        """Check for every calculation of the batch whether the quantity is available.

        A calculation where this is False did not compute the quantity, did not finish
        a single step, or its file is missing or damaged.

        Parameters
        ----------
        selection : str | list[str] | None
            A particular source of the quantity. Pass a list to check several sources.
        method : str | None
            The method you intend to call, because some require additional data.

        Returns
        -------
        dict[str, bool] | dict[str, dict[str, bool]]
            The names of the calculations are the keys. The values are True if the data
            is available and False otherwise. If *selection* is a list, the values are
            dictionaries that contain this information for every source.
        """
        return {
            name: self._is_available(name, selection, method)
            for name in self._batch.selections()
        }

    def _is_available(self, calculation, selection, method):
        if isinstance(selection, (list, tuple)):
            return {
                source: self._is_available(calculation, source, method)
                for source in selection
            }
        try:
            quantity = self._select_for_availability(calculation)
            available = quantity.is_available(selection, method=method)
            return available and count_steps_of_source(quantity, selection) != 0
        except UNAVAILABLE_EXCEPTIONS:
            return False

    def _can_read(self, calculation, args, kwargs):
        sources = self._selected_sources(calculation, args, kwargs)
        return all(
            self._is_available(calculation, source, "read") for source in sources
        )

    def _read(self, calculation, args, kwargs):
        try:
            return self._select(calculation).read(*args, **kwargs)
        except (exception.Py4VaspError, IndexError) as error:
            if not isinstance(error, UNAVAILABLE_EXCEPTIONS):
                # without any steps, quantities raise the same errors as for wrong input
                self._raise_error_if_no_steps(calculation, args, kwargs)
            if f"'{calculation}'" not in str(error):
                _explain(
                    error, f"The error occurred in the calculation '{calculation}'."
                )
            raise

    def _raise_error_if_no_steps(self, calculation, args, kwargs):
        quantity = self._select_all(calculation)
        for source in self._selected_sources(calculation, args, kwargs):
            if count_steps_of_source(quantity, source) == 0:
                message = f"""\
The calculation '{calculation}' does not contain a single step for the quantity \
{self._name}. Please check that VASP did not stop in the first step."""
                raise exception.NoData(message)

    def _selected_sources(self, calculation, args, kwargs):
        quantity = self._select_all(calculation)
        try:
            arguments = inspect.signature(quantity.read).bind(*args, **kwargs).arguments
        except TypeError:
            quantity.read(*args, **kwargs)  # raises the error with the usual message
            raise
        contexts = _parse_selections(
            _availability_quantity_of(quantity), arguments.get("selection")
        )
        return {context.selection_name for context in contexts}

    def _select(self, calculation):
        quantity = self._select_all(calculation)
        if self._steps is _DEFAULT_STEPS:
            return quantity
        if not hasattr(quantity, "__getitem__"):
            message = f"The [] operator is not available for the quantity {self._name}."
            raise exception.IncorrectUsage(message)
        return quantity[self._steps]

    def _select_for_availability(self, calculation):
        # Whether the data exists does not depend on the steps. However, [] may also
        # select the source of a density or one of many instances of the same quantity.
        try:
            quantity = self._select(calculation)
        except IndexError:
            return self._select_all(calculation)
        if hasattr(quantity, "is_available"):
            return quantity
        return self._select_all(calculation)

    def _select_all(self, calculation):
        return operator.attrgetter(self._name)(self._batch[calculation])

    def __getattr__(self, name):
        # called only if the attribute does not exist
        if name.startswith("_"):
            raise AttributeError(name)
        message = f"The quantity {self._name} of a batch has no attribute '{name}'."
        if hasattr(_class_of(self._name), name):
            message += f""" It is available for a single calculation, please use
batch[name].{self._name}.{name} instead."""
        raise AttributeError(message)


class BatchGroup:
    "Namespace for the quantities of a group, e.g. *batch.phonon.dos*."

    def __init__(self, batch, name):
        self._batch = batch
        self._name = name

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in GROUPS[self._name]:
            raise AttributeError(f"The group {self._name} has no quantity '{name}'.")
        return BatchQuantity(self._batch, f"{self._name}.{name}")

    def __dir__(self):
        return list(GROUPS[self._name])


def _class_of(quantity_name):
    group, _, member = quantity_name.rpartition(".")
    return _REGISTRY[group][member] if group else _REGISTRY[member]


def _explain(error, explanation):
    message = str(error).rstrip()
    if message and not message.endswith((".", "!", "?")):
        message += "."
    error.args = (f"{message} {explanation}".lstrip(), *error.args[1:])
