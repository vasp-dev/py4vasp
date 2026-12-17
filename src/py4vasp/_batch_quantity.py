# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import inspect

from py4vasp import exception
from py4vasp._calculation.dispatch import (
    UNAVAILABLE_EXCEPTIONS,
    _availability_quantity_of,
    _parse_selections,
    count_steps_of_source,
)

_DEFAULT_STEPS = object()  # None is different, because it could be passed by the user
_HOW_TO_SKIP = "Set skip_unavailable=True to leave out calculations without this data."


class BatchQuantity:
    """Access the same quantity for all calculations of a batch.

    You obtain an instance of this class from the attributes of a :class:`py4vasp.Batch`,
    e.g. *batch.energy*. The data is read at the moment when you call one of the methods.

    Use the [] operator in the same way as for the quantity of a single calculation, e.g.
    *batch.energy[:]* accesses all steps and *batch.energy[0]* the first one. Without it,
    you obtain the last step of every calculation.
    """

    def __init__(self, batch, name, steps=_DEFAULT_STEPS):
        self._batch = batch
        self._name = name
        self._steps = steps

    def __getitem__(self, steps) -> "BatchQuantity":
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
            data. Set this to True to leave out these calculations instead. Other
            errors, e.g. a typo in the selection, are always raised.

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
                result[name] = self._read(name, args, kwargs, skip_unavailable)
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
            quantity = self._select(calculation)
            if not hasattr(quantity, "is_available"):
                # [] selects something else than steps, e.g. one of the instances
                quantity = self._select_all(calculation)
            available = quantity.is_available(selection, method=method)
            return available and count_steps_of_source(quantity, selection) != 0
        except UNAVAILABLE_EXCEPTIONS:
            return False

    def _read(self, calculation, args, kwargs, check_steps):
        try:
            quantity = self._select(calculation)
            if check_steps:  # reading all of zero steps does not raise an error
                self._raise_error_if_no_steps(calculation, args, kwargs)
            return quantity.read(*args, **kwargs)
        except (exception.Py4VaspError, IndexError) as error:
            if not isinstance(error, UNAVAILABLE_EXCEPTIONS):
                # without any steps, quantities raise the same errors as for wrong input
                self._raise_error_if_no_steps(calculation, args, kwargs)
            if f"'{calculation}'" not in str(error):
                _explain(error, f"The error occurred in the calculation '{calculation}'.")
            raise

    def _raise_error_if_no_steps(self, calculation, args, kwargs):
        quantity = self._select_all(calculation)
        arguments = inspect.signature(quantity.read).bind(*args, **kwargs).arguments
        for source in _selected_sources(quantity, arguments.get("selection")):
            if count_steps_of_source(quantity, source) == 0:
                message = f"""\
The calculation '{calculation}' does not contain a single step for the quantity \
{self._name}. Please check that VASP did not stop in the first step."""
                raise exception.NoData(message)

    def _select(self, calculation):
        quantity = self._select_all(calculation)
        if self._steps is _DEFAULT_STEPS:
            return quantity
        if not hasattr(quantity, "__getitem__"):
            message = f"The [] operator is not available for the quantity {self._name}."
            raise exception.IncorrectUsage(message)
        return quantity[self._steps]

    def _select_all(self, calculation):
        return getattr(self._batch[calculation], self._name)


def _selected_sources(quantity, selection):
    contexts = _parse_selections(_availability_quantity_of(quantity), selection)
    return {context.selection_name for context in contexts}


def _explain(error, explanation):
    error.args = (f"{error} {explanation}", *error.args[1:])
