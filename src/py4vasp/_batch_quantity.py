# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
from py4vasp import exception

_DEFAULT_STEPS = object()  # None is different, because it could be passed by the user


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

    def read(self, *args, **kwargs):
        """Read the quantity for every calculation of the batch.

        Parameters
        ----------
        *args, **kwargs
            All arguments are passed on to the *read* method of the quantity, please
            check the documentation there.

        Returns
        -------
        dict
            The names of the calculations are the keys and the results of *read* are
            the values.
        """
        return {
            name: self._read(name, *args, **kwargs) for name in self._batch.selections()
        }

    def _read(self, calculation, *args, **kwargs):
        try:
            return self._select(calculation).read(*args, **kwargs)
        except (exception.Py4VaspError, IndexError) as error:
            _name_calculation(error, calculation)
            raise

    def _select(self, calculation):
        quantity = getattr(self._batch[calculation], self._name)
        if self._steps is _DEFAULT_STEPS:
            return quantity
        if not hasattr(quantity, "__getitem__"):
            message = f"The [] operator is not available for the quantity {self._name}."
            raise exception.IncorrectUsage(message)
        return quantity[self._steps]


def _name_calculation(error, calculation):
    message = str(error)
    if f"'{calculation}'" not in message:
        explanation = f" The error occurred in the calculation '{calculation}'."
        error.args = (message + explanation, *error.args[1:])
