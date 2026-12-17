# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
from py4vasp import exception


class BatchQuantity:
    """Access the same quantity for all calculations of a batch.

    You obtain an instance of this class from the attributes of a :class:`py4vasp.Batch`,
    e.g. *batch.energy*. The data is read at the moment when you call one of the methods.
    """

    def __init__(self, batch, name):
        self._batch = batch
        self._name = name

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
        except exception.Py4VaspError as error:
            _name_calculation(error, calculation)
            raise

    def _select(self, calculation):
        return getattr(self._batch[calculation], self._name)


def _name_calculation(error, calculation):
    message = str(error)
    if f"'{calculation}'" not in message:
        explanation = f" The error occurred in the calculation '{calculation}'."
        error.args = (message + explanation, *error.args[1:])
