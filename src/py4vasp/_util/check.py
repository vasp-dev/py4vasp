# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import inspect
import numbers

import numpy as np

from py4vasp import exception, raw


def is_none(obj):
    if isinstance(obj, raw.VaspData):
        return obj.is_none()
    return obj is None


def raise_error_if_not_string(test_if_string, error_message, field=None):
    if test_if_string.__class__ != str:
        raise exception.IncorrectUsage(error_message, field=field)


def raise_error_if_not_number(test_if_number, error_message):
    if not isinstance(test_if_number, numbers.Number):
        raise exception.IncorrectUsage(error_message)


def raise_error_if_not_single_number(test_if_number, error_message, field=None):
    """Accept a real number or an array that contains exactly one."""
    if isinstance(test_if_number, np.ndarray) and test_if_number.size == 1:
        test_if_number = test_if_number.item()
    is_real = isinstance(test_if_number, numbers.Real)
    if not is_real or isinstance(test_if_number, bool):
        raise exception.IncorrectUsage(error_message, field=field)


def raise_error_if_not_fermi_energy(fermi_energy):
    message = (
        "The argument fermi_energy must be a single energy in eV. If you want to use a "
        "result of the band gap, select one energy of one step, e.g., "
        'calculation.bandgap.read()["valence_band_maximum"].'
    )
    raise_error_if_not_single_number(fermi_energy, message, field="fermi_energy")


def raise_error_if_options_unknown(options, known_options, plot):
    """Name the options a plot takes when it is given one it does not know."""
    unknown = [option for option in options if option not in known_options]
    if unknown:
        message = (
            f"The {plot} does not take the option {', '.join(map(repr, unknown))}. It "
            f"takes {', '.join(map(repr, known_options))}."
        )
        raise exception.IncorrectUsage(message)


def raise_error_if_not_callable(function, *args, **kwargs):
    signature = inspect.signature(function)
    try:
        signature.bind(*args, **kwargs)
    except TypeError as error:
        message = f"You tried to call {function.__name__}, but the arguments are incorrect! Please double check your input."
        raise exception.IncorrectUsage(message) from None
