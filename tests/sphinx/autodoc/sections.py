# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)


def table_in_parameter(selection: str):
    """The description of the parameter contains a table.

    Parameters
    ----------
    selection
        Choose one of

        =====  ========
        name   meaning
        =====  ========
        up     spin up
        =====  ========

        Text after the table.
    """


def raises(value: int):
    """The function documents its errors.

    Parameters
    ----------
    value
        Description of the value.

    Raises
    ------
    ValueError
        If the value is wrong.
    """


def mentions_quantity():
    """This summary contains ``Band``."""
