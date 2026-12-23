# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Deals with the possible exceptions in py4vasp.

The design goal is that all foreseeable exceptions in py4vasp issue an exception of the Py4VaspException class. Any other kind of exception would indicate a bug in the code. If possible the part standard users interact with should not raise any exception, but should give advice on how to overcome the issue.
"""


class Py4VaspError(Exception):
    """Base class for all exceptions raised by py4vasp

    Parameters
    ----------
    field : str | None
        The name of the argument that holds the unsuitable input, e.g. "selection",
        so that a tool can point the user at it. None if no argument is to blame or
        it is not known.
    """

    def __init__(self, *args, field=None):
        super().__init__(*args)
        self.field = field


class RefinementError(Py4VaspError):
    """When refining the raw dataclass into the class handling e.g. reading and
    plotting of the data an error occurred"""


class IncorrectUsage(Py4VaspError):
    """The user provided input is not suitable for processing"""


class _InvalidPoscar(IncorrectUsage):
    """Raised when a text is not a complete POSCAR. It is private because users should
    catch IncorrectUsage; it lets py4vasp tell a file it cannot read apart from a wrong
    argument when it checks which sources are available."""


class DataMismatch(Py4VaspError):
    """The data provided is not suitable to be processed by the called function."""


class NotImplemented(Py4VaspError):
    """Exception raised when a function is called that is not implemented."""


class NoData(Py4VaspError):
    """Exception raised when certain data is not present, because the corresponding
    INCAR flags have not been set or because the selected source of a quantity is not
    part of the calculation. Where possible, the message lists the missing datasets and
    names the sources of the quantity that do contain the data."""


class _DatasetNotFound(NoData):
    """Raised when a dataset absent from the VASP output is accessed. It is private
    because users should catch NoData; it lets py4vasp tell this generic case apart
    from the more specific NoData raised by the quantities and replace its message."""


class FileAccessError(Py4VaspError):
    """Exception raised when error occurs during accessing the HDF5 file."""


class OutdatedVaspVersion(Py4VaspError):
    """Exception raised when the py4vasp features used are not available in the
    used version of Vasp."""


class ModuleNotInstalled(Py4VaspError):
    """Exception raised when a functionality is used that relies on an optional
    dependency of py4vasp but that dependency is not installed."""


class StopExecution(Py4VaspError):
    """Exception raised when an error occurred in the user interface. This prevents
    further cells from being executed."""

    def _render_traceback_(self):
        "This exception is silent and does not produce any traceback."
        pass


class ParserError(Py4VaspError):
    """Exception raised when the parser encounters an error."""


class _Py4VaspInternalError(Exception):
    """This error should not propagate to the user. It should be raised when a local
    routine encounters unexpected behavior that the routine cannot deal with. Then
    the calling routine should resolve the error or reraise it as a Py4VaspError."""
