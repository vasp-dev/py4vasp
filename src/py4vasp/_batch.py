# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import functools
import inspect
import pathlib
import warnings
from typing import Dict, Iterator, List

from py4vasp import combine, exception
from py4vasp._batch_quantity import BatchGroup, BatchQuantity
from py4vasp._calculation import GROUPS, QUANTITIES, Calculation
from py4vasp._calculation.dispatch import FileSource
from py4vasp._raw import read
from py4vasp._util import convert, suggest

MAX_NAMES_IN_ERROR = 10
_QUANTITY_OF_ATTRIBUTE = {"energies": "energy", "forces": "force", "stresses": "stress"}


class Batch:
    """Access many VASP calculations at once.

    There are two ways to set up a batch that provide different functionality.

    If you collected the output of many VASP calculations in a single HDF5 file, use
    :meth:`from_file`. Every calculation is stored in a group of that file. The method
    :meth:`selections` lists the calculations contained in the file. Select one of them by
    its name to obtain a :class:`Calculation`.

    If the calculations are in separate directories or files, use
    :meth:`from_many_paths` or :meth:`from_many_files`. Then you can read the energies,
    forces, and stresses of all calculations with the attributes *energies*, *forces*,
    and *stresses*. These attributes are not available for a batch from a single file.

    Examples
    --------
    Let's create two example calculations in a new temporary directory and print where
    they are so that you can look at the files.

    >>> import pathlib, tempfile
    >>> import h5py
    >>> import py4vasp
    >>> path = pathlib.Path(tempfile.mkdtemp())
    >>> print("The example data is in", path)
    The example data is in ...
    >>> for name in ("data_run_1", "data_run_2"):
    ...     _ = py4vasp.demo.calculation(path / name)

    Collect the output of both calculations in a single file. The name of the group is
    your choice and may contain a / to organize many calculations in multiple levels.

    >>> with h5py.File(path / "batch.h5", "w") as batch_file:
    ...     for name in ("data_run_1", "data_run_2"):
    ...         with h5py.File(path / name / "vaspout.h5", "r") as vaspout:
    ...             vaspout.copy(vaspout["/"], batch_file, name=name)

    Now you can access both calculations from this file.

    >>> batch = py4vasp.Batch.from_file(path / "batch.h5")
    >>> batch.selections()
    ['data_run_1', 'data_run_2']
    >>> calculation = batch["data_run_1"]
    >>> calculation.dos.plot()
    Graph(series=[...], ...)

    Iterate over the batch to compare all calculations. If some of them did not finish,
    check that the quantity is available to skip those.

    >>> {
    ...     name: batch[name].energy.read()
    ...     for name in batch
    ...     if batch[name].energy.is_available()
    ... }
    {'data_run_1': {'free energy    TOTEN': ...}, 'data_run_2': {...}}

    The charge density is not part of vaspout.h5, because VASP writes it to vaspwave.h5.
    If you need it, add the group *charge* of that file to the same calculation.

    >>> with h5py.File(path / "batch.h5", "a") as batch_file:
    ...     for name in ("data_run_1", "data_run_2"):
    ...         with h5py.File(path / name / "vaspwave.h5", "r") as vaspwave:
    ...             vaspwave.copy("charge", batch_file[name])
    >>> batch["data_run_1"].density.read()
    {'structure': {...}, 'charge': array(...)}

    Alternatively, you can use the original directories to read the energies, forces, or
    stresses of all calculations into a dictionary.

    >>> batch = py4vasp.Batch.from_many_paths(
    ...     first=path / "data_run_1", second=path / "data_run_2"
    ... )
    >>> batch.energies.read()
    {'first': [{...}], 'second': [{...}]}

    Notes
    -----
    To create new instances, you should use one of the classmethods and *not* the
    constructor. Note that this is an alpha version and the API might change in the
    future.
    """

    _file = None

    def __init__(self, *args, **kwargs):
        if not kwargs.get("_internal"):
            message = """\
Please setup new Batch instance using the classmethod Batch.from_file(),
Batch.from_many_paths(), or Batch.from_many_files() instead of the constructor Batch()."""
            raise exception.IncorrectUsage(message)

    def _path_finder(**kwargs):
        for key, value in kwargs.items():
            if not (isinstance(value, pathlib.Path) or isinstance(value, str)):
                message = """\
Please provide a path to a VASP calculation as a string or pathlib.Path."""
                raise exception.IncorrectUsage(message)
            pattern = pathlib.Path(value).expanduser().absolute()
            if _has_wildcard(pattern):
                paths = sorted(list(pattern.parent.glob(pattern.name)))
            else:
                paths = [pattern]
            yield key, pattern, paths

    @classmethod
    def from_file(cls, file_name):
        """Set up a Batch for many calculations stored in a single HDF5 file.

        VASP writes one file per calculation. If you run many calculations, you can
        collect their output in a single file, where each calculation is stored in its
        own group. The groups may be nested, e.g. *convergence/encut_400*. The examples of
        :class:`Batch` show how to copy the data.

        A group may also be an external link to the vaspout.h5 file of the calculation,
        then you do not need to copy the data. In this case, you need to keep the
        original files where they are and the data in vaspwave.h5, e.g. the charge
        density, is not available.

        Creating the Batch does not open the file. All data is loaded lazily, i.e., at
        the moment when it is needed.

        Use :meth:`from_many_files` instead if every calculation is in its own file.

        Parameters
        ----------
        file_name : str or pathlib.Path
            Name of the file in which the calculations are stored.

        Returns
        -------
        Batch
            A batch accessing the calculations in the given file.

        Examples
        --------
        Let's create a file that links to two example calculations.

        >>> import pathlib, tempfile
        >>> import h5py
        >>> import py4vasp
        >>> path = pathlib.Path(tempfile.mkdtemp())
        >>> print("The example data is in", path)
        The example data is in ...
        >>> with h5py.File(path / "batch.h5", "w") as batch_file:
        ...     for name in ("encut_400", "encut_500"):
        ...         _ = py4vasp.demo.calculation(path / name)
        ...         link = h5py.ExternalLink(f"{name}/vaspout.h5", "/")
        ...         batch_file[f"convergence/{name}"] = link

        Now you can access the calculations in the file.

        >>> batch = py4vasp.Batch.from_file(path / "batch.h5")
        >>> batch.selections()
        ['convergence/encut_400', 'convergence/encut_500']
        """
        if not isinstance(file_name, (str, pathlib.Path)):
            message = "Please provide the name of the file as a string or pathlib.Path."
            raise exception.IncorrectUsage(message)
        batch = cls(_internal=True)
        batch._file = pathlib.Path(file_name).expanduser().resolve()
        return batch

    @classmethod
    def from_many_paths(cls, **kwargs):
        """Set up a Batch object for paths.

        Setup a calculation for paths by passing in a dictionary with the name of the
        calculation as key and the path to the calculation as value.

        Parameters
        ----------
        **kwargs : Dict[str, str or pathlib.Path]
            A dictionary with the name of the calculation as key and the path to the
            calculation as value. The last part of the path may contain the wildcard *,
            then the batch contains all matching directories.
        """
        calculations = cls(_internal=True)
        calculations._paths = {}
        calculations._patterns = {}
        for key, pattern, paths in cls._path_finder(**kwargs):
            calculations._paths[key] = paths
            calculations._patterns[key] = pattern
        calculations = _add_all_combination_classes(
            calculations, _add_attribute_from_path
        )
        return calculations

    @classmethod
    def from_many_files(cls, **kwargs):
        """Set up a Batch object from files.

        Setup a calculation for files by passing in a dictionary with the name of the
        calculation as key and the path to the calculation as value. Note that this
        limits the amount of information, you have access to, so prefer creating the
        instance with the :meth:`from_many_paths` if possible.

        Parameters
        ----------
        **kwargs : Dict[str, str or pathlib.Path]
            A dictionary with the name of the calculation as key and the files to the
            calculation as value. The name of the file may contain the wildcard *, then
            the batch contains all matching files.
        """
        calculations = cls(_internal=True)
        calculations._paths = {}
        calculations._files = {}
        calculations._patterns = {}
        for key, pattern, paths in cls._path_finder(**kwargs):
            calculations._patterns[key] = pattern
            basedir_paths = [path.parent for path in paths]
            calculations._paths[key] = basedir_paths
            calculations._files[key] = paths
        calculations = _add_all_combination_classes(
            calculations, _add_attribute_from_file
        )
        return calculations

    @classmethod
    def from_paths(cls, **kwargs):
        """Deprecated, use :meth:`from_many_paths` instead."""
        _warn_about_new_name("from_paths", "from_many_paths")
        return cls.from_many_paths(**kwargs)

    @classmethod
    def from_files(cls, **kwargs):
        """Deprecated, use :meth:`from_many_files` instead."""
        _warn_about_new_name("from_files", "from_many_files")
        return cls.from_many_files(**kwargs)

    def selections(self) -> List[str]:
        """List the names of all calculations in the batch.

        If you created the batch with :meth:`from_file`, every group of the file that
        contains the version of VASP is a calculation. The name is the full path of the
        group in the file. Only the structure of the file is inspected, no data of the
        calculations is loaded. A link to a file that does not exist is included in the
        list.

        If you created the batch with :meth:`from_many_paths` or :meth:`from_many_files`,
        the names are the ones you chose. If the path contains a wildcard, the name of
        every matching directory or file is appended, e.g. *name/run_1* and *name/run_2*.

        Returns
        -------
        list[str]
            The names of the calculations. They are sorted alphabetically, but numbers
            are sorted by their value so that *run_2* comes before *run_10*. The names
            you chose yourself keep the order in which you passed them.
        """
        if self._file is None:
            return list(self._locations)
        with read.open_file(self._file) as h5f:
            result = read.find_calculations(h5f)
            if not result:
                raise exception.NoData(self._no_calculation_message(h5f))
        return result

    def __getitem__(self, selection: str) -> Calculation:
        """Access one of the calculations in the batch.

        py4vasp checks immediately that the batch contains the calculation, but loads
        its data only when you use one of the quantities.

        If you created the batch with :meth:`from_file` and save an image or csv file of
        a quantity without specifying a filename, it is written next to the file of the
        batch with a name that depends only on the quantity. Specify the filename to
        keep the output of more than one calculation.

        Parameters
        ----------
        selection : str
            Name of the calculation exactly as reported by :meth:`selections`.

        Returns
        -------
        Calculation
            Provides the same quantities as any other calculation. The INCAR, KPOINTS,
            and POSCAR files are not part of a single HDF5 file, so for a batch created
            with :meth:`from_file` you can only access what VASP stored in there.

        Examples
        --------
        Let's create a file that links to two example calculations.

        >>> import pathlib, tempfile
        >>> import h5py
        >>> import py4vasp
        >>> path = pathlib.Path(tempfile.mkdtemp())
        >>> print("The example data is in", path)
        The example data is in ...
        >>> with h5py.File(path / "batch.h5", "w") as batch_file:
        ...     for name in ("run_1", "run_2"):
        ...         _ = py4vasp.demo.calculation(path / name)
        ...         batch_file[name] = h5py.ExternalLink(f"{name}/vaspout.h5", "/")

        Select one of the calculations and read its band gap

        >>> batch = py4vasp.Batch.from_file(path / "batch.h5")
        >>> calculation = batch["run_1"]
        >>> calculation.bandgap.read()
        {...}
        """
        if not isinstance(selection, str):
            message = (
                f"Please select the calculation with its name as a string, not "
                f"{selection!r}. Use selections() to list the available names."
            )
            raise exception.IncorrectUsage(message)
        if self._file is None:
            return self._separate_calculation(selection)
        with read.open_file(self._file) as h5f:
            # the lookup avoids the search through the whole file
            found = read.contains_calculation(h5f, selection)
        if not found:
            self._raise_error_calculation_not_found(selection)
        source = FileSource(self._file.parent, file=self._file.name, group=selection)
        return Calculation._from_source(source, file=self._file.name)

    def _separate_calculation(self, selection):
        location = self._locations.get(selection)
        if location is None:
            self._raise_error_calculation_not_found(selection)
        if hasattr(self, "_files"):
            return Calculation.from_file(location)
        return Calculation.from_path(location)

    @functools.cached_property
    def _locations(self):
        "Map the name of every calculation to its path or file."
        matches = self._files if hasattr(self, "_files") else self._paths
        result = {}
        for key, pattern in self._patterns.items():
            if not matches[key]:
                _raise_error_no_match(key, pattern)
            paths = {path.name: path for path in matches[key]}
            for path_name in sorted(paths, key=read.sort_numbers_by_value):
                name = f"{key}/{path_name}" if _has_wildcard(pattern) else key
                if name in result:
                    message = f"""\
The name "{name}" refers to more than one calculation, because {key} contains a \
wildcard. Please choose different names."""
                    raise exception.IncorrectUsage(message)
                result[name] = paths[path_name]
        return result

    def __getattr__(self, name):
        # called only if the attribute does not exist
        if name in QUANTITIES:
            return BatchQuantity(self, name)
        if name in GROUPS:
            return BatchGroup(self, name)
        message = f"'Batch' object has no attribute '{name}'"
        if name in _QUANTITY_OF_ATTRIBUTE:
            quantity = _QUANTITY_OF_ATTRIBUTE[name]
            message += f""" if it is created from a single file. Please use
{{name: batch[name].{quantity}.read() for name in batch}} instead."""
        raise AttributeError(message)

    def __dir__(self):
        # the quantities are resolved in __getattr__, so Tab completion only finds
        # them if they are named here
        return sorted({*super().__dir__(), *QUANTITIES, *GROUPS})

    def __iter__(self) -> Iterator[str]:
        "Iterate over the names of all calculations in the batch."
        return iter(self.selections())

    def __len__(self) -> int:
        "The number of calculations in the batch."
        return len(self.selections())

    def __bool__(self) -> bool:
        # without this, Python would use the length, which needs to open the file
        return True

    def _raise_error_calculation_not_found(self, selection):
        available = self.selections()
        if self._file is not None and selection in available:  # it is a link, opening it explains the problem
            with read.open_calculation(self._file, selection):
                pass
        names = [f'"{name}"' for name in available[:MAX_NAMES_IN_ERROR]]
        if len(available) > len(names):
            names.append(f"... ({len(available)} in total)")
        container = "The batch" if self._file is None else f"The file {self._file}"
        message = (
            f'{container} does not contain the calculation "{selection}". '
            f"{suggest.did_you_mean(selection, available)}Available calculations are: "
            f"{', '.join(names)}."
        )
        raise exception.IncorrectUsage(message)

    def _no_calculation_message(self, h5f):
        message = f"The file {self._file} does not contain any group with the output of a VASP calculation."
        if read.is_calculation(h5f):
            message += f""" It is the output of a single calculation, which you can read with
Calculation.from_file("{self._file}")."""
        return message

    def _raise_error_if_from_file(self):
        if self._file is not None:
            message = """\
All calculations of this batch are in a single file, so they have no separate paths or
files. Please use selections() to list the calculations in the file."""
            raise exception.IncorrectUsage(message)

    def paths(self) -> Dict[str, List[pathlib.Path]]:
        """Return the paths of the calculations."""
        self._raise_error_if_from_file()
        return self._paths

    def files(self) -> Dict[str, List[pathlib.Path]]:
        """Return the files of the calculations."""
        self._raise_error_if_from_file()
        return self._files

    def number_of_calculations(self) -> Dict[str, int]:
        """Return the number of calculations for each calculation."""
        return {key: len(value) for key, value in self.paths().items()}


def _has_wildcard(path):
    return "*" in path.as_posix()


def _raise_error_no_match(key, pattern):
    message = f'There is no calculation for "{key}", because nothing matches {pattern}.'
    if _has_wildcard(pattern.parent):
        message += " Only the last part of the path may contain a wildcard."
    raise exception.IncorrectUsage(message)


def _warn_about_new_name(old_name, new_name):
    message = (
        f"Batch.{old_name} was renamed to Batch.{new_name} and will be removed in a "
        "future version of py4vasp. Please use the new name, the arguments are the same."
    )
    # FutureWarning because Python hides a DeprecationWarning from most users
    warnings.warn(message, FutureWarning, stacklevel=3)


def _add_attribute_from_path(calc, class_):
    instance = class_.from_paths(calc.paths())
    setattr(calc, convert.quantity_name(class_.__name__), instance)
    return calc


def _add_attribute_from_file(calc, class_):
    instance = class_.from_files(calc.files())
    setattr(calc, convert.quantity_name(class_.__name__), instance)
    return calc


def _add_all_combination_classes(calc, add_single_class):
    for _, class_ in inspect.getmembers(combine, inspect.isclass):
        calc = add_single_class(calc, class_)
    return calc
