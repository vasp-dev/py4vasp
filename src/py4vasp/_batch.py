# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import functools
import os
import pathlib
import warnings
from typing import Dict, Iterator, List

from py4vasp import combine, exception
from py4vasp._batch_quantity import BatchGroup, BatchQuantity
from py4vasp._calculation import GROUPS, QUANTITIES, Calculation
from py4vasp._calculation.dispatch import FileSource
from py4vasp._raw import read
from py4vasp._util import suggest

MAX_NAMES_IN_ERROR = 10
_SINGULAR_NAMES = {"energies": "energy", "forces": "force", "stresses": "stress"}


class Batch:
    """Access many VASP calculations at once.

    If you collected the output of many VASP calculations in a single HDF5 file, use
    :meth:`from_file` to set up the batch. Every calculation is stored in a group of that
    file. If the calculations are in separate directories or files, use
    :meth:`from_many_paths` or :meth:`from_many_files`.

    The method :meth:`selections` lists the names of the calculations. Select one of them
    by its name to obtain a :class:`Calculation`. To read a quantity of all calculations,
    use the attribute with the same name as for a single calculation, e.g. *batch.energy*
    or *batch.phonon.dos*. It provides the methods *read* and *is_available* and returns a
    dictionary with one entry for every calculation.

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

    Read the same quantity of all calculations to compare them. All arguments are the same
    as for a single calculation, in particular the [] operator selects the steps.

    >>> batch.energy.read("TOTEN")
    {'data_run_1': {'TOTEN': ...}, 'data_run_2': {'TOTEN': ...}}
    >>> batch.energy[:].read("TOTEN")
    {'data_run_1': {'TOTEN': array(...)}, 'data_run_2': {'TOTEN': array(...)}}

    This raises an error if one of the calculations failed or did not compute the
    quantity. Check which ones contain the data or leave out the others.

    >>> batch.energy.is_available()
    {'data_run_1': True, 'data_run_2': True}
    >>> batch.energy.read("TOTEN", skip_unavailable=True)
    {'data_run_1': {'TOTEN': ...}, 'data_run_2': {'TOTEN': ...}}

    For everything else, e.g. plots, iterate over the calculations.

    >>> graphs = [batch[name].dos.plot().label(name) for name in batch]
    >>> graph = sum(graphs[1:], graphs[0])
    >>> [series.label for series in graph]
    ['data_run_1', 'data_run_2']

    The charge density is not part of vaspout.h5, because VASP writes it to vaspwave.h5.
    If you need it, add the group *charge* of that file to the same calculation.

    >>> with h5py.File(path / "batch.h5", "a") as batch_file:
    ...     for name in ("data_run_1", "data_run_2"):
    ...         with h5py.File(path / name / "vaspwave.h5", "r") as vaspwave:
    ...             vaspwave.copy("charge", batch_file[name])
    >>> batch["data_run_1"].density.read()
    {'structure': {...}, 'charge': array(...)}

    Alternatively, you can use the original directories without collecting the data in a
    single file. If you use a wildcard, the names contain the matching directories.

    >>> batch = py4vasp.Batch.from_many_paths(scan=path / "data_run_*")
    >>> batch.energy.read("TOTEN")
    {'scan/data_run_1': {'TOTEN': ...}, 'scan/data_run_2': {'TOTEN': ...}}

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

        Pass the path of every calculation as a keyword argument. The keyword is the name
        of the calculation in the batch.

        Parameters
        ----------
        **kwargs : str or pathlib.Path
            The directory of the calculation with this name. The last part of the path may
            contain the wildcard ``*``, then the batch contains all matching directories
            and ignores files.

        Returns
        -------
        Batch
            A batch accessing the calculations in the given directories.

        Examples
        --------
        Let's create two example calculations.

        >>> import pathlib, tempfile
        >>> import py4vasp
        >>> path = pathlib.Path(tempfile.mkdtemp())
        >>> for name in ("encut_400", "encut_500"):
        ...     _ = py4vasp.demo.calculation(path / name)

        Choose a name for every calculation

        >>> batch = py4vasp.Batch.from_many_paths(
        ...     low=path / "encut_400", high=path / "encut_500"
        ... )
        >>> batch.selections()
        ['low', 'high']

        or use a wildcard to include all directories that match.

        >>> batch = py4vasp.Batch.from_many_paths(scan=path / "encut_*")
        >>> batch.selections()
        ['scan/encut_400', 'scan/encut_500']

        If you have the paths in a dictionary, or the names contain characters that are
        not allowed in a keyword, unpack the dictionary with ``**``.

        >>> paths = {"400 eV": path / "encut_400", "500 eV": path / "encut_500"}
        >>> batch = py4vasp.Batch.from_many_paths(**paths)
        >>> batch.selections()
        ['400 eV', '500 eV']
        """
        calculations = cls(_internal=True)
        calculations._paths = {}
        calculations._patterns = {}
        for key, pattern, paths in cls._path_finder(**kwargs):
            if _has_wildcard(pattern):
                # keep broken links, so that reading reports the missing calculation
                paths = [path for path in paths if not os.path.isfile(path)]
            calculations._paths[key] = paths
            calculations._patterns[key] = pattern
        return calculations

    @classmethod
    def from_many_files(cls, **kwargs):
        """Set up a Batch object from files.

        Pass the output file of every calculation as a keyword argument. The keyword is
        the name of the calculation in the batch. Note that this limits the amount of
        information, you have access to, so prefer creating the instance with the
        :meth:`from_many_paths` if possible.

        Parameters
        ----------
        **kwargs : str or pathlib.Path
            The file of the calculation with this name. The name of the file may contain
            the wildcard ``*``, then the batch contains all matching files.

        Returns
        -------
        Batch
            A batch accessing the calculations in the given files.

        Examples
        --------
        Let's create two example calculations.

        >>> import pathlib, tempfile
        >>> import py4vasp
        >>> path = pathlib.Path(tempfile.mkdtemp())
        >>> for name in ("encut_400", "encut_500"):
        ...     _ = py4vasp.demo.calculation(path / name)

        Choose a name for every file

        >>> batch = py4vasp.Batch.from_many_files(
        ...     low=path / "encut_400" / "vaspout.h5", high=path / "encut_500" / "vaspout.h5"
        ... )
        >>> batch.selections()
        ['low', 'high']

        If you have the files in a dictionary, unpack it with ``**``.

        >>> files = {name: path / name / "vaspout.h5" for name in ("encut_400", "encut_500")}
        >>> batch = py4vasp.Batch.from_many_files(**files)
        >>> batch.selections()
        ['encut_400', 'encut_500']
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

    def _matches(self):
        "The paths or files for every name; raises an error if there are none."
        from_files = hasattr(self, "_files")
        matches = self._files if from_files else self._paths
        kind = "file" if from_files else "directory"
        for key, paths in matches.items():
            if not paths:
                _raise_error_no_match(key, self._patterns[key], kind)
        return matches

    @functools.cached_property
    def _locations(self):
        "Map the name of every calculation to its path or file."
        matches = self._matches()
        result = {}
        for key, pattern in self._patterns.items():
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
        if name not in _SINGULAR_NAMES:
            message = f"'Batch' object has no attribute '{name}'. "
            if not name.startswith("_"):
                message += suggest.did_you_mean(name, [*QUANTITIES, *GROUPS])
            raise AttributeError(message.rstrip())
        message = f"Please use batch.{_SINGULAR_NAMES[name]} instead of batch.{name}."
        if self._file is not None:
            raise AttributeError(message)
        message += f""" It contains one entry per calculation and not a list for every \
name. A future version of py4vasp will remove batch.{name}."""
        # FutureWarning because Python hides a DeprecationWarning from most users
        warnings.warn(message, FutureWarning, stacklevel=2)
        return self._lists_of(name)

    def _read_lists(self, name, *args):
        """Read the quantity with the given plural name as a list for every name.

        In contrast to :class:`BatchQuantity`, this keeps the grouping by wildcard."""
        return self._lists_of(name).read(*args)

    def _lists_of(self, name):
        class_ = getattr(combine, name.capitalize())
        if hasattr(self, "_files"):
            return class_.from_files(self._matches())
        return class_.from_paths(self._matches())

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
        if (
            self._file is not None and selection in available
        ):  # it is a link, opening it explains the problem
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


def _raise_error_no_match(key, pattern, kind):
    message = (
        f'There is no calculation for "{key}", because no {kind} matches {pattern}.'
    )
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
