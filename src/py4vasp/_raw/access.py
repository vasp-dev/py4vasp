# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import contextlib
import dataclasses
import functools
import pathlib

import h5py

from py4vasp import exception, raw
from py4vasp._raw import read
from py4vasp._raw.definition import DEFAULT_FILE, DEFAULT_SOURCE, schema
from py4vasp._raw.mapping import Mapping
from py4vasp._raw.schema import Fallback, Length, Link, error_message
from py4vasp._util import check, convert


@contextlib.contextmanager
def _access(quantity, *, selection=None, path=None, file=None, group=None):
    """Create access to a particular quantity from the VASP output.

    Parameters
    ----------
    quantity : str
        Select which particular quantity to access.
    selection : str, optional
        Keyword-only argument to select different sources of the quantity.
    path : str, optional
        Keyword-only argument to set the path from which VASP output is read. Defaults
        to the current directory.
    file : str, optional
        Keyword-only argument to set the file from which VASP output is read. Defaults
        are set in the schema.
    group : str, optional
        Keyword-only argument to set the HDF5 group in which the output of VASP is
        stored if the file contains more than one calculation. Defaults to the root of
        the file.

    Returns
    -------
    ContextManager
        Entering the context manager results in access to the desired quantity. Note
        that the access terminates at the end of the context to ensure all VASP files
        are properly closed.
    """
    state = _State(path, file, group)
    with state.exit_stack:
        yield state.access(quantity, selection)


@functools.wraps(_access)
def access(*args, **kwargs):
    try:
        return _access(*args, **kwargs)
    except TypeError as error:
        message = (
            "The arguments to the function are incorrect. Please use keywords for all "
            "arguments except for the first."
        )
        raise exception.IncorrectUsage(message) from None


class _State:
    def __init__(self, path, file, group):
        self.exit_stack = contextlib.ExitStack()
        self._files = {}
        self._path = path or pathlib.Path(".")
        self._file = file
        self._group = group

    def access(self, quantity, source):
        source = self._get_source(quantity, source)
        filename = self._file or source.file or DEFAULT_FILE
        path = self._path / pathlib.Path(filename)
        if source.data is not None:
            return self._access_data_from_hdf5(quantity, source, path)
        try:
            return self._run_data_factory(source, path)
        except FileNotFoundError:
            message = f"{path} could not be opened. Please make sure the file exists."
            raise exception.FileAccessError(message) from None
        except OSError:
            message = (
                f"{path} could not be read. Please check that it is a file and that you "
                "have the permission to read it."
            )
            raise exception.FileAccessError(message) from None
        except UnicodeDecodeError:
            message = f"{path} is not a text file and cannot be read as {source.file}."
            raise exception.FileAccessError(message) from None

    def _run_data_factory(self, source, path):
        if self._group is None:
            self._refuse_hdf5_for_text_file(source, path)
            return source.data_factory(path)
        if source.file is not None:  # the factory reads a file other than vaspout.h5
            message = (
                f"The data of {source.file} is not available, because the calculation "
                f"is stored in the group '{self._group}' of {path} and that does not "
                f"include the file {source.file}."
            )
            raise exception.FileAccessError(message)
        return source.data_factory(path, group=self._group)

    def _refuse_hdf5_for_text_file(self, source, path):
        # a data factory with a file reads a text file; a file passed explicitly
        # replaces it, but an HDF5 file would be decoded as text, e.g. the INCAR
        # reader replaces bytes that are not UTF-8, so refuse it before reading
        if source.file is not None and path.is_file() and h5py.is_hdf5(path):
            message = f"{path} is an HDF5 file and cannot be read as {source.file}."
            raise exception.FileAccessError(message)

    def _get_source(self, quantity, source):
        source = source or DEFAULT_SOURCE
        try:
            return schema.sources[quantity][source]
        except KeyError as error:
            message = error_message(schema, quantity, source)
            raise exception.FileAccessError(message) from None

    def _access_data_from_hdf5(self, quantity, source, path):
        h5f = self._open_file(path)
        self._check_version(h5f, source.required, quantity)
        datasets = self._get_datasets(h5f, source.data)
        return dataclasses.replace(source.data, **datasets)

    def _open_file(self, filename):
        if filename in self._files:
            return self._files[filename]
        else:
            context = read.open_calculation(filename, self._group)
            self._files[filename] = self.exit_stack.enter_context(context)
            return self._files[filename]

    def _check_version(self, h5f, required, quantity):
        if not required:
            return
        try:
            version = raw.Version(
                major=h5f[schema.version.major][()],
                minor=h5f[schema.version.minor][()],
                patch=h5f[schema.version.patch][()],
            )
        except KeyError:
            # A file without version datasets cannot satisfy a version requirement;
            # treat it as an outdated version so optional links degrade to no data.
            message = f"The {quantity} is not available because {h5f.file.filename} does not specify a VASP version. It requires at least {required}."
            raise exception.OutdatedVaspVersion(message) from None
        if version < required:
            message = f"The {quantity} is not available in VASP {version}. It requires at least {required}."
            raise exception.OutdatedVaspVersion(message)

    def _get_datasets(self, h5f, data):
        valid_indices = self._get_valid_indices(h5f, data)
        result = {
            field.name: self._get_dataset(h5f, getattr(data, field.name), valid_indices)
            for field in dataclasses.fields(data)
            if field.name != "valid_indices"
        }
        if valid_indices is not None:
            result["valid_indices"] = valid_indices
        return result

    def _get_valid_indices(self, h5f, data):
        if not isinstance(data, Mapping):
            return None
        valid_indices = self._get_dataset(h5f, data.valid_indices)
        if hasattr(valid_indices, "is_none"):
            if valid_indices.is_none():
                return range(0)
        if valid_indices.ndim == 0:
            return range(valid_indices)
        else:
            return tuple(convert.text_to_string(index) for index in valid_indices)

    def _get_dataset(self, h5f, key, valid_indices=None):
        if check.is_none(key):
            return raw.VaspData(None)
        if isinstance(key, Link):
            return self._resolve_link(key)
        if isinstance(key, Length):
            return self._get_length(h5f.get(key.dataset), key.axis)
        if isinstance(key, Fallback):
            return self._parse_first_available(h5f, key.datasets)
        if key.format(0) == key or valid_indices is None:
            return self._parse_dataset(h5f, key)
        return [self._parse_dataset(h5f, key, index) for index in valid_indices]

    def _get_length(self, dataset, axis):
        if not dataset:
            return raw.VaspData(None)
        return len(dataset) if axis == 0 else dataset.shape[axis]

    def _parse_first_available(self, h5f, datasets):
        for dataset in datasets:
            if h5f.get(dataset) is not None:
                return self._parse_dataset(h5f, dataset)
        return raw.VaspData(None)

    def _resolve_link(self, key):
        try:
            return self.access(key.quantity, source=key.source)
        except (exception.OutdatedVaspVersion, exception.FileAccessError):
            return raw.VaspData(None)

    def _parse_dataset(self, h5f, key, index=None):
        if index is not None:
            if isinstance(index, int):
                index = index + 1  # convert to Fortran index
            key = key.format(index)
        result = raw.VaspData(h5f.get(key))
        if _is_scalar(result):
            result = result[()]
        return result


def _is_scalar(data):
    return not data.is_none() and data.ndim == 0
