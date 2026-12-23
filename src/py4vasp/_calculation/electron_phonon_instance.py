# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import abc
import contextlib
import functools
import threading
from typing import Any, Dict

from py4vasp._raw.definition import DEFAULT_SOURCE


def open_once(method):
    """Decorate a method of an instance that reads more than one dataset.

    Every source is opened once for the whole method instead of once for every dataset.
    """

    @functools.wraps(method)
    def with_open_source(self, *args, **kwargs):
        with self._keep_sources_open():
            return method(self, *args, **kwargs)

    return with_open_source


class InstancesOfSource:
    """Mixin for quantities that provide instances reading their data from the source.

    The user reads the data of an instance after the source is closed. Hence, the parent
    of the instance must be the quantity, which can open the source again, and not the
    handler, which can read only while the source is open."""

    @contextlib.contextmanager
    def _open_handler(self, selection=None):
        with self._source.access(self._quantity_name, selection=selection) as raw_data:
            yield self._handler_factory(raw_data)

    def _attach(self, instance):
        return type(instance)(self, instance.index)

    def __getitem__(self, key):
        with self._open_handler() as handler:
            return self._attach(handler[key])

    def __len__(self):
        with self._open_handler() as handler:
            return len(handler)


class InstancesOfHandler:
    "Mixin for handlers that provide instances to use while the source is open."

    @contextlib.contextmanager
    def _open_handler(self, selection=None):
        yield self


class _OpenSources:
    "Handlers of all the sources opened while a method of an instance is running."

    def __init__(self, parent, exit_stack):
        self._parent = parent
        self._exit_stack = exit_stack
        self._handlers = {}

    def get_handler(self, selection):
        if selection == DEFAULT_SOURCE:
            selection = None
        if selection not in self._handlers:
            context = self._parent._open_handler(selection)
            self._handlers[selection] = self._exit_stack.enter_context(context)
        return self._handlers[selection]


class ElectronPhononInstance(abc.ABC):
    def __init__(self, parent, index):
        self.parent = parent
        self.index = index
        self._open_sources = {}

    @contextlib.contextmanager
    def _keep_sources_open(self):
        "The sources opened inside of this context stay open until the outermost one ends."
        thread = threading.get_ident()
        if thread in self._open_sources:
            yield self._open_sources[thread]
            return
        with contextlib.ExitStack() as exit_stack:
            self._open_sources[thread] = _OpenSources(self.parent, exit_stack)
            try:
                yield self._open_sources[thread]
            finally:
                del self._open_sources[thread]

    @contextlib.contextmanager
    def _open_handler(self, selection=None):
        with self._keep_sources_open() as open_sources:
            yield open_sources.get_handler(selection)

    def _get_data(self, name, selection=None):
        with self._open_handler(selection) as handler:
            return handler._get_data(name, self.index)

    @abc.abstractmethod
    def __str__(self):
        pass

    def print(self):
        "Print a string representation of this instance."
        print(str(self))

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    @abc.abstractmethod
    def to_dict(self):
        pass

    @open_once
    def read_metadata(self) -> Dict[str, Any]:
        """Read metadata for this instance.

        The metadata contains information about the settings used for this instance,
        such as the number of bands included in the summation, the delta value used
        for the self-energy calculation, and the scattering approximation employed.

        Returns
        -------
        -
            A dictionary containing the metadata for this instance. The keys correspond to
            settings in the INCAR file, and the values are the respective settings used.
        """
        with self._open_handler() as handler:
            mu_tag, mu_val = handler.chemical_potential_mu_tag()
        optional_metadata = {}
        if nbands_sum := self._get_data("nbands_sum"):
            optional_metadata["nbands_sum"] = nbands_sum
        if selfen_delta := self._get_data("delta"):
            optional_metadata["selfen_delta"] = selfen_delta
        return {
            mu_tag: mu_val[self._get_data("id_index")[2] - 1],
            **optional_metadata,
            "scattering_approx": self._get_data("scattering_approximation"),
        }

    def _metadata_string(self):
        metadata = self.read_metadata()
        return "\n".join([f"    {key}: {value}" for key, value in metadata.items()])

    def read(self):
        "Convenient wrapper around to_dict. Check that function for examples and optional arguments."
        return self.to_dict()
