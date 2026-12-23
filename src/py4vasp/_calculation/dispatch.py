# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Dispatch infrastructure for the new Dispatcher/Handler architecture.

Provides Source classes, dispatch functions, merge strategies, and the
@quantity registry decorator used by all quantities.
"""

import contextlib
import dataclasses
import inspect
import pathlib
import tempfile
import typing
import warnings

import numpy as np

from py4vasp import exception
from py4vasp import raw as _raw_module
from py4vasp._raw import mapping
from py4vasp._raw.definition import DEFAULT_FILE, DEFAULT_WAVEFILE
from py4vasp._raw.definition import schema as _schema
from py4vasp._raw.definition import selections as schema_selections
from py4vasp._raw.definition import unique_selections as schema_unique_selections
from py4vasp._raw.read import contains_only_batch
from py4vasp._raw.schema import DEFAULT_SELECTION, Fallback, Link
from py4vasp._third_party.graph import Graph
from py4vasp._util import archive, check, form, select

_REGISTRY = {}

INPUT_FILES = ("INCAR", "KPOINTS", "POSCAR")


def quantity(name, group=None):
    """Decorator that registers a dispatcher class in the registry.

    Also injects ``from_path``, ``from_file``, and a ``_path`` property
    onto the class so that every dispatcher can be instantiated standalone.

    Parameters
    ----------
    name : str
        The attribute name for this quantity on Calculation.
    group : str | None
        If set, registers under a group namespace (e.g. "phonon").
    """

    def decorator(cls):
        # The registry key keeps a leading underscore to mark a quantity as private
        # (Calculation.__getattr__ rejects underscore-prefixed names), but the schema
        # never uses that underscore, so strip it for the access name.
        access_name = name.lstrip("_")
        if group is None:
            cls._quantity_name = access_name
        else:
            # Use the full schema name f"{group}_{name}" so that FileSource
            # can look up the correct schema entry (e.g. "electron_phonon_self_energy").
            cls._quantity_name = f"{group}_{access_name}"

        @classmethod
        def from_path(klass, path="."):
            """Create dispatcher that reads from HDF5 files at *path*."""
            return klass(source=FileSource(path))

        @classmethod
        def from_file(klass, file_name):
            """Create dispatcher that reads from a specific HDF5 file."""
            resolved = pathlib.Path(file_name).expanduser().resolve()
            return klass(source=FileSource(resolved.parent, file=resolved.name))

        cls.from_path = from_path
        cls.from_file = from_file

        def __repr__(self):
            return f"{type(self).__name__}.from_path({self._path!r})"

        # Preserve an explicit __repr__ defined on the class (e.g. Structure).
        if "__repr__" not in cls.__dict__:
            cls.__repr__ = __repr__

        if not isinstance(getattr(cls, "_path", None), property):
            cls._path = property(lambda self: self._source.path or pathlib.Path.cwd())

        # The public path is an alias of _path, which the graph and view mixins write
        # their output to. Quantities defining their own path property keep it.
        if not isinstance(getattr(cls, "path", None), property):
            cls.path = property(
                lambda self: self._path,
                doc="Returns the path from which the output is obtained.",
            )

        # Every quantity shares the public is_available (documented once); the
        # per-quantity logic lives in _is_available, which defaults to the mandatory
        # schema check and is overridden by the few quantities needing custom logic.
        cls.is_available = is_available
        if "_is_available" not in cls.__dict__:
            cls._is_available = _default_is_available

        # The graph mixin calls this before it writes a file with a relative name to the
        # directory of the quantity; for the demo data that directory is temporary.
        cls._warn_about_output = _warn_about_output

        # A quantity whose routines take more than a source in their selection declares
        # the tokens they combine; see py4vasp._util.form for the axes.
        if "_selection_axes" not in cls.__dict__:
            cls._selection_axes = _no_selection_axes

        if group is None:
            _REGISTRY[name] = cls
        else:
            _REGISTRY.setdefault(group, {})[name] = cls
        return cls

    return decorator


class SelectionContext(typing.NamedTuple):
    selection_name: str | None
    remaining_selection: str | None


def _find_source_in_schema(selection, quantity_name):
    """Identify the source name and remaining parts from a parsed selection tuple.

    Mirrors base.py's _find_selection_in_schema: uses the schema to find which
    element of the tuple is the data-source identifier; the rest becomes the
    remaining parts forwarded to the handler.

    Returns (source_name, remaining_parts_list) where source_name is a str or
    None and remaining_parts_list is a list of the non-source elements.
    """
    options = schema_selections(quantity_name)
    for option in options:
        if select.contains(selection, option, ignore_case=True):
            remaining = [
                part for part in selection if str(part).lower() != option.lower()
            ]
            return option.lower(), remaining

    # No source matched: the selection is forwarded to the handler as remaining.
    return None, list(selection)


def _parse_selections(quantity_name, selection):
    """Parse a user selection into individual (source, remainder) pairs.

    Uses select.Tree to support nested selections such as "foo(bar)", where
    "foo" becomes selection_name and "bar" becomes remaining_selection.
    The schema for quantity_name is consulted to identify the source element,
    matching the approach in base.py's _find_selection_in_schema.

    Multiple Tree entries that resolve to the same source name are grouped into
    one SelectionContext (e.g. "foo(bar,baz)" → SelectionContext("foo","bar, baz")).

    Returns a list of SelectionContext named tuples.
    """
    if selection is None:
        return [SelectionContext(None, None)]
    tree = select.Tree.from_selection(selection)
    grouped = {}
    for sel in tree.selections():
        source_name, remaining = _find_source_in_schema(sel, quantity_name)
        grouped.setdefault(source_name, [])
        grouped[source_name].append(remaining)
    if DEFAULT_SELECTION in grouped and None in grouped:
        # a part without a source reads the default source, so it joins the part that
        # names the default explicitly; both results would be stored as "default"
        unnamed = grouped.pop(None)
        named = grouped[DEFAULT_SELECTION]
        if [] in named:
            # a bare "default" asks for the default of the handler, which cannot be
            # written next to another part; dropping it would lose that result
            message = (
                f"The selection '{selection}' asks for the default source twice, once "
                "without further selection. Please name what you want from the "
                "default source explicitly, e.g. 'default(1, 2)' instead of "
                "'default, 2'."
            )
            raise exception.IncorrectUsage(message, field="selection")
        grouped[DEFAULT_SELECTION] = named + unnamed
    result = []
    for source_name, remaining_list in grouped.items():
        if remaining_list == [[]]:
            remaining_str = None
        else:
            remaining_str = select.selections_to_string(remaining_list) or None
        result.append(SelectionContext(source_name, remaining_str))
    return result


class FileSource:
    """Production source: reads raw data from HDF5 files in a directory.

    Parameters
    ----------
    path : str or pathlib.Path
        Directory of the VASP calculation.
    file : str or pathlib.Path or None
        Specific HDF5 file to read from. If None, the schema default is used.
    group : str or None
        Group of the HDF5 file in which the calculation is stored. If None, the
        calculation is in the root of the file, where VASP writes it.
    """

    def __init__(self, path, file=None, group=None):
        self._path = pathlib.Path(path).expanduser().resolve()
        self._file = file
        self._group = group

    @property
    def path(self):
        """The resolved path of the calculation directory."""
        return self._path

    @contextlib.contextmanager
    def access(self, quantity, selection=None):
        arguments = {"selection": selection, "path": self._path, "file": self._file}
        if self._group is not None:
            arguments["group"] = self._group
        try:
            with _raw_module.access(quantity, **arguments) as raw:
                yield raw
        except exception._DatasetNotFound:
            raise  # _dispatch replaces this error by a more specific one
        except (exception.NoData, exception.OutdatedVaspVersion) as error:
            explanation = self.explain_location(quantity, selection)
            if explanation and explanation not in str(error):
                error.args = (f"{error}{explanation}", *error.args[1:])
            raise

    def explain_location(self, quantity, selection=None):
        """Explain where data was expected, if that helps to understand why it is missing.

        The result is empty or starts with a space to append it to an error message."""
        if self._group is not None:
            message = (
                f" This refers to the calculation '{self._group}' in {self._file}."
            )
            if _is_in_wavefile(quantity, selection):
                message += (
                    f" py4vasp looks for the data of {DEFAULT_WAVEFILE} in the same group, "
                    f"so please check that it was added there and not only {DEFAULT_FILE}."
                )
            return message
        if self._file is not None and contains_only_batch(self._path / self._file):
            return (
                f" The file {self._file} contains many calculations, please use "
                "Batch.from_file to access them."
            )
        return ""


def _is_in_wavefile(quantity, selection):
    source = _schema.sources.get(quantity, {}).get(selection or DEFAULT_SELECTION)
    return source is not None and source.file == DEFAULT_WAVEFILE


def _temporary_directory():
    # TemporaryDirectory removes the directory when its owner is garbage collected and
    # at the latest when the interpreter shuts down. On Windows the removal may fail if
    # another process still accesses one of the files; ignoring the error leaves the
    # files behind instead of raising in an unrelated part of the code.
    return tempfile.TemporaryDirectory(prefix="py4vasp-", ignore_cleanup_errors=True)


class TemporarySource(FileSource):
    """Production source: reads raw data from a new temporary directory.

    The directory is created empty, so the data has to be written into :attr:`path`
    before it is read. It is removed when this source is deleted. Every quantity holds
    on to the source it reads from, so the directory lives as long as any calculation
    or quantity that can still read from it.
    """

    def __init__(self):
        self._directory = _temporary_directory()
        self._warned = False
        super().__init__(self._directory.name)

    def warn_about_removal(self, stacklevel):
        """Warn that files saved to :attr:`path` are removed with it.

        Only the first call warns; *stacklevel* is passed on to :func:`warnings.warn`.
        """
        if self._warned:
            return
        self._warned = True
        message = (
            f"The data of this calculation is in the temporary directory {self.path}, "
            "which is removed together with every file you save there as soon as the "
            "calculation is no longer in use. Pass a path to demo.calculation() to keep "
            "the data, or save your files with an absolute filename elsewhere."
        )
        warnings.warn(message, UserWarning, stacklevel=stacklevel)

    def __deepcopy__(self, memo):
        # A copy of the directory object would point to the same directory, which the
        # first of them to be deleted removes. Sharing the source is safe, because it
        # never changes after it is created.
        return self


class ArchiveSource:
    """Production source: reads raw data from an archived VASP calculation.

    The archive may contain the files of the calculation directly or inside a
    directory. Only the files that py4vasp reads are extracted and only when the data
    is accessed for the first time. They are stored in a temporary directory that is
    removed when this source is deleted.

    Parameters
    ----------
    archive_name : str or pathlib.Path
        Name of the zip or tar archive containing the VASP calculation.
    path : str or pathlib.Path or None
        Directory inside the archive in which the calculation is stored. If None,
        py4vasp determines the directory from the content of the archive.
    file : str or pathlib.Path or None
        Specific HDF5 file to read from. If None, the schema default is used.
    """

    def __init__(self, archive_name, path=None, file=None):
        self._archive = pathlib.Path(archive_name).expanduser().resolve()
        self._path_in_archive = path
        # the files are extracted next to each other, so a directory in the name of the
        # file would not be reproduced in the directory py4vasp reads from
        self._file = None if file is None else pathlib.PurePath(file).name
        self._directory = None

    @property
    def path(self):
        """The directory in which the archive is stored.

        Note that this is deliberately not the directory from which the data is read.
        The files of the archive are extracted to a temporary directory, so reporting
        that one would make py4vasp write generated output, e.g. an image of a plot,
        to a directory that is removed shortly afterwards.
        """
        return self._archive.parent

    @contextlib.contextmanager
    def access(self, quantity, selection=None):
        with _raw_module.access(
            quantity, selection=selection, path=self._extract(), file=self._file
        ) as raw:
            yield raw

    def _extract(self):
        if self._directory is None:
            self._directory = self._extract_calculation()
        return pathlib.Path(self._directory.name)

    def _extract_calculation(self):
        directory = _temporary_directory()
        with archive.open_archive(self._archive) as opened:
            selected = archive.select_directory(
                opened, self._markers(), self._path_in_archive
            )
            relevant_files = self._relevant_files()
            members = [
                member
                for member in opened.members()
                if member.parent == selected and member.name in relevant_files
            ]
            if not members:
                raise exception.FileAccessError(
                    self._no_readable_file_message(selected, relevant_files)
                )
            opened.extract(members, directory.name)
        return directory

    def _no_readable_file_message(self, selected, relevant_files):
        return f"""The directory "{selected}" of the archive {self._archive.name} does not contain any
file that py4vasp can read. py4vasp looked for the files
{", ".join(sorted(relevant_files))} in this directory."""

    def _markers(self):
        "Files that identify a directory of the archive as a VASP calculation."
        markers = {DEFAULT_FILE, DEFAULT_WAVEFILE}
        return markers | self._explicit_file()

    def _relevant_files(self):
        "All files that py4vasp may want to read from the calculation."
        files = {DEFAULT_FILE, *INPUT_FILES}
        for sources in _schema.sources.values():
            for source in sources.values():
                if source.file:
                    files.add(source.file)
        return files | self._explicit_file()

    def _explicit_file(self):
        if self._file is None:
            return set()
        return {self._file}


class DataSource:
    """Wraps a single raw data object. Ignores quantity/selection."""

    path = None

    def __init__(self, raw_data):
        self._raw_data = raw_data

    @contextlib.contextmanager
    def access(self, quantity, selection=None):
        yield self._raw_data


class DictSource:
    """Maps quantity names (with optional selection) to raw data."""

    path = None

    def __init__(self, data):
        self._data = data

    @contextlib.contextmanager
    def access(self, quantity, selection=None):
        key = (quantity, selection) if selection else quantity
        if key not in self._data:
            key = quantity
        yield self._data[key]


def _method_accepts_selection(method):
    """Check if the handler method's first positional parameter (after self) is 'selection'.

    Returns a tuple (accepts, has_default) where:
    - accepts: True if the first param is named 'selection'
    - has_default: True if that param has a default value
    """
    try:
        sig = inspect.signature(method)
        params = list(sig.parameters.values())
        non_self = [p for p in params if p.name != "self"]
        if not non_self:
            return False, False
        first = non_self[0]
        accepts = first.name == "selection" and first.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        has_default = first.default is not inspect.Parameter.empty
        return accepts, has_default
    except (ValueError, TypeError):
        return False, False


def _dispatch(
    source, quantity_name, selection, handler_factory, method, *args, **kwargs
):
    """Core dispatch: parse selections, call method for each, collect results.

    Parameters
    ----------
    source : Source
        The data source (DataSource, DictSource, etc.).
    quantity_name : str
        Name used to look up data in the source.
    selection : str | None
        User-provided selection string (may contain multiple comma-separated items).
        Used for source routing AND automatically forwarded to the handler method
        (as remaining_selection with source prefix stripped) when the handler's first
        positional parameter is named ``selection``.
    handler_factory : callable(raw) -> Handler
        Called with the raw data object to construct a handler.
    method : unbound method reference
        The Handler method to call.
    *args, **kwargs
        Extra arguments forwarded to method(handler, [remaining_selection,] *args, **kwargs).
        Do NOT pass selection here; it is forwarded automatically when needed.

    Returns
    -------
    dict[str, result]
        Maps selection_name (or "default") to each result.
    """
    contexts = _parse_selections(quantity_name, selection)
    handler_wants_selection, selection_has_default = _method_accepts_selection(method)
    results = {}
    for ctx in contexts:
        if ctx.remaining_selection is not None and not handler_wants_selection:
            # without this check, a mistyped source would silently fall back to
            # the default source and return data the user did not ask for
            message = (
                f"The selection '{ctx.remaining_selection}' is not a source of the "
                f"quantity '{quantity_name.lstrip('_')}' and the method takes no "
                "further selections. Use `selections` or `is_available` to see "
                "which sources exist."
            )
            raise exception.IncorrectUsage(message, field="selection")
        # a quantity without a default source uses its sole source, as is_available
        selection_name = _effective_source(quantity_name, ctx.selection_name)
        try:
            with source.access(quantity_name, selection=selection_name) as raw:
                handler = handler_factory(raw)
                if handler_wants_selection:
                    if ctx.remaining_selection is None and selection_has_default:
                        result = method(handler, *args, **kwargs)
                    else:
                        result = method(
                            handler, ctx.remaining_selection, *args, **kwargs
                        )
                else:
                    result = method(handler, *args, **kwargs)
                key = ctx.selection_name or "default"
                results[key] = result
        except exception._DatasetNotFound:
            # The generic error only says that some data is absent. A source that
            # suppresses errors (database collection) never gets here.
            message = _explain_missing_data(source, quantity_name, selection_name)
            if message is None:
                raise
            if isinstance(source, FileSource):
                message += source.explain_location(quantity_name, selection_name)
            raise exception.NoData(message) from None
    return results


def _explain_missing_data(source, quantity_name, selection):
    """Describe the data missing from *selection*, or None if it cannot be named."""
    try:
        with source.access(quantity_name, selection=selection) as raw_data:
            missing = _missing_datasets(quantity_name, selection, raw_data)
    except UNAVAILABLE_EXCEPTIONS:
        missing = None
    if missing == ([], []):
        return None
    if missing and not missing[0]:
        complete = []  # the source is complete, so other sources do not help
    else:
        complete = _complete_sources(source, quantity_name, exclude=selection)
    return _missing_data_message(quantity_name, selection, missing, complete)


# accessing a source raises one of these when its data is not there or not readable
UNAVAILABLE_EXCEPTIONS = (
    exception.FileAccessError,
    exception.OutdatedVaspVersion,
    exception.NoData,
    exception.ParserError,
    exception._InvalidPoscar,
    FileNotFoundError,
)


def _result_has_data(result) -> bool:
    """Return True if *result* contains any data field that carries data.

    Dataclass instances (DB objects) are considered empty when every field is
    empty. A field is empty when it is None, or when it is a ``has_*`` flag set
    to False (such a flag only signals presence, so False means "not present").
    Empty dicts are also considered empty. Everything else is assumed to have
    data.
    """
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        return any(
            _field_has_data(f.name, getattr(result, f.name))
            for f in dataclasses.fields(result)
        )
    if isinstance(result, dict):
        return bool(result)
    return True


def _field_has_data(name, value) -> bool:
    if value is None:
        return False
    if name.startswith("has_"):
        return bool(value)
    return True


_SUPPRESSED_DB_EXCEPTIONS = (
    exception.Py4VaspError,
    exception.OutdatedVaspVersion,
    exception.NoData,
    exception.FileAccessError,
    AttributeError,
    TypeError,
    ValueError,
    # a source may point to an optional external file (e.g. the structure "poscar"
    # source); its absence simply means that selection has no data for the database
    FileNotFoundError,
)


class SuppressErrorsSourceWrapper:
    def __init__(self, source):
        self._source = source

    class AccessContext:
        def __init__(self, original_context):
            self.original_context = original_context
            self.entered = False

        def __enter__(self):
            try:
                self.raw = self.original_context.__enter__()
                self.entered = True
                return self.raw
            except _SUPPRESSED_DB_EXCEPTIONS:
                return None

        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is not None and issubclass(exc_type, _SUPPRESSED_DB_EXCEPTIONS):
                if self.entered:
                    try:
                        self.original_context.__exit__(exc_type, exc_val, exc_tb)
                    except Exception:
                        # Intentionally ignore teardown errors here: this wrapper suppresses
                        # known database-access exceptions and should not re-raise failures
                        # from the underlying context cleanup.
                        pass
                return True
            if self.entered:
                return self.original_context.__exit__(exc_type, exc_val, exc_tb)
            return False

    def access(self, quantity, selection=None):
        return self.AccessContext(self._source.access(quantity, selection))

    def __getattr__(self, name):
        return getattr(self._source, name)


def merge_to_database(
    source, quantity_name, handler_factory, method, *args, key_name=None, **kwargs
):
    """Collect database results across all of a quantity's sources.

    Database collection is internal and never user-selected, so this enumerates
    every unique (non-alias) source of *quantity_name* from the schema and lets
    :func:`_dispatch` handle them in one pass. Results are remapped from selection
    names to quantity-based keys: the default source maps to just the quantity
    name and every other source to ``quantity_source``. Leading underscores are
    stripped from *quantity_name* so private quantities (``_CONTCAR``,
    ``_stoichiometry``) appear without the underscore prefix.

    A derived quantity accesses the schema and raw data under one name but should
    store its results under another (e.g. ``optics`` derives from
    ``dielectric_function``). Pass *key_name* to override the name used for the
    result keys while still looking up data under *quantity_name*.

    Sources without data are dropped (errors are suppressed via
    :class:`SuppressErrorsSourceWrapper`). A source whose result merely duplicates
    the default result is dropped too, so an in-memory :class:`DataSource` (which
    ignores the selection and yields the same data for every source) collapses to
    a single ``quantity`` entry.

    Parameters
    ----------
    source : Source
        The data source (DataSource, DictSource, etc.).
    quantity_name : str
        Name used to look up data in the source and the schema. Leading
        underscores are stripped for key generation.
    handler_factory : callable(raw) -> Handler
        Called with the raw data object to construct a handler.
    method : unbound method reference
        The Handler method to call.
    *args, **kwargs
        Extra arguments forwarded to the method.

    Returns
    -------
    dict[str, dict[str, result]]
        Nested ``{quantity: {selection: result}}``. The outer key is the
        (underscore-stripped) quantity name; the inner dict is keyed by selection
        with the default source keyed ``"default"``. Empty quantities are omitted.
    """
    wrapped_source = SuppressErrorsSourceWrapper(source)
    base = (key_name or quantity_name).lstrip("_")
    selection = _all_sources_selection(quantity_name.lstrip("_"))
    raw_results = _dispatch(
        wrapped_source,
        quantity_name,
        selection,
        handler_factory,
        method,
        *args,
        **kwargs,
    )
    selections = {
        sel: result for sel, result in raw_results.items() if _result_has_data(result)
    }
    selections = _drop_duplicates_of_default(selections)
    return {base: selections} if selections else {}


def _all_sources_selection(quantity_name):
    """Return a selection string covering every unique source of *quantity_name*.

    Returns None when the quantity is unknown to the schema, so :func:`_dispatch`
    falls back to the default source only.
    """
    try:
        sources = schema_unique_selections(quantity_name)
    except exception.FileAccessError:
        return None
    return ", ".join(str(source_name) for source_name in sources)


def _drop_duplicates_of_default(selections):
    """Drop non-default selections whose result equals the ``default`` result."""
    if "default" not in selections:
        return selections
    default_result = selections["default"]
    return {
        sel: result
        for sel, result in selections.items()
        if sel == "default" or result != default_result
    }


def _substitute_remaining_selection(args, original_selection, remaining_selection):
    """Replace args[0] with remaining_selection when it equals the original dispatch selection.

    .. deprecated::
        This function is no longer used internally. The dispatch system now
        automatically forwards remaining_selection to handler methods that accept
        a ``selection`` parameter. Kept for backward compatibility.
    """
    if not args or args[0] != original_selection:
        return args
    return (remaining_selection,) + args[1:]


def merge_default(
    source, quantity_name, selection, handler_factory, method, *args, **kwargs
):
    """Dispatch and merge results into a single dict.

    If a single selection is provided, the result is returned directly.
    If multiple selections are present, returns a dict keyed by selection name.
    """
    results = _dispatch(
        source, quantity_name, selection, handler_factory, method, *args, **kwargs
    )
    if len(results) == 1:
        return next(iter(results.values()))
    return results


def merge_graphs(
    source, quantity_name, selection, handler_factory, method, *args, **kwargs
):
    """Dispatch and merge Graph results into a single overlay Graph.

    If a single selection is provided, the graph is returned directly.
    If multiple selections, graphs are combined with labels from selection names.
    """
    results = _dispatch(
        source, quantity_name, selection, handler_factory, method, *args, **kwargs
    )
    if len(results) == 1:
        return next(iter(results.values()))
    merged = Graph(series=[])
    for label, graph in results.items():
        merged = merged + graph.label(label)
    return merged


def merge_strings(
    source, quantity_name, selection, handler_factory, method, *args, **kwargs
):
    """Dispatch and merge string results into a single string.

    If a single selection is provided, the string is returned directly.
    If multiple selections, strings are joined with newlines.
    """
    results = _dispatch(
        source, quantity_name, selection, handler_factory, method, *args, **kwargs
    )
    if len(results) == 1:
        return next(iter(results.values()))
    return "\n".join(results.values())


def _availability_quantity_of(instance):
    """The schema quantity an availability check should target.

    Defaults to the instance's own ``_quantity_name``. Derived quantities that
    read another quantity's data (e.g. ``optics`` -> ``dielectric_function``,
    ``neighbor_list`` -> ``structure``) set ``_availability_quantity`` to redirect
    the check to the quantity that actually holds the data.
    """
    return getattr(instance, "_availability_quantity", None) or instance._quantity_name


_ROUTINES_WITH_TOKENS = (
    "read",
    "to_dict",
    "to_graph",
    "to_frame",
    "to_numpy",
    "to_view",
    "to_contour",
    "to_quiver",
    "to_stm",
)


def selections_with_axes(instance, selections, methods=_ROUTINES_WITH_TOKENS):
    """Add the tokens the selection of the routines combines to *selections*.

    Entries already in *selections* are kept as they are; the tokens of every axis that
    *instance* declares for one of *methods* are added under the name of the axis, if
    the calculation contains the data the method needs. Without the data the tokens are
    built from, only *selections* remains.
    """
    axes = {}
    try:
        for method in methods:
            declared = instance._selection_axes(method)
            if declared and instance.is_available(method=method):
                for axis in declared:
                    axes.setdefault(axis["name"], axis)
    except UNAVAILABLE_EXCEPTIONS:
        return selections
    added = form.selections_from_axes(axes.values())
    return {**selections, **{key: added[key] for key in added if key not in selections}}


def _no_selection_axes(self, method):
    """The axes of the selection of *method* besides its source: none by default.

    A quantity overrides this when the selection of some routine also takes tokens,
    e.g. the orbitals a DOS is projected on. The axes are built from the data, so this
    may raise the same errors as reading the data.
    """
    return []


def _warn_about_output(self):
    if isinstance(self._source, TemporarySource):
        # skip this function, the graph mixin, and its public method to reach the user
        self._source.warn_about_removal(stacklevel=5)


def is_available(self, selection=None, method=None):
    """Check whether the data required to use this quantity is available.

    py4vasp inspects the VASP output of the calculation and compares it against the
    schema to report whether the data a given method needs is present. Only the
    existence of the relevant datasets is checked; the (potentially large) arrays
    are not loaded. A file that exists but that py4vasp cannot read, e.g. an incomplete
    POSCAR, counts as not available; read it to learn what is wrong with it. This lets you decide up front whether a call such as
    :meth:`read` or :meth:`plot` will succeed.

    Parameters
    ----------
    selection : str | list[str] | None
        A particular source of the quantity, using the same ``selection`` string
        accepted by :meth:`read`. ``None`` (default) checks the primary source, as
        elsewhere in py4vasp. Pass a list of sources to check several at once.
    method : str | None
        The method you intend to call, e.g. ``"to_view"``. Most quantities report
        the same availability for every method, but some require additional data
        for specific methods and take *method* into account.

    Returns
    -------
    bool | dict[str, bool]
        A single boolean when *selection* is ``None`` or a string. When *selection*
        is a list, a dictionary mapping each requested source to its availability,
        e.g. ``{"default": True, "final": False}``.
    """
    quantity = _availability_quantity_of(self)
    if isinstance(selection, (list, tuple)):
        return {
            source: _availability_of_source(self, quantity, source, method)
            for source in selection
        }
    return _availability_of_source(self, quantity, selection, method)


def _availability_of_source(instance, quantity, selection, method):
    """Open a single access for one source and evaluate its availability."""
    source = _effective_source(quantity, selection)
    try:
        with instance._source.access(quantity, selection=source) as raw_data:
            return instance._is_available(raw_data, selection, method)
    except UNAVAILABLE_EXCEPTIONS:
        return False


def _default_is_available(self, raw_data, selection=None, method=None):
    """Default availability check: verify the mandatory schema data is present.

    This is the fallback :meth:`_is_available` used by every quantity that does
    not need special handling. Quantities whose methods depend on optional data
    (or on the data configuration) override ``_is_available`` -- never the public
    :func:`is_available` -- so the public method keeps a single, uniform signature
    and documentation.
    """
    return is_available_raw(
        _availability_quantity_of(self), raw_data, selection=selection
    )


def is_available_raw(
    quantity_name,
    raw_data,
    *,
    selection=None,
    enforce_optional=(),
    enforce_optional_linked=(),
):
    """Check availability of a quantity's data in an already-accessed raw object.

    Performs no file access; it inspects *raw_data* (obtained from a single prior
    access) against the schema. Mandatory fields -- and the mandatory fields of
    linked quantities -- must be present. Optional fields are ignored unless their
    name is listed explicitly. This is the shared helper that :meth:`_is_available`
    implementations call.

    Parameters
    ----------
    quantity_name : str
        Name used to look up the quantity in the schema.
    raw_data
        The raw data object returned by accessing the quantity.
    selection : str | None
        Which source of the quantity to check. Defaults to the primary source.
    enforce_optional : Sequence[str]
        Names of otherwise-optional fields of *quantity_name* that must also be
        present. Listing the required names explicitly (instead of "all optional
        fields") keeps the check stable as new optional fields are added to the
        schema.
    enforce_optional_linked : Sequence[str]
        Names of otherwise-optional fields of linked quantities that must also be
        present.

    Returns
    -------
    bool
        True if every mandatory field plus every explicitly enforced optional
        field is present.
    """
    spec = _schema_specification(quantity_name, selection)
    if not _data_available(spec, raw_data, enforce_optional, enforce_optional_linked):
        return False
    return not _has_no_instances(raw_data)


def _has_no_instances(raw_data):
    """Whether a quantity made of instances, e.g. the perturbations of an NMR current,
    holds none of them. The file may contain its group without any instance in it."""
    return isinstance(raw_data, mapping.Mapping) and len(raw_data.valid_indices) == 0


def data_available(
    source,
    quantity_name,
    *,
    selection=None,
    enforce_optional=(),
    enforce_optional_linked=(),
):
    """Open a single access to *source* and check availability via is_available_raw.

    Convenience wrapper used mainly for testing and by callers that hold a source
    rather than a dispatcher. Errors accessing the data are treated as "not
    available". See :func:`is_available_raw` for the meaning of the parameters.
    """
    try:
        with source.access(
            quantity_name, selection=_effective_source(quantity_name, selection)
        ) as raw_data:
            return is_available_raw(
                quantity_name,
                raw_data,
                selection=selection,
                enforce_optional=enforce_optional,
                enforce_optional_linked=enforce_optional_linked,
            )
    except UNAVAILABLE_EXCEPTIONS:
        return False


def _complete_sources(source, quantity_name, exclude):
    """List the sources of *quantity_name* whose required data is all present.

    Aliases are skipped, and so is the source *exclude* (None excludes the default
    source). A source that cannot be opened counts as incomplete.
    """
    try:
        names = schema_unique_selections(quantity_name.lstrip("_"))
    except exception.FileAccessError:
        return []
    excluded = (exclude or DEFAULT_SELECTION).lower()
    complete = []
    for name in map(str, names):
        if name.lower() == excluded:
            continue
        if _schema_specification(quantity_name, name) is None:
            continue  # built by a data factory, so nothing proves it complete
        with contextlib.suppress(FileNotFoundError):
            if data_available(source, quantity_name, selection=name):
                complete.append(name)
    return complete


_MAX_LISTED_DATASETS = 5


def _missing_data_message(quantity_name, selection, missing, complete):
    """Explain which data of a source is missing and where the user finds it instead.

    Parameters
    ----------
    quantity_name : str
        The quantity whose data is missing.
    selection : str | None
        The source that was accessed; None is the default source.
    missing : tuple[list[str], list[str]] | None
        The missing required and optional datasets as returned by
        :func:`_missing_datasets`, or None if they cannot be determined.
    complete : list[str]
        The other sources of the quantity that contain all required data.
    """
    quantity = quantity_name.lstrip("_")
    source = _effective_source(quantity_name, selection) or DEFAULT_SELECTION
    if missing and not missing[0] and missing[1]:
        return (
            f"The source '{source}' of '{quantity}' contains all required data, but "
            "this method also needs optional data that is missing. The optional "
            f"{_format_datasets(missing[1])} absent from the VASP output; please make "
            "sure that the INCAR tags of the calculation produce the one you need."
        )
    message = f"'{quantity}' has no data for the source '{source}' in this calculation"
    if missing and missing[0]:
        datasets = _format_datasets(missing[0])
        message += f": the required {datasets} missing from the VASP output"
    message += ". "
    if complete:
        message += _point_to_complete_sources(complete)
    else:
        message += (
            f"No source of '{quantity}' contains the required data. Please make sure "
            "that the INCAR tags of the calculation produce this data, that VASP "
            "finished, and that it did not exit with an error."
        )
    return message


def _format_datasets(datasets):
    "Name the datasets including noun and verb, e.g. 'dataset x is'."
    listed = ", ".join(datasets[:_MAX_LISTED_DATASETS])
    remaining = len(datasets) - _MAX_LISTED_DATASETS
    if remaining > 0:
        listed += f" and {remaining} more"
    return f"dataset {listed} is" if len(datasets) == 1 else f"datasets {listed} are"


def _point_to_complete_sources(complete):
    names = ", ".join(f"'{name}'" for name in complete)
    if len(complete) == 1:
        intro = f"The source {names} contains all required data; select it"
    else:
        intro = f"The sources {names} contain all required data; select one of them"
    return f'{intro} by passing it as the selection, e.g. selection="{complete[0]}".'


def _effective_source(quantity_name, selection):
    """Resolve the schema source name to use for an availability check.

    Quantities are normally stored under the ``"default"`` source, but some define
    a single differently-named source (e.g. ``current_density`` -> ``"nmr"``). When
    no explicit selection is given and there is no ``"default"`` source, fall back
    to that sole source so the check targets the real data. Returns ``None`` when
    the default source should be used (or when the choice is ambiguous).
    """
    if selection is not None:
        return selection
    sources = _schema.sources.get(quantity_name.lstrip("_"))
    if not sources or DEFAULT_SELECTION in sources:
        return None
    unique = [name for name, source in sources.items() if source.alias_for is None]
    return unique[0] if len(unique) == 1 else None


def _schema_specification(quantity_name, selection):
    sources = _schema.sources.get(quantity_name.lstrip("_"))
    if not sources:
        return None
    source = sources.get(
        _effective_source(quantity_name, selection) or DEFAULT_SELECTION
    )
    return source.data if source is not None else None


def _data_available(
    spec, raw_data, enforce_optional, enforce_optional_linked, seen=None
):
    seen = seen or set()
    if spec is None:
        # Sources built by a data_factory have no introspectable schema; treat
        # the resolved data as available whenever it is present.
        return raw_data is not None and not check.is_none(raw_data)
    for field in dataclasses.fields(spec):
        specification = getattr(spec, field.name)
        if check.is_none(specification):
            continue  # the schema does not list this field
        if _field_is_optional(field) and field.name not in enforce_optional:
            continue
        value = getattr(raw_data, field.name)
        if isinstance(specification, Link):
            if not _linked_data_available(
                specification, value, enforce_optional_linked, seen
            ):
                return False
        elif check.is_none(value):
            return False
    return True


def _linked_data_available(link, value, enforce_optional_linked, seen):
    if check.is_none(value):
        return False
    key = (link.quantity, link.source)
    if key in seen:
        return True
    nested_spec = _schema_specification(link.quantity, link.source)
    return _data_available(
        nested_spec,
        value,
        enforce_optional_linked,
        enforce_optional_linked,
        seen | {key},
    )


def _missing_datasets(quantity_name, selection, raw_data):
    """List the HDF5 datasets of one source that are absent from *raw_data*.

    The paths are reconstructed from the schema, so this is a best effort: datasets
    whose path depends on an index cannot be named. Optional ones are skipped; a missing
    required one makes the whole list unreliable, so None is returned. Datasets of
    linked quantities are included; when a whole link is absent, all its datasets are
    listed.

    Returns
    -------
    tuple[list[str], list[str]] | None
        The missing required and the missing optional datasets, or None when they
        cannot be determined, e.g. because the source is built by a data factory and so
        has no datasets in the schema.
    """
    spec = _schema_specification(quantity_name, selection)
    if spec is None:
        return None
    required, optional, unnamed_required = [], [], []
    missing = (required, optional, unnamed_required)
    _collect_missing(spec, raw_data, False, missing, set())
    return None if unnamed_required else (required, optional)


def _collect_missing(spec, raw_data, optional, missing, seen):
    for field in dataclasses.fields(spec):
        specification = getattr(spec, field.name)
        if check.is_none(specification):
            continue
        field_optional = optional or _field_is_optional(field)
        value = None if raw_data is None else getattr(raw_data, field.name)
        if isinstance(specification, Link):
            _collect_missing_linked(specification, value, field_optional, missing, seen)
        elif check.is_none(value):
            dataset = _dataset_name(specification)
            if "{" in dataset:
                if not field_optional:
                    missing[2].append(dataset)
            elif dataset not in missing[field_optional]:
                missing[field_optional].append(dataset)


def _dataset_name(specification):
    "The path of a field; a Fallback is named after where current VASP writes it."
    if isinstance(specification, Fallback):
        return specification.datasets[0]
    return getattr(specification, "dataset", specification)


def _collect_missing_linked(link, value, optional, missing, seen):
    key = (link.quantity, link.source)
    nested_spec = _schema_specification(link.quantity, link.source)
    if key in seen or nested_spec is None:
        return
    nested_value = None if check.is_none(value) else value
    _collect_missing(nested_spec, nested_value, optional, missing, seen | {key})


def _field_is_optional(field):
    return (
        field.default is not dataclasses.MISSING
        or field.default_factory is not dataclasses.MISSING
    )


def slice_steps(data, steps, default_ndim):
    """Slice the step dimension from data.

    The data is indexed, never converted as a whole, so that reading one step of a
    history stored in a file does not read all the other ones.

    Parameters
    ----------
    data : array-like
        Array that may have a leading step dimension.
    steps : int | slice | None
        None → last step, int → single step, slice → range.
    default_ndim : int
        The expected number of dimensions without a step axis.
        If data.ndim <= default_ndim, the data has no step dimension
        and is returned unchanged.

    Returns
    -------
    array-like
        The selected step(s), or the data itself if it has no step dimension.
    """
    if np.ndim(data) <= default_ndim:
        return data
    if steps is None:
        return data[-1]
    try:
        return data[steps]
    except (IndexError, TypeError) as error:
        message = (
            f"Error accessing step {steps!r}, the data contains {len(data)} steps. "
            "Please check that it is a valid integer or slice."
        )
        raise exception.IncorrectUsage(message) from error


def count_steps(data, default_ndim):
    """How many steps *data* holds, as :func:`slice_steps` sees it.

    Parameters
    ----------
    data : array-like
        Array that may have a leading step dimension.
    default_ndim : int
        The expected number of dimensions without a step axis.

    Returns
    -------
    int
        The length of the step dimension, or 1 if the data has none.
    """
    return len(data) if np.ndim(data) > default_ndim else 1


def count_steps_of_source(instance, source=None):
    """How many steps a source of a quantity holds regardless of the selected ones.

    Parameters
    ----------
    instance : quantity
        Any of the quantities of a calculation.
    source : str | None
        The source of the quantity, ``None`` is the default one.

    Returns
    -------
    int | None
        The number of steps or None if the quantity does not count them.
    """
    if hasattr(instance, "_number_steps"):
        return instance._number_steps(source)
    if hasattr(instance, "number_steps"):
        return int(instance[:].number_steps(source))
    return None


def check_single_step(steps):
    """Return the step as int; only a single step can be selected from a history.

    Quantities that present one step of a history at a time use this to reject a
    slice, because they have no way to show more than one step at once.

    Parameters
    ----------
    steps : int
        The step the user selected with the [] operator.

    Returns
    -------
    int
        The same step, so that it can be passed on to :func:`slice_steps`.

    Raises
    ------
    IncorrectUsage
        If the step is anything but a single integer.
    """
    if isinstance(steps, (int, np.integer)) and not isinstance(steps, bool):
        return int(steps)
    message = f"Select a single step with an integer, {steps!r} is not supported."
    raise exception.IncorrectUsage(message)


def make_group(name, source, quantities):
    """Create the group of the given name, whose help() describes its quantities.

    Python reads the text for help() from the class and not from the object, so every
    group needs a class of its own.
    """
    documentation = _describe_group(name, quantities)

    def reduce(self):
        # pickle cannot find a class that is created here, so it repeats the call
        return make_group, (name, self._source, self._quantities)

    attributes = {"__doc__": documentation, "__reduce__": reduce}
    return type(name, (Group,), attributes)(source, quantities)


def _describe_group(name, quantities):
    lines = [f"The quantities in the group {name}.", ""]
    for member, cls in sorted(quantities.items()):
        lines.append(f"calculation.{name}.{member}")
        lines.append(f"    {_first_sentence(cls.__doc__)}")
    lines.extend(["", "Use help on one of these quantities to learn what it provides."])
    return "\n".join(lines)


def _first_sentence(docstring):
    paragraph, *_ = (docstring or "").strip().split("\n\n")
    sentence, separator, _ = " ".join(paragraph.split()).partition(". ")
    return sentence + separator.strip()


class Group:
    # Thin namespace for nested quantities (e.g. phonon.dos, phonon.band). On attribute
    # access, instantiates the dispatcher class with the source. This is a comment because
    # make_group provides the documentation for the user.

    def __init__(self, source, quantities):
        self._source = source
        self._quantities = quantities

    def __dir__(self):
        # the quantities are resolved in __getattr__, so Tab completion only finds
        # them if they are named here
        return sorted(self._quantities)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            cls = self._quantities[name]
        except KeyError:
            raise AttributeError(
                f"'{type(self).__name__}' has no quantity '{name}'"
            ) from None
        return cls(source=self._source, quantity_name=cls._quantity_name)
