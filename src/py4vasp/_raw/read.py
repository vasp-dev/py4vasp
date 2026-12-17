# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import contextlib
import re
import warnings

import h5py
import numpy as np

from py4vasp import exception
from py4vasp._raw import data
from py4vasp._util import convert, parse


def open_file(filename):
    """Open the HDF5 file for reading and explain the problem if that is impossible."""
    try:
        return h5py.File(filename, "r")
    except FileNotFoundError:
        message = f"{filename} could not be opened. Please make sure the file exists."
        raise exception.FileAccessError(message) from None
    except OSError:
        message = (
            f"Error when reading from {filename}. Please check whether the file "
            "format is correct and you have the permissions to read it."
        )
        raise exception.FileAccessError(message)


@contextlib.contextmanager
def open_calculation(filename, group=None):
    """Open the file and provide the part of it that contains the output of VASP. This is
    the file itself, where VASP writes it, unless the name of a group is given."""
    with open_file(filename) as h5f:
        if group is None:
            yield h5f
            return
        selected = _select_group(h5f, group)
        # the group may link to another file, which is not closed along with the first
        with selected.file:
            yield selected


def _select_group(h5f, name):
    group = _get_item(h5f, name)
    if isinstance(group, h5py.Group):
        return group
    link = None if group is not None else h5f.get(name, getlink=True)
    target = getattr(link, "filename", None) or getattr(link, "path", None)
    if target is None:
        message = f"The file {h5f.filename} does not contain a group '{name}'."
    else:
        message = (
            f"The group '{name}' of the file {h5f.filename} is a link to {target}, which "
            "could not be opened. Please make sure that it exists, is complete, and that "
            "you have the permissions to read it."
        )
    raise exception.FileAccessError(message)


def _get_item(group, name):
    "Return None if the item does not exist or is a link that cannot be followed."
    try:
        return group.get(name)
    except (RuntimeError, OSError, ValueError):
        # a link to itself is a RuntimeError, an impossible name a ValueError
        return None


def find_calculations(h5f):
    """Return the names of all groups of the file that contain the output of VASP.

    The groups may be nested, then the name contains the full path to the group. The
    search does not continue inside of a calculation. A link that cannot be followed is
    included, because it presumably pointed to a calculation and leaving it out would
    hide that data is missing."""
    names = _find_calculations(h5f, ancestors=[h5f])
    return sorted(names, key=_sort_numbers_by_value)


def is_calculation(group):
    "VASP writes its version to every file, so this identifies a calculation."
    from py4vasp._raw.definition import schema  # definition imports this module

    return isinstance(group, h5py.Group) and schema.version.major in group


def contains_calculation(h5f, name):
    """Is this one of the names :func:`find_calculations` returns? Looking up the name is
    faster than the search but does not recognize links that cannot be followed."""
    group = h5f
    for part in name.split("/"):
        is_inside_calculation = group is not h5f and is_calculation(group)
        # HDF5 ignores empty parts and dots, so they would be other names for a group
        if part in ("", ".") or is_inside_calculation:
            return False
        group = _get_item(group, part)
        if not isinstance(group, h5py.Group):
            return False
    return is_calculation(group)


def contains_only_batch(filename):
    "Are there calculations in the groups of the file but none in the file itself?"
    try:
        with open_file(filename) as h5f:
            return not is_calculation(h5f) and any(_find_calculations(h5f, [h5f]))
    except exception.FileAccessError:
        return False


def _find_calculations(group, ancestors):
    for name in group:
        if isinstance(name, bytes):
            message = (
                f"The name {name} in {group.file.filename} is not valid UTF-8, so py4vasp "
                "ignores it. Please rename it to access the data."
            )
            warnings.warn(message, UserWarning)
            continue
        item = _get_item(group, name)
        if item is None or is_calculation(item):
            yield name
        elif isinstance(item, h5py.Group) and item not in ancestors:
            # a link to one of the ancestors would lead to an infinite recursion
            for nested in _find_calculations(item, [*ancestors, item]):
                yield f"{name}/{nested}"


def _sort_numbers_by_value(name):
    "Sort run_2 before run_10."
    parts = re.split(r"([0-9]+)", name)
    return [int(part) if part.isdecimal() else part for part in parts], name


def structure(filename):
    contcar = CONTCAR(filename)
    return contcar.structure


def CONTCAR(filename):
    with open(filename, "r") as file:
        return parse.POSCAR(file.read())


def incar_file(filename):
    """Read an INCAR text file; VASP did not read it yet, so there are no typed tags.
    VASP reads the file as bytes, so characters that are not UTF-8, e.g., in a comment,
    are replaced instead of failing."""
    with open(filename, "r", encoding="utf-8", errors="replace", newline="") as file:
        return data.INCAR(content=file.read())


def incar(filename, group=None):
    """Read the INCAR VASP stored in the file: the content as the user wrote it and the
    group of the tags VASP read with their types. The data is read eagerly so that the
    file can be closed before returning. The content is None if VASP did not store it,
    e.g., in older versions, and the tags are empty if VASP did not store them."""
    with open_calculation(filename, group) as root:
        content = root.get("original/incar/content")
        content = None if content is None else _decode(content[()])
        tags = root.get("input/incar")
        tags = {} if tags is None else _read_incar_group(tags)
    return data.INCAR(content=content, tags=tags)


def _decode(text):
    "VASP stores the bytes of the file; characters that are not UTF-8 are replaced."
    return text.decode(errors="replace") if isinstance(text, bytes) else text


def _read_incar_group(group):
    return {
        key: (
            _read_incar_group(item)
            if isinstance(item, h5py.Group)
            else _read_setup_value(item)
        )
        for key, item in group.items()
    }


def run_info_extension(filename, group=None):
    """Read every section of the /setup and /metadata groups VASP wrote into the file.

    The sections of /setup keep their name, the ones of /metadata get the prefix
    "metadata/", e.g. "metadata/build". Subgroups of a section are flattened into
    keys like "functional_1/NAME". The data is read eagerly so that the file can be
    closed before returning. Because access does not check the version of
    data_factory sources, this function raises an OutdatedVaspVersion error itself
    for files older than the version the schema requires for run_info_extension."""
    from py4vasp._raw.definition import DEFAULT_SOURCE, schema  # imports this module

    required = schema.sources["run_info_extension"][DEFAULT_SOURCE].required
    with open_calculation(filename, group) as root:
        _check_version(root, required, filename)
        sections = {
            **_read_sections(root, "setup", prefix=""),
            **_read_sections(root, "metadata", prefix="metadata/"),
        }
    return data.RunInfoExtension(sections=sections)


def _read_sections(h5f, group_name, prefix):
    group = h5f.get(group_name, {})
    return {
        prefix + name: _read_setup_section(subgroup)
        for name, subgroup in group.items()
        if isinstance(subgroup, h5py.Group)
    }


def _check_version(h5f, required, filename):
    from py4vasp._raw.definition import schema  # definition imports this module

    try:
        version = data.Version(
            major=h5f[schema.version.major][()],
            minor=h5f[schema.version.minor][()],
            patch=h5f[schema.version.patch][()],
        )
    except KeyError:
        message = f"The settings in /setup are not available because {filename} does not specify a VASP version. They require at least {required}."
        raise exception.OutdatedVaspVersion(message) from None
    if version < required:
        message = f"The settings in /setup are not available in VASP {version}. They require at least {required}."
        raise exception.OutdatedVaspVersion(message)


def _read_setup_section(group):
    section = data.SetupSection()
    group.visititems(lambda key, item: _add_to_section(section, key, item))
    return section


def _add_to_section(section, key, item):
    if not isinstance(item, h5py.Dataset):
        return
    section.values[key] = _read_setup_value(item)
    if "units" in item.attrs:
        section.units[key] = convert.fortran_text_to_string(item.attrs["units"])
    if "description" in item.attrs:
        section.descriptions[key] = convert.fortran_text_to_string(
            item.attrs["description"]
        )


def _read_setup_value(dataset):
    value = dataset[()]
    if _is_logical(dataset):
        value = np.asarray(value).astype(np.bool_)
        return value if value.ndim > 0 else value.item()
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "OS":
            strings = [
                convert.fortran_text_to_string(element) for element in value.flat
            ]
            return np.array(strings).reshape(value.shape)
        return value
    if isinstance(value, bytes):
        return convert.fortran_text_to_string(value)
    return value.item() if isinstance(value, np.generic) else value


def _is_logical(dataset):
    "VASP stores logicals as integers 0/1 and marks them with the attribute dtype."
    dtype = dataset.attrs.get("dtype")
    return dtype is not None and convert.fortran_text_to_string(dtype) == "bool"
