# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import h5py
import numpy as np

from py4vasp import exception
from py4vasp._raw import data
from py4vasp._util import convert, parse


def select_group(h5f, name):
    """Return the group of the file that contains the output of VASP. Without a name
    this is the file itself, because VASP writes to the root of the file."""
    if name is None:
        return h5f
    group = h5f.get(name)  # None if the group is a link to a file that does not exist
    if not isinstance(group, h5py.Group):
        message = (
            f"The file {h5f.filename} does not contain a group '{name}'. Please check "
            "the spelling and, if the group is a link to another file, that this file "
            "exists."
        )
        raise exception.FileAccessError(message)
    return group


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
    with h5py.File(filename, "r") as h5f:
        root = select_group(h5f, group)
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
    with h5py.File(filename, "r") as h5f:
        root = select_group(h5f, group)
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
