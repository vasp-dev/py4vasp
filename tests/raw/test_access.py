# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import pathlib
from dataclasses import fields
from unittest.mock import MagicMock, call, patch

import h5py
import numpy as np
import pytest
from util import VERSION, WithLength, write_setup_file

import py4vasp.raw as raw
from py4vasp import exception
from py4vasp._raw.definition import DEFAULT_FILE
from py4vasp._raw.mapping import Mapping
from py4vasp._raw.schema import Length, Schema
from py4vasp._util import check


@pytest.fixture
def mock_access(complex_schema):
    schema, sources = complex_schema
    with patch("h5py.File") as mock_file:
        h5f = mock_file.return_value.__enter__.return_value
        h5f.get.side_effect = mock_read_result
        h5f.__getitem__.side_effect = lambda _: mock_version_dataset(999)
        with patch("py4vasp._raw.access.schema", schema):
            yield mock_file, sources


@pytest.fixture
def mock_schema(complex_schema):
    schema, sources = complex_schema
    with patch("py4vasp._raw.access.schema", schema):
        yield sources


_mock_results = {}
EXAMPLE_ARRAY = np.zeros(4)
EXAMPLE_SCALAR = np.array(3)
EXAMPLE_INDICES = np.array((b"one", b"two", b"three"))


def mock_read_result(key):
    if key not in _mock_results:
        mock = MagicMock()
        if "foo" in key:
            mock.ndim = 0
            mock.__array__ = MagicMock(return_value=EXAMPLE_SCALAR)
        elif "list" in key:
            mock = EXAMPLE_INDICES
        else:
            mock.__array__ = MagicMock(return_value=EXAMPLE_ARRAY)
        _mock_results[key] = mock
    return _mock_results[key]


def check_data(actual, key):
    mock = mock_read_result(key)
    if mock.ndim == 0:
        mock.__array__.assert_called_once()
        assert actual == EXAMPLE_SCALAR
    else:
        assert isinstance(actual, raw.VaspData)
        assert actual[:] == mock.__getitem__.return_value


def test_access_quantity(mock_access):
    quantity = "optional_argument"
    mock_file, sources = mock_access
    source = sources[quantity]["default"]
    with raw.access(quantity) as opt_arg:
        check_single_file_access(mock_file, DEFAULT_FILE, source)
        check_data(opt_arg.mandatory, source.data.mandatory)
        check_data(opt_arg.optional, source.data.optional)


def test_access_other_file(mock_access):
    quantity = "simple"
    mock_file, sources = mock_access
    source = sources[quantity]["default"]
    with raw.access(quantity) as simple:
        check_single_file_access(mock_file, source.file, source)
        check_data(simple.foo, source.data.foo)
        check_data(simple.bar, source.data.bar)


def test_access_optional_argument(mock_access):
    quantity = "optional_argument"
    mock_file, sources = mock_access
    source = sources[quantity]["mandatory"]
    with raw.access(quantity, selection="mandatory") as opt_arg:
        check_single_file_access(mock_file, DEFAULT_FILE, source)
        check_data(opt_arg.mandatory, source.data.mandatory)
        assert opt_arg.optional.is_none()


def test_access_with_link(mock_access):
    reference, file_calls, get_calls = linked_quantity_reference(mock_access)
    quantity = "with_link"
    mock_file, sources = mock_access
    source = sources[quantity]["default"]
    with raw.access(quantity) as with_link:
        file_calls += [call(pathlib.Path(DEFAULT_FILE), "r")]
        get_calls += list(expected_calls(source))
        check_file_access(mock_file, file_calls, get_calls)
        check_data(with_link.baz, source.data.baz)
        assert with_link.simple.foo == reference.foo
        assert with_link.simple.bar[:] == reference.bar[:]


@pytest.mark.parametrize("selection", (None, "my_list"))
def test_access_mapping(mock_access, selection):
    if selection is None:
        expected_indices = range(EXAMPLE_SCALAR)
    else:
        expected_indices = tuple(index.decode() for index in EXAMPLE_INDICES)
    quantity = "mapping"
    mock_file, sources = mock_access
    source = sources[quantity][selection or "default"]
    with raw.access(quantity, selection=selection) as mapping:
        assert len(mapping.valid_indices) == len(mapping)
        assert all(np.atleast_1d(mapping.valid_indices == expected_indices))
        check_single_file_access(mock_file, DEFAULT_FILE, source)
        for index, element in mapping.items():
            assert len(element) == 1
            assert element.valid_indices == [index]
            check_data(element.common, source.data.common)
            if selection is None:
                index = str(index + 1)  # convert Python to Fortran index
            variable = source.data.variable.format(index)
            check_data(element.variable, variable)


def linked_quantity_reference(mock_access, file=None):
    quantity = "simple"
    mock_file, _ = mock_access
    with raw.access(quantity, file=file) as simple:
        h5f = mock_file.return_value.__enter__.return_value
        result = simple, mock_file.call_args_list, h5f.get.call_args_list
    mock_file.reset_mock()
    return result


def test_access_open_once(mock_access):
    mock_file, _ = mock_access
    with raw.access("complex", selection="mandatory") as complex:
        # open two different files
        assert mock_file.call_count == 2


def test_access_from_path(mock_access):
    quantity = "optional_argument"
    path = "pathname"
    mock_file, sources = mock_access
    source = sources[quantity]["default"]
    with raw.access(quantity, path=path) as opt_arg:
        check_single_file_access(mock_file, f"{path}/{DEFAULT_FILE}", source)
        check_data(opt_arg.mandatory, source.data.mandatory)
        check_data(opt_arg.optional, source.data.optional)


def test_access_from_file(mock_access):
    file = "filename"
    reference, file_calls, get_calls = linked_quantity_reference(mock_access, file=file)
    quantity = "with_link"
    mock_file, sources = mock_access
    source = sources[quantity]["default"]
    with raw.access(quantity, file=file) as with_link:
        get_calls += list(expected_calls(source))
        check_file_access(mock_file, file_calls, get_calls)
        check_data(with_link.baz, source.data.baz)
        assert with_link.simple.foo == reference.foo
        assert with_link.simple.bar[:] == reference.bar[:]


@pytest.fixture
def file_with_groups(tmp_path):
    """A file with two calculations next to a third one in the root of the file."""
    from py4vasp import _demo
    from py4vasp._raw.write import write

    filename = tmp_path / "batch.h5"
    structures = {
        "/": _demo.structure.Fe3O4(),
        "run_1": _demo.structure.Sr2TiO4(),
        "nested/run 2, T=300K": _demo.structure.Ca3AsBr3(),
    }
    with h5py.File(filename, "w") as h5f:
        for name, structure in structures.items():
            group = h5f.require_group(name)
            write(group, raw.Version(99, 99, 99))
            write(group, structure)
        h5f["not_a_group"] = 1
        h5f["broken_link"] = h5py.ExternalLink("missing.h5", "/")
    return filename, structures


@pytest.mark.parametrize("group", ["run_1", "nested/run 2, T=300K"])
def test_access_group(file_with_groups, group, Assert):
    filename, structures = file_with_groups
    expected = structures[group]
    with raw.access("structure", file=filename, group=group) as structure:
        Assert.allclose(structure.positions, expected.positions)
        # stoichiometry and cell are links, so they must stay in the same group
        Assert.allclose(structure.cell.lattice_vectors, expected.cell.lattice_vectors)
        Assert.allclose(
            structure.stoichiometry.number_ion_types,
            expected.stoichiometry.number_ion_types,
        )


def test_access_group_opens_file_once(file_with_groups):
    filename, _ = file_with_groups
    with patch("h5py.File", wraps=h5py.File) as mock_file:
        with raw.access("structure", file=filename, group="run_1"):
            mock_file.assert_called_once_with(filename, "r")


@pytest.mark.parametrize("group", ["missing", "not_a_group", "broken_link"])
def test_access_missing_group(file_with_groups, group):
    filename, _ = file_with_groups
    with pytest.raises(exception.FileAccessError, match=group):
        with raw.access("structure", file=filename, group=group):
            pass


@pytest.fixture
def linked_file(tmp_path):
    "The group of the file links to the output of a calculation in another file."
    from py4vasp import _demo
    from py4vasp._raw.write import write

    with h5py.File(tmp_path / "vaspout.h5", "w") as h5f:
        write(h5f, _demo.structure.Sr2TiO4())
        _demo.incar.write_to_h5(h5f)
    with h5py.File(tmp_path / "batch.h5", "w") as h5f:
        h5f["run_1"] = h5py.ExternalLink("vaspout.h5", "/")
    return tmp_path / "batch.h5"


@pytest.mark.parametrize("quantity", ["structure", "incar"])
def test_access_closes_linked_file(linked_file, quantity):
    # an interactive session keeps the last error including all the local variables
    with pytest.raises(ZeroDivisionError) as error:
        with raw.access(quantity, file=linked_file, group="run_1") as data:
            1 / 0
    # h5py refuses to open a file for writing that is still open for reading
    with h5py.File(linked_file.parent / "vaspout.h5", "a") as h5f:
        assert "input" in h5f
    if quantity == "structure":
        assert not data.positions.data  # a closed dataset is False


def test_nested_access_keeps_linked_file_open(linked_file):
    with raw.access("structure", file=linked_file, group="run_1") as outer:
        expected = outer.positions[:]
        with raw.access("structure", file=linked_file, group="run_1"):
            pass
        assert np.all(outer.positions[:] == expected)


def test_access_broken_group_names_the_target(tmp_path):
    (tmp_path / "corrupt.h5").write_text("not an HDF5 file")
    with h5py.File(tmp_path / "batch.h5", "w") as h5f:
        h5f["run_1"] = h5py.ExternalLink("corrupt.h5", "/")
        h5f["loop"] = h5py.SoftLink("/loop")
    for group, target in {"run_1": "corrupt.h5", "loop": "/loop"}.items():
        with pytest.raises(exception.FileAccessError, match=f"link.*{target}"):
            with raw.access("structure", file=tmp_path / "batch.h5", group=group):
                pass


def test_access_group_without_version_names_the_file(tmp_path):
    filename = tmp_path / "batch.h5"
    with h5py.File(filename, "w") as h5f:
        h5f.create_group("run_1")
    with pytest.raises(exception.OutdatedVaspVersion, match="batch.h5"):
        with raw.access("bandgap", file=filename, group="run_1"):
            pass


@pytest.fixture
def file_with_settings(tmp_path):
    """Two calculations in groups next to a third one in the root of the file."""
    filename = tmp_path / "batch.h5"
    with h5py.File(filename, "w") as h5f:
        for name, encut in {"/": 100.0, "run_1": 200.0, "run_2": 300.0}.items():
            group = h5f.require_group(name)
            for key, number in zip(("major", "minor", "patch"), (6, 7, 0)):
                group[f"version/{key}"] = number
            group["original/incar/content"] = f"ENCUT = {encut}".encode()
            group["input/incar/ENCUT"] = encut
            group["setup/plane_waves/ENCUT"] = encut
    return filename


@pytest.mark.parametrize("group, encut", [("run_1", 200.0), ("run_2", 300.0)])
def test_access_group_with_data_factory(file_with_settings, group, encut):
    with raw.access("incar", file=file_with_settings, group=group) as incar:
        assert incar.content == f"ENCUT = {encut}"
        assert incar.tags == {"ENCUT": encut}
    with raw.access("run_info", file=file_with_settings, group=group) as run_info:
        sections = run_info.extension.sections
        assert sections["plane_waves"].values == {"ENCUT": encut}


@pytest.mark.parametrize("quantity", ["incar", "run_info_extension"])
def test_access_missing_group_with_data_factory(file_with_settings, quantity):
    with pytest.raises(exception.FileAccessError, match="missing"):
        with raw.access(quantity, file=file_with_settings, group="missing"):
            pass


@pytest.mark.parametrize(
    "quantity, selection, text_file",
    [("incar", "file", "INCAR"), ("structure", "poscar", "POSCAR")],
)
def test_access_text_file_in_group(file_with_settings, quantity, selection, text_file):
    # the group holds the data of the HDF5 file only, so there is no text file to read
    with pytest.raises(exception.FileAccessError, match=text_file):
        with raw.access(
            quantity, selection=selection, file=file_with_settings, group="run_1"
        ):
            pass


def test_required_version(mock_access):
    mock_file, sources = mock_access
    mock_get_version = initialize_version_mock(mock_file)
    with raw.access("simple"):
        mock_get_version.assert_not_called()
    with pytest.raises(exception.OutdatedVaspVersion):
        with raw.access("with_link"):
            pass
    assert mock_get_version.call_count == 3
    expected_calls = call(VERSION.major), call(VERSION.minor), call(VERSION.patch)
    mock_get_version.assert_has_calls(expected_calls, any_order=True)


def test_optional_type_become_none_instead_of_raising_error(mock_access):
    mock_file, sources = mock_access
    mock_get_version = initialize_version_mock(mock_file)
    with raw.access("with_optional_link") as with_optional:
        assert with_optional.simple.is_none()
    assert mock_get_version.call_count == 3


def test_missing_version_treated_as_outdated(mock_access):
    # A file without version datasets cannot satisfy a version requirement, so a
    # version-gated quantity must raise OutdatedVaspVersion (which optional links
    # then turn into the none sentinel) rather than leaking a raw KeyError.
    mock_file, sources = mock_access
    h5f = mock_file.return_value.__enter__.return_value

    def raise_key_error(key):
        raise KeyError(key)

    h5f.__getitem__.side_effect = raise_key_error
    with pytest.raises(exception.OutdatedVaspVersion):
        with raw.access("with_link"):
            pass


def initialize_version_mock(mock_file):
    mock_get_version = mock_file.return_value.__enter__.return_value.__getitem__
    version = {
        VERSION.major: mock_version_dataset(1),
        VERSION.minor: mock_version_dataset(0),
        VERSION.patch: mock_version_dataset(2),
    }
    mock_get_version.side_effect = lambda key: version[key]
    return mock_get_version


def mock_version_dataset(number):
    mock = MagicMock()
    mock.__getitem__.side_effect = lambda _: number
    return mock


def test_access_none(mock_access):
    mock_file, _ = mock_access
    mock_get = mock_file.return_value.__enter__.return_value.get
    mock_get.side_effect = lambda _: None
    with raw.access("simple") as simple:
        assert simple.foo.is_none()
        assert simple.bar.is_none()


def test_access_bytes(mock_access):
    quantity = "simple"
    mock_file, sources = mock_access
    mock_get = mock_file.return_value.__enter__.return_value.get
    mock_get.side_effect = lambda key: np.array(key.encode())
    source = sources[quantity]["default"]
    with raw.access(quantity) as simple:
        assert simple == source.data


def test_access_length(mock_access):
    quantity = "with_length"
    num_data = 11
    mock_file, sources = mock_access
    mock_get = mock_file.return_value.__enter__.return_value.get
    source = sources[quantity]["default"]
    mock_data = mock_read_result(source.data.num_data.dataset)
    mock_data.__len__.side_effect = (num_data,)
    with raw.access(quantity) as with_length:
        mock_get.assert_called_once_with(source.data.num_data.dataset)
        mock_data.__len__.assert_called_once_with()
        assert with_length.num_data == num_data
    mock_get.side_effect = (None,)
    with raw.access(quantity) as with_length:
        assert with_length.num_data.is_none()


def test_access_length_of_another_axis(tmp_path):
    schema = Schema(VERSION)
    schema.add(WithLength, num_data=Length("data", axis=2))
    schema.add(WithLength, name="missing", num_data=Length("missing", axis=2))
    with h5py.File(tmp_path / DEFAULT_FILE, "w") as h5f:
        h5f["data"] = np.zeros((2, 3, 5, 7))
    with patch("py4vasp._raw.access.schema", schema):
        with raw.access("with_length", path=tmp_path) as with_length:
            assert with_length.num_data == 5
        with raw.access(
            "with_length", path=tmp_path, selection="missing"
        ) as with_length:
            assert with_length.num_data.is_none()


def test_access_data_factory(mock_schema, tmp_path):
    quantity = "simple"
    selection = "factory"
    source = mock_schema[quantity][selection]
    with raw.access(quantity, path=tmp_path, selection=selection) as raw_data:
        assert raw_data.foo == "custom_factory"
        assert raw_data.bar == tmp_path / source.file
    filename = tmp_path / "overwrite_file"
    with raw.access(quantity, file=filename, selection=selection) as raw_data:
        assert raw_data.foo == "custom_factory"
        assert raw_data.bar == filename


def test_access_data_factory_missing_file(tmp_path):
    # the poscar source of structure reads the POSCAR file through a data factory
    with pytest.raises(exception.FileAccessError):
        with raw.access("structure", path=tmp_path, selection="poscar"):
            pass


def test_access_data_factory_binary_file(tmp_path):
    # a file passed explicitly replaces the POSCAR file, e.g. with a binary file that
    # is not HDF5; 0x81 decodes neither as UTF-8 nor as cp1252, the default on Windows
    (tmp_path / "WAVECAR").write_bytes(b"\x81\x00\xff")
    with pytest.raises(exception.FileAccessError, match="not a text file"):
        with raw.access("structure", path=tmp_path, file="WAVECAR", selection="poscar"):
            pass


@pytest.mark.parametrize(
    "quantity, selection, filename",
    [("incar", "file", "INCAR"), ("structure", "poscar", "POSCAR")],
)
def test_access_text_source_is_directory(tmp_path, quantity, selection, filename):
    (tmp_path / filename).mkdir()
    with pytest.raises(exception.FileAccessError, match=filename):
        with raw.access(quantity, path=tmp_path, selection=selection):
            pass


@pytest.mark.parametrize(
    "quantity, selection, filename",
    [("incar", "file", "INCAR"), ("structure", "poscar", "POSCAR")],
)
def test_access_text_source_without_permission(tmp_path, quantity, selection, filename):
    # root and Windows ignore the permissions of a file, so mock the error
    (tmp_path / filename).touch()
    with patch("builtins.open", side_effect=PermissionError):
        with pytest.raises(exception.FileAccessError, match="permission") as error:
            with raw.access(quantity, path=tmp_path, selection=selection):
                pass
    assert filename in str(error.value)


@pytest.mark.parametrize(
    "quantity, selection", [("incar", "file"), ("structure", "poscar")]
)
def test_access_text_source_refuses_hdf5_file(tmp_path, quantity, selection):
    # a file passed explicitly replaces the text file; the INCAR reader replaces bytes
    # that are not UTF-8, so the HDF5 file must be refused before it is decoded
    filename = tmp_path / "vaspout.h5"
    with h5py.File(filename, "w") as h5f:
        h5f["version/major"] = VERSION.major
    with pytest.raises(exception.FileAccessError, match="HDF5"):
        with raw.access(quantity, file=filename, selection=selection):
            pass


def test_access_text_source_from_renamed_text_file(tmp_path):
    filename = tmp_path / "INCAR.relax"
    filename.write_text("ENCUT = 400")
    with raw.access("incar", file=filename, selection="file") as incar:
        assert incar.content == "ENCUT = 400"


def test_access_version(mock_access):
    quantity = "version"
    mock_file, sources = mock_access
    source = sources[quantity]["default"]
    with raw.access(quantity) as version:
        check_single_file_access(mock_file, DEFAULT_FILE, source)
        check_data(version.major, source.data.major)
        check_data(version.minor, source.data.minor)
        check_data(version.patch, source.data.patch)


def check_single_file_access(mock_file, filename, source):
    file_calls = (call(pathlib.Path(filename), "r"),)
    check_file_access(mock_file, file_calls, expected_calls(source))


def check_file_access(mock_file, file_calls, get_calls):
    assert mock_file.call_count == len(file_calls)
    mock_file.assert_has_calls(file_calls, any_order=True)
    h5f = mock_file.return_value.__enter__.return_value
    get_calls = list(get_calls)
    assert h5f.get.call_count == len(get_calls)
    h5f.get.assert_has_calls(get_calls, any_order=True)


def expected_calls(source):
    for field in fields(source.data):
        yield from expected_call(source.data, field)


def expected_call(data, field):
    key = getattr(data, field.name)
    if not isinstance(key, str):
        return
    if not isinstance(data, Mapping):
        distinct_keys = {key}
    elif data.valid_indices == "list_mapping":
        distinct_keys = {key.format(index.decode()) for index in EXAMPLE_INDICES}
    else:
        # convert to Fortran index
        distinct_keys = {key.format(index + 1) for index in range(EXAMPLE_SCALAR)}
    for key in distinct_keys:
        yield call(key)


def test_access_nonexisting_file(mock_access):
    mock_file, _ = mock_access
    mock_file.side_effect = FileNotFoundError()
    with pytest.raises(exception.FileAccessError):
        with raw.access("simple"):
            pass


def test_access_broken_file(mock_access):
    mock_file, _ = mock_access
    mock_file.side_effect = OSError()
    with pytest.raises(exception.FileAccessError):
        with raw.access("simple"):
            pass


def test_access_missing_quantity_or_source(mock_access):
    with pytest.raises(exception.FileAccessError):
        with raw.access("quantity not available in the schema"):
            pass
    with pytest.raises(exception.FileAccessError):
        with raw.access("simple", selection="source not available in the schema"):
            pass


def test_access_without_keyword(mock_access):
    with pytest.raises(exception.IncorrectUsage):
        with raw.access("simple", "further arguments are keyword only"):
            pass


def test_access_run_info_extension(tmp_path):
    write_setup_file(tmp_path / DEFAULT_FILE, {"dos/SIGMA": 0.05, "dos/ISMEAR": 0})
    with raw.access("run_info_extension", path=tmp_path) as extension:
        assert extension.sections["dos"].values == {"SIGMA": 0.05, "ISMEAR": 0}
    with raw.access("run_info", path=tmp_path) as run_info:
        assert run_info.extension.sections["dos"].values["SIGMA"] == 0.05


@pytest.mark.parametrize("version", [(6, 6, 1), None])
def test_run_info_extension_outdated_version_is_none(tmp_path, version):
    write_setup_file(tmp_path / DEFAULT_FILE, {"dos/SIGMA": 0.05}, version=version)
    with pytest.raises(exception.OutdatedVaspVersion):
        with raw.access("run_info_extension", path=tmp_path):
            pass
    with raw.access("run_info", path=tmp_path) as run_info:
        assert isinstance(run_info.extension, raw.VaspData)
        assert run_info.extension.is_none()


def test_access_incar(tmp_path):
    content = "ENCUT = 520"
    setup = {"/original/incar/content": content.encode(), "/input/incar/ENCUT": 520.0}
    write_setup_file(tmp_path / DEFAULT_FILE, setup)
    with raw.access("incar", path=tmp_path) as incar:
        assert incar.content == content
        assert incar.tags == {"ENCUT": 520.0}
    (tmp_path / "INCAR").write_text("ISMEAR = 0")
    with raw.access("incar", selection="file", path=tmp_path) as incar:
        assert incar.content == "ISMEAR = 0"
        assert incar.tags == {}


def test_access_incar_the_demo_writes(tmp_path, raw_data):
    from py4vasp import _demo
    from py4vasp._util import parse

    with h5py.File(tmp_path / DEFAULT_FILE, "w") as h5f:
        _demo.incar.write_to_h5(h5f)
    expected = raw_data.incar("Sr2TiO4")
    with raw.access("incar", path=tmp_path) as incar:
        assert incar == expected
    assert parse.INCAR(expected.content).keys() == expected.tags.keys()


def test_run_info_extension_without_setup_group_is_empty(tmp_path):
    write_setup_file(tmp_path / DEFAULT_FILE, {})
    with raw.access("run_info_extension", path=tmp_path) as extension:
        assert extension.sections == {}


def test_run_info_reads_every_core_setting_the_demo_writes(tmp_path):
    from py4vasp import _demo

    with h5py.File(tmp_path / DEFAULT_FILE, "w") as h5f:
        for name, number in zip(("major", "minor", "patch"), (6, 7, 0)):
            h5f[f"version/{name}"] = number
        _demo.run_info.write_to_h5(h5f)
    expected = _demo.run_info.run_setup()
    messages = ("exit_status", "message_text", "message_severity", "message_count")
    with raw.access("run_info", path=tmp_path) as run_info:
        for field, desired in expected.items():
            if field in messages:
                continue
            actual = getattr(run_info, field)
            # the demo leaves some datasets out, e.g., EFERMI if it is not a number
            assert check.is_none(actual) == check.is_none(desired), field
            if check.is_none(desired):
                continue
            actual = actual[()] if isinstance(actual, raw.VaspData) else actual
            if isinstance(actual, bytes):
                actual = actual.decode().strip()
            assert actual == desired, field


def test_run_info_of_vasp_without_setup_has_no_settings(tmp_path):
    from py4vasp import _demo

    write_setup_file(tmp_path / DEFAULT_FILE, {}, version=(6, 6, 1))
    with raw.access("run_info", path=tmp_path) as run_info:
        for field in _demo.run_info.run_setup():
            assert check.is_none(getattr(run_info, field)), field


def test_run_info_counts_the_ionic_steps_without_reading_them(tmp_path):
    positions = np.zeros((3, 4, 3))
    path = "/intermediate/ion_dynamics/position_ions"
    write_setup_file(tmp_path / DEFAULT_FILE, {path: positions})
    with raw.access("run_info", path=tmp_path) as run_info:
        assert run_info.number_ionic_steps == 3


@pytest.mark.parametrize(
    "flags, expected",
    [
        ({"ionic/selective_dynamics": 1, "/input/poscar/selective_dynamics": 0}, 1),
        # VASP versions before the setup flag write it only for the POSCAR
        ({"/input/poscar/selective_dynamics": 1}, 1),
    ],
)
def test_run_info_reads_selective_dynamics_from_setup_or_poscar(
    tmp_path, flags, expected
):
    write_setup_file(tmp_path / DEFAULT_FILE, flags)
    with raw.access("run_info", path=tmp_path) as run_info:
        assert run_info.selective_dynamics == expected


def test_run_info_reads_the_setup_of_the_phonons(tmp_path):
    phonons = {
        "phonons/method": "finite differences",
        "phonons/num_modes": 12,
        "phonons/num_qpoints": 20,
        "phonons/num_branches": 6,
        "/results/phonons/frequencies": np.zeros((20, 6)),
    }
    write_setup_file(tmp_path / DEFAULT_FILE, phonons)
    with raw.access("run_info", path=tmp_path) as run_info:
        assert run_info.phonon_method == b"finite differences"
        assert run_info.phonon_num_modes == 12
        assert run_info.phonon_num_qpoints == 20
        assert run_info.phonon_num_branches == 6
        assert run_info.phonon_frequencies.shape == (20, 6)


PHONON_SETUP = {
    # the default phonon mode is the dynamical matrix of the supercell at Gamma
    ("phonon_mode", None): ("method", "num_modes"),
    # the dispersion lives on the primitive cell, so the supercell count does not fit
    ("phonon_mode", "dispersion"): ("method",),
    ("phonon_band", None): ("method", "num_qpoints", "num_branches"),
}


def _write_phonon_demo(filename, quantity, selection):
    from py4vasp import _demo
    from py4vasp._raw.write import write

    demo = {
        ("phonon_mode", None): _demo.phonon.mode.Sr2TiO4,
        ("phonon_mode", "dispersion"): _demo.phonon.mode.dispersion,
        ("phonon_band", None): _demo.phonon.band.Sr2TiO4,
    }[quantity, selection]()
    with h5py.File(filename, "w") as h5f:
        write(h5f, raw.Version(99, 99, 99))
        write(h5f, demo, selection=selection)
    return demo


def _decode(data):
    data = data[()] if isinstance(data, raw.VaspData) else data
    return data.decode().strip() if isinstance(data, bytes) else data


@pytest.mark.parametrize("quantity, selection", PHONON_SETUP)
def test_phonon_quantity_reads_the_setup_of_the_phonons(tmp_path, quantity, selection):
    demo = _write_phonon_demo(tmp_path / DEFAULT_FILE, quantity, selection)
    with raw.access(quantity, selection=selection, path=tmp_path) as actual:
        for field in PHONON_SETUP[quantity, selection]:
            desired = getattr(demo, field)
            assert not check.is_none(desired), field
            assert _decode(getattr(actual, field)) == desired, field


@pytest.mark.parametrize("quantity, selection", PHONON_SETUP)
def test_phonon_quantity_without_setup_of_the_phonons(tmp_path, quantity, selection):
    # VASP versions before the setup of the phonons only write the results
    filename = tmp_path / DEFAULT_FILE
    _write_phonon_demo(filename, quantity, selection)
    with h5py.File(filename, "a") as h5f:
        del h5f["setup/phonons"]
    with raw.access(quantity, selection=selection, path=tmp_path) as actual:
        for field in PHONON_SETUP[quantity, selection]:
            assert check.is_none(getattr(actual, field)), field


def test_run_info_without_algo_reports_it_as_missing(tmp_path):
    # VASP writes no ALGO if the INCAR sets only IALGO
    write_setup_file(tmp_path / DEFAULT_FILE, {"electronic/PREC": "accurate"})
    with raw.access("run_info", path=tmp_path) as run_info:
        assert check.is_none(run_info.ALGO)
        assert run_info.PREC == b"accurate"


@pytest.mark.parametrize(
    "flags, expected",
    [
        ({"ldau/LDAU": 0, "/input/incar/LDAU": 1}, 0),
        # VASP versions before the setup flag record LDAU only if the INCAR sets it
        ({"/input/incar/LDAU": 1}, 1),
    ],
)
def test_run_info_reads_the_ldau_flag_from_setup_or_incar(tmp_path, flags, expected):
    write_setup_file(tmp_path / DEFAULT_FILE, flags)
    with raw.access("run_info", path=tmp_path) as run_info:
        assert run_info.LDAU == expected


@pytest.mark.parametrize(
    "datasets, expected",
    [({"first": 1, "second": 2}, 1), ({"second": 2}, 2), ({}, None)],
)
def test_access_fallback_reads_the_first_available_dataset(
    tmp_path, datasets, expected
):
    from util import VERSION, WithFallback

    from py4vasp._raw.schema import Fallback, Schema

    schema = Schema(VERSION)
    schema.add(WithFallback, value=Fallback("first", "second"))
    with h5py.File(tmp_path / DEFAULT_FILE, "w") as h5f:
        for key, value in datasets.items():
            h5f[key] = value
    with patch("py4vasp._raw.access.schema", schema):
        with raw.access("with_fallback", path=tmp_path) as with_fallback:
            if expected is None:
                assert check.is_none(with_fallback.value)
            else:
                assert with_fallback.value == expected
