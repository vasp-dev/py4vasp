# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import copy
import inspect
import operator
import os
import pickle
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from py4vasp import Batch, Calculation, exception
from py4vasp._batch_quantity import BatchQuantity


def test_error_when_using_constructor():
    with pytest.raises(Exception):
        Batch()


def test_creation_from_many_paths():
    # Test creation from absolute paths
    absolute_path_1 = Path(__file__) / "path_1"
    absolute_path_2 = Path(__file__) / "path_2"
    batch = Batch.from_many_paths(
        path_name_1=absolute_path_1, path_name_2=absolute_path_2
    )
    output_paths = batch.paths()
    assert output_paths["path_name_1"] == [absolute_path_1]
    assert output_paths["path_name_2"] == [absolute_path_2]
    output_number_of_calculations = batch.number_of_calculations()
    assert output_number_of_calculations["path_name_1"] == 1
    assert output_number_of_calculations["path_name_2"] == 1
    # Test creation from relative paths
    relative_path_1 = os.path.relpath(absolute_path_1, Path.cwd())
    relative_path_2 = os.path.relpath(absolute_path_2, Path.cwd())
    batch = Batch.from_many_paths(
        path_name_1=relative_path_1, path_name_2=relative_path_2
    )
    output_paths = batch.paths()
    assert output_paths["path_name_1"] == [absolute_path_1]
    assert output_paths["path_name_2"] == [absolute_path_2]
    output_number_of_calculations = batch.number_of_calculations()
    assert output_number_of_calculations["path_name_1"] == 1
    assert output_number_of_calculations["path_name_2"] == 1
    # Test creation with string paths
    batch = Batch.from_many_paths(
        path_name_1=absolute_path_1.as_posix(), path_name_2=absolute_path_2.as_posix()
    )
    output_paths = batch.paths()
    assert output_paths["path_name_1"] == [absolute_path_1]
    assert output_paths["path_name_2"] == [absolute_path_2]
    output_number_of_calculations = batch.number_of_calculations()
    assert output_number_of_calculations["path_name_1"] == 1
    assert output_number_of_calculations["path_name_2"] == 1


def test_creation_from_many_paths_with_incorrect_input():
    with pytest.raises(Exception):
        Batch.from_many_paths(path_name_1=1, path_name_2=2)


def test_creation_from_many_paths_with_wildcards(tmp_path):
    paths_1 = [tmp_path / "path1_a", tmp_path / "path1_b"]
    absolute_paths_1 = [path.resolve() for path in paths_1]
    paths_2 = [tmp_path / "path2_a", tmp_path / "path2_b"]
    absolute_paths_2 = [path.resolve() for path in paths_2]
    create_paths = lambda paths: [path.mkdir() for path in paths]
    create_paths(paths_1)
    create_paths(paths_2)
    batch = Batch.from_many_paths(
        path_name_1=tmp_path / "path1_*", path_name_2=tmp_path / "path2_*"
    )
    output_paths = batch.paths()
    assert all(
        [
            output_paths["path_name_1"][i] == absolute_paths_1[i]
            for i in range(len(absolute_paths_1))
        ]
    )
    assert all(
        [
            output_paths["path_name_2"][i] == absolute_paths_2[i]
            for i in range(len(absolute_paths_2))
        ]
    )
    output_number_of_calculations = batch.number_of_calculations()
    assert output_number_of_calculations["path_name_1"] == 2
    assert output_number_of_calculations["path_name_2"] == 2


def test_creation_from_file():
    absolute_path_1 = Path(__file__) / "example_1.h5"
    absolute_path_2 = Path(__file__) / "example_2.h5"
    batch = Batch.from_many_files(
        path_name_1=absolute_path_1, path_name_2=absolute_path_2
    )
    output_paths = batch.paths()
    assert output_paths["path_name_1"] == [absolute_path_1.parent]
    assert output_paths["path_name_2"] == [absolute_path_2.parent]
    output_number_of_calculations = batch.number_of_calculations()
    assert output_number_of_calculations["path_name_1"] == 1
    assert output_number_of_calculations["path_name_2"] == 1


def test_create_from_many_files_with_wildcards(tmp_path):
    paths_1 = [tmp_path / "example1_a.h5", tmp_path / "example1_b.h5"]
    absolute_paths_1 = [path.resolve() for path in paths_1]
    paths_2 = [tmp_path / "example2_a.h5", tmp_path / "example2_b.h5"]
    absolute_paths_2 = [path.resolve() for path in paths_2]
    create_files = lambda paths: [path.touch() for path in paths]
    create_files(paths_1)
    create_files(paths_2)
    batch = Batch.from_many_files(
        file_1=tmp_path / "example1_*.h5",
        file_2=tmp_path / "example2_*.h5",
    )
    output_paths = batch.paths()
    assert all(
        [
            output_paths["file_1"][i] == absolute_paths_1[i].parent
            for i in range(len(absolute_paths_1))
        ]
    )
    assert all(
        [
            output_paths["file_2"][i] == absolute_paths_2[i].parent
            for i in range(len(absolute_paths_2))
        ]
    )
    output_number_of_calculations = batch.number_of_calculations()
    assert output_number_of_calculations["file_1"] == 2
    assert output_number_of_calculations["file_2"] == 2


PLURAL_NAMES = [("energies", "energy"), ("forces", "force"), ("stresses", "stress")]


@pytest.mark.parametrize("plural, singular", PLURAL_NAMES)
@patch("py4vasp.raw.access", autospec=True)
def test_plural_names_warn(mock_access, plural, singular):
    batch = Batch.from_many_paths(path_name_1="path_1", path_name_2="path_2")
    with pytest.warns(FutureWarning, match=rf"batch\.{singular}\b") as record:
        quantities = getattr(batch, plural)
    assert record[0].filename == __file__
    output_read = quantities.read()
    assert isinstance(output_read, dict)
    assert output_read.keys() == {"path_name_1", "path_name_2"}
    assert isinstance(output_read["path_name_1"], list)
    assert isinstance(output_read["path_name_2"], list)


@pytest.mark.parametrize("suffix", ["paths", "files"])
def test_deprecated_names(tmp_path, suffix):
    filename = tmp_path / "vaspout.h5"
    deprecated = getattr(Batch, f"from_{suffix}")
    with pytest.warns(FutureWarning, match=f"from_many_{suffix}") as record:
        actual = deprecated(name=filename)
    assert record[0].filename == __file__  # points to the code that needs an update
    expected = getattr(Batch, f"from_many_{suffix}")(name=filename)
    assert actual.paths() == expected.paths()


def write_groups(filename, *names):
    with h5py.File(filename, "w") as h5f:
        for name in names:
            h5f[f"{name}/version/major"] = 6
    return filename


def test_from_file_is_lazy(tmp_path):
    filename = tmp_path / "batch.h5"
    batch = Batch.from_file(filename)  # the file does not exist yet
    write_groups(filename, "run_1")
    assert batch.selections() == ["run_1"]
    write_groups(filename, "run_1", "run_2")
    assert batch.selections() == ["run_1", "run_2"]


def test_from_file_keeps_location(tmp_path, monkeypatch):
    write_groups(tmp_path / "batch.h5", "run_1")
    monkeypatch.chdir(tmp_path)
    batch = Batch.from_file("batch.h5")
    monkeypatch.chdir("/")
    assert batch.selections() == ["run_1"]


def test_selections(batch_file):
    filename, references = batch_file
    selections = Batch.from_file(filename).selections()
    assert selections == ["magnets/Fe3O4", "run 2, T=300K", "run_1"]


def test_selections_sort_numbers(tmp_path):
    names = ["data_run_10", "data_run_2", "data_run_1", "scan 3/b", "scan 3/a", "7"]
    batch = Batch.from_file(write_groups(tmp_path / "batch.h5", *names))
    assert batch.selections() == [
        *("7", "data_run_1", "data_run_2", "data_run_10", "scan 3/a", "scan 3/b")
    ]


def test_selections_with_links(tmp_path):
    with h5py.File(tmp_path / "vaspout.h5", "w") as h5f:
        h5f["version/major"] = 6
    with h5py.File(tmp_path / "batch.h5", "w") as h5f:
        h5f["external"] = h5py.ExternalLink("vaspout.h5", "/")
        h5f["nested/broken"] = h5py.ExternalLink("missing.h5", "/")
        h5f["nested/cycle"] = h5py.SoftLink("/")
        h5f["nested/loop"] = h5py.SoftLink("/nested/loop")
        h5f["dataset"] = 1
        h5f["group/without/calculation"] = 2
    batch = Batch.from_file(tmp_path / "batch.h5")
    # the broken link is included so that a run does not vanish without notice
    assert batch.selections() == ["external", "nested/broken", "nested/loop"]


def test_selections_ignore_groups_inside_calculation(tmp_path):
    names = ["run_1", "run_1/run_2"]
    batch = Batch.from_file(write_groups(tmp_path / "batch.h5", *names))
    assert batch.selections() == ["run_1"]


def test_file_without_calculations(tmp_path):
    with h5py.File(tmp_path / "empty.h5", "w"):
        pass
    with pytest.raises(exception.NoData, match="empty.h5"):
        Batch.from_file(tmp_path / "empty.h5").selections()


def test_file_with_single_calculation(tmp_path):
    with h5py.File(tmp_path / "vaspout.h5", "w") as h5f:
        h5f["version/major"] = 6
        h5f["results/positions/scale"] = 1.0
    with pytest.raises(exception.NoData, match="Calculation.from_file"):
        Batch.from_file(tmp_path / "vaspout.h5").selections()


def test_selections_of_unreadable_file(tmp_path):
    with pytest.raises(exception.FileAccessError):
        Batch.from_file(tmp_path / "missing.h5").selections()
    (tmp_path / "text.h5").write_text("not an HDF5 file")
    with pytest.raises(exception.FileAccessError):
        Batch.from_file(tmp_path / "text.h5").selections()


def test_from_file_with_incorrect_input():
    with pytest.raises(exception.IncorrectUsage):
        Batch.from_file(1)


@pytest.mark.parametrize("method", ["paths", "files", "number_of_calculations"])
def test_single_file_has_no_paths(tmp_path, method):
    batch = Batch.from_file(tmp_path / "batch.h5")
    with pytest.raises(exception.IncorrectUsage, match="selections"):
        getattr(batch, method)()


def test_getitem(batch_file, Assert):
    filename, references = batch_file
    batch = Batch.from_file(filename)
    for name, directory in references.items():
        actual = batch[name]
        expected = Calculation.from_path(directory)
        assert isinstance(actual, Calculation)
        assert actual.path() == filename.parent
        assert actual.selections(only_available=True) == expected.selections(
            only_available=True
        )
        Assert.allclose(actual.structure.positions(), expected.structure.positions())
        assert str(actual.structure) == str(expected.structure)


def test_getitem_reads_current_data(tmp_path):
    filename = write_groups(tmp_path / "batch.h5", "run_1")
    calculation = Batch.from_file(filename)["run_1"]
    with h5py.File(filename, "a") as h5f:
        h5f["run_1/input/incar/SYSTEM"] = "added later"
    assert str(calculation.system) == "added later"


def test_getitem_unknown_name(tmp_path):
    filename = write_groups(tmp_path / "batch.h5", "run_1", "other")
    batch = Batch.from_file(filename)
    with pytest.raises(exception.IncorrectUsage, match='Did you mean "run_1"') as error:
        batch["run1"]
    assert "other" in str(error.value)


@pytest.mark.parametrize(
    "name",
    [
        *("run_1/version", "run_1/version/major", "run_1/nested", "\udcff"),
        *("", "/", ".", "./", "/run_1", "run_1/", "./run_1", "run_1/.", "a//b"),
    ],
)
def test_getitem_needs_exact_name(tmp_path, name):
    filename = tmp_path / "batch.h5"
    batch = Batch.from_file(write_groups(filename, "run_1", "run_1/nested", "a/b"))
    with h5py.File(filename, "a") as h5f:
        h5f["version/major"] = 6  # another calculation in the root of the file
    with pytest.raises(exception.IncorrectUsage):
        batch[name]


def test_getitem_of_file_without_batch(tmp_path):
    with h5py.File(tmp_path / "vaspout.h5", "w") as h5f:
        h5f["version/major"] = 6
    with pytest.raises(exception.NoData, match="Calculation.from_file"):
        Batch.from_file(tmp_path / "vaspout.h5")["run_1"]


def test_name_that_is_not_text(tmp_path):
    filename = write_groups(tmp_path / "batch.h5", "run_1")
    with h5py.File(filename, "a") as h5f:
        h5f.create_group(b"T=300\xb0")["version/major"] = 6  # Latin-1 not UTF-8
    with pytest.warns(UserWarning, match="T=300"):
        assert Batch.from_file(filename).selections() == ["run_1"]


def test_getitem_unknown_name_in_large_batch(tmp_path):
    names = [f"run_{i}" for i in range(1000)]
    batch = Batch.from_file(write_groups(tmp_path / "batch.h5", *names))
    with pytest.raises(exception.IncorrectUsage) as error:
        batch["unknown"]
    assert len(str(error.value)) < 1000


def test_getitem_broken_link(tmp_path):
    with h5py.File(tmp_path / "batch.h5", "w") as h5f:
        h5f["broken"] = h5py.ExternalLink("missing.h5", "/")
    with pytest.raises(exception.FileAccessError, match="broken"):
        Batch.from_file(tmp_path / "batch.h5")["broken"]


@pytest.mark.parametrize("selection", [0, None, slice(None), ["run_1"]])
def test_getitem_needs_string(tmp_path, selection):
    batch = Batch.from_file(write_groups(tmp_path / "batch.h5", "run_1"))
    with pytest.raises(exception.IncorrectUsage, match="string"):
        batch[selection]


def test_iterate_over_batch(batch_file):
    filename, _ = batch_file
    batch = Batch.from_file(filename)
    assert list(batch) == batch.selections()
    assert "run_1" in batch
    assert "unknown" not in batch


def test_len(batch_file, tmp_path):
    filename, references = batch_file
    assert len(Batch.from_file(filename)) == len(references)


def test_truth_value_does_not_open_file(tmp_path):
    assert Batch.from_many_paths(name="path")
    assert Batch.from_file(tmp_path / "missing.h5")


@pytest.mark.parametrize(
    "read",
    [
        lambda calculation: calculation.energy.read(),  # no datasets
        lambda calculation: calculation.bandgap.read(),  # VASP version is too old
        lambda calculation: calculation.density.read(),  # error of the quantity itself
        lambda calculation: calculation.electron_phonon.bandgap.read(),
    ],
)
def test_error_names_calculation(tmp_path, read):
    filename = write_groups(tmp_path / "batch.h5", "run_1", "run_2")
    with h5py.File(filename, "a") as h5f:
        h5f["run_2/version/minor"] = h5f["run_2/version/patch"] = 0
    with pytest.raises(exception.Py4VaspError) as error:
        read(Batch.from_file(filename)["run_2"])
    message = str(error.value)
    assert message.count("'run_2'") == 1
    assert "batch.h5" in message


def test_error_explains_where_wave_data_is_expected(tmp_path):
    filename = write_groups(tmp_path / "batch.h5", "run_1")
    calculation = Batch.from_file(filename)["run_1"]
    with pytest.raises(exception.NoData, match="vaspwave.h5 .* same group"):
        calculation.density.read()
    with pytest.raises(exception.NoData) as error:
        calculation.energy.read()
    assert "vaspwave.h5" not in str(error.value)


@pytest.mark.parametrize("quantity", ["energy", "bandgap"])
def test_reading_batch_as_single_calculation(tmp_path, quantity):
    filename = write_groups(tmp_path / "batch.h5", "run_1")
    calculation = Calculation.from_file(filename)
    with pytest.raises(exception.Py4VaspError, match="Batch.from_file"):
        getattr(calculation, quantity).read()


def test_reading_missing_data_of_single_calculation(tmp_path):
    with h5py.File(tmp_path / "vaspout.h5", "w") as h5f:
        h5f["version/major"] = 6
    with pytest.raises(exception.NoData) as error:
        Calculation.from_file(tmp_path / "vaspout.h5").energy.read()
    assert "Batch" not in str(error.value)


@pytest.mark.parametrize("plural, singular", PLURAL_NAMES)
def test_single_file_explains_plural_names(tmp_path, plural, singular):
    batch = Batch.from_file(tmp_path / "batch.h5")
    with pytest.raises(AttributeError, match=rf"batch\.{singular}\b"):
        getattr(batch, plural)
    assert not hasattr(batch, plural)


def test_read_quantity_of_all_calculations(batch_file, Assert):
    filename, references = batch_file
    batch = Batch.from_file(filename)
    actual = batch.structure.read()
    assert list(actual) == batch.selections()
    for name, directory in references.items():
        expected = Calculation.from_path(directory).structure.read()
        assert actual[name].keys() == expected.keys()
        assert actual[name]["elements"] == expected["elements"]
        Assert.allclose(actual[name]["positions"], expected["positions"])


def test_quantity_is_lazy(tmp_path):
    batch = Batch.from_file(tmp_path / "batch.h5")
    energy = batch.energy  # the file does not exist yet
    write_energies(tmp_path / "batch.h5", run_1=[1.0, 2.0])
    assert energy.read("TOTEN") == {"run_1": {"TOTEN": 2.0}}
    write_energies(tmp_path / "batch.h5", run_2=[3.0])
    assert energy.read("TOTEN") == {"run_1": {"TOTEN": 2.0}, "run_2": {"TOTEN": 3.0}}


def write_energies(filename, **energies):
    "Every calculation contains only the total energy for each of the given steps."
    with h5py.File(filename, "a") as h5f:
        for name, values in energies.items():
            h5f[f"{name}/version/major"] = 6
            values = np.reshape(values, (len(values), 1))
            h5f[f"{name}/intermediate/ion_dynamics/energies"] = values
            labels = np.array(["free energy    TOTEN"], dtype="S")
            h5f[f"{name}/intermediate/ion_dynamics/energies_tags"] = labels
    return filename


@pytest.mark.parametrize("error", ["missing data", "wrong selection"])
def test_error_of_quantity_names_calculation(tmp_path, error):
    filename = write_energies(tmp_path / "batch.h5", run_1=[1.0], run_2=[2.0])
    if error == "missing data":
        with h5py.File(filename, "a") as h5f:
            del h5f["run_2/intermediate"]
        selection, name, expected = "TOTEN", "run_2", exception.NoData
    else:
        selection, name, expected = "TOTNE", "run_1", exception.IncorrectUsage
    with pytest.raises(expected) as error:
        Batch.from_file(filename).energy.read(selection)
    assert str(error.value).count(f"'{name}'") == 1


@pytest.mark.parametrize("steps", [0, -2, slice(None), slice(1, None)])
def test_select_steps_of_all_calculations(tmp_path, steps, Assert):
    energies = {"run_1": [1.0, 2.0, 3.0], "run_2": [4.0, 5.0]}
    batch = Batch.from_file(write_energies(tmp_path / "batch.h5", **energies))
    last_step = batch.energy
    actual = last_step[steps].read("TOTEN")
    assert actual.keys() == energies.keys()
    for name, expected in energies.items():
        Assert.allclose(actual[name]["TOTEN"], np.array(expected)[steps])
    assert last_step.read("TOTEN")["run_1"] == {"TOTEN": 3.0}  # still the last one


def test_error_of_missing_step_names_calculation(tmp_path):
    filename = write_energies(tmp_path / "batch.h5", run_1=[1.0, 2.0], run_2=[3.0])
    with pytest.raises(IndexError, match="'run_2'"):
        Batch.from_file(filename).energy[1].read()


def test_error_selecting_steps_of_quantity_without_steps(batch_file):
    batch = Batch.from_file(batch_file[0])
    with pytest.raises(exception.IncorrectUsage, match="system"):
        batch.system[0].read()


@pytest.fixture(scope="module")
def batch_with_broken_runs(tmp_path_factory):
    "Only the calculations good and short contain the energy and force."
    from py4vasp import demo

    tmp_path = tmp_path_factory.mktemp("broken_runs")
    names = ["good", "link_gone", "no_data", "no_steps", "short", "truncated"]
    with h5py.File(tmp_path / "batch.h5", "w") as h5f:
        for name in names:
            demo.calculation(tmp_path / name)
            h5f[name] = h5py.ExternalLink(f"{name}/vaspout.h5", "/")
    files = {name: tmp_path / name / "vaspout.h5" for name in names}
    files["link_gone"].unlink()
    with open(files["truncated"], "r+b") as file:
        file.truncate(files["truncated"].stat().st_size // 2)
    with h5py.File(files["no_data"], "a") as h5f:
        del h5f["intermediate/ion_dynamics"]
    keep_steps(files["no_steps"], 0)
    keep_steps(files["short"], 1)
    return Batch.from_file(tmp_path / "batch.h5")


def keep_steps(filename, number_steps):
    names = "energies", "forces", "ion_velocities", "lattice_vectors", "position_ions"
    with h5py.File(filename, "a") as h5f:
        group = h5f["intermediate/ion_dynamics"]
        for name in (*names, "stress"):
            steps = group[name][:number_steps]
            del group[name]
            group[name] = steps


@pytest.mark.parametrize("quantity", ["energy", "force", "stress", "structure"])
def test_is_available_for_each_calculation(batch_with_broken_runs, quantity):
    batch = batch_with_broken_runs
    expected = {name: name in ("good", "short") for name in batch}
    assert getattr(batch, quantity).is_available() == expected
    assert getattr(batch, quantity)[:].is_available() == expected


def test_is_available_passes_arguments(batch_with_broken_runs):
    batch = batch_with_broken_runs
    actual = batch.energy.is_available(["default", "afqmc"], method="plot")
    available = {"default": True, "afqmc": False}
    unavailable = {"default": False, "afqmc": False}
    good = ("good", "short")
    assert actual == {
        name: available if name in good else unavailable for name in batch
    }
    assert not any(batch.energy.is_available("afqmc").values())
    # the exciton supercell does not depend on the steps of the relaxation
    assert batch.structure.is_available("exciton")["no_steps"]


@pytest.mark.parametrize("quantity", ["energy", "force", "stress", "structure"])
@pytest.mark.parametrize("steps", [None, slice(None)])
def test_skip_unavailable_calculations(batch_with_broken_runs, quantity, steps):
    quantity = getattr(batch_with_broken_runs, quantity)
    quantity = quantity if steps is None else quantity[steps]
    assert list(quantity.read(skip_unavailable=True)) == ["good", "short"]


def test_skip_unavailable_source(batch_with_broken_runs):
    batch = batch_with_broken_runs
    assert batch.energy.read("afqmc", skip_unavailable=True) == {}
    structures = batch.structure.read(selection="exciton", skip_unavailable=True)
    assert list(structures) == ["good", "no_data", "no_steps", "short"]


@pytest.mark.parametrize("skip_unavailable", [True, False])
def test_skip_does_not_hide_wrong_usage(batch_with_broken_runs, skip_unavailable):
    batch = batch_with_broken_runs
    arguments = {"skip_unavailable": skip_unavailable}
    with pytest.raises(exception.IncorrectUsage, match="TOTEN"):
        batch.energy.read("TOTNE", **arguments)
    with pytest.raises(TypeError):
        batch.energy.read(unknown_argument=1, **arguments)
    with pytest.raises(exception.IncorrectUsage, match="system"):
        batch.system[0].read(**arguments)


@pytest.mark.parametrize("quantity", ["energy", "force"])
def test_skip_does_not_hide_missing_step(batch_with_broken_runs, quantity):
    quantity = getattr(batch_with_broken_runs, quantity)
    with pytest.raises((IndexError, exception.IncorrectUsage), match="'short'"):
        quantity[5].read(skip_unavailable=True)


def test_skip_does_not_hide_missing_file(tmp_path):
    with pytest.raises(exception.FileAccessError):
        Batch.from_file(tmp_path / "missing.h5").energy.read(skip_unavailable=True)


@pytest.mark.parametrize("quantity", ["energy", "force"])
def test_error_if_calculation_has_no_steps(tmp_path, quantity):
    from py4vasp import demo

    demo.calculation(tmp_path / "run")
    keep_steps(tmp_path / "run/vaspout.h5", 0)
    with h5py.File(tmp_path / "batch.h5", "w") as h5f:
        h5f["no_steps"] = h5py.ExternalLink("run/vaspout.h5", "/")
    quantity = getattr(Batch.from_file(tmp_path / "batch.h5"), quantity)
    with pytest.raises(exception.NoData, match="'no_steps'.*skip_unavailable"):
        quantity.read()


def test_every_quantity_is_accessible(tmp_path):
    from py4vasp import demo

    calculation = demo.calculation(tmp_path / "run")
    with h5py.File(tmp_path / "batch.h5", "w") as h5f:
        h5f["run"] = h5py.ExternalLink("run/vaspout.h5", "/")
    batch = Batch.from_file(tmp_path / "batch.h5")
    in_group = batch["run"]
    for name in calculation.selections():
        get_quantity = operator.attrgetter(name)
        available = get_quantity(in_group).is_available()
        assert get_quantity(batch).is_available() == {"run": available}, name
        if name in ("neighbor_list", "reaction_path"):
            continue  # these need additional arguments
        result = get_quantity(batch).read(skip_unavailable=True)
        assert list(result) == (["run"] if available else []), name


def test_arguments_are_passed_to_quantity(batch_file):
    pytest.importorskip("scipy")
    batch = Batch.from_file(batch_file[0])
    neighbor_lists = batch.neighbor_list.read(cutoff=3.0)
    assert list(neighbor_lists) == batch.selections()
    with pytest.raises(TypeError, match="cutoff"):
        batch.neighbor_list.read()


def test_operator_selects_something_else_than_steps(batch_file, Assert):
    batch = Batch.from_file(batch_file[0])
    actual = batch.density["charge"].read(skip_unavailable=True)["run_1"]
    expected = batch["run_1"].density["charge"].read()
    Assert.allclose(actual["charge"], expected["charge"])
    # the example data contains zero instances of the self energy
    self_energy = batch.electron_phonon.self_energy[0]
    assert not any(self_energy.is_available().values())
    assert self_energy.read(skip_unavailable=True) == {}


def test_tab_completion(tmp_path):
    batch = Batch.from_file(tmp_path / "batch.h5")
    assert {"energy", "phonon", "selections"} <= set(dir(batch))
    assert {"dos", "band"} <= set(dir(batch.phonon))
    assert {"read", "is_available"} <= set(dir(batch.energy))


def test_unknown_attributes(tmp_path):
    batch = Batch.from_file(tmp_path / "batch.h5")
    with pytest.raises(AttributeError, match="'Batch'.*unknown"):
        batch.unknown
    with pytest.raises(AttributeError, match="phonon.*unknown"):
        batch.phonon.unknown
    with pytest.raises(AttributeError, match=r"batch\[name\]\.phonon\.dos\.plot"):
        batch.phonon.dos.plot
    with pytest.raises(AttributeError, match="unknown"):
        batch.energy.unknown
    assert copy.deepcopy(batch.energy)._name == "energy"


@pytest.fixture(scope="module")
def separate_runs(tmp_path_factory):
    from py4vasp import demo

    path = tmp_path_factory.mktemp("separate_runs")
    for name in ("run_1", "run_2", "run_10", "other"):
        demo.calculation(path / name)
    (path / "files").mkdir()
    for name in ("run_1", "run_2", "run_10"):
        os.symlink(path / name / "vaspout.h5", path / "files" / f"{name}.h5")
    return path


def test_wildcard_expands_to_names(separate_runs):
    path = separate_runs
    batch = Batch.from_many_paths(first=path / "run_*", second=path / "other")
    names = ["first/run_1", "first/run_2", "first/run_10", "second"]
    assert batch.selections() == list(batch) == names
    assert len(batch) == 4
    assert "first/run_2" in batch
    assert list(batch.energy.read()) == names
    assert batch.energy.is_available() == {name: True for name in names}
    assert batch["first/run_2"].path() == path / "run_2"
    assert batch["second"].path() == path / "other"


def test_names_of_many_files(separate_runs):
    path = separate_runs / "files"
    batch = Batch.from_many_files(first=path / "run_*.h5", second=path / "run_1.h5")
    names = ["first/run_1.h5", "first/run_2.h5", "first/run_10.h5", "second"]
    assert batch.selections() == names
    actual = batch.force[:].read()
    assert list(actual) == names
    assert actual["second"]["forces"].shape == (12, 7, 3)
    # only the file but not the rest of the directory is accessed
    assert not batch["second"].density.is_available()


def test_wildcard_with_single_match_is_expanded(separate_runs):
    # the names do not depend on how many calculations there are
    batch = Batch.from_many_paths(name=separate_runs / "oth*")
    assert batch.selections() == ["name/other"]


def test_wildcard_without_match_raises_error(tmp_path):
    batch = Batch.from_many_paths(good=tmp_path, bad=tmp_path / "missing_*")
    for function in (Batch.selections, lambda batch: batch.energy.read()):
        with pytest.raises(exception.IncorrectUsage, match=r"missing_\*") as error:
            function(batch)
    assert "last part" not in str(error.value)
    # this result does not change, because MLFFErrorAnalysis relies on it
    assert batch.paths() == {"good": [tmp_path], "bad": []}


def test_wildcard_ignores_files(separate_runs, tmp_path):
    (tmp_path / "run_1").symlink_to(separate_runs / "run_1", target_is_directory=True)
    (tmp_path / "batch.h5").touch()
    batch = Batch.from_many_paths(scan=tmp_path / "*")
    assert batch.selections() == ["scan/run_1"]
    assert batch.paths() == {"scan": [tmp_path / "run_1"]}
    assert batch.number_of_calculations() == {"scan": 1}
    assert list(batch.energy.read()) == ["scan/run_1"]


def test_wildcard_matching_only_files_raises_error(tmp_path):
    (tmp_path / "batch.h5").touch()
    batch = Batch.from_many_paths(scan=tmp_path / "*")
    with pytest.raises(exception.IncorrectUsage, match="no directory matches"):
        batch.selections()
    with pytest.warns(FutureWarning), pytest.raises(exception.IncorrectUsage):
        batch.energies.read()


def test_wildcard_keeps_broken_link(tmp_path):
    # ignoring it would hide that the calculation is missing
    (tmp_path / "run_1").symlink_to(tmp_path / "missing")
    batch = Batch.from_many_paths(scan=tmp_path / "run_*")
    assert batch.selections() == ["scan/run_1"]


def test_wildcard_in_directory_explains_limitation(separate_runs):
    batch = Batch.from_many_files(name=separate_runs / "run_*" / "vaspout*.h5")
    with pytest.raises(exception.IncorrectUsage, match="last part"):
        batch.selections()


def test_getitem_unknown_name_of_many_paths(separate_runs):
    batch = Batch.from_many_paths(first=separate_runs / "run_*")
    with pytest.raises(exception.IncorrectUsage, match='Did you mean "first/run_1"'):
        batch["first/run1"]
    with pytest.raises(exception.IncorrectUsage, match="first/run_10"):
        batch["first"]
    with pytest.raises(exception.IncorrectUsage, match="string"):
        batch[0]


def test_ambiguous_names_of_many_paths(separate_runs):
    path = separate_runs
    batch = Batch.from_many_paths(**{"a": path / "run_*", "a/run_1": path / "other"})
    with pytest.raises(exception.IncorrectUsage, match="a/run_1"):
        batch.selections()


def test_missing_calculation_of_many_paths(separate_runs, tmp_path):
    batch = Batch.from_many_paths(good=separate_runs / "other", bad=tmp_path / "bad")
    assert batch.energy.is_available() == {"good": True, "bad": False}
    assert list(batch.energy.read(skip_unavailable=True)) == ["good"]
    with pytest.raises(exception.FileAccessError, match="'bad'.*skip_unavailable"):
        batch.energy.read()


@pytest.mark.parametrize("suffix", ["paths", "files"])
def test_plural_names_keep_result(separate_runs, suffix):
    path = separate_runs if suffix == "paths" else separate_runs / "files"
    batch = getattr(Batch, f"from_many_{suffix}")(name=path / "run_*")
    with pytest.warns(FutureWarning):
        actual = batch.energies.read("TOTEN")
    assert actual == {"name": list(batch.energy.read("TOTEN").values())}


def test_quantity_is_not_iterable(tmp_path):
    # Python would otherwise call [] with 0, 1, 2, ... and never stop
    batch = Batch.from_file(tmp_path / "batch.h5")
    with pytest.raises(TypeError, match="iterable"):
        iter(batch.energy)


@pytest.mark.parametrize(
    "copy_", [copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))]
)
def test_copy_quantity(tmp_path, copy_):
    batch = Batch.from_file(write_energies(tmp_path / "batch.h5", run_1=[1.0, 2.0]))
    assert copy_(batch.energy).read("TOTEN") == {"run_1": {"TOTEN": 2.0}}
    assert "object at" not in repr(inspect.signature(BatchQuantity))


def test_explanation_is_a_new_sentence(tmp_path):
    filename = write_energies(tmp_path / "batch.h5", run_1=[1.0])
    with pytest.raises(IndexError, match=r"\. The error occurred"):
        Batch.from_file(filename).energy[3].read()


@pytest.mark.parametrize("skip_unavailable", [True, False])
def test_wrong_argument_names_method(tmp_path, skip_unavailable):
    batch = Batch.from_file(write_energies(tmp_path / "batch.h5", run_1=[1.0]))
    with pytest.raises(TypeError, match=r"Energy\.read\(\) got an unexpected"):
        batch.energy.read(foo=1, skip_unavailable=skip_unavailable)


def test_typo_in_quantity_suggests_name(tmp_path):
    batch = Batch.from_file(tmp_path / "batch.h5")
    with pytest.raises(AttributeError, match='Did you mean "energy"'):
        batch.enrgy
