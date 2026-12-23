# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import gc
import warnings
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from py4vasp import Calculation, _demo, demo, exception
from py4vasp._calculation.dos import Dos
from py4vasp._third_party.graph import Graph


def test_creating_default_calculation(tmp_path):
    demo.calculation(tmp_path / "specific_example")


def test_creating_perovskite_calculation(tmp_path):
    # the "perovskite" selection pairs a structure with its symmetry so the
    # symmetry-derived structure examples have consistent data
    calculation = demo.calculation(tmp_path / "perovskite_example", "perovskite")
    assert calculation.structure.number_atoms() == 5


def test_creating_surface_calculation(tmp_path):
    # the "surface" selection is the only one with a vacuum region, which the surface
    # quantities need
    calculation = demo.calculation(tmp_path / "surface_example", "surface")
    assert calculation.structure.number_atoms() == 8


def test_creating_metal_calculation(tmp_path):
    # the "metal" selection is the only one with states at the Fermi energy
    calculation = demo.calculation(tmp_path / "metal_example", "metal")
    assert calculation.structure.number_atoms() == 1


def test_existing_path_is_rejected(tmp_path):
    with pytest.raises(exception.IncorrectUsage):
        demo.calculation(tmp_path)


def test_existing_path_message_says_how_to_reopen_the_data(tmp_path):
    # rerunning a notebook cell is the common way to get here
    path = tmp_path / "example"
    demo.calculation(path)
    with pytest.raises(exception.IncorrectUsage) as error:
        demo.calculation(path)
    message = str(error.value)
    assert f'Calculation.from_path("{path}")' in message
    assert "demo.calculation()" in message


def test_calculation_without_path_creates_new_directory():
    first = demo.calculation()
    second = demo.calculation()
    assert first.path().is_dir()
    assert first.path() != second.path()
    assert "total" in first.dos.read()


def test_selection_without_path():
    calculation = demo.calculation(selection="metal")
    assert calculation.structure.number_atoms() == 1


def test_quantity_outlives_the_temporary_calculation():
    # nothing but the quantity keeps the calculation's directory alive here
    dos = demo.calculation().dos
    gc.collect()
    assert "total" in dos.read()


def test_group_outlives_the_temporary_calculation():
    exciton = demo.calculation().exciton
    gc.collect()
    assert exciton.density.read()


def test_folder_removed_after_calculation_and_quantities_deleted():
    calculation = demo.calculation()
    path = calculation.path()
    dos = calculation.dos
    del calculation
    gc.collect()
    assert path.is_dir()
    del dos
    gc.collect()
    assert not path.exists()


def test_explicit_path_is_never_removed(tmp_path):
    path = tmp_path / "example"
    calculation = demo.calculation(path)
    del calculation
    gc.collect()
    assert path.is_dir()
    assert Calculation.from_path(path).dos.read()


def test_path_of_temporary_calculation_warns_that_it_is_removed():
    calculation = demo.calculation()
    with pytest.warns(UserWarning, match="temporary") as record:
        path = calculation.path()
    assert str(path) in str(record[0].message)


def test_path_of_explicit_calculation_does_not_warn(tmp_path, recwarn):
    demo.calculation(tmp_path / "example").path()
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_path_of_temporary_calculation_warns_only_once():
    calculation = demo.calculation()
    with pytest.warns(UserWarning):
        calculation.path()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calculation.path()


@pytest.mark.parametrize(
    "method, filename, patched",
    [("to_image", "dos.png", "plot"), ("to_csv", "dos.csv", "to_frame")],
)
def test_saving_into_temporary_calculation_warns(method, filename, patched):
    calculation = demo.calculation()
    with patch.object(Dos, patched):
        with pytest.warns(UserWarning, match="temporary") as record:
            getattr(calculation.dos, method)(filename=filename)
    assert str(calculation.dos.path) in str(record[0].message)
    assert record[0].filename == __file__


def test_saving_into_temporary_calculation_warns_together_with_path():
    calculation = demo.calculation()
    with patch.object(Dos, "plot"):
        with pytest.warns(UserWarning):
            calculation.dos.to_image(filename="dos.png")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calculation.path()


def test_failed_save_into_temporary_calculation_keeps_the_warning():
    calculation = demo.calculation()
    with patch.object(Dos, "plot"), warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(exception.FileAccessError):
            calculation.dos.to_image(filename="missing/dos.png")
    with pytest.warns(UserWarning, match="temporary"):
        calculation.path()


def test_saving_temporary_calculation_elsewhere_does_not_warn(tmp_path):
    calculation = demo.calculation()
    with patch.object(Dos, "plot"), warnings.catch_warnings():
        warnings.simplefilter("error")
        calculation.dos.to_image(filename=tmp_path / "dos.png")


def test_graph_of_temporary_calculation_does_not_warn(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = demo.calculation().dos.plot()
    with patch.object(Graph, "to_plotly"), warnings.catch_warnings():
        warnings.simplefilter("error")
        graph.to_image("dos.png", backend="plotly")


def test_default_calculation_reports_the_phonon_dispersion_it_contains():
    from py4vasp._demo import showcase

    eigenvalues = showcase.phonon.band_Sr2TiO4().dispersion.eigenvalues
    run_info = demo.calculation().run_info.read()
    assert run_info["phonon_num_qpoints"] == eigenvalues.shape[0]
    assert run_info["phonon_num_branches"] == eigenvalues.shape[1]


def test_default_calculation_reports_the_kpoints_opt_it_contains():
    calculation = demo.calculation()
    assert calculation.band.read("kpoints_opt")  # the demo has kpoints_opt bands
    assert calculation.run_info.read()["LKPOINTS_OPT"] is True


@pytest.mark.parametrize("selection", [key for key in demo._DATA_GENERATORS if key])
def test_data_is_reproducible(selection):
    # so that a figure changes only if the user changes something
    first = read_all_datasets(demo.calculation(selection=selection))
    second = read_all_datasets(demo.calculation(selection=selection))
    assert first.keys() == second.keys()
    assert len(first) > 0
    different = [name for name in first if not is_same(first[name], second[name])]
    assert not different


def is_same(first, second):
    if np.shape(first) != np.shape(second):
        return False
    if np.issubdtype(np.asarray(first).dtype, np.inexact):
        # LAPACK may round the last digits differently in every call, e.g. for the
        # orthonormal phonon modes, depending on where the arrays are in memory
        return np.allclose(first, second, rtol=1e-12, atol=1e-12, equal_nan=True)
    return np.array_equal(first, second)


def read_all_datasets(calculation):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the files are temporary
        path = calculation.path()
    datasets = {}
    for filename in ("vaspout.h5", "vaspwave.h5"):

        def read_dataset(name, item):
            if isinstance(item, h5py.Dataset):
                datasets[filename, name] = item[()]

        with h5py.File(path / filename, "r") as h5f:
            h5f.visititems(read_dataset)
    return datasets


def test_random_numbers_of_the_user_are_not_affected():
    np.random.seed(42)
    expected = np.random.random(3)
    np.random.seed(42)
    demo.calculation(selection="spin_texture")
    assert np.array_equal(np.random.random(3), expected)


def test_random_data_differs_outside_of_the_demo_calculation():
    # the tests use random data to notice that py4vasp reads the wrong quantity
    demo.calculation(selection="perovskite")
    first = _demo.wrap_random_data((3, 3))
    second = _demo.wrap_random_data((3, 3))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("selection", ("collinear", "noncollinear"))
def test_magnetic_data_contains_density_and_potential(tmp_path, selection):
    calculation = demo.calculation(tmp_path / selection, selection=selection)
    assert "magnetization" in calculation.density.read()
    assert "kinetic_energy" in calculation.density.read("kinetic_energy")
    assert {"total", "ionic", "xc", "hartree"} <= calculation.potential.read().keys()
