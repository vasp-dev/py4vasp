# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import contextlib
import copy
import dataclasses
import json

import h5py
import hypothesis
import numpy as np
import pytest
from numpy.testing import assert_allclose

from py4vasp import Calculation, _demo, exception, raw
from py4vasp._calculation.dispatch import DataSource
from py4vasp._raw.definition import DEFAULT_FILE
from py4vasp._raw.write import write
from py4vasp._util import check, database

# Hypothesis measures how long the first example of a test takes, fails the test if that
# exceeds the deadline, and calls it flaky when the rerun is fast. The examples in
# tests/raw/test_data.py are not slow -- 1-4 ms each, up to 9 ms under coverage, against
# a default deadline of 200 ms -- but on a shared CI runner scheduling jitter or a
# garbage collection inside that one call is enough to cross it. That measures the
# runner rather than the code, so switch the deadline off.
#
# Loading the profile here covers every test under tests/; packages/ has its own
# conftests, so a @given test added there would get the default deadline back.
hypothesis.settings.register_profile("py4vasp", deadline=None)
hypothesis.settings.load_profile("py4vasp")


def pytest_addoption(parser):
    parser.addoption(
        "--update-schema-snapshot",
        action="store_true",
        default=False,
        help="Rewrite the snapshot of a schema, e.g. of the database models.",
    )


@pytest.fixture
def schema_snapshot(request):
    """Check a schema fingerprint against its committed snapshot.

    With ``--update-schema-snapshot`` the snapshot is rewritten instead, once the
    counter of the schema allows the change.
    """
    test_file = request.path.relative_to(request.config.rootpath)
    command = f"`pytest {test_file} --update-schema-snapshot`"

    def check(path, current, counter=database.DATABASE):
        stored = json.loads(path.read_text()) if path.exists() else None
        problem = stored and database.check_schema_snapshot(stored, current, counter)
        if request.config.getoption("--update-schema-snapshot"):
            if problem:
                pytest.fail(
                    "Cannot record the snapshot yet: --update-schema-snapshot only "
                    "saves the new schema *after* you bump the version by hand, but "
                    f"the version has not been advanced.\n\n{problem}\n\nMake that "
                    f"one-line edit in {counter.module}, then run {command} again to "
                    "record the snapshot."
                )
            path.write_text(json.dumps(current, indent=2) + "\n")
            return
        assert stored is not None, f"Missing {path.name}; create it with {command}."
        assert problem is None, (
            f"{problem}\n\nOnce {counter.name} is correct, record the new schema "
            f"with {command}."
        )
        # the version too: a release resets the counter, and a snapshot of the old
        # series would let the next change of the schema pass without a new version
        stale = f"The snapshot {path.name} is stale. Regenerate it with {command}."
        assert stored == current, stale

    return check


class _Assert:
    @staticmethod
    def allclose(actual, desired, tolerance=1):
        if check.is_none(actual):
            assert check.is_none(desired)
        elif dataclasses.is_dataclass(actual):
            _compare_dataclasses(actual, desired, tolerance)
        else:
            _compare_arrays(actual, desired, tolerance)

    @staticmethod
    def same_structure(actual, desired):
        for key in actual:
            if key in ("elements", "names"):
                assert actual[key] == desired[key]
            else:
                _Assert.allclose(actual[key], desired[key])

    @staticmethod
    def same_structure_view(actual, desired):
        assert np.all(actual.elements == desired.elements)
        _Assert.allclose(actual.lattice_vectors, desired.lattice_vectors)
        _Assert.allclose(actual.positions, desired.positions)
        _Assert.allclose(actual.supercell, desired.supercell)

    @staticmethod
    def same_raw_contcar(actual, desired, exact_match=True):
        # exact_match requires cell to be identical and not just equivalent
        _Assert.same_raw_structure(actual.structure, desired.structure, exact_match)
        assert actual.system == desired.system
        _Assert.allclose(actual.selective_dynamics, desired.selective_dynamics)
        # velocities use a lower precision when writing
        _Assert.allclose(
            actual.lattice_velocities.astype(np.float32),
            desired.lattice_velocities.astype(np.float32),
        )
        _Assert.allclose(
            actual.ion_velocities.astype(np.float32),
            desired.ion_velocities.astype(np.float32),
        )

    @staticmethod
    def same_raw_structure(actual, desired, exact_match=True):
        # exact_match requires cell to be identical and not just equivalent
        _Assert.allclose(actual.stoichiometry, desired.stoichiometry)
        _Assert.same_raw_cell(actual.cell, desired.cell, exact_match)
        _Assert.allclose(actual.positions, desired.positions)

    @staticmethod
    def same_raw_cell(actual, desired, exact_match=True):
        # exact_match requires cell to be identical and not just equivalent
        if exact_match:
            _Assert.allclose(actual.lattice_vectors, desired.lattice_vectors)
            _Assert.allclose(actual.scale, desired.scale)
        else:
            actual_lattice_vectors = actual.lattice_vectors * actual.scale
            desired_lattice_vectors = desired.lattice_vectors * desired.scale
            _Assert.allclose(actual_lattice_vectors, desired_lattice_vectors)


def _compare_dataclasses(actual, desired, tolerance):
    assert dataclasses.is_dataclass(desired)
    assert type(actual) is type(desired)
    for field in dataclasses.fields(actual):
        actual_field = getattr(actual, field.name)
        desired_field = getattr(desired, field.name)
        _Assert.allclose(actual_field, desired_field, tolerance)


def _compare_arrays(actual, desired, tolerance):
    actual = np.array(actual)
    desired = np.array(desired)
    type_ = actual.dtype.type
    if type_ in (np.bool_, np.str_, np.bytes_):
        assert type_ == desired.dtype.type
        assert np.array_equal(actual, desired)
    else:
        actual, desired = np.broadcast_arrays(actual, desired)
        actual, mask_actual = _finite_subset(actual)
        desired, mask_desired = _finite_subset(desired)
        assert np.all(mask_actual == mask_desired)
        tolerance = 1e-14 * tolerance
        assert_allclose(actual, desired, rtol=tolerance, atol=tolerance)


def _finite_subset(array):
    array = np.atleast_1d(array)
    mask = np.isfinite(array)
    return array[mask], mask


@pytest.fixture(scope="session")
def Assert():
    return _Assert


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    "Make '~' expand to a new empty directory; Windows reads USERPROFILE, not HOME."
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


class RawDataFactory:
    @staticmethod
    def band(selection):
        band, *options = selection.split()
        options = options[0] if len(options) > 0 else None
        if band == "single":
            return _demo.band.single_band()
        elif band == "multiple":
            return _demo.band.multiple_bands(options)
        elif band == "line":
            return _demo.band.line_mode(options)
        elif band == "spin_polarized":
            return _demo.band.spin_polarized_bands(options)
        elif band == "noncollinear":
            return _demo.band.noncollinear_bands(options)
        elif band == "spin_texture":
            return _demo.band.spin_texture(options)
        elif band == "mislabeled_orbitals":
            return _demo.band.mislabeled_orbitals()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def bandgap(selection):
        return _demo.bandgap.bandgap(selection)

    @staticmethod
    def born_effective_charge(selection):
        if selection == "Sr2TiO4":
            return _demo.born_effective_charge.Sr2TiO4()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def CONTCAR(selection):
        if selection == "Sr2TiO4":
            return _demo.CONTCAR.Sr2TiO4()
        elif selection == "Fe3O4":
            return _demo.CONTCAR.Fe3O4()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def current_density(selection):
        return _demo.current_density.current_density(selection)

    @staticmethod
    def density(selection):
        parts = selection.split()
        if parts[0] == "Sr2TiO4":
            return _demo.density.Sr2TiO4()
        elif parts[0] == "Fe3O4":
            return _demo.density.Fe3O4(parts[1])
        elif parts[0] == "all_electron":
            return _demo.density.all_electron()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def raman(selection):
        if selection == "Sr2TiO4":
            return _demo.raman.Sr2TiO4()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def dielectric_function(selection):
        if selection == "electron":
            return _demo.dielectric_function.electron()
        elif selection == "ion":
            return _demo.dielectric_function.ionic()
        elif selection == "q_point":
            return _demo.dielectric_function.q_point()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def dielectric_tensor(selection):
        method, with_ion = selection.split()
        with_ion = with_ion == "with_ion"
        return _demo.dielectric_tensor.dielectric_tensor(method, with_ion)

    @staticmethod
    def dispersion(selection):
        if selection == "single_band":
            return _demo.dispersion.single_band()
        elif selection == "multiple_bands":
            return _demo.dispersion.multiple_bands()
        elif selection == "line":
            return _demo.dispersion.line_mode("no_labels")
        elif selection == "spin_polarized":
            return _demo.dispersion.spin_polarized_bands()
        elif selection == "phonon":
            return _demo.dispersion.phonon()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def dos(selection):
        structure, *projectors = selection.split()
        projectors = projectors[0] if len(projectors) > 0 else "no_projectors"
        if structure == "Sr2TiO4":
            return _demo.dos.Sr2TiO4(projectors)
        elif structure == "Fe3O4":
            return _demo.dos.Fe3O4(projectors)
        elif structure == "Ba2PbO4":
            return _demo.dos.Ba2PbO4(projectors)
        elif structure == "mislabeled_orbitals":
            return _demo.dos.mislabeled_orbitals()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def effective_coulomb(selection):
        if selection == "crpa":
            return _demo.effective_coulomb.crpa(two_center=False)
        elif selection == "crpa_two_center":
            return _demo.effective_coulomb.crpa(two_center=True)
        elif selection == "crpar":
            return _demo.effective_coulomb.crpar(two_center=False)
        elif selection == "crpar_two_center":
            return _demo.effective_coulomb.crpar(two_center=True)
        else:
            raise exception.NotImplemented()

    @staticmethod
    def elastic_modulus(selection):
        return _demo.elastic_modulus.elastic_modulus(selection)

    @staticmethod
    def electron_phonon_band_gap(selection):
        return _demo.electron_phonon.bandgap.bandgap(selection)

    @staticmethod
    def electron_phonon_chemical_potential(selection):
        return _demo.electron_phonon.chemical_potential.chemical_potential(selection)

    @staticmethod
    def electron_phonon_self_energy(selection):
        return _demo.electron_phonon.self_energy.self_energy(selection)

    @staticmethod
    def electron_phonon_transport(selection):
        return _demo.electron_phonon.transport.transport(selection)

    @staticmethod
    def electronic_minimization(selection=None):
        return _demo.electronic_minimization.electronic_minimization()

    @staticmethod
    def energy(selection, randomize: bool = False):
        if selection == "MD":
            return _demo.energy.MD(randomize)
        elif selection == "relax":
            return _demo.energy.relax(randomize)
        elif selection == "afqmc":
            return _demo.energy.afqmc()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def exciton_density():
        return _demo.exciton.density.Sr2TiO4()

    @staticmethod
    def exciton_eigenvector(selection):
        return _demo.exciton.eigenvector.Sr2TiO4()

    @staticmethod
    def force_constant(selection):
        if selection == "Sr2TiO4 all atoms":
            return _demo.force_constant.Sr2TiO4(use_selective_dynamics=False)
        if selection == "Sr2TiO4 selective dynamics":
            return _demo.force_constant.Sr2TiO4(use_selective_dynamics=True)
        else:
            raise exception.NotImplemented()

    @staticmethod
    def force(selection, randomize: bool = False):
        if selection == "Sr2TiO4":
            return _demo.force.Sr2TiO4(randomize)
        elif selection == "Fe3O4":
            return _demo.force.Fe3O4(randomize)
        else:
            raise exception.NotImplemented()

    @staticmethod
    def incar(selection):
        if selection == "Sr2TiO4":
            return _demo.incar.Sr2TiO4()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def internal_strain(selection):
        if selection == "Sr2TiO4":
            return _demo.internal_strain.Sr2TiO4()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def kpoint(selection):
        if selection == "qpoints":
            return _demo.kpoint.qpoints()
        mode, *labels = selection.split()
        labels = labels[0] if len(labels) > 0 else "no_labels"
        if mode[0] in ["l", b"l"[0]]:
            return _demo.kpoint.line_mode(mode, labels)
        else:
            return _demo.kpoint.grid(mode, labels)

    @staticmethod
    def local_moment(selection):
        return _demo.local_moment.local_moment(selection)

    @staticmethod
    def nics(selection):
        if selection == "on-a-grid":
            return _demo.nics.Sr2TiO4()
        if selection == "at-points":
            return _demo.nics.Fe3O4()

    @staticmethod
    def pair_correlation(selection):
        return _demo.pair_correlation.Sr2TiO4()

    @staticmethod
    def partial_density(selection):
        return _demo.partial_density.partial_density(selection)

    @staticmethod
    def piezoelectric_tensor(selection):
        if selection == "default":
            return _demo.piezoelectric_tensor.piezoelectric_tensor()
        elif selection == "as-slab":
            return _demo.piezoelectric_tensor.piezoelectric_tensor(selection)
        else:
            raise exception.NotImplemented()

    @staticmethod
    def polarization(selection):
        return _demo.polarization.polarization()

    @staticmethod
    def phonon_band(selection):
        return _demo.phonon.band.Sr2TiO4()

    @staticmethod
    def phonon_dos(selection):
        return _demo.phonon.dos.Sr2TiO4()

    @staticmethod
    def phonon_mode(selection):
        if selection == "dispersion":
            return _demo.phonon.mode.dispersion()
        return _demo.phonon.mode.Sr2TiO4()

    @staticmethod
    def potential(selection: str):
        parts = selection.split()
        if parts[0] == "Sr2TiO4":
            return _demo.potential.Sr2TiO4(parts[1])
        elif parts[0] == "Fe3O4":
            return _demo.potential.Fe3O4(*parts[1:])
        else:
            raise exception.NotImplemented()

    @staticmethod
    def projector(selection):
        if selection == "Sr2TiO4":
            return _demo.projector.Sr2TiO4(use_orbitals=True)
        elif selection == "Fe3O4":
            return _demo.projector.Fe3O4(use_orbitals=True)
        elif selection == "Ba2PbO4":
            return _demo.projector.Ba2PbO4(use_orbitals=True)
        elif selection == "without_orbitals":
            return _demo.projector.Sr2TiO4(use_orbitals=False)
        elif selection == "mislabeled_orbitals":
            return _demo.projector.mislabeled_orbitals()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def run_info(selection: str):
        if selection == "Sr2TiO4":
            return _demo.run_info.Sr2TiO4()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def stress(selection, randomize: bool = False):
        if selection == "Sr2TiO4":
            return _demo.stress.Sr2TiO4(randomize)
        elif selection == "Fe3O4":
            return _demo.stress.Fe3O4(randomize)
        else:
            raise exception.NotImplemented()

    @staticmethod
    def structure(selection):
        if selection == "BN":
            return _demo.structure.BN()
        elif selection == "Ca3AsBr3":
            return _demo.structure.Ca3AsBr3()
        elif selection == "Fe3O4":
            return _demo.structure.Fe3O4()
        elif selection == "SrTiO3":
            return _demo.structure.SrTiO3()
        elif selection == "Sr2TiO4":
            return _demo.structure.Sr2TiO4()
        elif selection == "Sr2TiO4 without ion types":
            return _demo.structure.Sr2TiO4(has_ion_types=False)
        elif selection == "ZnS":
            return _demo.structure.ZnS()
        elif selection == "Graphite":
            return _demo.structure.Graphite()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def stoichiometry(selection):
        if selection == "Sr2TiO4":
            return _demo.stoichiometry.Sr2TiO4()
        elif selection == "Sr2TiO4 without ion types":
            return _demo.stoichiometry.Sr2TiO4(has_ion_types=False)
        elif selection == "Fe3O4":
            return _demo.stoichiometry.Fe3O4()
        elif selection == "Ca2AsBr-CaBr2":  # test duplicate entries
            return _demo.stoichiometry.Ca3AsBr3()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def symmetry(selection):
        if selection == "CoO":
            return _demo.symmetry.CoO()
        elif selection == "AlP":
            return _demo.symmetry.AlP()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def velocity(selection):
        if selection == "Sr2TiO4":
            return _demo.velocity.Sr2TiO4()
        elif selection == "Fe3O4":
            return _demo.velocity.Fe3O4()
        else:
            raise exception.NotImplemented()

    @staticmethod
    def workfunction(selection):
        return _demo.workfunction.workfunction(selection)


@pytest.fixture(scope="session")
def raw_data():
    return RawDataFactory


class _ClosableData:
    """Array in memory that cannot be read anymore after its source is closed.

    An HDF5 dataset behaves in the same way when its file is closed."""

    def __init__(self, data, is_closed):
        self._data = data
        self._is_closed = is_closed

    def _open_data(self):
        if self._is_closed():
            raise RuntimeError(
                "The data is read after its source is closed. This fails for the data "
                "of an HDF5 file, so load it before or access the source again."
            )
        return self._data

    def __array__(self, *args, **kwargs):
        return np.array(self._open_data(), *args, **kwargs)

    def __getitem__(self, key):
        return self._open_data()[key]

    def __len__(self):
        return len(self._open_data())

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._open_data(), name)


def _make_closable(data, is_closed):
    "Copy raw data such that all its arrays, including linked ones, can be closed."
    if isinstance(data, np.ndarray):
        data = raw.VaspData(data)  # what py4vasp reads from a file
    if isinstance(data, raw.VaspData):
        if data.is_none() or data.ndim == 0:
            return data  # py4vasp loads scalars when it opens the file
        closable = copy.copy(data)
        closable._data = _ClosableData(data.data, is_closed)
        return closable
    if isinstance(data, list):
        return [_make_closable(item, is_closed) for item in data]
    if dataclasses.is_dataclass(data):
        closable = copy.copy(data)
        for field in dataclasses.fields(data):
            value = _make_closable(getattr(data, field.name), is_closed)
            object.__setattr__(closable, field.name, value)  # may be frozen
        return closable
    return data


@pytest.fixture(autouse=True)
def close_data_after_access(monkeypatch):
    """Data in memory becomes unreadable when its source is closed.

    Without it, a quantity that returns lazy data passes all tests using from_data and
    fails only for the user, who reads the data from a file."""

    @contextlib.contextmanager
    def access(self, quantity, selection=None):
        closed = False
        try:
            yield _make_closable(self._raw_data, lambda: closed)
        finally:
            closed = True

    monkeypatch.setattr(DataSource, "access", access)


@pytest.fixture
def write_calculation(tmp_path):
    """Write raw data to an HDF5 file and return the calculation reading it.

    The keys are the sources the data is written for."""

    def write_to_file(**raw_data_of_source):
        with h5py.File(tmp_path / DEFAULT_FILE, "w") as h5f:
            write(h5f, raw.Version(99, 99, 99))
            for source, data in raw_data_of_source.items():
                write(h5f, data, selection=source)
        return Calculation.from_path(tmp_path)

    return write_to_file


@pytest.fixture
def count_access(monkeypatch):
    "Count how often a function opens the source of a quantity."

    def count(quantity, function):
        original = quantity._source.access
        calls = []

        def access(*args, **kwargs):
            calls.append((args, kwargs))
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(quantity._source, "access", access)
            function()
        return len(calls)

    return count


@pytest.fixture
def batch_file(tmp_path):
    """A file storing three calculations in groups and the directories containing the
    same calculations written by themselves."""
    from py4vasp import demo

    selections = {"run_1": None, "magnets/Fe3O4": "collinear", "run 2, T=300K": "metal"}
    filename = tmp_path / "batch.h5"
    references = {}
    with h5py.File(filename, "w") as h5f:
        for number, (name, selection) in enumerate(selections.items()):
            calculation = demo.calculation(tmp_path / f"reference_{number}", selection)
            references[name] = calculation.path()
            group = h5f.create_group(name)
            # the data of the wave file is stored in the same group as everything else
            generator = demo._find_generator(selection)
            demo._write_calculation_data(generator, group, waveh5f=group)
    return filename, references
