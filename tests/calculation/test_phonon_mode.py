# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
import shutil
import types

import h5py
import numpy as np
import pytest

import py4vasp
from py4vasp import _demo, exception, raw
from py4vasp._calculation.kpoint import Kpoint
from py4vasp._calculation.phonon_mode import PhononMode, PhononModeHandler
from py4vasp._calculation.structure import Structure
from py4vasp._demo import showcase
from py4vasp._demo.phonon import mode as phonon_mode_demo
from py4vasp._raw.models import PhononModeModel
from py4vasp._util import convert, masses


@pytest.fixture
def phonon_mode(raw_data):
    raw_mode = raw_data.phonon_mode("default")
    mode = PhononMode.from_data(raw_mode)
    mode.ref = types.SimpleNamespace()
    mode.ref.structure = Structure.from_data(raw_mode.structure)
    mode.ref.frequencies = raw_mode.frequencies.flatten().view(np.complex128)
    mode.ref.eigenvectors = raw_mode.eigenvectors
    mode.ref.raw_data = raw_mode
    return mode


def test_read(phonon_mode, Assert):
    actual = phonon_mode.read()
    Assert.same_structure(actual["structure"], phonon_mode.ref.structure.read())
    Assert.allclose(actual["frequencies"], phonon_mode.ref.frequencies)
    Assert.allclose(actual["eigenvectors"], phonon_mode.ref.eigenvectors)


def test_frequencies(phonon_mode, Assert):
    Assert.allclose(phonon_mode.frequencies(), phonon_mode.ref.frequencies)


def test_print(phonon_mode, format_):
    actual, _ = format_(phonon_mode)
    expected_text = """\
 Eigenvalues of the dynamical matrix
 -----------------------------------
   1 f  =   76.463537 THz   480.434572 2PiTHz 2550.569965 cm-1   316.227766 meV
   2 f  =   74.134150 THz   465.798600 2PiTHz 2472.869329 cm-1   306.594194 meV
   3 f  =   71.729156 THz   450.687578 2PiTHz 2392.646712 cm-1   296.647939 meV
   4 f  =   69.240678 THz   435.052008 2PiTHz 2309.639335 cm-1   286.356421 meV
   5 f  =   66.659366 THz   418.833150 2PiTHz 2223.535345 cm-1   275.680975 meV
   6 f  =   63.973985 THz   401.960402 2PiTHz 2133.959934 cm-1   264.575131 meV
   7 f  =   61.170830 THz   384.347658 2PiTHz 2040.455972 cm-1   252.982213 meV
   8 f  =   58.232895 THz   365.888069 2PiTHz 1942.456214 cm-1   240.831892 meV
   9 f  =   55.138641 THz   346.446297 2PiTHz 1839.242158 cm-1   228.035085 meV
  10 f  =   51.860094 THz   325.846580 2PiTHz 1729.880715 cm-1   214.476106 meV
  11 f  =   48.359787 THz   303.853503 2PiTHz 1613.122084 cm-1   200.000000 meV
  12 f  =   44.585521 THz   280.139088 2PiTHz 1487.225077 cm-1   184.390889 meV
  13 f  =   40.460701 THz   254.222080 2PiTHz 1349.634766 cm-1   167.332005 meV
  14 f  =   35.864578 THz   225.343789 2PiTHz 1196.323356 cm-1   148.323970 meV
  15 f  =   30.585415 THz   192.173829 2PiTHz 1020.227986 cm-1   126.491106 meV
  16 f  =   24.179893 THz   151.926751 2PiTHz  806.561042 cm-1   100.000000 meV
  17 f  =   15.292707 THz    96.086914 2PiTHz  510.113993 cm-1    63.245553 meV
  18 f/i=   10.813577 THz    67.943709 2PiTHz  360.705064 cm-1    44.721360 meV
  19 f/i=   21.627154 THz   135.887418 2PiTHz  721.410127 cm-1    89.442719 meV
  20 f/i=   28.610036 THz   179.762157 2PiTHz  954.335895 cm-1   118.321596 meV
  21 f/i=   34.195533 THz   214.856872 2PiTHz 1140.649564 cm-1   141.421356 meV
"""
    assert actual == {"text/plain": expected_text}


def test_to_database(phonon_mode):
    handler = PhononModeHandler.from_data(phonon_mode.ref.raw_data)
    db_data: PhononModeModel = handler.to_database()
    assert isinstance(db_data, PhononModeModel)
    assert db_data.frequencies_real_max == float(
        np.max(phonon_mode.ref.frequencies.real)
    )
    assert db_data.frequencies_imag_max == float(
        np.max(phonon_mode.ref.frequencies.imag)
    )


def test_to_database_stores_the_phonon_setup(raw_data):
    raw_mode = raw_data.phonon_mode("default")
    # VASP pads fixed-length strings with blanks
    raw_mode.method = raw.VaspData(np.array(b"finite differences   "))
    raw_mode.num_modes = raw.VaspData(np.array(21))
    db_data = PhononModeHandler.from_data(raw_mode).to_database()
    assert db_data.method == "finite differences"
    assert db_data.num_modes == 21
    assert type(db_data.num_modes) is int


@pytest.mark.parametrize("selection", ("default", "dispersion"))
def test_to_database_without_setup_leaves_it_empty(raw_data, selection):
    raw_mode = raw_data.phonon_mode(selection)
    raw_mode.method = raw.VaspData(None)
    raw_mode.num_modes = raw.VaspData(None)
    db_data = PhononModeHandler.from_data(raw_mode).to_database()
    assert db_data.method is None
    assert db_data.num_modes is None


@pytest.mark.parametrize("selection", ("default", "dispersion"))
def test_to_database_without_frequencies_is_empty(raw_data, selection):
    # VASP writes the setup of the phonons for a run without a dispersion too, so
    # the setup alone must not turn a missing quantity into a record
    raw_mode = raw_data.phonon_mode(selection)
    raw_mode.frequencies = raw.VaspData(None)
    raw_mode.method = raw.VaspData(np.array(b"finite differences"))
    db_data = PhononModeHandler.from_data(raw_mode).to_database()
    assert db_data == PhononModeModel()


def test_to_database_dispatch(phonon_mode):
    """The standalone dispatcher keys the result by the full quantity name."""
    result = phonon_mode._to_database()
    assert set(result) == {"phonon_mode"}


def test_to_database_in_calculation(tmp_path):
    """Collecting a group member at the calculation level keys it ``<group>_<member>``
    (``phonon_mode``), not the doubled ``phonon_phonon_mode``."""
    with h5py.File(tmp_path / "vaspout.h5", "w") as h5f:
        py4vasp._raw.write.write(h5f, raw.Version(99, 99, 99))
        py4vasp._raw.write.write(h5f, phonon_mode_demo.Sr2TiO4())
    properties = py4vasp.Calculation.from_path(tmp_path)._to_database().properties
    assert "phonon_mode" in properties
    assert "phonon_phonon_mode" not in properties


def test_print_writes_to_stdout(phonon_mode, capsys):
    assert phonon_mode.print() is None
    assert capsys.readouterr().out == str(phonon_mode) + "\n"


def test_selections(phonon_mode, raw_data):
    # VASP stores the real and the imaginary part of the frequency of every mode
    number_modes, _ = np.shape(raw_data.phonon_mode("default").frequencies)
    assert number_modes > 2
    modes = [str(index + 1) for index in range(number_modes)]
    expected = {"phonon_mode": ["default", "dispersion"], "mode": modes}
    assert phonon_mode.selections() == expected


@pytest.fixture
def translation_mode(raw_data):
    """A phonon mode whose first eigenvector moves every atom by the same amount.

    VASP weights the eigenvectors with the square root of the mass, so translating the
    whole crystal along x does not give every atom the same eigenvector but one that is
    proportional to sqrt(mass). Undoing that weighting has to bring back the uniform
    displacement, which is what makes this pattern a useful reference.
    """
    raw_mode = raw_data.phonon_mode("default")
    number_modes = len(raw_mode.eigenvectors)
    elements = Structure.from_data(raw_mode.structure).read()["elements"]
    mass = masses.of(elements)
    translation = np.zeros((len(mass), 3))
    translation[:, 0] = np.sqrt(mass / np.sum(mass))
    eigenvectors = np.eye(number_modes)
    eigenvectors[0] = translation.flatten()
    raw_mode = dataclasses.replace(raw_mode, eigenvectors=eigenvectors)
    mode = PhononModeHandler.from_data(raw_mode)
    mode.ref = types.SimpleNamespace()
    mode.ref.masses = mass
    mode.ref.uniform_displacement = 1 / np.sqrt(np.sum(mass))
    mode.ref.eigenvectors = eigenvectors
    return mode


def test_displacements_undo_the_mass_weighting(translation_mode, Assert):
    actual = translation_mode.displacements()[0]
    expected = np.zeros_like(actual)
    expected[:, 0] = translation_mode.ref.uniform_displacement
    Assert.allclose(actual, expected)


def test_displacements_are_normalized_to_unit_normal_coordinate(
    translation_mode, Assert
):
    # the normal coordinate Q^2 = sum_i m_i u_i^2 is what sets the energy of a mode, so
    # every pattern is scaled to Q = 1 and displace only multiplies the physical scale
    displacements = translation_mode.displacements()
    mass = translation_mode.ref.masses[:, np.newaxis]
    normal_coordinate = np.sum(mass * displacements**2, axis=(1, 2))
    Assert.allclose(normal_coordinate, np.ones(len(displacements)))


def test_displacements_read_both_eigenvector_shapes(translation_mode, Assert):
    # VASP writes the eigenvectors as (mode, atom, direction) whereas the demo data
    # flattens the two trailing axes; both describe the same displacement
    flat = translation_mode.ref.eigenvectors
    raw_mode = dataclasses.replace(
        translation_mode._raw_phonon_mode,
        eigenvectors=flat.reshape(len(flat), -1, 3),
    )
    nested = PhononModeHandler.from_data(raw_mode)
    Assert.allclose(nested.displacements(), translation_mode.displacements())


def test_displacements_accept_custom_masses(translation_mode, Assert):
    # with all masses equal to one, undoing the weighting leaves the eigenvectors
    number_atoms = len(translation_mode.ref.masses)
    actual = translation_mode.displacements(masses={f"1:{number_atoms}": 1.0})
    expected = translation_mode.ref.eigenvectors.reshape(-1, number_atoms, 3)
    Assert.allclose(actual, expected)


def per_atom(masses_):
    # the mass of every atom keyed by its index counted from 1
    return {str(i + 1): float(mass) for i, mass in enumerate(masses_)}


def heavy_oxygen(translation_mode):
    elements = Structure.from_data(translation_mode._raw_phonon_mode.structure)
    elements = np.array(elements.read()["elements"])
    return np.where(elements == "O", 17.999, translation_mode.ref.masses)


def test_displacements_accept_masses_per_element(translation_mode, Assert):
    actual = translation_mode.displacements(masses={"O": 17.999})
    expected = translation_mode.displacements(
        masses=per_atom(heavy_oxygen(translation_mode))
    )
    Assert.allclose(actual, expected)


def test_displacements_accept_masses_per_atom(translation_mode, Assert):
    heavy_fourth_atom = translation_mode.ref.masses.copy()
    heavy_fourth_atom[3] = 17.999
    actual = translation_mode.displacements(masses={"4": 17.999})
    Assert.allclose(
        actual, translation_mode.displacements(masses=per_atom(heavy_fourth_atom))
    )


@pytest.fixture
def mode_handler(raw_data):
    raw_mode = raw_data.phonon_mode("default")
    handler = PhononModeHandler.from_data(raw_mode)
    handler.ref = types.SimpleNamespace()
    handler.ref.structure = Structure.from_data(raw_mode.structure)
    handler.ref.masses = masses.of(handler.ref.structure.read()["elements"])
    handler.ref.frequencies = raw_mode.frequencies.flatten().view(np.complex128)
    handler.ref.raw_mode = raw_mode
    return handler


def get_displacement(handler, raw_structure):
    """How far every atom moved from the equilibrium structure in Å."""
    displaced = Structure.from_data(raw_structure)
    return displaced.cartesian_positions() - handler.ref.structure.cartesian_positions()


def get_normal_coordinate(handler, displacement):
    """The mass-weighted amplitude Q = sqrt(sum_i m_i u_i²) in Å sqrt(amu)."""
    return np.sqrt(np.sum(handler.ref.masses[:, np.newaxis] * displacement**2))


@pytest.fixture
def dispersion_mode(raw_data):
    raw_mode = raw_data.phonon_mode("dispersion")
    mode = PhononMode.from_data(raw_mode)
    mode.ref = types.SimpleNamespace()
    mode.ref.raw_data = raw_mode
    mode.ref.structure = Structure.from_data(raw_mode.structure)
    mode.ref.frequencies_THz = np.array(raw_mode.frequencies)
    mode.ref.eigenvectors = convert.to_complex(np.array(raw_mode.eigenvectors))
    mode.ref.qpoints = np.array(raw_mode.qpoints.coordinates)
    return mode


def test_dispersion_frequencies_are_energies(dispersion_mode, Assert):
    # VASP reports a dispersion in THz and marks an unstable mode with a negative
    # frequency, where the modes of the zone centre are complex energies in eV
    in_THz = dispersion_mode.ref.frequencies_THz
    actual = dispersion_mode.frequencies()
    assert actual.shape == in_THz.shape
    Assert.allclose(np.abs(actual) * convert.EV_TO_THZ, np.abs(in_THz))
    assert np.all(actual.imag[in_THz < 0] > 0)
    assert np.all(actual.imag[in_THz > 0] == 0)


def test_dispersion_read(dispersion_mode, Assert):
    actual = dispersion_mode.read()
    Assert.same_structure(actual["structure"], dispersion_mode.ref.structure.read())
    Assert.allclose(actual["frequencies"], dispersion_mode.frequencies())
    Assert.allclose(actual["eigenvectors"], dispersion_mode.ref.eigenvectors)
    Assert.allclose(actual["qpoints"], dispersion_mode.ref.qpoints)


def test_dispersion_print(dispersion_mode, format_):
    actual, _ = format_(dispersion_mode)
    reference = """\
phonon dispersion:
    20 q-points
    21 modes
    Sr2TiO4"""
    assert actual == {"text/plain": reference}


def test_dispersion_to_view(dispersion_mode, Assert):
    view = dispersion_mode.plot("dispersion")
    Assert.same_structure_view(view, dispersion_mode.ref.structure.plot())
    phonon = view.phonon
    number_qpoints, number_modes = dispersion_mode.ref.frequencies_THz.shape
    number_atoms = len(dispersion_mode.ref.structure.read()["elements"])
    assert np.shape(phonon.displacements) == (
        number_qpoints,
        number_modes,
        number_atoms,
        3,
    )
    Assert.allclose(phonon.qpoints, dispersion_mode.ref.qpoints)
    expected = dispersion_mode.ref.frequencies_THz / convert.EV_TO_THZ
    Assert.allclose(phonon.frequencies, expected)
    Assert.allclose(phonon.supercell_matrix, np.eye(3))
    Assert.allclose(phonon.primitive_index, np.arange(number_atoms))
    labels = Kpoint.from_data(dispersion_mode.ref.raw_data.qpoints).labels()
    expected = [[index, label] for index, label in enumerate(labels) if label] or None
    assert phonon.path_labels == expected


def test_dispersion_to_view_selects_the_mode(dispersion_mode, Assert):
    # the modes are counted per q point, so the selection must not pick up the number
    # of q points as the number of modes
    phonon = dispersion_mode.plot("dispersion(4)").phonon
    number_qpoints = len(dispersion_mode.ref.qpoints)
    number_atoms = len(dispersion_mode.ref.structure.read()["elements"])
    assert np.shape(phonon.displacements) == (number_qpoints, 1, number_atoms, 3)
    expected = dispersion_mode.ref.frequencies_THz[:, [3]] / convert.EV_TO_THZ
    Assert.allclose(phonon.frequencies, expected)


def test_dispersion_to_view_normalizes_every_mode(dispersion_mode, Assert):
    # a complex eigenvector has to be scaled by its magnitude, mode by mode
    phonon = dispersion_mode.plot("dispersion").phonon
    elements = dispersion_mode.ref.structure.read()["elements"]
    mass = masses.of(elements)[:, np.newaxis]
    displacements = np.array(phonon.displacements)
    normal_coordinate = np.sum(mass * np.abs(displacements) ** 2, axis=(-2, -1))
    Assert.allclose(normal_coordinate, np.ones_like(normal_coordinate))


def test_dispersion_without_labels_has_no_path_labels(raw_data):
    # a KPOINTS file need not name the high symmetry points of the path
    raw_mode = raw_data.phonon_mode("dispersion")
    raw_mode.qpoints = _demo.kpoint.line_mode("explicit", "no_labels")
    mode = PhononMode.from_data(raw_mode)
    assert mode.plot("dispersion").phonon.path_labels is None


def test_displace_raises_error_for_a_dispersion(dispersion_mode):
    with pytest.raises(exception.NotImplemented, match="dispersion"):
        dispersion_mode.displace("dispersion(4)")


def test_to_view(mode_handler, Assert):
    view = mode_handler.to_view()
    Assert.same_structure_view(view, mode_handler.ref.structure.plot())
    phonon = view.phonon
    Assert.allclose(phonon.displacements, mode_handler.displacements()[np.newaxis])
    Assert.allclose(phonon.qpoints, np.zeros((1, 3)))
    Assert.allclose(phonon.supercell_matrix, np.eye(3))
    number_atoms = len(mode_handler.ref.masses)
    Assert.allclose(phonon.primitive_index, np.arange(number_atoms))
    assert phonon.path_labels == [[0, "\u0393"]]


def test_to_view_reports_the_frequency_in_eV(mode_handler, Assert):
    # the viewer draws a real frequency and puts an unstable mode below zero, where
    # VASP reports it as an imaginary energy; the magnitude is the energy in eV
    frequencies = mode_handler.ref.frequencies
    expected = np.where(
        frequencies.imag != 0, -np.abs(frequencies.imag), frequencies.real
    )
    phonon = mode_handler.to_view().phonon
    Assert.allclose(phonon.frequencies, expected[np.newaxis])


def test_to_view_undoes_the_mass_weighting(translation_mode, Assert):
    # the viewer knows no masses, so passing VASP's eigenvectors would animate a rigid
    # translation as if the heavy atoms moved further than the light ones
    phonon = translation_mode.to_view().phonon
    translation = np.array(phonon.displacements)[0, 0]
    number_atoms = len(translation_mode.ref.masses)
    expected = np.zeros((number_atoms, 3))
    expected[:, 0] = translation_mode.ref.uniform_displacement
    Assert.allclose(translation, expected)


def test_to_view_accepts_custom_masses(translation_mode, Assert):
    number_atoms = len(translation_mode.ref.masses)
    phonon = translation_mode.to_view(masses={f"1:{number_atoms}": 1.0}).phonon
    expected = translation_mode.ref.eigenvectors.reshape(-1, number_atoms, 3)
    Assert.allclose(np.array(phonon.displacements)[0], expected)


def test_to_view_supercell(mode_handler, Assert):
    view = mode_handler.to_view(supercell=2)
    Assert.same_structure_view(view, mode_handler.ref.structure.plot(supercell=2))


def test_to_view_selects_a_single_mode(mode_handler, Assert):
    phonon = mode_handler.to_view("4").phonon
    expected = mode_handler.displacements()[3]
    Assert.allclose(phonon.displacements, expected[np.newaxis, np.newaxis])
    expected_frequency = mode_handler._signed_frequencies()[3]
    Assert.allclose(phonon.frequencies, [[expected_frequency]])


def test_to_view_selects_several_modes(mode_handler, Assert):
    phonon = mode_handler.to_view("4, 6").phonon
    expected = mode_handler.displacements()[[3, 5]]
    Assert.allclose(phonon.displacements, expected[np.newaxis])
    expected_frequencies = mode_handler._signed_frequencies()[[3, 5]]
    Assert.allclose(phonon.frequencies, expected_frequencies[np.newaxis])


def test_to_view_without_selection_shows_every_mode(mode_handler, Assert):
    # unlike a displacement, an animation needs no energy scale, so the modes that
    # translate the crystal are shown like any other
    phonon = mode_handler.to_view().phonon
    number_modes = len(mode_handler.ref.frequencies)
    assert np.shape(phonon.displacements)[1] == number_modes


@pytest.mark.parametrize("selection", ["1:2", "1 + 2"])
def test_to_view_raises_error_for_ranges_and_operations(mode_handler, selection):
    with pytest.raises(exception.IncorrectUsage, match="single mode"):
        mode_handler.to_view(selection)


def test_to_view_raises_error_for_mode_outside_the_range(mode_handler):
    number_modes = len(mode_handler.ref.frequencies)
    with pytest.raises(exception.IncorrectUsage, match="not a phonon mode"):
        mode_handler.to_view(str(number_modes + 1))


def test_public_to_view_selects_the_mode(phonon_mode, Assert):
    number_atoms = len(phonon_mode.ref.structure.read()["elements"])
    view = phonon_mode.plot("4")
    assert np.shape(view.phonon.displacements) == (1, 1, number_atoms, 3)


def test_plot_is_alias_of_to_view(phonon_mode, Assert):
    Assert.same_structure_view(phonon_mode.plot(), phonon_mode.to_view())


def test_displace_without_amplitude_keeps_the_structure(mode_handler, Assert):
    actual = Structure.from_data(mode_handler.displace("4", amplitude=0.0))
    Assert.same_structure(actual.read(), mode_handler.ref.structure.read())


def test_displace_keeps_cell_and_elements(mode_handler, Assert):
    actual = Structure.from_data(mode_handler.displace("4", amplitude=0.5)).read()
    expected = mode_handler.ref.structure.read()
    Assert.allclose(actual["lattice_vectors"], expected["lattice_vectors"])
    assert actual["elements"] == expected["elements"]


def test_displace_follows_the_displacement_pattern(mode_handler, Assert):
    actual = get_displacement(mode_handler, mode_handler.displace("4", amplitude=0.5))
    pattern = mode_handler.displacements()[3]
    # displace stores the positions in direct coordinates, so comparing the Cartesian
    # displacement means converting back and forth through the lattice vectors
    Assert.allclose(
        actual / get_normal_coordinate(mode_handler, actual), pattern, tolerance=100
    )


def test_amplitude_one_displaces_by_the_energy_of_the_mode(mode_handler, Assert):
    # the amplitude is the normal coordinate in units where 1 puts the harmonic energy
    # ½ω²Q² of the mode at ħω, so that a frozen-phonon scan is a scan in units of ħω
    displacement = get_displacement(mode_handler, mode_handler.displace("4"))
    normal_coordinate = get_normal_coordinate(mode_handler, displacement)
    frequency = np.abs(mode_handler.ref.frequencies[3])
    energy = 0.5 * frequency**2 / convert.HBAR_SQUARED * normal_coordinate**2
    # the normal coordinate is recovered from positions stored in direct coordinates,
    # so it carries the rounding of the conversion through the lattice vectors
    Assert.allclose(energy, frequency, tolerance=100)


def test_displace_scales_the_normal_coordinate_with_the_amplitude(mode_handler, Assert):
    frequency = np.abs(mode_handler.ref.frequencies[3])
    expected = np.sqrt(2 * convert.HBAR_SQUARED / frequency)
    for amplitude in (0.25, 1.0, 2.0):
        displacement = get_displacement(
            mode_handler, mode_handler.displace("4", amplitude)
        )
        actual = get_normal_coordinate(mode_handler, displacement)
        Assert.allclose(actual, amplitude * expected, tolerance=100)


def test_negative_amplitude_displaces_to_the_other_side(mode_handler, Assert):
    # a frozen-phonon scan needs both sides of the minimum, in particular for the double
    # well an unstable mode produces
    forward = get_displacement(mode_handler, mode_handler.displace("6", 0.7))
    backward = get_displacement(mode_handler, mode_handler.displace("6", -0.7))
    Assert.allclose(backward, -forward)


def test_displace_uses_the_magnitude_of_an_imaginary_frequency(mode_handler, Assert):
    # an unstable mode lowers the energy, so ½ω²Q² is negative; taking the magnitude of
    # the frequency makes the amplitude of the soft mode the one a frozen-phonon scan
    # of a stable mode of the same magnitude would use
    frequency = np.abs(mode_handler.ref.frequencies[3])
    stable = _mode_with_frequency(mode_handler, complex(frequency, 0.0))
    unstable = _mode_with_frequency(mode_handler, complex(0.0, frequency))
    expected = get_displacement(mode_handler, stable.displace("4", 0.5))
    actual = get_displacement(mode_handler, unstable.displace("4", 0.5))
    Assert.allclose(actual, expected)


def _mode_with_frequency(mode_handler, frequency):
    frequencies = np.array(mode_handler.ref.frequencies)
    frequencies[3] = frequency
    raw_mode = dataclasses.replace(
        mode_handler.ref.raw_mode,
        frequencies=frequencies.view(np.float64).reshape(-1, 2),
    )
    return PhononModeHandler.from_data(raw_mode)


def test_displace_normalizes_the_eigenvector(mode_handler, Assert):
    # VASP normalizes its eigenvectors, so the amplitude may not depend on the length
    # of the eigenvector even if some other source of the data leaves it unnormalized
    eigenvectors = np.array(mode_handler.ref.raw_mode.eigenvectors)
    eigenvectors[3] *= 3.0
    stretched = PhononModeHandler.from_data(
        dataclasses.replace(mode_handler.ref.raw_mode, eigenvectors=eigenvectors)
    )
    actual = get_displacement(mode_handler, stretched.displace("4", 0.5))
    expected = get_displacement(mode_handler, mode_handler.displace("4", 0.5))
    Assert.allclose(actual, expected)


def test_displace_selects_several_modes(mode_handler, Assert):
    actual = mode_handler.displace("4, 6", amplitude=0.5)
    assert sorted(actual) == ["4", "6"]
    for label in actual:
        expected = mode_handler.displace(label, amplitude=0.5)
        Assert.allclose(actual[label].positions, expected.positions)


def test_displace_without_selection_takes_every_mode_with_a_frequency(mode_handler):
    # the modes that translate the crystal have no energy scale, so they are skipped
    # instead of raising an error when the user did not select a particular mode
    actual = mode_handler.displace(amplitude=0.5)
    number_modes = len(mode_handler.ref.frequencies)
    assert sorted(actual, key=int) == [str(mode + 1) for mode in range(number_modes)]
    acoustic = _mode_with_frequency(mode_handler, complex(0.0, 0.0))
    assert "4" not in acoustic.displace(amplitude=0.5)


def test_displace_raises_error_for_mode_without_frequency(mode_handler):
    # a mode of zero frequency translates the crystal, which costs no energy, so there
    # is no amplitude at which the energy of the mode is ħω
    acoustic = _mode_with_frequency(mode_handler, complex(0.0, 0.0))
    with pytest.raises(exception.IncorrectUsage) as error:
        acoustic.displace("4", 0.5)
    assert "4" in str(error.value)


def test_displace_raises_error_for_frequency_below_the_threshold(mode_handler):
    # VASP reports the translations with a small numerical frequency rather than zero,
    # which would otherwise displace the atoms by an arbitrarily large distance
    almost_acoustic = _mode_with_frequency(mode_handler, complex(1e-9, 0.0))
    with pytest.raises(exception.IncorrectUsage):
        almost_acoustic.displace("4", 0.5)


def test_minimum_frequency_decides_which_modes_are_translations(mode_handler, Assert):
    # how far above zero VASP puts the translations depends on the calculation, so the
    # user has to be able to move the threshold in either direction
    frequency = np.abs(mode_handler.ref.frequencies[3])
    almost_acoustic = _mode_with_frequency(mode_handler, complex(1e-4, 0.0))
    with pytest.raises(exception.IncorrectUsage):
        almost_acoustic.displace("4", 0.5, minimum_frequency=1e-3)
    displaced = almost_acoustic.displace("4", 0.5, minimum_frequency=1e-5)
    assert len(get_displacement(mode_handler, displaced)) == 7
    # raising the threshold above a mode also removes it from an empty selection
    assert "4" in mode_handler.displace(amplitude=0.5, minimum_frequency=frequency / 2)
    assert "4" not in mode_handler.displace(amplitude=0.5, minimum_frequency=frequency)


def test_displace_raises_error_for_negative_minimum_frequency(mode_handler):
    # the threshold is compared to the magnitude of the frequency, so a negative value
    # would let a mode of zero frequency through and displace the atoms by infinity
    with pytest.raises(exception.IncorrectUsage) as error:
        mode_handler.displace("4", 0.5, minimum_frequency=-1.0)
    assert "-1.0" in str(error.value)


def test_public_displace_passes_the_minimum_frequency_on(phonon_mode):
    frequency = np.abs(phonon_mode.ref.frequencies[3])
    assert "4" in phonon_mode.displace(amplitude=0.5, minimum_frequency=frequency / 2)
    assert "4" not in phonon_mode.displace(amplitude=0.5, minimum_frequency=frequency)


@pytest.mark.parametrize("selection", ("0", "22", "100", "x"))
def test_displace_raises_error_for_mode_out_of_range(mode_handler, selection):
    with pytest.raises(exception.IncorrectUsage) as error:
        mode_handler.displace(selection, 0.5)
    assert selection in str(error.value)
    assert "1 to 21" in str(error.value)


@pytest.mark.parametrize("selection", ("1:3", "1 + 2"))
def test_displace_raises_error_for_ranges_and_operations(mode_handler, selection):
    # both are valid py4vasp selection syntax, so the error has to say that displace
    # does not implement them rather than that they are not modes
    with pytest.raises(exception.IncorrectUsage) as error:
        mode_handler.displace(selection, 0.5)
    assert "one by one" in str(error.value)


def test_displace_accepts_masses_per_element(mode_handler, Assert):
    elements = np.array(mode_handler.ref.structure.read()["elements"])
    heavy_oxygen = np.where(elements == "O", 17.999, mode_handler.ref.masses)
    actual = mode_handler.displace("4", 0.5, masses={"O": 17.999})
    expected = mode_handler.displace("4", 0.5, masses=per_atom(heavy_oxygen))
    Assert.allclose(actual, expected)


def test_displace_raises_error_for_a_list_of_masses(mode_handler):
    with pytest.raises(exception.IncorrectUsage) as error:
        mode_handler.displace("4", 0.5, masses=list(mode_handler.ref.masses))
    assert '{"4": 17.999}' in str(error.value)


@pytest.mark.parametrize("wrong_mass", (0.0, -1.0))
def test_displace_raises_error_for_nonpositive_mass(mode_handler, wrong_mass):
    # dividing by the square root of the mass would fill the structure with nan
    with pytest.raises(exception.IncorrectUsage):
        mode_handler.displace("4", 0.5, masses={"3": wrong_mass})


def test_displace_raises_error_for_unknown_element(raw_data):
    raw_mode = raw_data.phonon_mode("default")
    structure = dataclasses.replace(
        raw_mode.structure,
        stoichiometry=raw.Stoichiometry(number_ion_types=[7], ion_types=["Xx"]),
    )
    mode = PhononModeHandler.from_data(
        dataclasses.replace(raw_mode, structure=structure)
    )
    with pytest.raises(exception.IncorrectUsage) as error:
        mode.displace("4", 0.5)
    assert "Xx" in str(error.value)


def test_displace_returns_a_structure(phonon_mode, Assert):
    displaced = phonon_mode.displace("4", amplitude=0.5)
    assert isinstance(displaced, Structure)
    expected = PhononModeHandler.from_data(phonon_mode.ref.raw_data).displace("4", 0.5)
    Assert.allclose(displaced.positions(), expected.positions)


def test_displace_returns_dictionary_of_structures(phonon_mode):
    actual = phonon_mode.displace("4, 6", amplitude=0.5)
    assert sorted(actual) == ["4", "6"]
    assert all(isinstance(structure, Structure) for structure in actual.values())


def test_displace_passes_the_masses_on(phonon_mode, Assert):
    # the public class has to forward the masses; with all of them equal the atoms move
    # differently than with the standard atomic weights
    default_ = phonon_mode.displace("4", amplitude=0.5)
    custom = phonon_mode.displace("4", amplitude=0.5, masses={"1:7": 1.0})
    assert not np.allclose(default_.positions(), custom.positions())
    handler = PhononModeHandler.from_data(phonon_mode.ref.raw_data)
    expected = handler.displace("4", 0.5, masses={"1:7": 1.0})
    Assert.allclose(custom.positions(), expected.positions)


def test_displaced_structure_outlives_the_file(tmp_path, Assert):
    # the raw structure must not reference the HDF5 file, because py4vasp closes it as
    # soon as displace returns; reading it afterwards would raise a low-level error
    path = tmp_path / "calculation"
    calculation = py4vasp.demo.calculation(path)
    displaced = calculation.phonon.mode.displace("4", amplitude=0.5)
    shutil.rmtree(path)
    assert len(displaced.read()["elements"]) == 7
    assert "Sr" in displaced.to_POSCAR()


def test_acoustic_modes_of_the_showcase_move_every_atom_equally(Assert):
    # the showcase weights its eigenvectors with the masses py4vasp looks up, so undoing
    # the weighting has to give back the rigid translation the acoustic modes are
    handler = PhononModeHandler.from_data(showcase.phonon.mode_Sr2TiO4())
    displacement = handler.displacements()[0]
    Assert.allclose(displacement, np.broadcast_to(displacement[0], displacement.shape))


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.phonon_mode("Sr2TiO4")
    parameters = {"displace": {"selection": "4", "amplitude": 0.5}}
    check_factory_methods(
        PhononMode, data, parameters=parameters, skip_methods=["selections"]
    )


def make_modes(raw_data, frequencies):
    """A phonon mode quantity with the given complex frequencies in eV."""
    raw_mode = raw_data.phonon_mode("default")
    complex_frequencies = np.array(frequencies, dtype=np.complex128)
    pairs = complex_frequencies.view(np.float64).reshape(-1, 2)
    return PhononMode.from_data(
        dataclasses.replace(raw_mode, frequencies=raw.VaspData(pairs))
    )


def test_degenerate_groups(raw_data):
    modes = make_modes(raw_data, [0.010, 0.020, 0.020, 0.020, 0.030])
    assert modes.degenerate_groups() == [[0], [1, 2, 3], [4]]


def test_degenerate_groups_are_ordered_by_frequency(raw_data):
    modes = make_modes(raw_data, [0.030, 0.010, 0.030])
    assert modes.degenerate_groups() == [[1], [0, 2]]


def test_degenerate_groups_tolerance(raw_data):
    # the two modes differ by 0.5 micro-eV, which the default tolerance treats as the
    # numerical noise of a diagonalization rather than as two distinct vibrations
    modes = make_modes(raw_data, [0.010, 0.0100005, 0.030])
    assert modes.degenerate_groups() == [[0, 1], [2]]
    assert modes.degenerate_groups(tolerance=1e-7) == [[0], [1], [2]]


def test_degenerate_groups_of_distinct_modes(raw_data):
    modes = make_modes(raw_data, [0.010, 0.020, 0.030])
    assert modes.degenerate_groups() == [[0], [1], [2]]


def test_degenerate_groups_separate_imaginary_from_real(raw_data):
    # an unstable mode is not degenerate with a stable one of the same magnitude
    modes = make_modes(raw_data, [0.02, 0.02j])
    assert modes.degenerate_groups() == [[1], [0]]


def test_degenerate_groups_negative_tolerance_raises_error(raw_data):
    modes = make_modes(raw_data, [0.010, 0.020])
    with pytest.raises(exception.IncorrectUsage):
        modes.degenerate_groups(tolerance=-1e-3)


def test_degenerate_groups_of_dispersion_raises_error(raw_data):
    modes = PhononMode.from_data(raw_data.phonon_mode("dispersion"))
    with pytest.raises(exception.NotImplemented):
        modes.degenerate_groups()


def test_missing_default_source_names_dispersion(tmp_path):
    # a dispersion calculation stores its modes only under the "dispersion" source;
    # the error must point there instead of suggesting that VASP failed
    path = tmp_path / "calculation"
    calculation = py4vasp.demo.calculation(path)
    with h5py.File(path / "vaspout.h5", "a") as h5f:
        del h5f["results/linear_response/dynmat/eigenvalues"]
        del h5f["results/linear_response/dynmat/eigenvectors"]
    with pytest.raises(exception.NoData) as error:
        calculation.phonon.mode.read()
    message = str(error.value)
    assert "results/linear_response/dynmat/eigenvalues" in message
    assert 'selection="dispersion"' in message
    assert "VASP calculation already finished" not in message
