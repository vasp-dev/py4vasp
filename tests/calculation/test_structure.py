# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
import pathlib
import re
import types

import numpy as np
import pytest

from py4vasp import exception, raw
from py4vasp._calculation import _kpoints_file
from py4vasp._calculation._stoichiometry import Stoichiometry, StoichiometryHandler
from py4vasp._calculation.dispatch import DictSource
from py4vasp._calculation.structure import Structure, StructureHandler
from py4vasp._raw.models import StructureModel
from py4vasp._util import check, import_

REF_POSCAR = """\
Sr2TiO4
6.9229000000000003
   1.0000000000000000    0.0000000000000000    0.0000000000000000
   0.6781122097386930    0.7349583872510080    0.0000000000000000
  -0.8390553410420490   -0.3674788590908430    0.4011800378743010
Sr Ti O
2 1 4
Direct
   0.6452900000000000    0.6452900000000000    0.0000000000000000
   0.3547100000000000    0.3547100000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.8417800000000000    0.8417800000000000    0.0000000000000000
   0.1582300000000000    0.1582300000000000    0.0000000000000000
   0.5000000000000000    0.0000000000000000    0.5000000000000000
   0.0000000000000000    0.5000000000000000    0.5000000000000000"""

REF_HTML = """\
Sr2TiO4<br>
6.9229000000000003<br>
<table>
<tr><td>   1.0000000000000000</td><td>   0.0000000000000000</td><td>   0.0000000000000000</td></tr>
<tr><td>   0.6781122097386930</td><td>   0.7349583872510080</td><td>   0.0000000000000000</td></tr>
<tr><td>  -0.8390553410420490</td><td>  -0.3674788590908430</td><td>   0.4011800378743010</td></tr>
</table>
Sr Ti O<br>
2 1 4<br>
Direct<br>
<table>
<tr><td>   0.6452900000000000</td><td>   0.6452900000000000</td><td>   0.0000000000000000</td></tr>
<tr><td>   0.3547100000000000</td><td>   0.3547100000000000</td><td>   0.0000000000000000</td></tr>
<tr><td>   0.0000000000000000</td><td>   0.0000000000000000</td><td>   0.0000000000000000</td></tr>
<tr><td>   0.8417800000000000</td><td>   0.8417800000000000</td><td>   0.0000000000000000</td></tr>
<tr><td>   0.1582300000000000</td><td>   0.1582300000000000</td><td>   0.0000000000000000</td></tr>
<tr><td>   0.5000000000000000</td><td>   0.0000000000000000</td><td>   0.5000000000000000</td></tr>
<tr><td>   0.0000000000000000</td><td>   0.5000000000000000</td><td>   0.5000000000000000</td></tr>
</table>"""

REF_LAMMPS = r"""Configuration 1: system ".*2.*4"

7 atoms
3 atom types

0.0   6.9229000000000003E\+00 xlo xhi
0.0   5.0880434191000035E\+00 ylo yhi
0.0   2.7773292841999986E\+00 zlo zhi
  4.6945030167999979E\+00  -5.8086962205000017E\+00  -2.5440193935999971E\+00 xy xz yz

Atoms # atomic

1 1   7.49659399271087\d\dE\+00   3.28326353791104\d\dE\+00   0.0000000000000000E\+00
2 1   4.12080902408912\d\dE\+00   1.80477988118896\d\dE\+00   0.0000000000000000E\+00
3 2   0.00000000000000\d\dE\+00   0.00000000000000\d\dE\+00   0.0000000000000000E\+00
4 3   9.77929751148190\d\dE\+00   4.28301318933000\d\dE\+00   0.0000000000000000E\+00
5 3   1.83822167934826\d\dE\+00   8.05081110204193\d\dE\-01   0.0000000000000000E\+00
6 3   5.57101889749999\d\dE\-01  -1.27200969679999\d\dE\+00   1.3886646420999993E\+00
7 3  -5.57096601850001\d\dE\-01   1.27201201275000\d\dE\+00   1.3886646420999993E\+00"""

REF_LAMMPS_ZnS = r"""Configuration 1: system "Zn2S2"

4 atoms
2 atom types

0.0   3.8078865529319543E\+00 xlo xhi
0.0   3.2931653361218416E\+00 ylo yhi
0.0   6.2000000000000002E\+00 zlo zhi
 -1.9118216624375599E\+00  -0.0000000000000000E\+00   0.0000000000000000E\+00 xy xz yz

Atoms # atomic

1 1  -5.25225731438871\d\dE\-03   2.19544355741456\d\dE\+00   0.0000000000000000E\+00
2 1   1.90131714780878\d\dE\+00   1.09772177870728\d\dE\+00   3.1000000000000001E\+00
3 2  -5.25225731438871\d\dE\-03   2.19544355741456\d\dE\+00   2.3250000000000002E\+00
4 2   1.90131714780878\d\dE\+00   1.09772177870728\d\dE\+00   5.4249999999999998E\+00"""

REF_LAMMPS_ZnS_general = """Configuration 1: system "Zn2S2"

4 atoms
2 atom types

  1.8999999999999999E+00  -3.2999999999999998E+00   0.0000000000000000E+00 avec
  1.8999999999999999E+00   3.2999999999999998E+00   0.0000000000000000E+00 bvec
  0.0000000000000000E+00   0.0000000000000000E+00   6.2000000000000002E+00 cvec
0.0 0.0 0.0 abc origin

Atoms # atomic

1 1   1.8999999999999999E+00   1.0999999999999999E+00   0.0000000000000000E+00
2 1   1.8999999999999999E+00  -1.0999999999999999E+00   3.1000000000000001E+00
3 2   1.8999999999999999E+00   1.0999999999999999E+00   2.3250000000000002E+00
4 2   1.8999999999999999E+00  -1.0999999999999999E+00   5.4249999999999998E+00"""

REF_Ca3AsBr3 = """Ca3AsBr3
5.9299999999999997
   1.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    1.0000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    1.0000000000000000
Ca As Br Ca Br
2 1 1 1 2
Direct
   0.5000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.5000000000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.0000000000000000    0.5000000000000000    0.5000000000000000
   0.0000000000000000    0.0000000000000000    0.5000000000000000
   0.5000000000000000    0.0000000000000000    0.5000000000000000
   0.5000000000000000    0.5000000000000000    0.0000000000000000"""


@pytest.fixture(params=("Sr2TiO4", "Sr2TiO4 without ion types"))
def Sr2TiO4(request, raw_data):
    return make_structure(raw_data.structure(request.param))


@pytest.fixture
def Fe3O4(raw_data):
    return make_structure(raw_data.structure("Fe3O4"))


@pytest.fixture
def Ca3AsBr3(raw_data):
    return make_structure(raw_data.structure("Ca3AsBr3"))


@pytest.fixture
def ZnS(raw_data):
    return make_structure(raw_data.structure("ZnS"))


@pytest.fixture
def Graphite(raw_data):
    return make_structure(raw_data.structure("Graphite"))


@pytest.fixture(
    params=[
        "Sr2TiO4",
        "Sr2TiO4 without ion types",
        "Fe3O4",
        "Ca3AsBr3",
        "ZnS",
        "Graphite",
    ]
)
def structures(request, raw_data):
    return make_structure(raw_data.structure(request.param))


@pytest.fixture(params=[None, 2, (3, 2, 1)])
def supercell(request):
    return request.param


@pytest.fixture(params=["foo", (1, 2), (2.4, 1.1, 3.5)])
def not_a_supercell(request):
    return request.param


def make_structure(raw_structure: raw.Structure):
    structure = Structure.from_data(raw_structure)
    handler = StructureHandler.from_data(raw_structure)
    structure.ref = types.SimpleNamespace()
    structure.ref.raw_data = raw_structure
    if not raw_structure.cell.scale.is_none():
        scale = raw_structure.cell.scale[()]
    else:
        scale = 1.0
    structure.ref.lattice_vectors = scale * raw_structure.cell.lattice_vectors
    structure.ref.volume = np.abs(np.linalg.det(structure.ref.lattice_vectors))
    if handler._is_trajectory:
        all_steps = StructureHandler.from_data(raw_structure, steps=slice(None))
        structure.ref.area_2d, structure.ref.area_2d_span = all_steps._cell()._area_2d()
    else:
        structure.ref.area_2d, structure.ref.area_2d_span = handler._cell()._area_2d()
    structure.ref.dimensionality = handler._dimensionality()
    structure.ref.positions = raw_structure.positions
    if check.is_none(raw_structure.stoichiometry.ion_types):
        structure.ion_type_arg = {"ion_types": ("Sr", "Ti", "O")}
    else:
        structure.ion_type_arg = {}
    stoichiometry = Stoichiometry.from_data(raw_structure.stoichiometry)
    structure.ref.elements = stoichiometry.elements(**structure.ion_type_arg)
    return structure


def test_read_Sr2TiO4(Sr2TiO4, Assert):
    actual = Sr2TiO4.read(**Sr2TiO4.ion_type_arg)
    check_Sr2TiO4_structure(actual, Sr2TiO4.ref, -1, Assert)
    for steps in (slice(None), slice(1, 3), 0):
        actual = Sr2TiO4[steps].read(**Sr2TiO4.ion_type_arg)
        check_Sr2TiO4_structure(actual, Sr2TiO4.ref, steps, Assert)


def check_Sr2TiO4_structure(actual, reference, steps, Assert):
    Assert.allclose(actual["lattice_vectors"], reference.lattice_vectors[steps])
    Assert.allclose(actual["positions"], reference.positions[steps])
    assert actual["elements"] == reference.elements
    assert actual["names"] == ["Sr_1", "Sr_2", "Ti_1", "O_1", "O_2", "O_3", "O_4"]


def test_read_Fe3O4(Fe3O4, Assert):
    check_Fe3O4_structure(Fe3O4.read(), Fe3O4.ref, -1, Assert)
    for steps in (slice(None), slice(1, 3), 0):
        check_Fe3O4_structure(Fe3O4[steps].read(), Fe3O4.ref, steps, Assert)


def check_Fe3O4_structure(actual, reference, steps, Assert):
    Assert.allclose(actual["lattice_vectors"], reference.lattice_vectors[steps])
    Assert.allclose(actual["positions"], reference.positions[steps])
    assert actual["elements"] == reference.elements
    assert actual["names"] == ["Fe_1", "Fe_2", "Fe_3", "O_1", "O_2", "O_3", "O_4"]


def test_read_Ca3AsBr3(Ca3AsBr3, Assert):
    # special case of single structure instead of trajectory
    actual = Ca3AsBr3.read()
    Assert.allclose(actual["lattice_vectors"], Ca3AsBr3.ref.lattice_vectors)
    Assert.allclose(actual["positions"], Ca3AsBr3.ref.positions)
    assert actual["elements"] == Ca3AsBr3.ref.elements
    assert actual["names"] == ["Ca_1", "Ca_2", "As_1", "Br_1", "Ca_3", "Br_2", "Br_3"]


def test_to_poscar(Sr2TiO4, Ca3AsBr3):
    assert Sr2TiO4.to_POSCAR(**Sr2TiO4.ion_type_arg) == REF_POSCAR
    expected_poscar = REF_POSCAR.replace("Sr2TiO4", "Sr2TiO4 (step 1)")
    assert Sr2TiO4[0].to_POSCAR(**Sr2TiO4.ion_type_arg) == expected_poscar
    for steps in (slice(None), slice(1, 3)):
        with pytest.raises(exception.NotImplemented):
            Sr2TiO4[steps].to_POSCAR()
    assert Ca3AsBr3.to_POSCAR() == REF_Ca3AsBr3


def test_from_poscar(Sr2TiO4, Assert):
    structure = Structure.from_POSCAR(REF_POSCAR)
    check_Sr2TiO4_structure(structure.read(), Sr2TiO4.ref, -1, Assert)
    elements = ["Ba", "Zr", "S"]
    structure = Structure.from_POSCAR(REF_POSCAR, elements=elements)
    actual = structure.read()
    Assert.allclose(actual["lattice_vectors"], Sr2TiO4.ref.lattice_vectors[-1])
    Assert.allclose(actual["positions"], Sr2TiO4.ref.positions[-1])
    assert actual["elements"] == ["Ba", "Ba", "Zr", "S", "S", "S", "S"]
    assert actual["names"] == ["Ba_1", "Ba_2", "Zr_1", "S_1", "S_2", "S_3", "S_4"]


@pytest.mark.parametrize("elements", [None, ["Sr", "Ti", "O"]])
@pytest.mark.parametrize(
    "filename",
    ["POSCAR", "run/CONTCAR\n", r"C:\Users\POSCAR", pathlib.Path("run") / "POSCAR"],
)
def test_from_poscar_with_filename(filename, elements):
    with pytest.raises(exception.IncorrectUsage) as error:
        Structure.from_POSCAR(filename, elements=elements)
    is_path = isinstance(filename, pathlib.Path)
    path = filename.as_posix() if is_path else filename.strip()
    assert f"Path({path!r}).read_text()" in str(error.value)


def test_from_poscar_with_single_line_mentions_incomplete_file():
    # the command line passes the text of a file, which may be truncated
    with pytest.raises(exception.IncorrectUsage, match="file is complete"):
        Structure.from_POSCAR("comment line")


def test_from_poscar_with_carriage_returns(Sr2TiO4, Assert):
    structure = Structure.from_POSCAR(REF_POSCAR.replace("\n", "\r"))
    check_Sr2TiO4_structure(structure.read(), Sr2TiO4.ref, -1, Assert)


@pytest.mark.parametrize("poscar", ["", "\n", "comment\n1.0\n1 0 0"])
def test_from_poscar_with_incomplete_text(poscar):
    with pytest.raises(exception.IncorrectUsage, match="ended before"):
        Structure.from_POSCAR(poscar)


def test_from_poscar_without_elements(Sr2TiO4, Assert):
    poscar = """\
POSCAR without elements
1.0
   6.9229000000000003    0.0000000000000000    0.0000000000000000
   4.6945030167999979    5.0880434191000035    0.0000000000000000
  -5.8086962205000017   -2.5440193935999971    2.7773292841999986
2 1 4
Direct
   0.6452900000000000    0.6452900000000000    0.0000000000000000
   0.3547100000000000    0.3547100000000000    0.0000000000000000
   0.0000000000000000    0.0000000000000000    0.0000000000000000
   0.8417800000000000    0.8417800000000000    0.0000000000000000
   0.1582300000000000    0.1582300000000000    0.0000000000000000
   0.5000000000000000    0.0000000000000000    0.5000000000000000
   0.0000000000000000    0.5000000000000000    0.5000000000000000"""
    with pytest.raises(exception.IncorrectUsage):
        structure = Structure.from_POSCAR(poscar)
    structure = Structure.from_POSCAR(poscar, elements=["Sr", "Ti", "O"])
    check_Sr2TiO4_structure(structure.read(), Sr2TiO4.ref, -1, Assert)


def test_to_ase_Sr2TiO4(Sr2TiO4, Assert):
    pytest.importorskip("ase")
    check_Sr2TiO4_ase(Sr2TiO4.to_ase(**Sr2TiO4.ion_type_arg), Sr2TiO4.ref, -1, Assert)
    check_Sr2TiO4_ase(Sr2TiO4[0].to_ase(**Sr2TiO4.ion_type_arg), Sr2TiO4.ref, 0, Assert)
    for steps in (slice(None), slice(1, 3)):
        with pytest.raises(exception.NotImplemented):
            Sr2TiO4[steps].to_ase(**Sr2TiO4.ion_type_arg)


def check_Sr2TiO4_ase(structure, reference, steps, Assert):
    Assert.allclose(structure.cell.array, reference.lattice_vectors[steps])
    Assert.allclose(structure.get_scaled_positions(), reference.positions[steps])
    assert all(structure.symbols == "Sr2TiO4")
    assert all(structure.pbc)


def test_to_ase_Fe3O4(Fe3O4, Assert):
    pytest.importorskip("ase")
    check_Fe3O4_ase(Fe3O4.to_ase(), Fe3O4.ref, -1, Assert)
    check_Fe3O4_ase(Fe3O4[0].to_ase(), Fe3O4.ref, 0, Assert)


def check_Fe3O4_ase(structure, reference, steps, Assert):
    Assert.allclose(structure.cell.array, reference.lattice_vectors[steps])
    ref_positions = np.mod(reference.positions[steps], 1)
    Assert.allclose(structure.get_scaled_positions(), ref_positions)
    assert all(structure.symbols == "Fe3O4")
    assert all(structure.pbc)


def test_to_ase_Ca3AsBr3(Ca3AsBr3, Assert):
    pytest.importorskip("ase")
    structure = Ca3AsBr3.to_ase()
    Assert.allclose(structure.cell.array, Ca3AsBr3.ref.lattice_vectors)
    Assert.allclose(structure.get_scaled_positions(), Ca3AsBr3.ref.positions)
    assert all(structure.symbols == "Ca2AsBrCaBr2")
    assert all(structure.pbc)


def test_from_ase(Sr2TiO4, Assert):
    pytest.importorskip("ase")
    structure = Structure.from_ase(Sr2TiO4.to_ase(**Sr2TiO4.ion_type_arg))
    check_Sr2TiO4_structure(structure.read(), Sr2TiO4.ref, -1, Assert)


def test_to_mdtraj(Sr2TiO4, Assert):
    pytest.importorskip("mdtraj")
    for steps in (slice(None), slice(1, 3)):
        trajectory = Sr2TiO4[steps].to_mdtraj(**Sr2TiO4.ion_type_arg)
        check_Sr2TiO4_mdtraj(trajectory, Sr2TiO4.ref, steps, Assert)
    with pytest.raises(exception.NotImplemented):
        Sr2TiO4[0].to_mdtraj(**Sr2TiO4.ion_type_arg)
    with pytest.raises(exception.NotImplemented):
        Sr2TiO4.to_mdtraj(**Sr2TiO4.ion_type_arg)


def check_Sr2TiO4_mdtraj(trajectory, reference, steps, Assert):
    assert trajectory.n_frames == len(reference.positions[steps])
    assert trajectory.n_atoms == 7
    unitcell_vectors = Structure.A_to_nm * reference.lattice_vectors[steps]
    cartesian_positions = [
        pos @ cell for pos, cell in zip(reference.positions[steps], unitcell_vectors)
    ]
    Assert.allclose(trajectory.xyz, np.array(cartesian_positions).astype(np.float32))
    Assert.allclose(trajectory.unitcell_vectors, unitcell_vectors)


def test_supercell_scale_all(Sr2TiO4, Assert):
    pytest.importorskip("ase")
    number_atoms = 7
    scale = 2
    supercell = Sr2TiO4.to_ase(supercell=scale, **Sr2TiO4.ion_type_arg)
    assert len(supercell) == number_atoms * scale**3
    Assert.allclose(supercell.cell.array, scale * Sr2TiO4.ref.lattice_vectors)
    assert list(supercell.symbols) == 16 * ["Sr"] + 8 * ["Ti"] + 32 * ["O"]


def test_supercell_scale_individual(Sr2TiO4, Assert):
    pytest.importorskip("ase")
    number_atoms = 7
    scale = (2, 1, 3)
    supercell = Sr2TiO4.to_ase(supercell=scale, **Sr2TiO4.ion_type_arg)
    assert len(supercell) == number_atoms * np.prod(scale)
    Assert.allclose(supercell.cell.array, np.diag(scale) @ Sr2TiO4.ref.lattice_vectors)


def test_supercell_wrong_size(Sr2TiO4, not_a_supercell):
    pytest.importorskip("ase")
    with pytest.raises(exception.IncorrectUsage):
        Sr2TiO4.to_ase(not_a_supercell)


@pytest.mark.parametrize("steps", [-1, 0, slice(1, 3), slice(None)])
def test_lattice_vectors(Sr2TiO4, steps, Assert):
    structure = Sr2TiO4 if steps == -1 else Sr2TiO4[steps]
    Assert.allclose(structure.lattice_vectors(), Sr2TiO4.ref.lattice_vectors[steps])


@pytest.mark.parametrize("steps", [-1, 0, slice(1, 3), slice(None)])
def test_positions(Sr2TiO4, steps, Assert):
    structure = Sr2TiO4 if steps == -1 else Sr2TiO4[steps]
    Assert.allclose(structure.positions(), Sr2TiO4.ref.positions[steps])


def test_Sr2TiO4_cartesian_positions(Sr2TiO4, Assert):
    pytest.importorskip("ase")
    expected = Sr2TiO4.to_ase(**Sr2TiO4.ion_type_arg).get_positions()
    Assert.allclose(Sr2TiO4.cartesian_positions(), expected)


def test_cartesian_positions(Fe3O4, Ca3AsBr3, Assert):
    pytest.importorskip("ase")
    check_cartesian_positions(Fe3O4, Assert)
    check_cartesian_positions(Fe3O4[0], Assert)
    check_cartesian_positions(Ca3AsBr3, Assert)


def check_cartesian_positions(structure, Assert):
    Assert.allclose(structure.cartesian_positions(), structure.to_ase().get_positions())


def test_volume_Fe3O4(Fe3O4, Assert):
    reference_volumes = determine_reference_volumes(Fe3O4.ref.lattice_vectors)
    Assert.allclose(Fe3O4.volume(), reference_volumes[-1])
    Assert.allclose(Fe3O4[0].volume(), reference_volumes[0])
    Assert.allclose(Fe3O4[:].volume(), reference_volumes)
    Assert.allclose(Fe3O4[1:3].volume(), reference_volumes[1:3])


def test_volume_Ca3AsO3(Ca3AsBr3, Assert):
    lattice_vectors = Ca3AsBr3.ref.lattice_vectors[np.newaxis]
    reference_volumes = determine_reference_volumes(lattice_vectors)[-1]
    Assert.allclose(Ca3AsBr3.volume(), reference_volumes)


def determine_reference_volumes(lattice_vectors):
    cross_product = np.cross(lattice_vectors[:, 0], lattice_vectors[:, 1])
    return np.abs(np.einsum("ij,ij -> i", cross_product, lattice_vectors[:, 2]))


def test_number_atoms(Sr2TiO4, Ca3AsBr3):
    assert Sr2TiO4.number_atoms() == 7
    assert Ca3AsBr3.number_atoms() == 7


def test_number_steps(Sr2TiO4, Ca3AsBr3):
    assert Sr2TiO4.number_steps() == 1
    assert Sr2TiO4[0].number_steps() == 1
    assert Sr2TiO4[:].number_steps() == len(Sr2TiO4.ref.positions)
    assert Sr2TiO4[1:3].number_steps() == 2
    assert Ca3AsBr3.number_steps() == 1


def test_plot_Sr2TiO4(Sr2TiO4, supercell, Assert):
    check_plot_structure(Sr2TiO4, -1, Assert, supercell)
    for steps in (slice(None), slice(1, 3), 0):
        check_plot_structure(Sr2TiO4[steps], steps, Assert, supercell)


def test_plot_Fe3O4(Fe3O4, Assert):
    check_plot_structure(Fe3O4, -1, Assert)
    for steps in (slice(None), slice(1, 3), 0):
        check_plot_structure(Fe3O4[steps], steps, Assert)


def test_plot_Ca3AsBr3(Ca3AsBr3, Assert):
    check_plot_structure(Ca3AsBr3, slice(None), Assert)


def check_plot_structure(structure, steps, Assert, supercell=None):
    arguments = {}
    if supercell:
        arguments["supercell"] = supercell
    if hasattr(structure, "ion_type_arg"):
        arguments.update(structure.ion_type_arg)
    view = structure.plot(**arguments)
    assert view.elements.ndim == 2
    assert np.all(structure.ref.elements == view.elements)
    assert view.positions.ndim == 3
    Assert.allclose(structure.ref.positions[steps], view.positions)
    assert view.lattice_vectors.ndim == 3
    Assert.allclose(structure.ref.lattice_vectors[steps], view.lattice_vectors)
    if supercell is None:
        supercell = (1, 1, 1)
    if np.atleast_1d(supercell).size == 1:
        supercell = np.full(3, supercell)
    assert view.supercell.dtype == np.int_
    Assert.allclose(view.supercell, supercell)


def test_plot_not_a_supercell(Sr2TiO4, not_a_supercell):
    with pytest.raises(exception.IncorrectUsage):
        Sr2TiO4.plot(not_a_supercell)


def test_incorrect_step(Sr2TiO4, Ca3AsBr3):
    with pytest.raises(exception.IncorrectUsage):
        Sr2TiO4[100].read()
    with pytest.raises(exception.IncorrectUsage):
        Sr2TiO4[[0, 1]].read()
    with pytest.raises(exception.IncorrectUsage):
        Ca3AsBr3[1].read()


def test_Sr2TiO4_to_lammps(Sr2TiO4):
    pytest.importorskip("ase")
    assert re.match(REF_LAMMPS, Sr2TiO4.to_lammps())
    with pytest.raises(exception.NotImplemented):
        Sr2TiO4[:].to_lammps()


def test_ZnS_to_lammps(ZnS):
    pytest.importorskip("ase")
    assert re.match(REF_LAMMPS_ZnS, ZnS.to_lammps())
    assert ZnS.to_lammps(standard_form=False) == REF_LAMMPS_ZnS_general


@pytest.mark.parametrize(
    "steps, step_string",
    (
        (None, ""),
        (0, " (step 1)"),
        # a slice prints its last step and names the range it was taken from
        (slice(1, 3), " (step 3 of range 2:3)"),
        (slice(None), " (step 4 of range 1:4)"),
        (slice(-2, None), " (step 4 of range 3:4)"),
        (slice(0, 4, 2), " (step 3 of range 1:3)"),
    ),
)
def test_print_final(Sr2TiO4, steps, step_string, format_):
    if steps is None:
        structure = Sr2TiO4
    else:
        structure = Sr2TiO4[steps]
    actual, _ = format_(structure)
    reference = get_reference_output(step_string, **Sr2TiO4.ion_type_arg)
    assert actual == reference


@pytest.mark.parametrize(
    "steps, last_step",
    (
        # a stop beyond the trajectory selects up to its last step
        (slice(0, 500), 3),
        (slice(0, 4, 2), 2),
        (slice(None, None, -1), 0),
    ),
)
def test_print_slice_shows_last_selected_step(Fe3O4, steps, last_step):
    without_comment_line = lambda structure: str(structure).splitlines()[1:]
    actual = without_comment_line(Fe3O4[steps])
    assert actual == without_comment_line(Fe3O4[last_step])


@pytest.mark.parametrize("source", ("final", "phonon"))
def test_print_all_steps_of_single_structure(raw_data, source):
    # The steps are chosen before the source, so selecting all steps of a trajectory
    # may meet a source holding a single structure. It has no steps to label.
    single = raw_data.structure("Ca3AsBr3")
    trajectory = raw_data.structure("Sr2TiO4")
    data = {"structure": trajectory, ("structure", source): single}
    structure = Structure(source=DictSource(data))[:]
    assert structure.__str__(source) == str(Structure.from_data(single))
    assert structure.number_steps(source) == 1


@pytest.mark.parametrize("steps", (0, -1, slice(None), slice(0, 1), slice(-1, None)))
def test_single_structure_takes_the_steps_of_its_one_step(raw_data, steps):
    # A single structure behaves like a trajectory with one step, also as the default
    # source; it has no steps to label.
    structure = Structure.from_data(raw_data.structure("Ca3AsBr3"))
    assert str(structure[steps]) == str(structure)
    np.testing.assert_equal(structure[steps].read(), structure.read())
    assert structure[steps].number_steps() == 1


@pytest.mark.parametrize("steps", (1, -2, slice(1, 3)))
def test_single_structure_has_no_other_step(raw_data, steps):
    structure = Structure.from_data(raw_data.structure("Ca3AsBr3"))
    with pytest.raises(exception.IncorrectUsage, match="has 1 step"):
        structure[steps].read()


def get_reference_output(step_string, ion_types=None):
    ref_plain = REF_POSCAR.replace("Sr2TiO4", f"Sr2TiO4{step_string}")
    ref_html = REF_HTML.replace("Sr2TiO4", f"Sr2TiO4{step_string}")
    if ion_types is not None:
        ref_plain = ref_plain.replace("Sr2TiO4", "(A)2(B)(C)4")
        ref_plain = ref_plain.replace("Sr Ti O\n", "")
        ref_html = ref_html.replace("Sr2TiO4", "(A)2(B)(C)4")
        ref_html = ref_html.replace("Sr Ti O<br>\n", "")
    return {"text/plain": ref_plain, "text/html": ref_html}


def test_print_Ca3AsBr3(Ca3AsBr3, format_):
    actual, _ = format_(Ca3AsBr3)
    assert actual["text/plain"] == REF_Ca3AsBr3


def test_is_suspected_2d_system(Graphite, Sr2TiO4, Fe3O4):
    def is_suspected_2d(structure):
        cell = StructureHandler.from_data(structure.ref.raw_data)._cell()
        return cell.is_suspected_2d_system

    assert is_suspected_2d(Graphite)
    assert not is_suspected_2d(Sr2TiO4)
    assert not is_suspected_2d(Fe3O4)


def test_system_dimensionality(Graphite, Sr2TiO4, Fe3O4):
    assert StructureHandler.from_data(Graphite.ref.raw_data)._dimensionality() == 2
    assert StructureHandler.from_data(Sr2TiO4.ref.raw_data)._dimensionality() == 3
    assert StructureHandler.from_data(Fe3O4.ref.raw_data)._dimensionality() == 3


def test_to_database(structures, Assert):
    handler = StructureHandler.from_data(structures.ref.raw_data)
    has_timesteps = structures.ref.positions.ndim == 3
    dimensionality = structures.ref.dimensionality
    num_ions = len(
        structures.ref.positions[-1] if has_timesteps else structures.ref.positions
    )

    def reference_geometry(index):
        lattice = (
            structures.ref.lattice_vectors[index]
            if has_timesteps
            else structures.ref.lattice_vectors
        )
        volume = (
            structures.ref.volume[index] if has_timesteps else structures.ref.volume
        )
        area_2d = (
            (
                structures.ref.area_2d[index]
                if structures.ref.area_2d is not None
                else None
            )
            if has_timesteps
            else structures.ref.area_2d
        )
        return lattice, volume, area_2d

    def check_geometry(db_data, index):
        # Each model now holds a single geometry with unprefixed fields.
        assert isinstance(db_data, StructureModel)
        assert db_data.num_ions == num_ions
        assert db_data.dimensionality == dimensionality
        lattice, volume, area_2d = reference_geometry(index)
        assert db_data.cell_volume == pytest.approx(volume)
        if dimensionality == 2:
            assert db_data.cell_area_2d == pytest.approx(area_2d)
            assert db_data.cell_area_2d_span == "12"
        else:
            assert db_data.cell_area_2d is None
            assert db_data.cell_area_2d_span is None
        for idx in range(3):
            Assert.allclose(getattr(db_data, f"lattice_vector_{idx + 1}"), lattice[idx])
            assert getattr(
                db_data, f"lattice_vector_{idx + 1}_length"
            ) == pytest.approx(np.linalg.norm(lattice[idx]))
        alpha, beta, gamma = (
            np.degrees(
                np.arccos(
                    np.dot(lattice[i], lattice[j])
                    / (np.linalg.norm(lattice[i]) * np.linalg.norm(lattice[j]))
                )
            )
            for i, j in ((1, 2), (0, 2), (0, 1))
        )
        assert db_data.angle_alpha == pytest.approx(alpha)
        assert db_data.angle_beta == pytest.approx(beta)
        assert db_data.angle_gamma == pytest.approx(gamma)

    # the default describes the final geometry; steps=0 describes the initial one
    check_geometry(handler.to_database(), -1)
    check_geometry(handler.to_database(steps=0), 0)

    # stoichiometry is folded into the structure model
    stoichiometry = StoichiometryHandler.from_data(
        structures.ref.raw_data.stoichiometry
    ).to_database()
    db_data = handler.to_database()
    assert db_data.formula == stoichiometry.formula
    assert db_data.compound == stoichiometry.compound
    assert db_data.ion_types == stoichiometry.ion_types
    assert db_data.num_ion_types == stoichiometry.num_ion_types
    assert db_data.num_ion_types_primitive == stoichiometry.num_ion_types_primitive


def test_to_database_split_distinct_initial_final(raw_data):
    """A trajectory with distinct first/last steps yields both a final and an
    initial structure model, each describing a single geometry."""
    raw_structure = raw_data.structure("Fe3O4")  # trajectory with shifting positions
    result = Structure.from_data(raw_structure)._to_database()
    assert set(result) == {"structure"}
    assert set(result["structure"]) == {"final", "initial"}
    expected_final = StructureHandler.from_data(raw_structure).to_database(steps=-1)
    expected_initial = StructureHandler.from_data(raw_structure).to_database(steps=0)
    assert result["structure"]["final"] == expected_final
    assert result["structure"]["initial"] == expected_initial
    assert result["structure"]["final"] != result["structure"]["initial"]


def test_to_database_identical_steps_only_final(raw_data):
    """When the initial geometry matches the final one, only the final model is
    stored (initial is dropped as a duplicate)."""
    raw_structure = raw_data.structure("Sr2TiO4")  # trajectory of identical steps
    result = Structure.from_data(raw_structure)._to_database()
    assert set(result["structure"]) == {"final"}


def test_to_database_single_geometry_only_final(raw_data):
    """A single-geometry structure is stored under the final key only."""
    raw_structure = raw_data.structure("ZnS")  # not a trajectory
    result = Structure.from_data(raw_structure)._to_database()
    assert set(result["structure"]) == {"final"}


def test_to_database_collects_available_sources(tmp_path):
    """Database collection enumerates every structure source. For a CONTCAR-only
    calculation only the ``final`` source carries data, so the result is nested as
    ``{"structure": {"final": ...}}`` (default/exciton/poscar have no data)."""
    import h5py

    import py4vasp
    from py4vasp._demo import CONTCAR as contcar_demo

    with h5py.File(tmp_path / "vaspout.h5", "w") as h5f:
        py4vasp._raw.write.write(h5f, raw.Version(99, 99, 99))
        py4vasp._raw.write.write(h5f, contcar_demo.Sr2TiO4())
    result = py4vasp.Calculation.from_path(tmp_path).structure._to_database()
    assert set(result) == {"structure"}
    assert set(result["structure"]) == {"final"}
    assert result["structure"]["final"].num_ions == 7


def test_print_writes_to_stdout(Sr2TiO4, capsys):
    assert Sr2TiO4.print() is None
    assert capsys.readouterr().out == str(Sr2TiO4) + "\n"


def test_selections(Sr2TiO4):
    assert Sr2TiO4.selections() == {
        "structure": ["default", "final", "exciton", "phonon", "poscar"]
    }


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.structure("Sr2TiO4")
    # the Sr2TiO4 trajectory carries no symmetry, so the symmetry-derived methods
    # raise NoData; they are exercised on the perovskite fixture instead
    # the schema-only selections never opens the data file, so it cannot satisfy the
    # single-access-per-method contract that check_factory_methods verifies
    skip_methods = [
        "selections",
        "equivalent_atoms",
        "wyckoff_positions",
        "standardized_cell",
        "prototype",
    ]
    check_factory_methods(Structure, data, skip_methods=skip_methods)


# ---------------------------------------------------------------------------
# Symmetry-derived properties (SrTiO3 perovskite carries a matching symmetry)
# ---------------------------------------------------------------------------


def test_srtio3_demo_carries_symmetry(raw_data):
    """The SrTiO3 demo pairs the structure with its cubic Pm-3m symmetry."""
    raw_structure = raw_data.structure("SrTiO3")
    assert not check.is_none(raw_structure.symmetry)
    assert raw_structure.symmetry.number_of_operations == 48
    assert np.array(raw_structure.symmetry.atom_permutations).shape == (1, 48, 5)


@pytest.fixture
def perovskite(raw_data):
    return make_structure(raw_data.structure("SrTiO3"))


def test_equivalent_atoms(perovskite, Assert):
    # Sr and Ti each sit on their own site, the three oxygens form one orbit
    Assert.allclose(perovskite.equivalent_atoms(), np.array([0, 1, 2, 2, 2]))


def test_equivalent_atoms_without_symmetry(Sr2TiO4):
    with pytest.raises(exception.NoData):
        Sr2TiO4.equivalent_atoms()


def test_to_view_includes_crystal_symmetry(perovskite):
    pytest.importorskip("spglib")
    symmetry = perovskite.to_view().crystal_symmetry
    assert symmetry is not None
    assert symmetry.space_group == 221  # cubic Pm-3m
    assert symmetry.crystal_system == "cubic"
    np.testing.assert_array_equal(symmetry.equivalent_atoms, [0, 1, 2, 2, 2])
    assert symmetry.wyckoff_letters == ["a", "b", "c", "c", "c"]
    assert len(symmetry.wyckoff_site_symmetries) == 5


def test_to_view_without_symmetry_has_no_crystal_symmetry(raw_data):
    # a structure lacking the symmetry link (pre-VASP-6.6) degrades gracefully
    structure = make_structure(raw_data.structure("Sr2TiO4"))
    assert structure.to_view().crystal_symmetry is None


def test_to_view_of_multiple_steps_has_no_crystal_symmetry(raw_data):
    # The symmetry analysis describes a single step, so it raises for a trajectory.
    # Visualizing a trajectory is a legitimate thing to do, so the viewer gets no
    # crystal symmetry rather than the exception.
    pytest.importorskip("spglib")
    raw_structure = raw_data.structure("SrTiO3")
    raw_structure.positions = _repeat_first_axis(raw_structure.positions)
    raw_structure.cell.lattice_vectors = _repeat_first_axis(
        raw_structure.cell.lattice_vectors
    )
    structure = make_structure(raw_structure)
    assert structure[:].to_view().crystal_symmetry is None


def _repeat_first_axis(array, number_steps=2):
    return np.array(number_steps * [np.array(array)])


_SYMMETRY_METHODS = (
    "equivalent_atoms",
    "wyckoff_positions",
    "standardized_cell",
    "prototype",
)


def test_is_available_symmetry_methods(perovskite, raw_data):
    # perovskite carries symmetry; this Sr2TiO4 is complete but has no symmetry
    without_symmetry = make_structure(raw_data.structure("Sr2TiO4"))
    for method in _SYMMETRY_METHODS:
        assert perovskite.is_available("default", method=method) is True
        assert without_symmetry.is_available("default", method=method) is False


def test_is_available_default_and_other_methods(perovskite, raw_data):
    without_symmetry = make_structure(raw_data.structure("Sr2TiO4"))
    assert perovskite.is_available("default") is True
    assert without_symmetry.is_available("default") is True
    # methods that do not need symmetry stay available without it
    assert without_symmetry.is_available("default", method="to_view") is True


def test_is_available_reports_every_source(tmp_path, Assert):
    """Every Structure method takes a source selection, so a source is available
    whenever its data is present."""
    import h5py

    import py4vasp
    from py4vasp._demo import CONTCAR as contcar_demo

    with h5py.File(tmp_path / "vaspout.h5", "w") as h5f:
        py4vasp._raw.write.write(h5f, raw.Version(99, 99, 99))
        py4vasp._raw.write.write(h5f, contcar_demo.Sr2TiO4())
    (tmp_path / "POSCAR").write_text(REF_POSCAR)
    structure = py4vasp.Calculation.from_path(tmp_path).structure
    sources = ["default", "final", "exciton", "poscar"]
    assert structure.is_available(sources) == {
        "default": False,  # no intermediate/ion_dynamics data in this file
        "final": True,
        "exciton": False,
        "poscar": True,
    }
    Assert.allclose(
        structure.lattice_vectors("final"), structure.lattice_vectors("poscar")
    )
    assert set(structure._to_database()["structure"]) == {"final"}


def test_wyckoff_positions(perovskite):
    pytest.importorskip("spglib")
    from py4vasp._calculation.structure import Wyckoff

    actual = perovskite.wyckoff_positions()
    assert isinstance(actual, Wyckoff)
    assert actual.letters == ["a", "b", "c", "c", "c"]
    assert actual.site_symmetries == ["m-3m", "m-3m", "4/mm.m", "4/mm.m", "4/mm.m"]


def test_wyckoff_positions_honor_vasp_symmetry(perovskite, Assert):
    # the orbit-relabeled cell must reproduce VASP's space group (not a higher one)
    # and spglib's equivalent atoms must match the VASP orbit partition
    spglib = pytest.importorskip("spglib")
    from py4vasp._calculation.symmetry import SymmetryHandler

    raw_structure = perovskite.ref.raw_data
    expected_number = (
        SymmetryHandler.from_data(raw_structure.symmetry).space_group().number
    )
    handler = StructureHandler.from_data(raw_structure)
    orbits = perovskite.equivalent_atoms()
    cell = (handler.lattice_vectors(), handler.positions(), orbits)
    dataset = spglib.get_symmetry_dataset(cell)
    assert dataset.number == expected_number
    Assert.allclose(dataset.equivalent_atoms, orbits)


def test_wyckoff_positions_without_symmetry(Sr2TiO4):
    pytest.importorskip("spglib")
    with pytest.raises(exception.NoData):
        Sr2TiO4.wyckoff_positions()


def test_standardized_cell(perovskite, Assert):
    pytest.importorskip("spglib")
    from py4vasp._calculation.structure import StandardizedCell

    actual = perovskite.standardized_cell()
    assert isinstance(actual, StandardizedCell)
    Assert.allclose(actual.lattice_vectors, 4.0 * np.eye(3))
    expected_positions = np.array(
        [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
    )
    Assert.allclose(actual.positions, expected_positions)
    assert actual.elements == ["Sr", "Ti", "O", "O", "O"]


def test_standardized_cell_without_symmetry(Sr2TiO4):
    pytest.importorskip("spglib")
    with pytest.raises(exception.NoData):
        Sr2TiO4.standardized_cell()


def test_prototype(perovskite):
    pytest.importorskip("spglib")
    # AFLOW label: stoichiometry_Pearson_spacegroup_Wyckoff (Sr a, Ti b, O c)
    assert perovskite.prototype() == "ABC3_cP5_221_a_b_c"


def test_prototype_without_symmetry(Sr2TiO4):
    pytest.importorskip("spglib")
    with pytest.raises(exception.NoData):
        Sr2TiO4.prototype()


def test_to_database_prototype(perovskite):
    pytest.importorskip("spglib")
    handler = StructureHandler.from_data(perovskite.ref.raw_data)
    assert handler.to_database().prototype == "ABC3_cP5_221_a_b_c"


def test_to_database_prototype_absent_without_symmetry(Sr2TiO4):
    # structures without symmetry (or without spglib) leave the field empty
    handler = StructureHandler.from_data(Sr2TiO4.ref.raw_data)
    assert handler.to_database().prototype is None


# ---------------------------------------------------------------------------
# Symmetrize (derived from the bare geometry, no VASP symmetry data required)
# ---------------------------------------------------------------------------

_IDEAL_PEROVSKITE = np.array(
    [
        [0.0, 0.0, 0.0],  # Sr
        [0.5, 0.5, 0.5],  # Ti
        [0.5, 0.5, 0.0],  # O
        [0.5, 0.0, 0.5],  # O
        [0.0, 0.5, 0.5],  # O
    ]
)
# small generic displacements (< symprec=0.1) that break the cubic symmetry
_PEROVSKITE_DISTORTION = np.array(
    [
        [0.004, -0.003, 0.002],
        [-0.002, 0.004, -0.003],
        [0.003, 0.002, -0.004],
        [-0.004, -0.002, 0.003],
        [0.002, 0.003, -0.002],
    ]
)
# a snapped special position matches the ideal one to well below this tolerance
_SNAP_TOLERANCE = 1e8  # Assert.allclose scales this by 1e-14 -> atol/rtol = 1e-6


def _perovskite_poscar(positions):
    lines = [
        "SrTiO3",
        "4.0",
        "1.0 0.0 0.0",
        "0.0 1.0 0.0",
        "0.0 0.0 1.0",
        "Sr Ti O",
        "1 1 3",
        "Direct",
    ]
    lines += [" ".join(f"{x:.10f}" for x in position) for position in positions]
    return "\n".join(lines)


def _positions_relative_to_first_atom(positions):
    """The symmetrized structure is anchored to the first atom, so compare offsets."""
    return np.remainder(np.array(positions) - positions[0], 1)


def test_symmetrize_snaps_atoms_keeping_the_cell(Assert):
    pytest.importorskip("spglib")
    poscar = _perovskite_poscar(_IDEAL_PEROVSKITE + _PEROVSKITE_DISTORTION)
    symmetrized = Structure.from_POSCAR(poscar).symmetrize(symprec=0.1)
    assert isinstance(symmetrized, Structure)
    actual = symmetrized.read()
    # the cell and the number and order of atoms are preserved
    Assert.allclose(actual["lattice_vectors"], 4.0 * np.eye(3))
    assert actual["elements"] == ["Sr", "Ti", "O", "O", "O"]
    # the atoms are snapped onto the ideal cubic perovskite geometry
    relative = _positions_relative_to_first_atom(actual["positions"])
    Assert.allclose(relative, _IDEAL_PEROVSKITE, tolerance=_SNAP_TOLERANCE)


def test_symmetrize_result_is_symmetric():
    spglib = pytest.importorskip("spglib")
    poscar = _perovskite_poscar(_IDEAL_PEROVSKITE + _PEROVSKITE_DISTORTION)
    symmetrized = Structure.from_POSCAR(poscar).symmetrize(symprec=0.1).read()
    cell = (symmetrized["lattice_vectors"], symmetrized["positions"], [0, 1, 2, 2, 2])
    # the snapped geometry is exactly cubic (Pm-3m) at a much tighter tolerance
    assert spglib.get_symmetry_dataset(cell, symprec=1e-5).number == 221


def test_symmetrize_of_symmetric_structure_is_unchanged(Assert):
    pytest.importorskip("spglib")
    structure = Structure.from_POSCAR(_perovskite_poscar(_IDEAL_PEROVSKITE))
    actual = structure.symmetrize().read()
    relative = _positions_relative_to_first_atom(actual["positions"])
    Assert.allclose(relative, _IDEAL_PEROVSKITE, tolerance=_SNAP_TOLERANCE)
    assert actual["elements"] == ["Sr", "Ti", "O", "O", "O"]


def test_symmetrize_respects_symprec():
    spglib = pytest.importorskip("spglib")
    poscar = _perovskite_poscar(_IDEAL_PEROVSKITE + _PEROVSKITE_DISTORTION)
    structure = Structure.from_POSCAR(poscar)
    # a tolerance smaller than the distortion hides the symmetry, so nothing snaps
    actual = structure.symmetrize(symprec=1e-6).read()
    cell = (actual["lattice_vectors"], actual["positions"], [0, 1, 2, 2, 2])
    assert spglib.get_symmetry_dataset(cell, symprec=1e-5).number == 1


def test_symmetrize_multiple_steps_not_implemented(Sr2TiO4):
    pytest.importorskip("spglib")
    with pytest.raises(exception.NotImplemented):
        Sr2TiO4[:].symmetrize()


_BCC_POSCAR = """\
Fe
3.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Fe
2
Direct
0.002 0.000 -0.001
0.500 0.501 0.499"""


def test_symmetrize_to_primitive_reduces_atoms(Assert):
    spglib = pytest.importorskip("spglib")
    primitive = Structure.from_POSCAR(_BCC_POSCAR).symmetrize(
        to_primitive=True, symprec=0.1
    )
    assert isinstance(primitive, Structure)
    actual = primitive.read()
    # the body-centered conventional cell reduces to a single-atom primitive cell
    assert actual["elements"] == ["Fe"]
    Assert.allclose(primitive.volume(), 13.5)
    cell = (actual["lattice_vectors"], actual["positions"], [0])
    assert spglib.get_symmetry_dataset(cell, symprec=1e-5).number == 229


def test_symmetrize_to_primitive_keeps_species_order(Assert):
    spglib = pytest.importorskip("spglib")
    poscar = _perovskite_poscar(_IDEAL_PEROVSKITE + _PEROVSKITE_DISTORTION)
    actual = (
        Structure.from_POSCAR(poscar).symmetrize(to_primitive=True, symprec=0.1).read()
    )
    # the primitive and conventional cells coincide for cubic perovskite
    assert actual["elements"] == ["Sr", "Ti", "O", "O", "O"]
    cell = (actual["lattice_vectors"], actual["positions"], [0, 1, 2, 2, 2])
    assert spglib.get_symmetry_dataset(cell, symprec=1e-5).number == 221


# ---------------------------------------------------------------------------
# Generate KPOINTS files (derived from the bare geometry like symmetrize)
# ---------------------------------------------------------------------------

_BCC_CONVENTIONAL_POSCAR = """\
Fe
3.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Fe
2
Direct
0.00 0.00 0.00
0.50 0.50 0.50"""

_ZINCBLENDE_POSCAR = """\
GaAs
5.65
0.0 0.5 0.5
0.5 0.0 0.5
0.5 0.5 0.0
Ga As
1 1
Direct
0.00 0.00 0.00
0.25 0.25 0.25"""


def test_generate_kpath_from_poscar(Assert):
    pytest.importorskip("seekpath")
    text = Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR).generate_kpath(
        number_points=20
    )
    lines = text.splitlines()
    assert lines[1] == "20"
    assert lines[2] == "line mode"
    assert lines[3] == "reciprocal"
    kpoints = [line for line in lines[4:] if line.strip()]
    # the bcc path Γ-H-N-Γ-P-H and P-N consists of six lines, i.e. twelve k points
    assert len(kpoints) == 12
    assert [line.split()[3] for line in kpoints[:4]] == ["Γ", "H", "H", "N"]
    # H is (1/2, -1/2, 1/2) in the primitive basis, which is the corner (0, 1, 0) of
    # the conventional cell that the POSCAR uses
    Assert.allclose([float(x) for x in kpoints[1].split()[:3]], [0, 1, 0])
    # the conventional bcc cell contains two primitive cells, so the bands fold
    assert "2 primitive cells" in lines[0]


def test_generate_kpath_without_time_reversal():
    pytest.importorskip("seekpath")
    structure = Structure.from_POSCAR(_ZINCBLENDE_POSCAR)
    with_reversal = structure.generate_kpath()
    without_reversal = structure.generate_kpath(time_reversal=False)
    # zincblende has no inversion symmetry, so without time reversal the path is
    # augmented by the primed images of the special points
    assert "X'" not in with_reversal
    assert "X'" in without_reversal
    assert len(without_reversal.splitlines()) > len(with_reversal.splitlines())


def test_generate_kpath_multiple_steps_not_implemented(Sr2TiO4):
    pytest.importorskip("seekpath")
    with pytest.raises(exception.NotImplemented):
        Sr2TiO4[:].generate_kpath()


_BCC_SUPERCELL_POSCAR = """\
Fe
3.0
2.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Fe
4
Direct
0.00 0.00 0.00
0.25 0.50 0.50
0.50 0.00 0.00
0.75 0.50 0.50"""


def test_generate_kpath_without_seekpath(monkeypatch):
    monkeypatch.setattr(
        _kpoints_file, "seekpath", import_.optional("_seekpath_not_installed_")
    )
    with pytest.raises(exception.ModuleNotInstalled):
        Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR).generate_kpath()


def test_generate_kpath_of_supercell():
    pytest.importorskip("seekpath")
    # the high-symmetry points of the crystal do not apply to a supercell, so py4vasp
    # refuses to write a path that would silently be wrong
    structure = Structure.from_POSCAR(_BCC_SUPERCELL_POSCAR)
    with pytest.raises(exception.IncorrectUsage) as error:
        structure.generate_kpath()
    assert "primitive cell" in str(error.value)


_BCC_PRIMITIVE_POSCAR = """\
Fe
3.0
-0.5  0.5  0.5
 0.5 -0.5  0.5
 0.5  0.5 -0.5
Fe
1
Direct
0.00 0.00 0.00"""


def _mesh_vectors(text):
    "The three basis vectors of the mesh follow the comment, the count, and the mode."
    return [[float(x) for x in line.split()] for line in text.splitlines()[3:6]]


def test_generate_kmesh_from_kspacing():
    pytest.importorskip("spglib")
    # the conventional cell has a = 3 Å, so |b| 2π = 2.094/Å rounds to four divisions
    expected = """\
k mesh of the conventional cell: divisions 4 4 4, kspacing 0.5
0
Reduced
  0.25000000   0.00000000   0.00000000
  0.00000000   0.25000000   0.00000000
  0.00000000   0.00000000   0.25000000
  0.00000000   0.00000000   0.00000000"""
    structure = Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR)
    assert structure.generate_kmesh(kspacing=0.5) == expected


def test_generate_kmesh_of_primitive_cell(Assert):
    pytest.importorskip("spglib")
    # the same crystal in its primitive setting is sampled by the same mesh of the
    # conventional cell, which is not a regular grid of the primitive cell
    structure = Structure.from_POSCAR(_BCC_PRIMITIVE_POSCAR)
    text = structure.generate_kmesh(kspacing=0.5)
    assert "divisions 4 4 4" in text.splitlines()[0]
    expected = 0.125 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    Assert.allclose(_mesh_vectors(text), expected)


def test_generate_kmesh_with_explicit_divisions(Assert):
    pytest.importorskip("spglib")
    structure = Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR)
    text = structure.generate_kmesh(divisions=[2, 2, 2])
    # without a kspacing the comment does not claim one
    assert text.splitlines()[0] == "k mesh of the conventional cell: divisions 2 2 2"
    Assert.allclose(_mesh_vectors(text), np.diag([0.5, 0.5, 0.5]))


def test_generate_kmesh_with_shift(Assert):
    pytest.importorskip("spglib")
    structure = Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR)
    text = structure.generate_kmesh(divisions=[2, 2, 2], shift=[0.5, 0.5, 0.0])
    shift = [float(x) for x in text.splitlines()[6].split()]
    Assert.allclose(shift, [0.5, 0.5, 0.0])


def test_generate_kmesh_without_kspacing_or_divisions():
    pytest.importorskip("spglib")
    structure = Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR)
    with pytest.raises(exception.IncorrectUsage) as error:
        structure.generate_kmesh()
    # the message must ask for one of the two arguments by name; complaining about
    # both of them being given sends the user looking for an argument they did not pass
    message = str(error.value)
    assert "kspacing" in message and "divisions" in message
    assert "both" not in message


def test_generate_kmesh_with_kspacing_and_divisions():
    pytest.importorskip("spglib")
    structure = Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR)
    with pytest.raises(exception.IncorrectUsage) as error:
        structure.generate_kmesh(kspacing=0.5, divisions=[2, 2, 2])
    message = str(error.value)
    assert "kspacing" in message and "divisions" in message
    assert "both" in message


def _without_symmetry_operations(raw_structure):
    """Replace VASP's symmetry by one that maps every atom only onto itself."""
    number_atoms = np.shape(raw_structure.positions)[-2]
    identity = np.arange(1, number_atoms + 1).reshape((1, 1, number_atoms))
    symmetry = dataclasses.replace(
        raw_structure.symmetry, atom_permutations=raw.VaspData(identity)
    )
    return dataclasses.replace(raw_structure, symmetry=symmetry)


def test_generate_kpath_respects_symmetry_lowering(raw_data):
    pytest.importorskip("seekpath")
    raw_structure = raw_data.structure("SrTiO3")
    cubic = make_structure(raw_structure).generate_kpath()
    assert "Pm-3m" in cubic.splitlines()[0]
    # when VASP relates no atoms by symmetry, the three oxygen atoms are inequivalent;
    # that breaks all three four-fold axes, so the crystal is orthorhombic rather than
    # cubic and gets the path of the lower symmetry
    lowered = make_structure(_without_symmetry_operations(raw_structure))
    assert "Pmmm" in lowered.generate_kpath().splitlines()[0]


def test_generate_kpath_of_poscar_uses_the_geometry(raw_data):
    pytest.importorskip("seekpath")
    # a POSCAR carries no symmetry, so the elements decide which atoms are equivalent
    # and the cubic path of the perovskite comes back
    cubic = make_structure(raw_data.structure("SrTiO3")).generate_kpath()
    poscar = _perovskite_poscar(_IDEAL_PEROVSKITE)
    assert Structure.from_POSCAR(poscar).generate_kpath() == cubic


@pytest.mark.parametrize(
    "arguments",
    [
        {"kspacing": 0},
        {"kspacing": -0.2},
        {"divisions": [0, 4, 4]},
        {"divisions": [-4, 4, 4]},
        {"divisions": [8, 8]},
        {"divisions": [8, 8, 8, 8]},
        {"divisions": [4, 4, 4], "shift": [0.5, 0.5]},
    ],
)
def test_generate_kmesh_rejects_invalid_arguments(arguments):
    pytest.importorskip("spglib")
    # a mesh that is not sampled or a vector with the wrong number of elements would
    # end up as nan, inf, or a malformed line in the file, so py4vasp refuses it
    structure = Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR)
    with pytest.raises(exception.IncorrectUsage):
        structure.generate_kmesh(**arguments)


@pytest.mark.parametrize("number_points", [0, -10])
def test_generate_kpath_rejects_invalid_number_points(number_points):
    pytest.importorskip("seekpath")
    structure = Structure.from_POSCAR(_BCC_CONVENTIONAL_POSCAR)
    with pytest.raises(exception.IncorrectUsage):
        structure.generate_kpath(number_points=number_points)


_INCOMPLETE_POSCARS = {
    "empty": "",
    "comment only": "Si",
    "no elements or positions": "Si\n5.43\n0 .5 .5\n.5 0 .5\n.5 .5 0",
    "no positions": "Si\n5.43\n0 .5 .5\n.5 0 .5\n.5 .5 0\nSi\n1\nDirect",
    "no coordinate system": "Si\n5.43\n0 .5 .5\n.5 0 .5\n.5 .5 0\nSi\n1",
}


@pytest.mark.parametrize(
    "poscar", _INCOMPLETE_POSCARS.values(), ids=_INCOMPLETE_POSCARS
)
def test_from_POSCAR_rejects_incomplete_content(poscar):
    # a truncated or empty file is a mistake of the user, so py4vasp must not let a
    # bare IndexError or StopIteration escape through an internal traceback
    with pytest.raises(exception.IncorrectUsage):
        Structure.from_POSCAR(poscar)


_MOS2_POSCAR = """\
MoS2
1.0
 3.1600000 0.0000000 0.0000000
-1.5800000 2.7366425 0.0000000
 0.0000000 0.0000000 20.000000
Mo S
1 2
Direct
0.3333333 0.6666667 0.5000000
0.6666667 0.3333333 0.4220000
0.6666667 0.3333333 0.5780000"""

_FCC_PRIMITIVE_POSCAR = """\
Si
5.43
0.0 0.5 0.5
0.5 0.0 0.5
0.5 0.5 0.0
Si
1
Direct
0.00 0.00 0.00"""

_FCC_CONVENTIONAL_POSCAR = """\
Si
5.43
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Si
4
Direct
0.00 0.00 0.00
0.00 0.50 0.50
0.50 0.00 0.50
0.50 0.50 0.00"""


@pytest.mark.parametrize("poscar", [_FCC_PRIMITIVE_POSCAR, _FCC_CONVENTIONAL_POSCAR])
def test_conventional_lattice_vectors(poscar, Assert):
    pytest.importorskip("spglib")
    # both settings of the same crystal have the same conventional cell, and that is
    # the cell the divisions of a generated mesh count along
    structure = Structure.from_POSCAR(poscar)
    Assert.allclose(structure.conventional_lattice_vectors(), 5.43 * np.eye(3))


def test_conventional_lattice_vectors_of_a_slab(Assert):
    pytest.importorskip("spglib")
    # a hexagonal slab keeps its vacuum axis, so the user can see which division
    # belongs to it
    structure = Structure.from_POSCAR(_MOS2_POSCAR)
    actual = structure.conventional_lattice_vectors(symprec=1e-3)
    # the conventional vectors are built from the cell of the POSCAR, which writes
    # a * sqrt(3) / 2 with seven decimals, so they inherit that imprecision
    lengths = np.linalg.norm(actual, axis=1)
    Assert.allclose(lengths, [3.16, 3.16, 20.0], tolerance=1e9)


def test_conventional_lattice_vectors_multiple_steps(Sr2TiO4):
    pytest.importorskip("spglib")
    with pytest.raises(exception.NotImplemented):
        Sr2TiO4[:].conventional_lattice_vectors()


@pytest.mark.parametrize(
    "content",
    [
        "ENCUT = 400\nISMEAR = 0\nSIGMA = 0.2\nNSW = 0\nIBRION = -1\nPREC = A",
        "not a structure at all\njust some text\nthat happens to have\nsix lines\n"
        "of prose in it\nand nothing numeric\nanywhere\nhere",
    ],
    ids=["INCAR", "prose"],
)
def test_from_POSCAR_rejects_content_that_is_not_a_poscar(content):
    # pointing py4vasp at the wrong file is an ordinary slip, so it must not surface
    # as a numpy ValueError about converting a string to a float
    with pytest.raises(exception.IncorrectUsage):
        Structure.from_POSCAR(content)


_VASP4_POSCAR = """\
Si
5.43
0.0 0.5 0.5
0.5 0.0 0.5
0.5 0.5 0.0
2
Direct
0.00 0.00 0.00
0.25 0.25 0.25"""


def test_from_POSCAR_without_elements_offers_every_route():
    with pytest.raises(exception.IncorrectUsage) as error:
        Structure.from_POSCAR(_VASP4_POSCAR)
    message = str(error.value)
    # the message is read by Python users and by command line users, so it must name
    # a route each of them can take
    assert "elements=" in message
    assert "--elements" in message
    # and it must not leak the indentation of the source it is written in
    assert not any(line.startswith("  ") for line in message.splitlines())


def test_from_POSCAR_with_elements_is_accepted(Assert):
    structure = Structure.from_POSCAR(_VASP4_POSCAR, elements=["Si"])
    assert structure.read()["elements"] == ["Si", "Si"]


def sorted_positions(positions):
    positions = np.mod(np.round(np.asarray(positions), 10), 1)
    return positions[np.lexsort(positions.T)]


def test_to_POSCAR_supercell(Sr2TiO4, Assert):
    pytest.importorskip("ase")
    poscar = Sr2TiO4.to_POSCAR(supercell=2, **Sr2TiO4.ion_type_arg)
    actual = Structure.from_POSCAR(poscar).read()
    reference = Sr2TiO4.to_ase(supercell=2, **Sr2TiO4.ion_type_arg)
    Assert.allclose(actual["lattice_vectors"], reference.cell.array)
    assert actual["elements"] == list(reference.symbols)
    Assert.allclose(
        sorted_positions(actual["positions"]),
        sorted_positions(reference.get_scaled_positions()),
    )


def test_to_POSCAR_supercell_along_each_direction(Sr2TiO4, Assert):
    pytest.importorskip("ase")
    scale = (3, 2, 1)
    poscar = Sr2TiO4.to_POSCAR(supercell=scale, **Sr2TiO4.ion_type_arg)
    actual = Structure.from_POSCAR(poscar).read()
    reference = Sr2TiO4.to_ase(supercell=scale, **Sr2TiO4.ion_type_arg)
    Assert.allclose(actual["lattice_vectors"], reference.cell.array)
    assert actual["elements"] == list(reference.symbols)
    Assert.allclose(
        sorted_positions(actual["positions"]),
        sorted_positions(reference.get_scaled_positions()),
    )


def test_to_POSCAR_without_supercell_is_unchanged(Sr2TiO4):
    assert Sr2TiO4.to_POSCAR(supercell=None, **Sr2TiO4.ion_type_arg) == REF_POSCAR
    assert Sr2TiO4.to_POSCAR(supercell=1, **Sr2TiO4.ion_type_arg) == REF_POSCAR


def test_to_POSCAR_not_a_supercell(Sr2TiO4, not_a_supercell):
    with pytest.raises(exception.IncorrectUsage):
        Sr2TiO4.to_POSCAR(supercell=not_a_supercell, **Sr2TiO4.ion_type_arg)


@pytest.fixture(params=[0, -1, (2, 0, 1), (2, -1, 1)])
def empty_supercell(request):
    return request.param


def test_to_POSCAR_empty_supercell(Sr2TiO4, empty_supercell):
    with pytest.raises(exception.IncorrectUsage):
        Sr2TiO4.to_POSCAR(supercell=empty_supercell, **Sr2TiO4.ion_type_arg)


def test_plot_empty_supercell(Sr2TiO4, empty_supercell):
    with pytest.raises(exception.IncorrectUsage):
        Sr2TiO4.plot(supercell=empty_supercell, **Sr2TiO4.ion_type_arg)


def test_to_POSCAR_supercell_is_keyword_only(Sr2TiO4):
    # the first positional argument is ion_types, so a number there is a mistake
    with pytest.raises(TypeError):
        Sr2TiO4.to_POSCAR(2)


@pytest.fixture(scope="module")
def demo_structure(tmp_path_factory):
    from py4vasp import demo

    path = tmp_path_factory.mktemp("structure") / "example"
    return demo.calculation(path).structure


@pytest.mark.parametrize(
    "method", ["lattice_vectors", "positions", "volume", "number_atoms"]
)
def test_accessor_selects_source(demo_structure, method, Assert):
    default = getattr(demo_structure, method)()
    Assert.allclose(getattr(demo_structure, method)("default"), default)
    phonon = getattr(demo_structure, method)("phonon")
    assert np.shape(phonon) == np.shape(default)
    with pytest.raises(exception.IncorrectUsage):
        getattr(demo_structure, method)("unknown_source")


def test_read_selects_source(demo_structure):
    phonon = demo_structure.read(selection="phonon")
    assert phonon["names"] == demo_structure.read()["names"]
    both = demo_structure.read(selection="default, phonon")
    assert both.keys() == {"default", "phonon"}
    # ion_types keeps its position, so existing positional calls do not change
    renamed = demo_structure.read(["A", "B", "C"], "phonon")
    assert renamed["names"][0].startswith("A")


@pytest.mark.parametrize("method", ["read", "to_dict", "to_POSCAR"])
def test_source_passed_as_ion_types_is_rejected(demo_structure, method):
    # ion_types comes first for compatibility, so a positional source lands there
    with pytest.raises(exception.IncorrectUsage, match="selection="):
        getattr(demo_structure, method)("exciton")


@pytest.mark.parametrize(
    "ion_types", (["Ba", "Zr"], ["Ba", "Zr", "S", "Se"]), ids=("too few", "too many")
)
@pytest.mark.parametrize(
    "method", ("read", "to_dict", "to_view", "plot", "to_POSCAR", "to_ase", "to_mdtraj")
)
def test_wrong_number_of_ion_types(raw_data, method, ion_types):
    if method == "to_ase":
        pytest.importorskip("ase")
    if method == "to_mdtraj":
        pytest.importorskip("mdtraj")
    structure = Structure.from_data(raw_data.structure("Sr2TiO4"))
    if method == "to_mdtraj":
        structure = structure[:]
    with pytest.raises(exception.IncorrectUsage, match="3 ion types"):
        getattr(structure, method)(ion_types=ion_types)


def test_step_out_of_range_for_selected_source(demo_structure):
    # the default trajectory has more steps than the exciton one
    assert demo_structure[10].positions().shape == (7, 3)
    with pytest.raises(exception.IncorrectUsage):
        demo_structure[10].positions("exciton")


def test_steps_of_single_structure_source(demo_structure, Assert):
    # a single structure behaves like a trajectory with one step
    single = demo_structure.positions("phonon")
    Assert.allclose(demo_structure[0].positions("phonon"), single)
    with pytest.raises(exception.IncorrectUsage):
        demo_structure[1:3].positions("phonon")
    with pytest.raises(exception.IncorrectUsage):
        demo_structure[5].positions("phonon")


def test_phonon_source_is_a_single_structure(demo_structure):
    # the primitive cell of a phonon calculation is one frame for cell and positions
    assert demo_structure[:].lattice_vectors("phonon").shape == (3, 3)
    poscar = demo_structure.to_POSCAR(selection="phonon")
    assert poscar.splitlines()[5].split() == ["Sr", "Ti", "O"]


def test_exporters_select_source(demo_structure):
    poscar = demo_structure.to_POSCAR(selection="exciton")
    assert poscar.splitlines()[5].split() == ["Sr", "Ti", "O"]
    assert demo_structure.to_view(2, selection="exciton") is not None


def test_other_sources_are_available(demo_structure):
    assert demo_structure.is_available("phonon") is True
    assert demo_structure.is_available("exciton") is True
    assert demo_structure.is_available("poscar") is False
