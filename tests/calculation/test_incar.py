# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import json
import warnings

import h5py
import numpy as np
import pytest

import py4vasp
from py4vasp import exception, raw
from py4vasp._calculation.incar import Incar


@pytest.fixture
def incar(raw_data):
    raw_incar = raw_data.incar("Sr2TiO4")
    incar = Incar.from_data(raw_incar)
    incar.ref = raw_incar
    return incar


def test_read(incar):
    expected = {
        "SYSTEM": "Sr2TiO4 calculation",
        "PREC": "Accurate",
        "ENCUT": 520.0,
        "EDIFF": 1e-6,
        "IBRION": 2,
        "NSW": 40,
        "ISMEAR": 0,
        "SIGMA": 0.05,
        "LORBIT": 11,
        "LDAU": False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = incar.read()
    assert actual == expected
    assert list(actual) == list(expected)  # in the order of the INCAR file
    assert type(actual["LDAU"]) is bool


def test_to_dict_is_alias_of_read(incar):
    assert incar.to_dict() == incar.read()


def test_read_is_plain_json():
    content = "MAGMOM = 2*1.0 -1\nLDAUU = 2 0\nNELM = 60\nLOPTICS = T"
    tags = {
        "MAGMOM": np.array([1.0, 1.0, -1.0]),
        "LDAUU": np.array([2.0, np.nan]),
        "NELM": np.int32(60),
        "LOPTICS": True,
    }
    actual = Incar.from_data(raw.INCAR(content, tags)).read()
    assert actual == {
        "MAGMOM": [1.0, 1.0, -1.0],
        "LDAUU": [2.0, None],
        "NELM": 60,
        "LOPTICS": True,
    }
    json.dumps(actual, allow_nan=False)


def test_read_nests_groups():
    content = "ML { MODE = train ; LMLFF = T }\nENCUT = 400"
    tags = {"ML": {"MODE": "train", "LMLFF": True}, "ENCUT": 400.0}
    actual = Incar.from_data(raw.INCAR(content, tags)).read()
    assert actual == {"ML": {"MODE": "train", "LMLFF": True}, "ENCUT": 400.0}


def test_read_keeps_unused_tags_as_written_and_warns():
    content = "ENCUT = 520\nENCTU = 400\nLMLFF = T"
    tags = {"ENCUT": 520.0}
    with pytest.warns(UserWarning, match="ENCTU, LMLFF") as record:
        actual = Incar.from_data(raw.INCAR(content, tags)).read()
    assert actual == {"ENCUT": 520.0, "ENCTU": "400", "LMLFF": "T"}
    assert len(record) == 1


def test_read_ignores_tags_vasp_wrote_but_the_user_did_not():
    # VASP writes ISMEAR a second time in lowercase
    tags = {"ISMEAR": 0, "ismear": 0}
    actual = Incar.from_data(raw.INCAR("ISMEAR = 0", tags)).read()
    assert actual == {"ISMEAR": 0}


def test_read_finds_tags_vasp_stored_in_lowercase():
    # some parts of VASP store the tags they read in lowercase, e.g., electron phonon
    content = "ELPH_RUN = T\nELPH { MODE = 1 }\nISMEAR = 0"
    tags = {"elph_run": True, "elph": {"mode": 1}, "ISMEAR": 0, "ismear": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = Incar.from_data(raw.INCAR(content, tags)).read()
    assert actual == {"ELPH_RUN": True, "ELPH": {"MODE": 1}, "ISMEAR": 0}


def test_read_without_content_uses_uppercase_tags():
    tags = {"ISMEAR": 0, "ismear": 1, "elph_run": True}
    actual = Incar.from_data(raw.INCAR(content=None, tags=tags)).read()
    assert actual == {"ISMEAR": 0, "ELPH_RUN": True}


def test_read_without_stored_incar_raises():
    incar = Incar.from_data(raw.INCAR(content=None))
    with pytest.raises(exception.NoData):
        incar.read()
    with pytest.raises(exception.NoData):
        incar.print()


def test_read_file_keeps_strings():
    raw_incar = raw.INCAR(content="ENCUT = 520\nLWAVE = F")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = Incar.from_data(raw_incar).read()
    assert actual == {"ENCUT": "520", "LWAVE": "F"}


def test_read_without_content_returns_the_tags_vasp_read():
    tags = {"ENCUT": 520.0, "MAGMOM": np.array([1.0, -1.0])}
    actual = Incar.from_data(raw.INCAR(content=None, tags=tags)).read()
    assert actual == {"ENCUT": 520.0, "MAGMOM": [1.0, -1.0]}


def test_print(incar, format_):
    actual, _ = format_(incar)
    assert actual == {"text/plain": incar.ref.content}


def test_print_writes_to_stdout(incar, capsys):
    assert incar.print() is None
    assert capsys.readouterr().out == incar.ref.content + "\n"


def test_selections(incar):
    assert incar.selections() == {"incar": ["default", "file"]}


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.incar("Sr2TiO4")
    check_factory_methods(Incar, data, skip_methods=["selections"])


def test_file_not_available_from_hdf5_file(tmp_path):
    # Calculation.from_file replaces the INCAR file with the HDF5 file
    filename = tmp_path / "vaspout.h5"
    with h5py.File(filename, "w") as h5f:
        h5f["version/major"] = 6
    calculation = py4vasp.Calculation.from_file(filename)
    assert not calculation.incar.is_available("file")
