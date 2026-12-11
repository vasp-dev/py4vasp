# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import warnings
from dataclasses import dataclass

import numpy as np
import pytest

from py4vasp import exception, raw
from py4vasp._calculation._CONTCAR import CONTCAR
from py4vasp._calculation._stoichiometry import Stoichiometry
from py4vasp._calculation.structure import Structure
from py4vasp._util import parse


@dataclass
class GeneralPOSCAR(raw.CONTCAR):
    scaling_factor: str = "default"
    show_ion_types: bool = True
    ion_coordinate_system: str = "direct"
    velocity_coordinate_system: str = "cartesian"
    string_format: str = "default"

    def __str__(self):
        return "\n".join(self._line_generator())

    def _line_generator(self):
        yield self.system
        yield from self._cell_lines()
        yield from self._stoichiometry_lines()
        yield from self._selective_dynamic_line()
        yield from self._ion_position_lines()
        yield from self._lattice_velocity_lines()
        yield from self._ion_velocity_lines()

    def _cell_lines(self):
        yield from self._to_string(self._scale(first_line=True))
        structure = Structure.from_data(self.structure)
        yield from self._to_string(structure.lattice_vectors() / self._scale())

    def _stoichiometry_lines(self):
        if self.show_ion_types:
            stoichiometry = Stoichiometry.from_data(self.structure.stoichiometry)
            yield stoichiometry.to_POSCAR()
        else:
            yield from self._to_string(self.structure.stoichiometry.number_ion_types)

    def _selective_dynamic_line(self):
        if self.selective_dynamics.is_none():
            return
        yield self._formatted_string("selective_dynamics")

    def _ion_position_lines(self):
        yield self._formatted_string(self.ion_coordinate_system)
        if parse.first_char(self.ion_coordinate_system) in "cCkK":
            structure = Structure.from_data(self.structure)
            positions = structure.cartesian_positions() / self._scale()
        else:
            positions = self.structure.positions
        if self.selective_dynamics.is_none():
            yield from self._to_string(positions)
        else:
            for line in zip(positions, self.selective_dynamics):
                row = np.array(line, dtype=np.object_).flatten()
                yield from self._to_string(row)

    def _lattice_velocity_lines(self):
        if self.lattice_velocities.is_none():
            return
        yield self._formatted_string("lattice velocities and vectors")
        yield "1"  # lattice vectors initialized
        yield from self._to_string(self.lattice_velocities)
        structure = Structure.from_data(self.structure)
        yield from self._to_string(structure.lattice_vectors())

    def _ion_velocity_lines(self):
        if self.velocity_coordinate_system == "nonempty":
            yield " "
        if self.ion_velocities.is_none():
            return
        yield self._formatted_string(self.velocity_coordinate_system)
        if parse.first_char(self.velocity_coordinate_system) in "cCkK ":
            velocities = self.ion_velocities
        else:
            # TODO: check that this conversion is appropriate
            lattice_vectors = Structure.from_data(self.structure).lattice_vectors()
            velocities = self.ion_velocities @ np.linalg.inv(lattice_vectors)
        yield from self._to_string(velocities)

    def _scale(self, first_line=False):
        if self.scaling_factor == "default":
            return self.structure.cell.scale
        elif self.scaling_factor == "one":
            return 1.0
        elif self.scaling_factor == "split":
            return [2.0, 3.0, 4.0]
        elif self.scaling_factor == "volume":
            structure = Structure.from_data(self.structure)
            if first_line:
                return -structure.volume()
            else:
                return 1 / 1.1
        elif self.scaling_factor == "missing":
            if first_line:
                return []
            else:
                return 1.0
        elif self.scaling_factor == "too many":
            if first_line:
                return [2.0, 3.0, 4.0, 5.0]
            else:
                return 1.0
        elif self.scaling_factor == "negative":
            return [-1.0, -2.0, -3.0]
        else:
            raise NotImplemented

    def _to_string(self, rows):
        rows = np.atleast_1d(rows)
        if rows.ndim > 1:
            for row in rows:
                yield from self._to_string(row)
        else:
            to_str = lambda x: ("T" if x else "F") if isinstance(x, bool) else str(x)
            yield " ".join(to_str(value) for value in rows)

    def _formatted_string(self, string):
        if self.string_format == "default":
            return string
        elif self.string_format == "capitalize":
            return string.capitalize()
        elif self.string_format == "first letter":
            return parse.first_char(string)
        else:
            raise NotImplemented


@pytest.fixture(
    params=[
        ("Cubic SrTiO3", "SrTiO3"),
        ("With selective dynamics", "SrTiO3"),
        ("With lattice velocities", "SrTiO3"),
        ("With ion velocities", "SrTiO3"),
        ("With velocities", "ZnS"),
        ("Without ion types", "BN"),
        ("Capitalize keywords", "BN"),
        ("First letter only", "SrTiO3"),
        ("Ion velocity string is space", "BN"),
        ("Empty ion velocity string", "BN"),
        ("Trailing nonempty line without velocities", "SrTiO3"),
        ("Multiple scaling factors", "BN"),
        ("Volume scaling factor", "SrTiO3"),
        ("Scaling factor set to 1", "BN"),
        ("Ion coordinates empty", "ZnS"),
        ("Cartesian ion positions", "ZnS"),
        ("Complex example with ion types", "BN"),
        ("Complex example without ion types", "BN"),
    ]
)
def example_poscar(raw_data, request):
    system, selection = request.param
    raw_structure = raw_data.structure(selection)
    common_part = {"structure": raw_structure, "system": system}
    if system in ("Cubic SrTiO3", "Hexagonal ZnS"):
        return raw.CONTCAR(**common_part)
    elif system == "With selective dynamics":
        selective_dynamics = raw.VaspData(np.random.choice([True, False], size=(5, 3)))
        return raw.CONTCAR(**common_part, selective_dynamics=selective_dynamics)
    elif system == "With lattice velocities":
        lattice_velocities = raw.VaspData(np.linspace(0, 0.2, 9).reshape(3, 3))
        return raw.CONTCAR(**common_part, lattice_velocities=lattice_velocities)
    elif system == "With ion velocities":
        ion_velocities = raw.VaspData(0.1 + 0.1 * raw_structure.positions)
        return raw.CONTCAR(**common_part, ion_velocities=ion_velocities)
    elif system == "With velocities":
        return raw.CONTCAR(
            **common_part,
            lattice_velocities=raw.VaspData(np.linspace(-1, 1, 9).reshape(3, 3)),
            ion_velocities=raw.VaspData(0.2 - 0.1 * raw_structure.positions),
        )
    elif system == "Without ion types":
        raw_structure.stoichiometry.ion_types = raw.VaspData(None)
        return GeneralPOSCAR(**common_part, show_ion_types=False)
    elif system == "Capitalize keywords":
        return GeneralPOSCAR(
            **common_part,
            selective_dynamics=raw.VaspData([[True, True, False], [False, True, True]]),
            string_format="capitalize",
        )
    elif system == "First letter only":
        return GeneralPOSCAR(
            **common_part,
            lattice_velocities=raw.VaspData(
                np.array([[0.0, -0.6, 0.2], [0.1, 0.3, -0.2], [0.2, -0.4, 0.4]])
            ),
            string_format="first letter",
        )
    elif system == "Ion velocity string is space":
        ion_velocities = raw.VaspData(np.array([[0.2, 0.4, -0.2], [0.4, 0.6, -0.3]]))
        return GeneralPOSCAR(
            **common_part, ion_velocities=ion_velocities, velocity_coordinate_system=" "
        )
    elif system == "Empty ion velocity string":
        ion_velocities = raw.VaspData(np.array([[0.2, 0.4, -0.2], [0.4, 0.6, -0.3]]))
        return GeneralPOSCAR(
            **common_part, ion_velocities=ion_velocities, velocity_coordinate_system=""
        )
    elif system == "Trailing nonempty line without velocities":
        return GeneralPOSCAR(**common_part, velocity_coordinate_system="newline")
    elif system == "Multiple scaling factors":
        return GeneralPOSCAR(**common_part, scaling_factor="split")
    elif system == "Volume scaling factor":
        return GeneralPOSCAR(**common_part, scaling_factor="volume")
    elif system == "Scaling factor set to 1":
        return GeneralPOSCAR(**common_part, scaling_factor="one")
    elif system == "Ion coordinates empty":
        return GeneralPOSCAR(**common_part, ion_coordinate_system="")
    elif system == "Cartesian ion positions":
        return GeneralPOSCAR(**common_part, ion_coordinate_system="cartesian")
    elif system == "Complex example with ion types":
        return GeneralPOSCAR(
            **common_part,
            selective_dynamics=raw.VaspData([[True, True, False], [False, True, True]]),
            string_format="capitalize",
            lattice_velocities=raw.VaspData(
                np.array([[0.0, -0.6, 0.2], [0.1, 0.3, -0.2], [0.2, -0.4, 0.4]])
            ),
            ion_velocities=raw.VaspData(np.array([[0.2, 0.4, -0.2], [0.4, 0.6, -0.3]])),
            scaling_factor="split",
        )
    elif system == "Complex example without ion types":
        raw_structure.stoichiometry.ion_types = raw.VaspData(None)
        return GeneralPOSCAR(
            **common_part,
            show_ion_types=False,
            ion_coordinate_system="cartesian",
            selective_dynamics=raw.VaspData([[True, True, False], [False, True, True]]),
            string_format="first letter",
            lattice_velocities=raw.VaspData(
                np.array([[0.0, -0.6, 0.2], [0.1, 0.3, -0.2], [0.2, -0.4, 0.4]])
            ),
            ion_velocities=raw.VaspData(np.array([[0.2, 0.4, -0.2], [0.4, 0.6, -0.3]])),
            scaling_factor="volume",
        )
    else:
        raise NotImplementedError


def test_parse_general_poscar(example_poscar, Assert):
    is_general_poscar = isinstance(example_poscar, GeneralPOSCAR)
    poscar_string = create_poscar_string(example_poscar, is_general_poscar)
    actual = parse.POSCAR(poscar_string)
    exact_match = not is_general_poscar
    Assert.same_raw_contcar(actual, example_poscar, exact_match)


def create_poscar_string(example_poscar, is_general_poscar):
    if is_general_poscar:
        return str(example_poscar)
    else:
        return str(CONTCAR.from_data(example_poscar))


@pytest.mark.parametrize("scaling_factor", ("missing", "too many", "negative"))
def test_error_in_scaling_factor(raw_data, scaling_factor):
    raw_poscar = GeneralPOSCAR(
        structure=raw_data.structure("ZnS"),
        system="wrong scaling factor",
        scaling_factor=scaling_factor,
    )
    poscar_string = str(raw_poscar)
    with pytest.raises(exception.ParserError):
        parse.POSCAR(poscar_string)


def test_error_velocities_in_fractional_coordinates(raw_data):
    raw_poscar = GeneralPOSCAR(
        structure=raw_data.structure("BN"),
        system="fractional velocities",
        velocity_coordinate_system="fractional",
        ion_velocities=raw.VaspData(np.array([[0.2, 0.4, -0.2], [0.4, 0.6, -0.3]])),
    )
    poscar_string = str(raw_poscar)
    with pytest.raises(exception.ParserError):
        parse.POSCAR(poscar_string)


@pytest.mark.parametrize("string, expected", (("", " "), (" ", " "), ("foo", "f")))
def test_first_char(string, expected):
    assert parse.first_char(string) == expected


# The INCAR cases are ported from VASP's unit tests (unit-test/test_incar.pf). Where
# VASP repeats a key there, the keys are made distinct, because only the first
# occurrence of a tag is used.
@pytest.mark.parametrize(
    "text, expected",
    (
        ("", {}),
        ("# empty INCAR file", {}),
        ("tag1 = value \n tag2 = 2", {"TAG1": "value", "TAG2": "2"}),
        ("first=1;second=2", {"FIRST": "1", "SECOND": "2"}),
        (
            "first = 1\n# separated by comment\nsecond = 2",
            {"FIRST": "1", "SECOND": "2"},
        ),
        ("# TAG = bash-style comment\n ! TAG2 = fortran-style comment", {}),
        ("# semicolon ; in = comment\n# = in comment\ntag = value", {"TAG": "value"}),
        (
            "bash = inline # comment\nfortran = inline ! comment",
            {"BASH": "inline", "FORTRAN": "inline"},
        ),
        ("first = present # ; commented = out", {"FIRST": "present"}),
        ("second = tag ; ! commented = out", {"SECOND": "tag"}),
        ("comment # = in middle ; of = line", {}),
        ("SYSTEM = Hello World!", {"SYSTEM": "Hello World"}),
        ("A = B = C", {"A": "B = C"}),
        (
            "MAGMOM = 2*1.0 -1 ; PREC = Accurate",
            {"MAGMOM": "2*1.0 -1", "PREC": "Accurate"},
        ),
        ("FOOTAG = \\  \n value", {"FOOTAG": "value"}),
        ("line = continuation\\\ncharacter", {"LINE": "continuation character"}),
    ),
)
def test_incar(text, expected):
    assert parse.INCAR(text) == expected


def test_incar_escape_characters():
    text = """\
assignment = assignment \\= character
semicolon = semicolon \\; character
braces = open \\{ and \\} close
comments = bash \\# and \\! fortran comment
backslash = literal backslash \\\\; # comment ignored"""
    expected = {
        "ASSIGNMENT": "assignment = character",
        "SEMICOLON": "semicolon ; character",
        "BRACES": "open { and } close",
        "COMMENTS": "bash # and ! fortran comment",
        "BACKSLASH": "literal backslash \\",
    }
    assert parse.INCAR(text) == expected


def test_incar_multiline_string():
    text = '''\
multiline = " tag begins by \\"
and is parsed including all
line breaks until the next"
inside = "a = multiline \\= tag ; escape \\;
characters { are \\{ not } needed \\} but #
will \\# still ! be \\! removed \\\\."'''
    expected = {
        "MULTILINE": ' tag begins by "\nand is parsed including all\nline breaks until the next',
        "INSIDE": """\
a = multiline = tag ; escape ;
characters { are { not } needed } but #
will # still ! be ! removed \\.""",
    }
    assert parse.INCAR(text) == expected


@pytest.mark.parametrize("line_break", ("\n", "\r\n"))
def test_incar_line_break(line_break):
    text = line_break.join(("! comment", "FIRST = 1", "", "SECOND = line", ""))
    assert parse.INCAR(text) == {"FIRST": "1", "SECOND": "line"}


@pytest.mark.parametrize(
    "text, expected",
    (
        ("nested/tag=set inline", {"NESTED": {"TAG": "set inline"}}),
        (
            "nested { tag = with inline delimiters }\n"
            "two { layers { of = nesting }}\n"
            "global = tag",
            {
                "NESTED": {"TAG": "with inline delimiters"},
                "TWO": {"LAYERS": {"OF": "nesting"}},
                "GLOBAL": "tag",
            },
        ),
        (
            """\
single {
   group = with
   more = than
   one = tag
}
nested {
   group = with
   multiple {
       layers = and
       tags { defined = within }
       inline = statements ; are = possible
}}""",
            {
                "SINGLE": {"GROUP": "with", "MORE": "than", "ONE": "tag"},
                "NESTED": {
                    "GROUP": "with",
                    "MULTIPLE": {
                        "LAYERS": "and",
                        "TAGS": {"DEFINED": "within"},
                        "INLINE": "statements",
                        "ARE": "possible",
                    },
                },
            },
        ),
        (
            "ignore { ! comment\n   after = open\n} # or = close",
            {"IGNORE": {"AFTER": "open"}},
        ),
        ("group { a = 1 }\nGROUP/b = 2", {"GROUP": {"A": "1", "B": "2"}}),
    ),
)
def test_incar_groups(text, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert parse.INCAR(text) == expected


@pytest.mark.parametrize(
    "text, expected, errors",
    (
        (  # from VASP's test_parse_tag_errors
            """\
missing = # value
correct = tag is parsed
tag with = space
two errors = # in the same line""",
            {"CORRECT": "tag is parsed"},
            """\
In line 1: Tag MISSING is not assigned.
In line 3: Tagname TAG WITH contains invalid characters.
In line 4: Tagname TWO ERRORS contains invalid characters.
In line 4: Tag TWO ERRORS is not assigned.""",
        ),
        (  # from VASP's test_parse_group_errors
            """\
! close without open
}
{
   missing = group name ; tags = ignored
} tag = after close
group with { wrong = format }
unmatched {
   open = delimiter""",
            {"UNMATCHED": {"OPEN": "delimiter"}},
            """\
In line 2: Found unmatched closing }.
In line 3: Missing group name before {.
In line 5: Found = after closing }.
In line 6: Groupname /GROUP WITH/ contains invalid characters.
Group /UNMATCHED/ never closed.""",
        ),
        (  # VASP opens two levels at once, but } closes only one of them
            "open/two { levels = at; the = same time }",
            {"OPEN": {"TWO": {"LEVELS": "at", "THE": "same time"}}},
            "Group /OPEN/ never closed.",
        ),
        (  # VASP silently uses the first occurrence
            "first = 1\nFIRST = 2 ; First = 3",
            {"FIRST": "1"},
            """\
In line 2: Tag FIRST is ignored, because it is already set in line 1.
In line 2: Tag FIRST is ignored, because it is already set in line 1.""",
        ),
        (  # VASP silently skips a line without =
            "ENCUT 400\nISMEAR = 0",
            {"ISMEAR": "0"},
            "In line 1: ENCUT 400 is ignored, because it does not contain =.",
        ),
        (  # VASP does not parse a file without any = at all
            "ENCUT 400\nISMEAR 0",
            {},
            """\
In line 1: ENCUT 400 is ignored, because it does not contain =.
In line 2: ISMEAR 0 is ignored, because it does not contain =.""",
        ),
        (  # VASP reads everything after an unclosed quotation mark as one line
            "# don't \"quote\nENCUT = 500\nISMEAR = 0",
            {},
            "The quotation mark in line 1 is never closed, so the rest of the file "
            "is part of that line.",
        ),
        (  # VASP drops the last character assuming it is the closing quotation mark
            'SYSTEM = "abc\nX = 1',
            {"SYSTEM": "abc\nX = "},
            "The quotation mark in line 1 is never closed, so the rest of the file "
            "is part of that line.",
        ),
        (  # VASP stores these tags, but nothing can read them
            "= 5\nA//B = 1\n/C = 2\nD = 3",
            {"D": "3"},
            """\
In line 1: Tag '' is ignored, because a part of its name is empty.
In line 2: Tag 'A//B' is ignored, because a part of its name is empty.
In line 3: Tag '/C' is ignored, because a part of its name is empty.""",
        ),
        (  # VASP stores both, but a dict can hold only one of them
            "A = 1\nA/B = 2\nC { D = 3 }\nC = 4",
            {"A": "1", "C": {"D": "3"}},
            """\
In line 2: Tag A/B is ignored, because A is already set in line 1.
In line 4: Tag C is ignored, because C/D is already set in line 3.""",
        ),
    ),
)
def test_incar_malformed(text, expected, errors):
    message = f"Found issues when parsing the INCAR file:\n{errors}"
    with pytest.warns(UserWarning) as record:
        assert parse.INCAR(text) == expected
    assert [str(warning.message) for warning in record] == [message]


def test_incar_written_by_user():
    text = """\
 ISPIN = 2

 MAGMOM = 2.0 -2.0 2*0
 EDIFF = 1.E-8
 ISMEAR = 0 ; SIGMA = 0.05
 LDAU = .TRUE.
 LDAUL = 2 -1
NBANDS= 48
KPAR=2 ; NCSHMEM = -1 ; FFTWMAKEPLAN = E ; PREC=Normal
EFERMI = MIDGAP
"""
    expected = {
        "ISPIN": "2",
        "MAGMOM": "2.0 -2.0 2*0",
        "EDIFF": "1.E-8",
        "ISMEAR": "0",
        "SIGMA": "0.05",
        "LDAU": ".TRUE.",
        "LDAUL": "2 -1",
        "NBANDS": "48",
        "KPAR": "2",
        "NCSHMEM": "-1",
        "FFTWMAKEPLAN": "E",
        "PREC": "Normal",
        "EFERMI": "MIDGAP",
    }
    assert parse.INCAR(text) == expected
