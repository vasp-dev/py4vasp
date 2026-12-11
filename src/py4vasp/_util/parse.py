# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import itertools
import warnings
from dataclasses import dataclass
from typing import List

import numpy as np

from py4vasp import exception, raw
from py4vasp._raw.data_wrapper import VaspData


def POSCAR(poscar_string):
    """Converts a string POSCAR file to a CONTCAR object.

    The CONTCAR object contains the Structure object and the system
    name (comment line), and the optional arguments selective_dynamics,
    lattice_velocities, and ion_velocities. The optional arguments are
    only included if they are present in the POSCAR file.

    Parameters
    ----------
    poscar_string : str
        A string in POSCAR format.

    Returns
    -------
    CONTCAR
        A CONTCAR object with the data in the string.
    """
    parser = PoscarParser(poscar_string.splitlines())
    contcar_content = parser.parse_lines()
    structure_keys = ["stoichiometry", "cell", "positions"]
    structure_content = {key: contcar_content.pop(key) for key in structure_keys}
    contcar_content["structure"] = raw.Structure(**structure_content)
    return raw.CONTCAR(**contcar_content)


@dataclass
class PoscarParser:
    poscar_lines: List[str]

    def parse_lines(self):
        try:
            return self._parse_mandatory_and_optional_lines()
        except ValueError as error:
            # a number was expected where the file has something else, so this is
            # very likely not a POSCAR at all
            message = f"""\
The file does not look like a POSCAR: {error}. A POSCAR contains a comment line, a
scaling factor, three lattice vectors, the number of ions per type, the coordinate
system, and one line per ion. Please check that you selected the right file."""
            raise exception.IncorrectUsage(message) from error
        except StopIteration as error:
            # the mandatory parts consume the lines with next, so an incomplete file
            # exhausts the iterator; the optional parts handle that case themselves
            message = """\
The POSCAR ended before all required parts were read. A POSCAR contains a comment
line, a scaling factor, three lattice vectors, the number of ions per type, the
coordinate system, and one line per ion. Please check that the file is complete."""
            raise exception.IncorrectUsage(message) from error

    def _parse_mandatory_and_optional_lines(self):
        remaining_lines = iter(self.poscar_lines)
        result = {"system": next(remaining_lines)}
        result, remaining_lines = self._parse_scaling_factor(result, remaining_lines)
        result, remaining_lines = self._parse_cell(result, remaining_lines)
        result, remaining_lines = self._parse_stoichiometry(result, remaining_lines)
        result, remaining_lines = self._parse_ion_lines(result, remaining_lines)
        result, remaining_lines = self._parse_lattice_velocity(result, remaining_lines)
        result, remaining_lines = self._parse_ion_velocities(result, remaining_lines)
        del result["scaling_factor"]  # remove unnessary element
        return result

    def _parse_scaling_factor(self, result, remaining_lines):
        """The scaling factor from the POSCAR file.

        Parses the scaling factor, deciding it the scaling factor is a single
        number (all dimensions) or a vector (each dimension). If the scaling
        if a negative number, then it is interpreted as a volume and the
        a single scaling is computed to make sure that the volume of the final
        cell is the same.
        """
        scaling_factor = next(remaining_lines)
        scaling_factor = np.squeeze(scaling_factor.split()).astype(np.float64)
        if scaling_factor.size not in [1, 3]:
            message = "The scaling factor should be one or three numbers"
            raise exception.ParserError(message)
        if scaling_factor.ndim == 1 and np.any(scaling_factor <= 0):
            message = "A negative scaling factor is only allowed for a single value."
            raise exception.ParserError(message)
        result["scaling_factor"] = scaling_factor
        return result, remaining_lines

    def _parse_cell(self, result, remaining_lines):
        """The cell from the POSCAR file.

        Parses the cell from the POSCAR file. The cell is parsed as is and
        the scaling factor is reported in the Cell object. In case volume scaling
        is used, the scaling factor is computed to make sure that the volume of
        the final cell is the same.
        """
        lattice_vectors = [next(remaining_lines).split() for _ in range(3)]
        lattice_vectors = np.array(lattice_vectors, dtype=np.float64)
        scaling_factor = result["scaling_factor"]
        if scaling_factor.ndim == 1:
            lattice_vectors *= scaling_factor
            scaling_factor = 1
        elif scaling_factor < 0:
            volume_ratio = abs(scaling_factor) / self._get_volume(lattice_vectors)
            result["scaling_factor"] = scaling_factor = volume_ratio ** (1 / 3)
        result["cell"] = raw.Cell(VaspData(lattice_vectors), VaspData(scaling_factor))
        return result, remaining_lines

    @staticmethod
    def _get_volume(lattice_vectors):
        return np.abs(np.linalg.det(lattice_vectors))

    def _parse_stoichiometry(self, result, remaining_lines):
        """The stoichiometry from the POSCAR file.

        Parses the stoichiometry from the POSCAR file. The stoichiometry is parsed as is
        and the species names are reported in the Topology object. If the species
        names are not specified in the POSCAR file, then the species names must
        be supplied as an argument.
        """
        possible_ion_types = next(remaining_lines)
        has_ion_types = all(type.isalpha() for type in possible_ion_types.split())
        if has_ion_types:
            ion_types = np.array(possible_ion_types.split())
        else:
            remaining_lines = _put_back(remaining_lines, possible_ion_types)
            ion_types = None
        number_ion_types = np.array(next(remaining_lines).split(), dtype=np.int32)
        result["stoichiometry"] = raw.Stoichiometry(
            number_ion_types=VaspData(number_ion_types),
            ion_types=VaspData(ion_types),
        )
        return result, remaining_lines

    def _parse_ion_lines(self, result, remaining_lines):
        """The ion positions and selective dynamics from the POSCAR file.

        Checks if the POSCAR file has selective dynamics. The check is done
        by looking at the 7th line of the POSCAR file. If the first letter
        is 'S' or 's', then it is assumed that the POSCAR file has selective
        dynamics.

        Parses the ion positions and selective dynamics from the POSCAR file.
        The ion positions and selective dynamics are parsed as is and the
        positions are reported in the Structure object. If the positions are
        specified in Cartesian coordinates, then the positions are converted
        to direct coordinates.
        """
        possible_selective_dynamics = next(remaining_lines)
        has_selective_dynamics = first_char(possible_selective_dynamics) in "sS"
        if not has_selective_dynamics:
            remaining_lines = _put_back(remaining_lines, possible_selective_dynamics)

        coordinate_system = next(remaining_lines)
        number_ions = np.sum(result["stoichiometry"].number_ion_types)
        positions = []
        selective_dynamics = []
        for _ in range(number_ions):
            self._parse_ion_line(next(remaining_lines), positions, selective_dynamics)

        positions = self._to_fractional(result, positions, coordinate_system)
        result["positions"] = VaspData(positions)
        if has_selective_dynamics:
            result["selective_dynamics"] = VaspData(np.array(selective_dynamics))
        return result, remaining_lines

    @staticmethod
    def _parse_ion_line(line, positions, selective_dynamics):
        parts = line.split()
        positions.append(np.array(parts[:3], dtype=np.float64))
        selective_dynamics.append(np.array([x == "T" for x in parts[3:]]))

    def _to_fractional(self, result, positions, coordinate_system):
        if not first_char(coordinate_system) in "cCkK":
            return np.array(positions)
        cartesian_positions = np.array(positions) * result["scaling_factor"]
        inverse_lattice_vectors = self._get_inverse_lattice_vectors(result["cell"])
        direct_positions = cartesian_positions @ inverse_lattice_vectors
        return np.remainder(direct_positions, 1)

    def _parse_lattice_velocity(self, result, remaining_lines):
        """The lattice velocities from the POSCAR file.

        Checks if the POSCAR file has lattice velocities. The check is done
        by looking at the line after the positions. If that line
        is 'Lattice velocities and vectors', then it is assumed that the POSCAR
        file has lattice velocities.

        Parses the lattice velocities from the POSCAR file. The lattice velocities
        are parsed as is and the velocities are reported in the Structure object.
        If the velocities are specified in Direct coordinates, then the velocities
        are converted to Cartesian coordinates.
        """
        try:
            possible_lattice_velocities = next(remaining_lines)
        except StopIteration:  # lattice velocity is optional
            return result, remaining_lines
        if not first_char(possible_lattice_velocities) in "lL":
            remaining_lines = _put_back(remaining_lines, possible_lattice_velocities)
            return result, remaining_lines
        init_lattice_velocities = next(remaining_lines)
        if init_lattice_velocities.strip() != "1":
            message = "Only init lattice velocities = 1 is implemented!"
            raise exception.ParserError(message)
        lattice_velocities = [next(remaining_lines).split() for _ in range(6)]
        lattice_velocities = np.array(lattice_velocities[:3], np.float64)
        result["lattice_velocities"] = VaspData(lattice_velocities)
        return result, remaining_lines

    def _parse_ion_velocities(self, result, remaining_lines):
        """The ion velocities from the POSCAR file.

        Checks if the POSCAR file has ion velocities. The header for the ion
        velocities can be either 'Cartesian' or 'Direct' or an empty line
        (assumed to be Cartesian). If the header is not one of these, then
        it is assumed that the POSCAR file does not have ion velocities.

        Parses the ion velocities from the POSCAR file. The ion velocities
        are parsed as is and the velocities are reported in the Structure object.
        If the velocities are specified in Direct coordinates, then the velocities
        are converted to Cartesian coordinates.
        """
        try:
            possible_coordinate_system = next(remaining_lines)
            possible_first_ion_velocity = next(remaining_lines)
            remaining_lines = _put_back(remaining_lines, possible_first_ion_velocity)
        except StopIteration:  # velocities are optional
            return result, remaining_lines
        coordinate_system = possible_coordinate_system
        number_ions = np.sum(result["stoichiometry"].number_ion_types)
        ion_velocities = [next(remaining_lines).split() for _ in range(number_ions)]
        ion_velocities = np.array(ion_velocities, dtype=np.float64)
        if not first_char(coordinate_system) in "cCkK ":
            # I'm not sure this implementation is correct, in VASP there is a factor of
            # POTIM to convert between Cartesian to fractional coordinates. Since this
            # case is not common, let's raise an error instead
            ion_velocities = self._convert_direct_to_cartesian(
                result["cell"], ion_velocities, scale=False
            )
            message = "Velocities can only be parsed in Cartesian coordinates."
            raise exception.ParserError(message)
        result["ion_velocities"] = VaspData(ion_velocities)
        return result, remaining_lines

    @staticmethod
    def _get_inverse_lattice_vectors(cell):
        """Get the inverse of lattice vectors from the cell.

        The inverse of the lattice vectors are related to the reciprocal lattice vectors
        up to a factor of 2 * pi.
        """
        lattice_vectors = cell.lattice_vectors.data * cell.scale
        return np.linalg.inv(lattice_vectors)

    @staticmethod
    def _convert_direct_to_cartesian(cell, x, scale=True):
        if scale:
            lattice_vectors = cell.lattice_vectors.data * cell.scale
        else:
            lattice_vectors = np.array(cell.lattice_vectors.data)
        cartesian_positions = x @ lattice_vectors.T
        return cartesian_positions


def _put_back(iterator, item):
    return itertools.chain([item], iterator)


def first_char(string):
    "Return first character of string of ' ' if string is empty"
    return " " if len(string) == 0 else string[0]


def INCAR(incar_string):
    """Split the content of an INCAR file into its tags the same way VASP does.

    The rules follow VASP's INCAR reader (incar_reader.F); the private helpers below
    name the Fortran routine they port. Tags are separated by line breaks and by ;,
    and # or ! start a comment. A \\ escapes the next special character, and before a
    line break it continues the line. A value starting with " runs until the closing "
    and keeps its line breaks. Tags are case insensitive and returned in uppercase.
    Tags inside a group, ``NAME { TAG = value }`` or ``NAME/TAG = value``, are returned
    as a nested dictionary.

    VASP decides the type of a value only when a routine reads the tag, so the values
    are returned as the strings VASP would pass to that routine.

    Malformed lines are skipped with a single warning that lists them all. Besides
    the issues VASP reports, the warning lists issues VASP passes over silently: a tag
    set more than once (VASP uses the first one), a line without =, and a tag that is
    also the name of a group, which a dictionary cannot hold.

    Parameters
    ----------
    incar_string : str
        The content of an INCAR file.

    Returns
    -------
    dict
        Maps every tag to its value as a string, or every group to its tags.
    """
    parser = _IncarParser()
    tags = parser.parse(incar_string)
    if parser.errors:
        message = "Found issues when parsing the INCAR file:\n" + "\n".join(
            parser.errors
        )
        warnings.warn(message, UserWarning, stacklevel=2)
    return tags


_INCAR_ESCAPE = "\\"
_INCAR_QUOTE = '"'
_INCAR_END_INLINE = ";"
_INCAR_COMMENTS = "#!"
_INCAR_ESCAPABLE = '\n;{}=\\#!"'
_INCAR_SEPARATOR = "/"
_INCAR_VALID_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789/")
_INCAR_UPPERCASE = str.maketrans(
    "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


class _IncarParser:
    "Port of incar_from_string, collecting the tags into a nested dictionary."

    def __init__(self):
        self.tags = {}
        self.errors = []
        self._line_numbers = {}

    def parse(self, text):
        # VASP does not parse a file without any =, which gives no tags either; the
        # lines are parsed anyway to report them
        line = _IncarLine()
        for string, line_number in _incar_lines(text):
            line = _IncarLine.from_string(string, line_number, line)
            self.errors.extend(line.errors)
            if line.has_tag:
                self._add_tag(line)
        if line.group != _INCAR_SEPARATOR:
            self.errors.append(f"Group {line.group} never closed.")
        self._check_quotes_closed(text)
        return self.tags

    def _check_quotes_closed(self, text):
        "VASP silently reads everything after an unclosed quotation mark as one line."
        position = _unclosed_quote(text)
        if position is None:
            return
        line_breaks = _find_unescaped(text[:position], newline=True, special=False)
        message = f"""\
The quotation mark in line {len(line_breaks) + 1} is never closed, so the rest of the \
file is part of that line."""
        self.errors.append(message)

    def _add_tag(self, line):
        if "" in line.key.split(_INCAR_SEPARATOR):  # VASP stores it, but cannot read it
            message = (
                f"Tag {line.key!r} is ignored, because a part of its name is empty."
            )
            self.errors.append(f"In line {line.line_number}: {message}")
            return
        conflict = self._conflicting_key(line.key)
        if conflict is not None:
            reason = "it is" if conflict == line.key else f"{conflict} is"
            message = f"Tag {line.key} is ignored, because {reason} already set in line"
            message = (
                f"In line {line.line_number}: {message} {self._line_numbers[conflict]}."
            )
            self.errors.append(message)
            return
        self._line_numbers[line.key] = line.line_number
        *groups, name = line.key.split(_INCAR_SEPARATOR)
        target = self.tags
        for group in groups:
            target = target.setdefault(group, {})
        target[name] = line.value

    def _conflicting_key(self, key):
        "A key set before that is the same as this one, or a group or tag within it."
        for other in self._line_numbers:
            if other == key or _is_group_of(other, key) or _is_group_of(key, other):
                return other
        return None


def _is_group_of(group, key):
    return key.startswith(group + _INCAR_SEPARATOR)


@dataclass
class _IncarLine:
    line_number: int = 0
    group: str = _INCAR_SEPARATOR
    is_comment: bool = False
    trailing_comment: bool = False
    termination: str = ""
    key: str = ""
    value: str = ""
    has_tag: bool = False
    errors: list = None

    @classmethod
    def from_string(cls, line, line_number, previous_line):
        "Port of parse_line, VASP's interpretation of one line of the INCAR file."
        result = cls(line_number, previous_line.group, termination=_termination(line))
        result.errors = []
        is_comment_line = line.startswith(tuple(_INCAR_COMMENTS))
        result.is_comment = previous_line.ends_with_comment() or is_comment_line
        if result.is_comment:
            return result
        comments = _find_unescaped(line, _INCAR_COMMENTS)
        trimmed_line = line[: comments[0]] + result.termination if comments else line
        # Fortran compares strings padded with blanks
        result.trailing_comment = trimmed_line.rstrip(" ") != line.rstrip(" ")
        result._parse_open_group(trimmed_line)
        result._parse_tag(trimmed_line)
        result._parse_close_group(trimmed_line)
        result._check_assignment_present(trimmed_line)
        return result

    def ends_with_comment(self):
        "A comment ended by ; extends to the next statement (VASP's is_comment)."
        comment = self.is_comment or self.trailing_comment
        return comment and self.termination == _INCAR_END_INLINE

    def _parse_open_group(self, line):
        self._first = 0
        for index in _find_unescaped(line, "{"):
            name = line[self._first : index].strip(" ").translate(_INCAR_UPPERCASE)
            self._first = index + 1
            self.group += name + _INCAR_SEPARATOR
            if not name:
                self._append_error("Missing group name before {.")
            if not _is_valid_name(name):
                message = f"Groupname {self.group} contains invalid characters."
                self._append_error(message)
        double_separator = 2 * _INCAR_SEPARATOR
        self._valid_group = _is_valid_name(self.group)
        self._valid_group = self._valid_group and double_separator not in self.group

    def _parse_tag(self, line):
        "Port of split_at_assignment, format_key, and check_key_val_correct."
        assignment = line.find("=")
        closing = _find_unescaped(line, "}")
        if closing:
            last = closing[0]
        else:
            last = len(line) - len(self.termination.rstrip(" "))
        if assignment >= last:
            self._append_error("Found = after closing }.")
        self.has_tag = 0 <= assignment < last and self._valid_group
        if not self.has_tag:
            return
        key = line[self._first : assignment].strip(" ").translate(_INCAR_UPPERCASE)
        self.key = self.group[1:] + key
        self.value = _format_value(line[assignment + 1 : last].strip(" "))
        if not _is_valid_name(self.key):
            self._append_error(f"Tagname {self.key} contains invalid characters.")
            self.has_tag = False
        if not self.value:
            self._append_error(f"Tag {self.key} is not assigned.")
            self.has_tag = False

    def _parse_close_group(self, line):
        for _ in _find_unescaped(line, "}"):
            position = self.group[:-1].rfind(_INCAR_SEPARATOR)
            if position < 0:
                self._append_error("Found unmatched closing }.")
                self.group = _INCAR_SEPARATOR
                return
            self.group = self.group[: position + 1]

    def _check_assignment_present(self, line):
        "VASP silently skips a statement without =; we report it."
        statement = line[: len(line) - len(self.termination)].strip(" ")
        if not statement or "=" in statement or _find_unescaped(statement, "{}"):
            return
        self._append_error(f"{statement} is ignored, because it does not contain =.")

    def _append_error(self, message):
        self.errors.append(f"In line {self.line_number}: {message}")


def _is_valid_name(name):
    return all(char in _INCAR_VALID_CHARS for char in name)


def _incar_lines(text):
    """Port of setup_parser and next_line: split at unescaped line breaks and ; and
    return every statement together with the number of the line it starts in."""
    line_ends = _find_unescaped(text, _INCAR_END_INLINE, newline=True)
    line_breaks = _find_unescaped(text, newline=True, special=False)
    first = 0
    line_number = 1
    for last in line_ends:
        next_line_number = sum(line_break <= last for line_break in line_breaks) + 1
        if text.startswith("\r\n", last):  # windows line break has two characters
            last += 1
        yield text[first : last + 1].strip(" "), line_number
        first = last + 1
        line_number = next_line_number
    if first < len(text):
        yield text[first:].strip(" "), line_number


def _termination(line):
    "The line break or ; that ends the line, if any."
    indices = _find_unescaped(line, _INCAR_END_INLINE, newline=True)
    return line[indices[0] :] if indices else ""


def _format_value(value):
    "Port of format_val: quoted values keep their line breaks, others are joined."
    is_quoted = value[:1] == _INCAR_QUOTE
    value = _remove_escape_characters(value)
    if is_quoted:
        return value[1 : len(value) - 1]
    return _replace_newline_with_space(value).strip(" ")


def _replace_newline_with_space(text):
    for index in _find_unescaped(text, newline=True, special=False):
        text = text[:index] + " " + text[index + 1 :]
    return text


def _remove_escape_characters(text):
    "Port of remove_escape_characters: drop a \\ that escapes a special character."
    indices = [index for index, char in enumerate(text) if char == _INCAR_ESCAPE]
    result = ""
    position = 0
    for count, index in enumerate(indices):
        next_char = index + 1
        if next_char >= len(text):
            break
        if count > 0 and position == index:  # this \ was escaped by the previous one
            continue
        if _should_remove_escape_character(text[next_char:]):
            result += text[position:index]
            position = next_char
    return result + text[position:]


def _should_remove_escape_character(text):
    "The next character is special, or only spaces separate the \\ from a line break."
    positions = [text.find(char) for char in _INCAR_ESCAPABLE]
    next_special = min(
        (position for position in positions if position >= 0), default=-1
    )
    if next_special == text.find("\n"):
        first_non_space = len(text) - len(text.lstrip(" ")) if text.strip(" ") else -1
        return next_special == first_non_space
    return next_special == 0


def _unclosed_quote(text):
    "The position of a quotation mark that opens a value which is never closed."
    opening = None
    active_escape = False
    for position, char in enumerate(text):
        if char == _INCAR_QUOTE and not active_escape:
            opening = position if opening is None else None
        active_escape = char == _INCAR_ESCAPE and not active_escape
    return opening


def _find_unescaped(text, search="", newline=False, special=True):
    """Port of VASP's indexer: the positions of the characters in search, and of the
    line breaks if requested, that are neither escaped by \\ nor inside quotes. A line
    break is also escaped if only spaces separate it from the \\. Without the special
    flag, \\ and quotes have no meaning."""
    indices = []
    active_escape = escape_with_whitespace = active_ignore = newline_dos = False
    for position, char in enumerate(text):
        is_ignore = special and char == _INCAR_QUOTE and not active_escape
        is_escape = special and char == _INCAR_ESCAPE and not active_escape
        # the second character of a windows line break is not a separate line break
        is_newline_unix = not newline_dos and char == "\n"
        newline_dos = text.startswith("\r\n", position) and not escape_with_whitespace
        is_newline = (is_newline_unix or char == "\r") and not escape_with_whitespace
        is_match = (char in search and not active_escape) or (newline and is_newline)
        if is_match and not active_ignore:
            indices.append(position)
        if is_ignore:
            active_ignore = not active_ignore
        escape_with_whitespace = is_escape or (escape_with_whitespace and char == " ")
        active_escape = is_escape
    return indices
