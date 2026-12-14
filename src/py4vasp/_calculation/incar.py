# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import warnings

from py4vasp import exception, raw
from py4vasp._calculation.dispatch import (
    DataSource,
    merge_default,
    merge_strings,
    quantity,
)
from py4vasp._util import convert, parse


class IncarHandler:
    """Handler for the INCAR file. Works with exactly one raw.INCAR object."""

    def __init__(self, raw_incar: raw.INCAR):
        self._raw_incar = raw_incar

    @classmethod
    def from_data(cls, raw_incar: raw.INCAR) -> "IncarHandler":
        return cls(raw_incar)

    def to_dict(self) -> dict:
        """Combine the tags the user wrote with the types VASP read them as."""
        typed_tags = _uppercase_tags(self._raw_incar.tags)
        if self._raw_incar.content is None:  # older VASP versions store only the tags
            if not typed_tags:
                raise exception.NoData(_NOT_STORED)
            return _plain_json_tags(typed_tags)
        unused_tags = []
        written_tags = parse.INCAR(self._raw_incar.content)
        result = _merge_tags(written_tags, typed_tags, "", unused_tags)
        if unused_tags and typed_tags:
            message = f"""\
VASP did not use the INCAR tags {", ".join(unused_tags)}, so they are returned as \
written. Please check their spelling and whether they apply to this calculation."""
            warnings.warn(message, UserWarning, stacklevel=2)
        return result

    def __str__(self) -> str:
        if self._raw_incar.content is None:
            raise exception.NoData(_NOT_STORED)
        return self._raw_incar.content


_NOT_STORED = """\
VASP did not store the INCAR file in this calculation. If the INCAR file is still in \
the directory of the calculation, you can read it with the selection "file"."""


def _uppercase_tags(tags):
    "Some parts of VASP store the tags they read in lowercase; uppercase ones win."
    result = {}
    for key, value in tags.items():
        name = key.upper()
        if name in result and key != name:
            continue
        result[name] = _uppercase_tags(value) if isinstance(value, dict) else value
    return result


def _merge_tags(written_tags, typed_tags, prefix, unused_tags):
    result = {}
    for key, value in written_tags.items():
        typed_value = typed_tags.get(key)
        if isinstance(value, dict):
            typed_group = typed_value if isinstance(typed_value, dict) else {}
            name = f"{prefix}{key}/"
            result[key] = _merge_tags(value, typed_group, name, unused_tags)
        elif key in typed_tags and not isinstance(typed_value, dict):
            result[key] = convert.to_plain_json(typed_value)
        else:
            unused_tags.append(prefix + key)
            result[key] = value
    return result


def _plain_json_tags(tags):
    return {
        key: (
            _plain_json_tags(value)
            if isinstance(value, dict)
            else convert.to_plain_json(value)
        )
        for key, value in tags.items()
    }


@quantity("incar")
class Incar:
    """The INCAR file sets the input parameters of a VASP calculation.

    VASP stores the INCAR file as you wrote it in the vaspout.h5 file, together with
    the value of every tag it read. This class gives you both: :py:meth:`read` returns
    the tags you wrote with the values and types VASP used, and :py:meth:`print`
    shows the file as you wrote it. Tags you did not write are not included; VASP
    used its default for them. You can also read an INCAR text file that VASP did not
    run yet by selecting the source "file".

    VASP reads the INCAR file in its own way, e.g., it uses the first occurrence if a
    tag is set more than once, and ignores lines without =. py4vasp follows the same
    rules and warns you about any line that VASP ignores.

    Examples
    --------
    Print the INCAR file of a calculation:

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()
    >>> calculation.incar.print()
    SYSTEM = Sr2TiO4 calculation
    PREC = Accurate
    ENCUT = 520
    EDIFF = 1E-6
    IBRION = 2 ; NSW = 40
    ISMEAR = 0 ; SIGMA = 0.05  # Gaussian smearing
    LORBIT = 11
    LDAU = F
    <BLANKLINE>
    """

    def __init__(self, source, quantity_name: str = "incar"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(cls, raw_incar: raw.INCAR) -> "Incar":
        """Create an Incar dispatcher from raw data (convenience for testing)."""
        return cls(source=DataSource(raw_incar))

    def read(self, selection: str | None = None) -> dict:
        """Read the tags of the INCAR file into a dictionary.

        Every tag you wrote maps to the value VASP used. VASP decides the type of a
        value only when it reads the tag, so the value has the type VASP read it as,
        e.g., ``LDAU = F`` becomes False and ``ENCUT = 520`` becomes 520.0. The tags of
        a group, ``NAME { TAG = value }`` or ``NAME/TAG = value``, are nested in a
        dictionary of the group. The result is plain JSON: arrays become lists, and
        values that are not finite (NaN or Infinity) become None.

        A tag VASP did not read keeps the string you wrote and py4vasp warns about
        it, because a misspelled tag is silently ignored by VASP. An INCAR file that
        VASP did not run yet (selection "file") has only strings, and py4vasp cannot
        tell a misspelled tag in it apart, because only VASP knows its tags.

        Parameters
        ----------
        selection : str | None
            Select the source of the INCAR. By default py4vasp reads the INCAR stored
            in the vaspout.h5 file; select "file" to read the INCAR file in the
            directory of the calculation instead. To read a file with another name,
            create the calculation from that file, e.g.,
            ``Calculation.from_file("run/INCAR.hse").incar.read("file")``.

        Returns
        -------
        -
            A dictionary that maps every tag of the INCAR file to its value, or the
            name of every group to a dictionary of its tags.

        Examples
        --------
        Read the tags of a calculation:

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> tags = calculation.incar.read()
        >>> tags["ENCUT"]
        520.0
        >>> tags["LDAU"]
        False
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            IncarHandler.from_data,
            IncarHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection)

    def print(self, selection: str | None = None) -> None:
        """Print the INCAR file as you wrote it.

        Parameters
        ----------
        selection : str | None
            Select the source of the INCAR, see :py:meth:`read`.
        """
        print(self.__str__(selection))

    def selections(self) -> dict:
        """Returns possible alternatives for this particular quantity VASP can produce.

        The returned dictionary contains a single item with the name of the quantity
        mapping to all possible selections. Each of these selections may be passed to
        the other methods of this quantity to choose which output of VASP is used.
        Not every calculation contains every source; use :py:meth:`is_available` to
        check which ones this calculation contains.

        Returns
        -------
        dict
            The key indicates this quantity and the value lists the possible choices
            for the selection argument of its other methods.
        """
        from py4vasp._raw import definition as raw_module

        return {self._quantity_name: list(raw_module.selections(self._quantity_name))}

    def __str__(self, selection: str | None = None) -> str:
        return merge_strings(
            self._source,
            self._quantity_name,
            selection,
            IncarHandler.from_data,
            IncarHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))
