# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
from py4vasp import exception
from py4vasp._calculation import _stoichiometry
from py4vasp._calculation.dispatch import (
    DataSource,
    _dispatch,
    merge_default,
    merge_strings,
    merge_to_database,
    quantity,
)
from py4vasp._raw import data as raw
from py4vasp._raw.models import ProjectorModel
from py4vasp._util import check, convert, form, index, select

SPIN_PROJECTION = "is_spin_projection"
_L_LABELS = ("s", "p", "d", "f")
_LM_LABELS = (
    "s",
    *("py", "pz", "px"),
    *("dxy", "dyz", "dz2", "dxz", "dx2y2"),
    *("fy3x2", "fxyz", "fyz2", "fz3", "fxz2", "fzx2", "fx3"),
)
# Before this version, VASP labeled lm-resolved projections with _L_LABELS unless LORBIT
# was 11 or 12. Newer labels may have another meaning so a mismatch is an error for them.
_VERSION_WITH_CORRECT_LABELS = raw.Version(6, 7)
_NUMBER_LM_CHANNELS = (9, 16)  # up to d or f orbitals
selection_doc = """\
selection : str | None
    A string specifying the projection of the orbitals, the source of the data, or
    both. There are four distinct possibilities:

    -   To specify the **atom**, you can either use its element name (Si, Al, ...)
        or its index as given in the input file (1, 2, ...). For the latter
        option it is also possible to specify ranges (e.g. 1:4).
    -   To select a particular **orbital** you can give a string (s, px, dxz, ...)
        or select multiple orbitals by their angular momentum (s, p, d, f).
    -   For the **spin**, you have the options up, down, or total.
    -   To select a **source** other than the default mesh specified in the KPOINTS
        file, choose e.g. "kpoints_opt" if you used a KPOINTS_OPT file, or "qp" after a
        GW calculation; :py:meth:`selections` lists every source. Nest a projection
        inside the source, e.g. `kpoints_opt(Sr(d))`, if VASP wrote projections for it.

    You separate multiple selections by commas or whitespace and can nest them using
    parenthesis, e.g. `Sr(s, p)` or `s(up), p(down)`. The order of the selections
    does not matter, but it is case sensitive to distinguish p (angular momentum
    l = 1) from P (phosphorus).

    It is possible to add or subtract different components, e.g., a selection of
    "Ti(d) - O(p)" would project onto the d orbitals of Ti and the p orbitals of O and
    then compute the difference of these two selections.

    You can only select orbitals that VASP included in the projection, e.g., f is not
    available if the projection stops at d. For some values of :tag:`LORBIT` (1, 2, 13,
    and 14), VASP versions before 6.7 label the orbitals incorrectly; py4vasp corrects
    this. For any other output where the labels do not match the projections, selecting
    an orbital raises an error, but you can still select atoms and spins.

    If you are unsure about the specific projections that are available,
    :py:meth:`selections` lists them under the keys "atom", "orbital", and "spin".
"""
# The example belongs to the Examples section of every routine that documents its
# selection with selection_doc, after the example data has been created there.
fermi_energy_doc = """\
fermi_energy : float | None
    The energy in eV that is placed at 0, given on the absolute scale on which VASP
    reports energies. By default, this is the Fermi energy of the calculation. Pass,
    e.g., the valence-band maximum from ``calculation.bandgap.read()`` to align a
    gapped material to the top of the valence band; its band edges are absolute
    energies, so you pass them as they are without subtracting the Fermi energy. A
    more accurate Fermi energy from a different calculation works the same way."""

selections_example = """\
If you are unsure about the specific projections that are available, you can use

>>> calculation.projector.selections()
{'atom': [...], 'orbital': [...], 'spin': [...]}

to get a list of all available ones.
"""


def projection_axes(selections):
    """The axes of a selection projecting on the atoms, orbitals, and spins.

    Parameters
    ----------
    selections : dict
        The selections of the quantity; without projectors it lists no atoms.

    Returns
    -------
    list[dict]
        The name and the options of every axis.
    """
    names = [name for name in ("atom", "orbital", "spin") if name in selections]
    return form.axes_from_selections(selections, names)


def has_projector_data(raw_projectors) -> bool:
    """Check whether VASP wrote the projector information needed for projections.

    VASP only writes the projectors when :tag:`LORBIT` is set. Quantities that link
    to the projectors then receive a :class:`~py4vasp.raw.Projector` whose fields are
    all unset (or no projector at all), which is what this detects. Use it to decide
    whether a projection on atoms and orbitals is possible.

    Parameters
    ----------
    raw_projectors
        The projector data of a quantity, e.g. ``raw_band.projectors``.

    Returns
    -------
    bool
        True if the projector information is present.
    """
    if check.is_none(raw_projectors):
        return False
    return not check.is_none(raw_projectors.orbital_types)


class ProjectorHandler:
    """Handler for projector data."""

    _missing_data_message = "No projectors found, please verify the LORBIT tag is set."

    def __init__(self, raw_projector: raw.Projector):
        self._raw_projector = raw_projector

    @classmethod
    def from_data(cls, raw_projector: raw.Projector) -> "ProjectorHandler":
        return cls(raw_projector)

    def __str__(self):
        if not has_projector_data(self._raw_projector):
            return "no projectors"
        if self._is_collinear:
            spin_projection = "\n    spin: total, up, down"
        elif self._is_noncollinear:
            spin_projection = "\n    spin: total, sigma_x, sigma_y, sigma_z"
        else:
            spin_projection = ""
        return f"""projectors:
    atoms: {", ".join(self._stoichiometry().ion_types())}
    orbitals: {self._describe_orbitals()}""" + spin_projection

    def _describe_orbitals(self):
        labels = self._orbital_types()
        if self._orbitals_are_labeled():
            return ", ".join(labels)
        number_channels = self._raw_projector.number_orbital_channels
        return f"not available, {len(labels)} labels for {number_channels} projections"

    def to_dict(self) -> dict:
        """Return a map from labels to indices in the arrays produced by VASP.

        Returns
        -------
        dict
            A dictionary containing three dictionaries for spin, atom, and orbitals.
            Each of those describes which indices VASP uses to store certain elements
            for projected quantities. If VASP was run without setting :tag:`LORBIT`
            this will return an empty dictionary.
            Only orbitals that VASP included in the projection are present. There are
            no orbitals at all if their labels in the VASP output do not match the
            projections; printing the projector shows this.

        Examples
        --------

        For spin-polarized Fe3O4 with :tag:`LORBIT` = 10, this would work like this

        >>> import pprint
        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="collinear")
        >>> pprint.pp(calculation.projector.to_dict())
        {'atom': {'Fe': slice(0, 6, None), '1': slice(0, 1, None), ...,
            'O': slice(6, 14, None), ...},
         'orbital': {'s': slice(0, 1, None), 'p': slice(1, 2, None),
            'd': slice(2, 3, None), 'f': slice(3, 4, None)},
         'spin': {'total': slice(0, 2, None), 'up': slice(0, 1, None),
            'down': slice(1, 2, None)}}
        """
        if not has_projector_data(self._raw_projector):
            return {}
        atom_dict = self._init_atom_dict()
        spin_dict = self._init_spin_dict()
        if not self._orbitals_are_labeled():
            return {"atom": atom_dict, "spin": spin_dict}
        orbital_dict = self._init_orbital_dict()
        return {"atom": atom_dict, "orbital": orbital_dict, "spin": spin_dict}

    def to_database(self) -> dict:
        return ProjectorModel(
            orbital_types=(
                sorted(list(self._init_orbital_dict().keys()), key=self._sort_key)
                if not check.is_none(self._raw_projector.orbital_types)
                and self._orbitals_are_labeled()
                else None
            )
        )

    def selections(self) -> dict:
        dicts = self.to_dict()
        if len(dicts) == 0:
            return dicts
        return {
            name: sorted(choices, key=self._sort_key) for name, choices in dicts.items()
        }

    def project(self, selection, projections):
        if not selection:
            return {}
        self._raise_error_if_orbitals_missing()
        self.raise_error_if_orbitals_mislabeled(selection)
        selector = self._make_selector(projections)
        return dict(self._create_projections(selector, selection))

    def _stoichiometry(self):
        return _stoichiometry.Stoichiometry.from_data(self._raw_projector.stoichiometry)

    def _orbital_types(self):
        is_legacy = self._has_legacy_labels()
        labels = _LM_LABELS if is_legacy else tuple(self._labels_in_file())
        number_channels = self._raw_projector.number_orbital_channels
        if check.is_none(number_channels):
            return labels
        return labels[:number_channels]  # skip orbitals without projections

    def _has_legacy_labels(self):
        """Whether VASP wrote l labels even though the projections are lm resolved."""
        return (
            not self._every_channel_has_a_label()
            and self._written_before(_VERSION_WITH_CORRECT_LABELS)
            and self._raw_projector.number_orbital_channels in _NUMBER_LM_CHANNELS
            and tuple(self._labels_in_file())[: len(_L_LABELS)] == _L_LABELS
        )

    def _written_before(self, version):
        vasp_version = self._raw_projector.vasp_version
        if check.is_none(vasp_version) or check.is_none(vasp_version.major):
            return False  # do not make assumptions about an unknown version
        return vasp_version < version

    def _labels_in_file(self):
        clean_string = lambda orbital: convert.text_to_string(orbital).strip()
        for orbital in self._raw_projector.orbital_types:
            orbital = clean_string(orbital)
            if orbital == "x2-y2":
                yield "dx2y2"
            else:
                yield orbital

    def _init_atom_dict(self):
        return {
            key: value.indices
            for key, value in self._stoichiometry().read().items()
            if key != select.all
        }

    def _init_orbital_dict(self):
        orbital_dict = {
            orbital: slice(i, i + 1) for i, orbital in enumerate(self._orbital_types())
        }
        if "px" in orbital_dict:
            orbital_dict["p"] = slice(1, 4)
        if "dxy" in orbital_dict:
            orbital_dict["d"] = slice(4, 9)
        if "fxyz" in orbital_dict:
            orbital_dict["f"] = slice(9, 16)
        return orbital_dict

    def _init_spin_dict(self):
        if self._is_nonpolarized:
            return {"total": slice(0, 1)}
        if self._is_collinear:
            return {"total": slice(0, 2), "up": slice(0, 1), "down": slice(1, 2)}
        return {
            "total": slice(0, 1),
            "sigma_x": slice(1, 2),
            "sigma_y": slice(2, 3),
            "sigma_z": slice(3, 4),
            "x": slice(1, 2),
            "y": slice(2, 3),
            "z": slice(3, 4),
            "sigma_1": slice(1, 2),
            "sigma_2": slice(2, 3),
            "sigma_3": slice(3, 4),
        }

    @property
    def _is_nonpolarized(self):
        return self._raw_projector.number_spin_projections == 1

    @property
    def _is_collinear(self):
        return self._raw_projector.number_spin_projections == 2

    @property
    def _is_noncollinear(self):
        return self._raw_projector.number_spin_projections == 4

    def _sort_key(self, key):
        spin_keys = [
            "total",
            "up",
            "down",
            "sigma_x",
            "sigma_y",
            "sigma_z",
            "x",
            "y",
            "z",
            "sigma_1",
            "sigma_2",
            "sigma_3",
        ]
        orbital_keys = ["s", "p", "d", "f"]
        if key in spin_keys:
            return 0
        if key[:1] in orbital_keys:
            return str(orbital_keys.index(key[:1])) + key
        if key.isdecimal():
            return int(key)
        assert key.istitle()
        return 0

    def _make_selector(self, projections):
        maps = self.to_dict()
        maps = {1: maps["atom"], 2: maps.get("orbital", {}), 0: maps["spin"]}
        try:
            return index.Selector(maps, projections, use_number_labels=True)
        except exception._Py4VaspInternalError:
            message = f"""Error reading the projections. Please make sure that the passed
                projections has the right format, i.e., the indices correspond to spin,
                atom, and orbital, respectively."""
            raise exception.IncorrectUsage(message) from None

    def _create_projections(self, selector, selection):
        spin_projections = []
        tree = select.Tree.from_selection(selection)
        for selection in tree.selections():
            if self._is_nonpolarized or self._spin_selected(selection):
                label, weight = self._create_projection(selector, selection)
                if "total" not in selection:
                    spin_projections.append(label)
                yield label, weight
            elif self._is_collinear:
                yield self._create_projection(selector, selection + ("up",))
                yield self._create_projection(selector, selection + ("down",))
            else:
                yield self._create_projection(selector, selection + ("total",))
        if self._is_noncollinear:
            yield SPIN_PROJECTION, spin_projections

    def _create_projection(self, selector, selection):
        label = selector.label(selection)
        if self._is_noncollinear:
            label = label.removesuffix("_total")
        return label, selector[selection]

    def _spin_selected(self, selection):
        return any(
            select.contains(selection, choice) for choice in self._init_spin_dict()
        )

    def _raise_error_if_orbitals_missing(self):
        if not has_projector_data(self._raw_projector):
            message = (
                "The selected source contains no projections on atoms and orbitals. "
                "VASP writes them only with LORBIT >= 10, separately for every "
                "k-point mesh; select a source that has them or rerun VASP."
            )
            raise exception.IncorrectUsage(message)

    def raise_error_if_orbitals_mislabeled(self, selection):
        """Every routine selecting orbitals should call this before it uses the labels."""
        if self._orbitals_are_labeled():
            return
        if not self._orbital_selected(selection):
            return  # summing over all the orbitals does not need to tell them apart
        labels = self._orbital_types()
        message = (
            f"The VASP output contains {len(labels)} orbital labels "
            f"({', '.join(labels)}) but "
            f"{self._raw_projector.number_orbital_channels} projections for every "
            "atom. Because some projections have no label, py4vasp cannot tell which "
            "one belongs to which orbital. Please check whether a newer version of "
            "py4vasp supports this output or rerun VASP with LORBIT = 11 to select "
            "orbitals. You can still select atoms and spins from this output."
        )
        raise exception.DataMismatch(message)

    def _orbitals_are_labeled(self):
        return self._every_channel_has_a_label() or self._has_legacy_labels()

    def _every_channel_has_a_label(self):
        number_channels = self._raw_projector.number_orbital_channels
        if check.is_none(number_channels):
            return True  # without the projections nothing contradicts the labels
        # VASP < 6.7 always writes labels up to f so there may be more than projections.
        return number_channels <= len(self._raw_projector.orbital_types)

    def _orbital_selected(self, selection):
        orbitals = {*self._orbital_types(), *_L_LABELS, *_LM_LABELS}
        return any(
            select.contains(part, orbital)
            for part in select.Tree.from_selection(selection).selections()
            for orbital in orbitals
        )


@quantity("projector")
class Projector:
    """The projectors used for atom and orbital resolved quantities.

    This is a utility class that facilitates projecting quantities such as the
    electronic band structure and the DOS on atoms and orbitals. As a user, you can
    investigate the available projections with the :meth:`read` or :meth:`selections`
    methods. The former is useful for scripts, when you need to know which array
    index corresponds to which orbital or atom. The latter describes the available
    selections that you can use in the methods that project on orbitals or atoms.
    """

    def __init__(self, source, quantity_name="projector"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(cls, raw_projector):
        return cls(source=DataSource(raw_projector))

    def _handler_factory(self, raw):
        return ProjectorHandler.from_data(raw)

    def print(self, selection: str | None = None) -> None:
        """Print a string representation of this quantity.

        Parameters
        ----------
        selection : str | None
            Select which source of the quantity is printed. If you select multiple
            sources, py4vasp prints one block per source.
        """
        print(self.__str__(selection))

    def __str__(self, selection: str | None = None) -> str:
        return merge_strings(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ProjectorHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    def read(self, selection: str | None = None) -> dict:
        """Return a map from labels to indices in the arrays produced by VASP.

        Returns
        -------
        dict
            A dictionary containing three dictionaries for spin, atom, and orbitals.
            Each of those describes which indices VASP uses to store certain elements
            for projected quantities. If VASP was run without setting :tag:`LORBIT`
            this will return an empty dictionary.
            Only orbitals that VASP included in the projection are present. There are
            no orbitals at all if their labels in the VASP output do not match the
            projections; printing the projector shows this.

        Examples
        --------

        For spin-polarized Fe3O4 with :tag:`LORBIT` = 10, this would work like this

        >>> import pprint
        >>> from py4vasp import demo
        >>> calculation = demo.calculation(selection="collinear")
        >>> pprint.pp(calculation.projector.read())
        {'atom': {'Fe': slice(0, 6, None), '1': slice(0, 1, None), ...,
            'O': slice(6, 14, None), ...},
         'orbital': {'s': slice(0, 1, None), 'p': slice(1, 2, None),
            'd': slice(2, 3, None), 'f': slice(3, 4, None)},
         'spin': {'total': slice(0, 2, None), 'up': slice(0, 1, None),
            'down': slice(1, 2, None)}}
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ProjectorHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection=selection)

    def selections(self, selection: str | None = None) -> dict:
        from py4vasp._raw import definition as raw_module

        handler_selections = merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ProjectorHandler.selections,
        )
        return handler_selections

    def project(self, selection, projections):
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ProjectorHandler.project,
            projections,
        )

    def _to_database(self) -> dict:
        """Return {quantity[_selection]: handler_result} for database storage."""
        return merge_to_database(
            self._source,
            self._quantity_name,
            ProjectorHandler.from_data,
            ProjectorHandler.to_database,
        )
