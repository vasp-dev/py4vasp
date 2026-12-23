# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import copy
import dataclasses
import pathlib
from contextlib import suppress

import numpy as np

from py4vasp import exception
from py4vasp._calculation import projector
from py4vasp._calculation.dispatch import (
    DataSource,
    _dispatch,
    check_single_step,
    count_steps,
    merge_default,
    merge_strings,
    merge_to_database,
    quantity,
    slice_steps,
)
from py4vasp._calculation.projector import ProjectorHandler
from py4vasp._raw import data as raw
from py4vasp._raw.models import DosModel
from py4vasp._third_party import graph
from py4vasp._util import check, documentation, form, import_

pd = import_.optional("pandas")

_TO_DATABASE_SUPPRESSED_EXCEPTIONS = (
    exception.Py4VaspError,
    AttributeError,
    TypeError,
    ValueError,
    IndexError,
    ZeroDivisionError,
)


class DosHandler:
    """Handler for density of states data."""

    def __init__(self, raw_dos: raw.Dos):
        self._raw_dos = raw_dos

    @classmethod
    def from_data(cls, raw_dos: raw.Dos) -> "DosHandler":
        return cls(raw_dos)

    def __str__(self):
        energies = self._raw_dos.energies
        if self._is_collinear():
            label = "collinear Dos"
        elif self._is_noncollinear():
            label = "noncollinear Dos"
        else:
            label = "Dos"
        return f"""\
{label}:
    energies: [{energies[0]:0.2f}, {energies[-1]:0.2f}] eV, {len(energies)} points
{self._fermi_energy_line()}{str(self._projector())}"""

    def _fermi_energy_line(self):
        fermi_energy = self._raw_dos.fermi_energy
        if check.is_none(fermi_energy):
            return ""
        note = "not subtracted from the energies above"
        return f"    Fermi energy: {fermi_energy:0.2f} eV ({note})\n"

    def to_dict(self, selection=None, fermi_energy=None) -> dict:
        data = self._read_data(selection, fermi_energy)
        data.pop(projector.SPIN_PROJECTION, None)
        return {**data, "fermi_energy": self._raw_dos.fermi_energy}

    def to_database(self, fermi_energy=None) -> dict:
        raw_fermi_energy = (
            self._raw_dos.fermi_energy
            if not check.is_none(self._raw_dos.fermi_energy)
            else None
        )
        dos_at_fermi_dict = self._dos_at_energy(fermi_energy or raw_fermi_energy)
        dos_at_raw_fermi_dict = self._dos_at_energy(raw_fermi_energy)

        dos_at_fermi_total = dos_at_fermi_dict.get("total", None)
        dos_at_raw_fermi_total = dos_at_raw_fermi_dict.get("total", None)
        dos_at_fermi_up = dos_at_fermi_dict.get("up", None)
        dos_at_fermi_down = dos_at_fermi_dict.get("down", None)
        dos_at_raw_fermi_up = dos_at_raw_fermi_dict.get("up", None)
        dos_at_raw_fermi_down = dos_at_raw_fermi_dict.get("down", None)

        return DosModel(
            dos_at_fermi_total=dos_at_fermi_total,
            dos_at_fermi_up=dos_at_fermi_up,
            dos_at_fermi_down=dos_at_fermi_down,
            dos_at_raw_fermi_total=dos_at_raw_fermi_total,
            dos_at_raw_fermi_up=dos_at_raw_fermi_up,
            dos_at_raw_fermi_down=dos_at_raw_fermi_down,
            energy_min=(
                float(np.min(self._raw_dos.energies[:]))
                if not check.is_none(self._raw_dos.energies)
                else None
            ),
            energy_max=(
                float(np.max(self._raw_dos.energies[:]))
                if not check.is_none(self._raw_dos.energies)
                else None
            ),
        )

    def to_graph(self, selection=None, fermi_energy=None) -> graph.Graph:
        data = self._read_data(selection, fermi_energy)
        energies = data.pop("energies")
        data.pop(projector.SPIN_PROJECTION, None)
        return graph.Graph(
            series=list(_series(energies, data)),
            xlabel="Energy (eV)",
            ylabel="DOS (1/eV)",
        )

    def to_frame(self, selection=None, fermi_energy=None):
        data = self._read_data(selection, fermi_energy)
        data.pop(projector.SPIN_PROJECTION, None)
        df = pd.DataFrame(data)
        df.fermi_energy = self._raw_dos.fermi_energy
        return df

    def selections(self) -> dict:
        return self._projector().selections()

    def _is_collinear(self):
        return len(self._raw_dos.dos) == 2

    def _is_noncollinear(self):
        return len(self._raw_dos.dos) == 4

    def _projector(self):
        return ProjectorHandler.from_data(self._raw_dos.projectors)

    def _read_data(self, selection, fermi_energy=None):
        return {
            **self._read_energies(fermi_energy),
            **self._read_total_dos(),
            **self._projector().project(selection, self._raw_dos.projections),
        }

    def _read_energies(self, fermi_energy):
        if fermi_energy is None:
            fermi_energy = self._raw_dos.fermi_energy
        else:
            fermi_energy = check.fermi_energy(fermi_energy)
        return {"energies": self._raw_dos.energies[:] - fermi_energy}

    def _read_total_dos(self):
        if self._is_collinear():
            return {"up": self._raw_dos.dos[0, :], "down": self._raw_dos.dos[1, :]}
        else:
            return {"total": self._raw_dos.dos[0, :]}

    def _dos_at_energy(self, energy):
        with suppress(*_TO_DATABASE_SUPPRESSED_EXCEPTIONS):
            energies = self._raw_dos.energies[:]
            dos_dict = self._read_total_dos()
            dos_at_energy = {}
            for key, dos in dos_dict.items():
                idx = (np.abs(energies - energy)).argmin()
                if energies[idx] == energy:
                    dos_at_energy[key] = float(dos[idx])
                else:
                    if energies[idx] < energy:
                        idx_low = idx
                        idx_high = idx + 1
                    else:
                        idx_low = idx - 1
                        idx_high = idx
                    if (idx_low < 0) or (idx_high >= len(energies)):
                        dos_at_energy[key] = None
                        continue
                    dos_low = dos[idx_low]
                    dos_high = dos[idx_high]
                    energy_low = energies[idx_low]
                    energy_high = energies[idx_high]
                    dos_at_energy[key] = float(
                        dos_low
                        + (dos_high - dos_low)
                        * (energy - energy_low)
                        / (energy_high - energy_low)
                    )
            return dos_at_energy
        return {}


@quantity("dos")
class Dos(graph.Mixin):
    """The density of states (DOS) describes the number of states per energy.

    The DOS quantifies the distribution of electronic states within an energy range
    in a material. It provides information about the number of electronic states at
    each energy level and offers insights into the material's electronic
    structure. On-site projections near the atoms (projected DOS) offer a more detailed
    view. This analysis breaks down the DOS contributions by atom, orbital and spin.
    Investigating the projected DOS is often a useful step to understand the
    electronic properties because it shows how different orbitals and elements
    contribute and influence the material's properties.

    VASP writes the DOS after every calculation and the projected DOS if you set
    :tag:`LORBIT` in the INCAR file. You can use this class to extract this data.
    Typically you want to run a non self consistent calculation with a denser
    mesh for a smoother DOS but the class will work independent of it. If you
    generated a projected DOS, you can use this class to select which subset of
    these orbitals to read or plot.

    Examples
    --------

    First, we create some example data so that you can follow along. Alternatively, you
    can use your own data if you have run VASP with :tag:`LORBIT`.

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()

    If you want to visualize the total DOS, you can use the `plot` method. This will
    show the different spin components if :tag:`ISPIN` = 2

    >>> calculation.dos.plot()
    Graph(series=[Series(x=array(...), y=array(...), label='total', ...)],
        xlabel='Energy (eV)', ..., ylabel='DOS (1/eV)', ...)

    If you need the raw data, you can read the DOS into a Python dictionary

    >>> calculation.dos.read()
    {'energies': array(...), 'total': array(...), 'fermi_energy': np.float64(1.3)}

    Print the DOS to get an overview of the data. It shows the energies as VASP wrote
    them, whereas `read` and `plot` shift the Fermi energy to 0

    >>> print(calculation.dos)
    Dos:
        energies: [-7.00, 7.33] eV, 301 points
        Fermi energy: 1.30 eV (not subtracted from the energies above)
    projectors:
        atoms: Sr, Ti, O
        orbitals: ...

    These methods also accept selections for specific orbitals if you used VASP with
    :tag:`LORBIT`. You can get a list of the allowed choices with

    >>> calculation.dos.selections()
    {'dos': ['default', 'kpoints_opt', 'qp', 'qp_linearized', 'qp_zeros'], 'atom': [...], 'orbital': [...], 'spin': [...]}

    The example data above describes an insulator, so its DOS vanishes at the Fermi
    energy. Generate a metal instead to see a DOS that does not vanish there:

    >>> metal = demo.calculation(selection="metal")
    >>> metal.dos.read()
    {'energies': array(...), 'total': array(...), 'fermi_energy': np.float64(0.0)}
    """

    _step_selection = "single"
    "Indexing selects one step of a history, e.g. of a GW run; see __getitem__."

    def __init__(self, source, quantity_name="dos"):
        self._source = source
        self._quantity_name = quantity_name
        self._steps = None

    @classmethod
    def from_data(cls, raw_dos):
        return cls(source=DataSource(raw_dos))

    def __getitem__(self, steps) -> "Dos":
        """Select one step of data written as a history.

        The "qp" sources store the density of states of every GW iteration, so they
        have the steps as an additional dimension. Sources without a history are not
        affected. Without a selection, the last step is used.

        Parameters
        ----------
        steps : int
            The GW iteration you want to read, 0 being the one the run started from.
            Only a single step can be selected, because the density of states of one
            step is what the methods of this class report.

        Returns
        -------
        -
            A density of states reporting the selected step.

        Examples
        --------
        >>> from py4vasp import demo
        >>> calculation = demo.calculation()

        Without a selection you obtain the last iteration, which reports the Fermi
        energy in the middle of the quasiparticle gap

        >>> round(calculation.dos.read("qp")["fermi_energy"], 1)
        np.float64(1.7)

        Step 0 holds the data the GW run started from

        >>> round(calculation.dos[0].read("qp")["fermi_energy"], 1)
        np.float64(1.3)
        """
        new = copy.copy(self)
        new._steps = check_single_step(steps)
        return new

    def _handler_factory(self, raw):
        return DosHandler.from_data(_select_step(raw, self._steps))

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
            DosHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    @documentation.format(
        selection_doc=projector.selection_doc,
        fermi_energy_doc=projector.fermi_energy_doc,
        selections_example=projector.selections_example,
    )
    def read(
        self, selection: str | None = None, fermi_energy: float | None = None
    ) -> dict:
        """Read the DOS into a dictionary.

        You will always get an "energies" component that describes the energy mesh for
        the density of states. The energies are shifted with respect to VASP such that
        the Fermi energy, or the `fermi_energy` you pass, is at 0. The "fermi_energy"
        in the result is always the one VASP found, so to revert the shift, add back
        the reference you used. If :tag:`ISPIN` = 2, you will get the total
        DOS spin resolved as "up" and "down" component. Otherwise, you will get just
        the "total" DOS. When you set :tag:`LORBIT` in the INCAR file and pass in a
        selection, you will obtain the projected DOS with a label corresponding to the
        projection.

        Parameters
        ----------
        {selection_doc}
        {fermi_energy_doc}

        Returns
        -------
        dict
            Contains the energies at which the DOS was evaluated relative to the
            Fermi energy (or the `fermi_energy` you pass) and the total DOS or the spin-resolved DOS for
            spin-polarized calculations. If available and a selection is passed,
            the orbital resolved DOS for the selected orbitals is included.

        Examples
        --------

        We create some example data so that you can follow along. Alternatively, you can
        use your own data if you have run VASP with :tag:`LORBIT`.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> collinear_calculation = demo.calculation(selection="collinear")
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        {selections_example}
        To obtain the total DOS along with the energy mesh and the Fermi energy you
        do not need any arguments. For :tag:`ISPIN` = 2, this will "up" and "down"
        DOS as two separate entries.

        >>> calculation.dos.read()
        {{'energies': array(...), 'total': array(...), 'fermi_energy': np.float64(1.3)}}

        Select the p orbitals of the first atom in the POSCAR file:

        >>> calculation.dos.read(selection="1(p)")
        {{'energies': array(...), 'total': array(...), 'Sr_1_p': array(...),
            'fermi_energy': np.float64(1.3)}}

        Select the d orbitals of Sr and Ti:

        >>> calculation.dos.read("d(Sr, Ti)")
        {{'energies': array(...), 'total': array(...), 'Sr_d': array(...),
            'Ti_d': array(...), 'fermi_energy': np.float64(1.3)}}

        Collinear calculations separate the DOS into two spin components

        >>> collinear_calculation.dos.read()
        {{'energies': array(...), 'up': array(...), 'down': array(...), ...}}

        You can also select spin contribution of specific atoms or orbitals, e.g. the
        spin-up contribution of the first three atoms combined

        >>> collinear_calculation.dos.read("up(1:3)")
        {{'energies': array(...), 'up': array(...), 'down': array(...),
            '1:3_up': array(...), 'fermi_energy': ...}}

        Noncollinear calculations contain four spin components but by default only
        the total DOS is shown

        >>> noncollinear_calculation.dos.read()
        {{'energies': array(...), 'total': array(...), 'fermi_energy': ...}}

        You can select specific spin components if you want, e.g. the spin projection
        along the z axis

        >>> noncollinear_calculation.dos.read("sigma_z")
        {{'energies': array(...), 'total': array(...), 'sigma_z': array(...),
            'fermi_energy': ...}}

        You can also use simple addition and subtraction to combine the contributions of
        different orbitals, e.g. add the contribution of three d orbitals

        >>> calculation.dos.read("dxy + dxz + dyz")
        {{'energies': array(...), 'total': array(...), 'dxy + dxz + dyz': array(...),
            'fermi_energy': np.float64(1.3)}}

        Read the density of states generated by the **k**-point mesh in the KPOINTS_OPT
        file

        >>> calculation.dos.read("kpoints_opt")
        {{'energies': array(...), 'total': array(...), 'fermi_energy': np.float64(1.3)}}
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            DosHandler.to_dict,
            fermi_energy=fermi_energy,
        )

    def to_dict(
        self, selection: str | None = None, fermi_energy: float | None = None
    ) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection=selection, fermi_energy=fermi_energy)

    @documentation.format(
        selection_doc=projector.selection_doc,
        fermi_energy_doc=projector.fermi_energy_doc,
        selections_example=projector.selections_example,
    )
    def to_graph(
        self, selection: str | None = None, fermi_energy: float | None = None
    ) -> graph.Graph:
        """Read the DOS and convert it into a graph.

        The x axis is the energy mesh used in the calculation shifted such that the
        Fermi energy, or the `fermi_energy` you pass, is at 0. On the y axis, we show the DOS. For :tag:`ISPIN` = 2, the
        different spin components are shown with opposite sign: "up" with a positive
        sign and "down" with a negative one. If you used :tag:`LORBIT` in your VASP
        calculation and you pass in a selection, py4vasp will add additional lines
        corresponding to the selected projections.

        Parameters
        ----------
        {selection_doc}
        {fermi_energy_doc}

        Returns
        -------
        Graph
            Graph containing the total DOS. If the calculation was spin polarized,
            the resulting DOS is spin resolved and the spin-down DOS is plotted
            towards negative values. If a selection is given the orbital-resolved
            DOS is given for the specified projectors.

        Examples
        --------

        We create some example data so that you can follow along. Alternatively, you can
        use your own data if you have run VASP with :tag:`LORBIT`.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> collinear_calculation = demo.calculation(selection="collinear")
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        {selections_example}
        For the total DOS, you do not need any arguments. py4vasp will automatically
        use two separate lines, if you used :tag:`ISPIN` = 2 in the VASP calculation

        >>> calculation.dos.to_graph()
        Graph(series=[Series(x=array(...), y=array(...), label='total', ...)],
            xlabel='Energy (eV)', ..., ylabel='DOS (1/eV)', ...)

        Select the p orbitals of the first atom in the POSCAR file:

        >>> calculation.dos.to_graph(selection="1(p)")
        Graph(series=[Series(..., label='total', ...), Series(..., label='Sr_1_p', ...)], ...)

        Select the d orbitals of Sr and Ti:

        >>> calculation.dos.to_graph("d(Sr, Ti)")
        Graph(series=[Series(..., label='total', ...), Series(..., label='Sr_d', ...),
            Series(..., label='Ti_d', ...)], ...)

        Collinear calculations separate the DOS into two spin components

        >>> collinear_calculation.dos.to_graph()
        Graph(series=[Series(..., label='up', ...), Series(..., label='down', ...)], ...)

        You can also select spin contribution of specific atoms or orbitals, e.g. the
        spin-up contribution of the first three atoms combined

        >>> collinear_calculation.dos.to_graph("up(1:3)")
        Graph(series=[Series(..., label='up', ...), Series(..., label='down', ...),
            Series(..., label='1:3_up', ...)], ...)

        Noncollinear calculations contain four spin components but by default only
        the total DOS is shown

        >>> noncollinear_calculation.dos.to_graph()
        Graph(series=[Series(..., label='total', ...)], ...)

        You can select specific spin components if you want, e.g. the spin projection
        along the z axis

        >>> noncollinear_calculation.dos.to_graph("sigma_z")
        Graph(series=[Series(..., label='total', ...), Series(..., label='sigma_z', ...)],
        ...)

        You can also use simple addition and subtraction to combine the contributions of
        different orbitals, e.g. add the contribution of three d orbitals

        >>> calculation.dos.to_graph("dxy + dxz + dyz")
        Graph(series=[Series(..., label='total', ...), Series(..., label='dxy + dxz + dyz',
        ...)], ...)

        Read the density of states generated by the **k**-point mesh in the KPOINTS_OPT
        file

        >>> calculation.dos.to_graph("kpoints_opt")
        Graph(series=[Series(..., label='total', ...)], ...)

        The energies are relative to the Fermi energy by default. For an insulator, you
        may prefer to put the top of the valence band at 0. Pass its energy, as the
        band gap reports it, as the reference

        >>> valence_band_maximum = calculation.bandgap.read()["valence_band_maximum"]
        >>> graph = calculation.dos.to_graph(fermi_energy=valence_band_maximum)
        >>> graph.series[0].x.max() > calculation.dos.to_graph().series[0].x.max()
        np.True_
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            DosHandler.to_graph,
            fermi_energy=fermi_energy,
        )

    @documentation.format(
        selection_doc=projector.selection_doc,
        fermi_energy_doc=projector.fermi_energy_doc,
        selections_example=projector.selections_example,
    )
    def to_frame(self, selection: str | None = None, fermi_energy: float | None = None):
        """Read the data into a pandas DataFrame.

        Parameters
        ----------
        {selection_doc}
        {fermi_energy_doc}

        Returns
        -------
        pd.DataFrame
            Contains the energies at which the DOS was evaluated relative to the
            Fermi energy (or the `fermi_energy` you pass) and the total DOS or the spin-resolved DOS for
            spin-polarized calculations. If available and a selection is passed,
            the orbital resolved DOS for the selected orbitals is included.

        Examples
        --------

        We create some example data so that you can follow along. Alternatively, you can
        use your own data if you have run VASP with :tag:`LORBIT`.

        >>> from py4vasp import demo
        >>> calculation = demo.calculation()
        >>> collinear_calculation = demo.calculation(selection="collinear")
        >>> noncollinear_calculation = demo.calculation(selection="noncollinear")

        {selections_example}
        For the total DOS, you do not need any arguments

        >>> calculation.dos.to_frame()
           energies  total
        0  ...

        Select the p orbitals of the first atom in the POSCAR file:

        >>> calculation.dos.to_frame(selection="1(p)")
           energies  total  Sr_1_p
        0  ...

        Select the d orbitals of Sr and Ti:

        >>> calculation.dos.to_frame("d(Sr, Ti)")
           energies  total  Sr_d  Ti_d
        0  ...

        Collinear calculations separate the DOS into two spin components

        >>> collinear_calculation.dos.to_frame()
           energies  up  down
        0  ...

        You can also select spin contribution of specific atoms or orbitals, e.g. the
        spin-up contribution of the first three atoms combined

        >>> collinear_calculation.dos.to_frame("up(1:3)")
           energies  up  down  1:3_up
        0  ...

        Noncollinear calculations contain four spin components but by default only
        the total DOS is shown

        >>> noncollinear_calculation.dos.to_frame()
           energies  total
        0  ...

        You can select specific spin components if you want, e.g. the spin projection
        along the z axis

        >>> noncollinear_calculation.dos.to_frame("sigma_z")
           energies  total  sigma_z
        0  ...

        You can also use simple addition and subtraction to combine the contributions of
        different orbitals, e.g. add the contribution of three d orbitals

        >>> calculation.dos.to_frame("dxy + dxz + dyz")
           energies  total  dxy + dxz + dyz
        0  ...

        Read the density of states generated by the **k**-point mesh in the KPOINTS_OPT
        file

        >>> calculation.dos.to_frame("kpoints_opt")
           energies  total
        0  ...
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            DosHandler.to_frame,
            fermi_energy=fermi_energy,
        )

    def selections(self, selection: str | None = None) -> dict:
        from py4vasp._raw import definition as raw_module

        handler_selections = merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            DosHandler.selections,
        )
        sources = list(raw_module.selections(self._quantity_name))
        return {self._quantity_name: sources, **handler_selections}

    def _to_database(self) -> dict:
        """Return {quantity[_selection]: handler_result} for database storage."""
        return merge_to_database(
            self._source,
            self._quantity_name,
            DosHandler.from_data,
            DosHandler.to_database,
        )

    def _selection_axes(self, method: str) -> list[dict]:
        "The tokens the selection of *method* combines besides the source."
        if method not in ("read", "to_dict", "to_graph", "to_frame"):
            return []
        return projector.projection_axes(self.selections())

    def _number_steps(self, source: str) -> int:
        "How many steps the given source holds; data without steps holds one."
        return merge_default(
            self._source,
            self._quantity_name,
            source,
            lambda raw: raw,
            lambda raw: count_steps(raw.dos, 2),
        )


def _series(energies, data):
    for name, dos in data.items():
        spin_factor = -1 if _flip_down_component(name) else 1
        yield graph.Series(energies, spin_factor * dos, name)


def _flip_down_component(name):
    return "down" in name and "up" not in name and "total" not in name


def _select_step(raw_dos, step):
    """The "qp" sources store the DOS of every GW iteration, so their data has the
    steps as additional first dimension (step, spin, energy); pick one step. Every
    field decides on its own whether it is written as a history, because VASP writes
    some of them only once; those are returned unchanged."""
    take = lambda data, ndim: (
        data if check.is_none(data) else slice_steps(data, step, ndim)
    )
    return dataclasses.replace(
        raw_dos,
        fermi_energy=take(raw_dos.fermi_energy, 0),
        energies=take(raw_dos.energies, 1),
        dos=take(raw_dos.dos, 2),
    )
