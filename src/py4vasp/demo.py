# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Generate example data, so that you can try py4vasp without a VASP calculation.

Every example in the documentation of the quantities builds its data with
:func:`calculation`, so you can copy and run them as they stand.
"""

from pathlib import Path
from typing import Optional

import h5py

from py4vasp import _demo, exception, raw
from py4vasp._calculation import Calculation
from py4vasp._calculation.dispatch import TemporarySource
from py4vasp._demo import showcase
from py4vasp._raw.definition import DEFAULT_FILE, DEFAULT_WAVEFILE
from py4vasp._raw.write import write

__all__ = ["calculation"]

_SEED = 20140214  # any number is fine, but another one changes the example figures


def calculation(
    path: Optional[Path] = None, selection: Optional[str] = None
) -> Calculation:
    """Initialize example data in the given path and return a Calculation accessing it.

    The example data is written in the format VASP uses for its output, i.e., the
    directory contains the HDF5 files vaspout.h5 and vaspwave.h5 but none of the text
    files like INCAR or POSCAR. The numbers are made up to be consistent with each
    other and to illustrate the features of py4vasp; they are not the result of a real
    VASP calculation, so do not compare them to a physical reference. Every call
    generates the same numbers. The densities, potentials, chemical shifts, and currents
    on a grid are random numbers for most selections, so their plots illustrate how to use
    py4vasp but not what to expect for a material. The default data combine quantities that come from
    different kinds of VASP runs, e.g., a relaxation and a phonon dispersion, which a
    single run would not produce together.

    Parameters
    ----------
    path
        Path where the calculation data will be generated. Without a selection, this
        directory must not exist yet; this function creates it and writes the data
        inside. With a selection, the data is written to a subdirectory named after the
        selection, so only that subdirectory must not exist yet.
        If no path is given, the data is generated in a new temporary directory. That
        directory is removed as soon as neither the returned calculation nor any
        quantity taken from it, e.g. ``calculation.dos``, is in use anymore. Keep the
        calculation around while you want to look at the files, because a path alone
        does not keep the directory alive.
    selection
        Optional choice of which data is generated. If not provided or None some default
        data is generated that is suitable for most examples. The alternatives describe
        other kinds of material: "collinear" and "noncollinear" a magnet resolved by two
        spin channels or by three spin axes, "metal" a system with states at the Fermi
        energy, "surface" a slab with vacuum on both sides, "spin_texture" a slice of
        the Brillouin zone, and "perovskite" a structure paired with its symmetry. Note
        that a selection other than the default contains only the quantities its kind of
        material illustrates.

    Returns
    -------
    -
        A calculation that accesses the generated data.

    Examples
    --------
    Generate the default example data in a temporary directory and print where the
    files are, so that you can look at them

    >>> from py4vasp import demo
    >>> calculation = demo.calculation()
    >>> print("The files are in", calculation.path())
    The files are in ...py4vasp-...

    Pick the data of a different kind of material with a selection

    >>> metal = demo.calculation(selection="metal")
    >>> metal.structure.number_atoms()
    1
    """
    generator = _find_generator(selection)
    if path is None:
        source = TemporarySource()
        _write_data_to_directory(generator, source.path)
        return Calculation._from_source(source)
    path = _create_path_for_data(path, selection)
    _write_data_to_directory(generator, path)
    return Calculation.from_path(path)


def _write_data_to_directory(generator, path):
    filename = path / DEFAULT_FILE
    wavefilename = path / DEFAULT_WAVEFILE
    with h5py.File(filename, "w") as h5f:
        with h5py.File(wavefilename, "w") as wavef:
            with _demo.reproducible_random_data(_SEED):
                _write_calculation_data(generator, h5f, waveh5f=wavef)


def _find_generator(selection):
    # resolved before any directory is made, so an invalid selection leaves nothing behind
    generator = _DATA_GENERATORS.get(selection)
    if generator is None:
        available = ", ".join(key for key in _DATA_GENERATORS if key)
        raise exception.IncorrectUsage(
            f"The selection '{selection}' is not recognized. "
            f"Available selections are: {available}. "
            "If no selection is given, some default data is generated."
        )
    return generator


def _create_path_for_data(path, selection):
    if selection is None:
        path = Path(path)
    else:
        path = Path(path) / selection
    if path.exists():
        message = f"""\
The path '{path}' already exists. If it contains example data you generated earlier,
reopen it with Calculation.from_path("{path}"). Otherwise choose a directory that does
not exist yet, or call demo.calculation() without a path to use a new temporary one."""
        raise exception.IncorrectUsage(message)
    path.mkdir(parents=True)
    return path


def _write_calculation_data(generator, h5f, waveh5f=None):
    version = raw.Version(major=99, minor=99, patch=99)
    write(h5f, version)
    if waveh5f is not None:
        # the wavefile carries its own version because py4vasp checks the version
        # requirement of a source against the file that source is read from
        write(waveh5f, version)
    generator(h5f, waveh5f=waveh5f)


def _generate_default_data(h5f, waveh5f=None):
    # The first write to a path is the one that lands, so the order matters wherever two
    # quantities share a field. The structure comes first because nearly every quantity
    # links one and would otherwise decide it: Force, Stress and Velocity slice the
    # structure with their own steps, so all four have to describe one trajectory.
    write(h5f, showcase.structure.Sr2TiO4())
    # Band and Dos share results/electron_dos/efermi, because a calculation has a single
    # Fermi energy. Both take it from the same band model, so they agree on it.
    write(h5f, showcase.dos.Sr2TiO4("with_projectors"))
    write(h5f, showcase.band.Sr2TiO4("with_projectors"))
    write(h5f, showcase.energy.relax())
    write(h5f, showcase.bandgap.Sr2TiO4())
    write(h5f, showcase.pair_correlation.Sr2TiO4())
    write(h5f, showcase.force.Sr2TiO4())
    write(h5f, showcase.stress.Sr2TiO4())
    write(h5f, showcase.elastic_modulus.Sr2TiO4())
    write(h5f, showcase.linear_response.born_effective_charge_Sr2TiO4())
    write(h5f, showcase.linear_response.dielectric_tensor_Sr2TiO4())
    write(h5f, showcase.effective_coulomb.Sr2TiO4())
    write(h5f, showcase.symmetry.Sr2TiO4())
    write(h5f, _demo.system.Sr2TiO4())
    write(h5f, showcase.phonon.band_Sr2TiO4())
    # the cell the modes of the dispersion are defined on; a real calculation writes
    # either this or the trajectory above, never both
    write(h5f, showcase.phonon.primitive_structure_Sr2TiO4(), selection="phonon")
    write(h5f, showcase.phonon.dos_Sr2TiO4())
    write(h5f, showcase.phonon.mode_Sr2TiO4())
    write(h5f, showcase.phonon.force_constant_Sr2TiO4())
    write(h5f, showcase.dielectric_function.electron())
    write(h5f, showcase.raman.Sr2TiO4())
    write(h5f, showcase.velocity.Sr2TiO4())
    # the quasiparticle energies of a GW run: a history over the GW iterations that
    # band and dos read with the same Fermi energy, so both take it from one model
    write(h5f, showcase.dos.quasiparticle_Sr2TiO4(), selection="qp")
    write(h5f, showcase.band.quasiparticle_Sr2TiO4(), selection="qp")
    write(h5f, showcase.dos.Sr2TiO4("no_projectors"), selection="kpoints_opt")
    write(
        h5f,
        showcase.band.Sr2TiO4("no_projectors", "no_labels"),
        selection="kpoints_opt",
    )
    write(h5f, _demo.current_density.current_density("all"), selection="nmr")
    write(h5f, _demo.exciton.density.Sr2TiO4())
    if waveh5f is not None:
        write(waveh5f, _demo.density.Sr2TiO4())
        write(waveh5f, _demo.density.Sr2TiO4(), selection="tau")
    write(h5f, _demo.partial_density.partial_density("Sr2TiO4"))
    write(h5f, _demo.nics.Sr2TiO4())
    write(h5f, _demo.potential.Sr2TiO4("all"))
    # the settings, metadata, and messages that run_info reports
    _demo.run_info.write_to_h5(h5f)
    # the INCAR as the user wrote it and the tags VASP read from it
    _demo.incar.write_to_h5(h5f)


def _generate_collinear_data(h5f, waveh5f=None):
    write(h5f, showcase.local_moment.Fe3O4())  # writes the structure both others link
    write(h5f, showcase.dos.Fe3O4("with_projectors"))
    write(h5f, showcase.band.Fe3O4("with_projectors"))
    if waveh5f is not None:
        write(waveh5f, _demo.density.Fe3O4("collinear"))
        write(waveh5f, _demo.density.Fe3O4("collinear"), selection="tau")
    write(h5f, _demo.potential.Fe3O4("collinear", "all"))


def _generate_noncollinear_data(h5f, waveh5f=None):
    write(h5f, showcase.local_moment.Fe3O4("noncollinear"))
    write(h5f, showcase.dos.Fe3O4("with_projectors", "noncollinear"))
    write(h5f, showcase.band.Fe3O4("with_projectors", magnetism="noncollinear"))
    if waveh5f is not None:
        write(waveh5f, _demo.density.Fe3O4("noncollinear"))
        write(waveh5f, _demo.density.Fe3O4("noncollinear"), selection="tau")
    write(h5f, _demo.potential.Fe3O4("noncollinear", "all"))


def _generate_spin_texture_data(h5f, waveh5f=None):
    write(h5f, _demo.band.spin_texture("x~y"))
    write(h5f, _demo.band.spin_texture("x~z"), selection="kpoints_opt")


def _generate_metal_data(h5f, waveh5f=None):
    # copper, whose density of states carries states at the Fermi energy where every
    # other selection has either a gap or only one spin channel there
    write(h5f, showcase.structure.Cu())
    write(h5f, showcase.dos.Cu("with_projectors"))
    write(h5f, showcase.band.Cu("with_projectors"))


def _generate_surface_data(h5f, waveh5f=None):
    # a graphite slab with vacuum above and below, the kind of cell a surface property
    # needs: py4vasp refuses to place a scanning tip above a bulk crystal
    write(h5f, showcase.structure.Graphite())
    write(h5f, showcase.partial_density.Graphite())
    # the work function links the band gap of the surface, so it writes both
    write(h5f, showcase.workfunction.Graphite())
    if waveh5f is not None:
        # the Bader basins a partial charge is integrated in come from the density, so
        # the two have to describe the same crystal on the same grid
        write(waveh5f, showcase.density.Graphite())


def _generate_perovskite_data(h5f, waveh5f=None):
    # cubic SrTiO3 with its matching Pm-3m symmetry, so the symmetry-derived
    # structure properties (Wyckoff positions, equivalent atoms, ...) are consistent
    write(h5f, _demo.structure.SrTiO3())
    write(h5f, _demo.symmetry.SrTiO3())
    write(h5f, _demo.system.Sr2TiO4())


_DATA_GENERATORS = {
    None: _generate_default_data,
    "default": _generate_default_data,
    "collinear": _generate_collinear_data,
    "noncollinear": _generate_noncollinear_data,
    "spin_texture": _generate_spin_texture_data,
    "metal": _generate_metal_data,
    "surface": _generate_surface_data,
    "perovskite": _generate_perovskite_data,
}
