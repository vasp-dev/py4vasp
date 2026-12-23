# `Batch`: one interface for a single file and for many paths

`Batch` reads many calculations from the groups of a single HDF5 file or from many
paths. It provides `batch.selections()`, `batch[selection]`, iteration, and the `read` and
`is_available` methods of every quantity, e.g. `batch.energy.read()`. Left open:

- **Write the file.** Users have to collect the calculations with h5py as shown in the
  docstring of `Batch`. A method of py4vasp should do that, e.g. as `/data_run_1`,
  `/data_run_2`, or nested groups. It should store the data of vaspwave.h5 in the same
  group as the one of vaspout.h5, because that is where `Batch` looks for it. The INCAR,
  KPOINTS, and POSCAR files have no place in the group yet. Decide how a run that crashed
  or never started enters the file: copying its vaspout.h5 fails in h5py, and a group
  without the VASP version vanishes from `selections()` without notice. A group that
  `is_available` reports as False would keep the run visible.
- **The path does not identify the calculation.** `Calculation.path()` is the directory of
  the file for every calculation in it. Hence, `_to_database` stores the same path for all
  of them, and neither the `repr` of the calculation nor of its quantities names it. The
  default filename of `to_image` and `to_csv` is the same for all calculations, so a loop
  over them silently keeps only the last image.
- **Command line.** `py4vasp convert` has no option to select a calculation of such a file.
- **Wildcards in directories.** `from_many_files(name="run_*/vaspout.h5")` finds nothing,
  because only the last part of the path may contain a wildcard. Supporting it needs names
  that identify the calculation, because all the files are called vaspout.h5.
- **Availability without steps.** `is_available` of a single calculation is True if the
  dataset exists but contains no steps, e.g. because VASP stopped in the first one, and
  `read` fails. `BatchQuantity` counts the steps in addition; move this to
  `dispatch.is_available`. A missing group or link of a batch file raises an error there.
- **Remove the deprecated names.** `Batch.from_paths` and `Batch.from_files` warn since
  they were renamed to `from_many_paths` and `from_many_files`. `batch.energies`,
  `batch.forces`, and `batch.stresses` warn since they were replaced by the singular.
  `MLFFErrorAnalysis` keeps its own `from_paths` and `from_files`, because the public
  tutorial on MLFF uses them, and needs the lists of `BaseCombine` grouped by wildcard.
- **Order of the names.** `batch.selections()` sorts numbers by value (400, 500, 1000) but
  `batch.paths()` alphabetically (1000, 400, 500). Combining both assigns the data to the
  wrong calculation.
- **The directory instead of a wildcard.** `from_many_paths(scan="scan")` with the runs in
  subdirectories only reports that `scan/vaspout.h5` is missing; suggest `scan/*`.
- **Overview.** `print(batch)` shows the address of the object and not the calculations,
  and "Common tasks" in `py4vasp.calculation` mentions only `from_file`.
