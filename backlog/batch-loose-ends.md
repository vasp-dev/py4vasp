# `Batch`: one interface for a single file and for many paths

`Batch.from_file` reads many calculations from the groups of a single HDF5 file and
provides `batch.selections()`, `batch[selection]`, and iteration. Left open:

- **Select from a batch of paths.** `batch[selection]` raises an error for
  `Batch.from_many_paths` and `Batch.from_many_files`. There, a name refers to a list of
  directories or files, because the paths may contain wildcards. Decide whether a name
  that matches several calculations is expanded (e.g. `name/directory`) or returns a list.
- **Energies, forces, and stresses of a single file.** `batch.energies` and the others
  exist only for a batch from many paths or files. `BaseCombine` builds its quantities
  with `from_path` and `from_file`; it needs to accept a `FileSource` with a group. Do
  this together with `batch-combine-spectral-quantities.md`.
- **Write the file.** Users have to collect the calculations with h5py as shown in the
  docstring of `Batch`. A method of py4vasp should do that, e.g. as `/data_run_1`,
  `/data_run_2`, or nested groups. It should store the data of vaspwave.h5 in the same
  group as the one of vaspout.h5, because that is where `Batch` looks for it. The INCAR,
  KPOINTS, and POSCAR files have no place in the group yet.
- **The path does not identify the calculation.** `Calculation.path()` is the directory of
  the file for every calculation in it. Hence, `_to_database` stores the same path for all
  of them, and neither the `repr` of the calculation nor of its quantities names it. The
  default filename of `to_image` and `to_csv` is the same for all calculations, so a loop
  over them silently keeps only the last image.
- **Command line.** `py4vasp convert` has no option to select a calculation of such a file.
- **Remove the deprecated names.** `Batch.from_paths` and `Batch.from_files` warn since
  they were renamed to `from_many_paths` and `from_many_files`. `MLFFErrorAnalysis` keeps
  the old names, because the public tutorial on MLFF uses `from_files`.
