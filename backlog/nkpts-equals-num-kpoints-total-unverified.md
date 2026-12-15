# Does `num_kpoints_total` equal NKPTS after finite differences with symmetry?

The database dropped `RunInfoModel.nkpts` (read from `setup/dimensions/NKPTS`) because
`KpointModel.num_kpoints_total`, the number of rows of
`results/electron_eigenvalues/kpoint_coords`, holds the same count. The docstrings of
`num_kpoints_total` and `Kpoint.number_kpoints` say that it equals NKPTS.

## Settled

- **Real files** (`~/SCRATCH/setup-writers-database/py4vasp-testdata/`, VASP branch
  `setup-writers-database`): the counts agree for automatic grids with symmetry
  (collinear and noncollinear), `ISYM = 0`, and GW (`LHFCALC = T`).
- **VASP source** (`setup-writers-database`): setup NKPTS is `KPOINTS%NKPTS`
  (`src/mgrid.F:96`). The eigenvalue writer stores `KPOINTS%VKPT`, which `RD_KPOINTS`
  allocates with exactly NKPTS columns (`src/mkpoints.F:916`). In each of these cases
  both describe the same set:
  - Line mode: the path is built in `RD_KPOINTS` and not reduced.
  - Zero-weight k points: they count in NKPTS and are rows of `kpoint_coords`. They
    reduce only `KPOINTS%NKPTS_NON_ZERO` (`mkpoints.F:892`).
  - `KPOINTS_OPT`: it is read into a copy (`linear_response.F:1719`) and written only to
    `electron_eigenvalues_kpoints_opt`; the default group stays the regular set.

## Open: IBRION = 5/6 with ISYM > 0

The finite-difference loops (`src/main.F:4349` and `:4411`) rerun `INISYM` and
`RE_READ_KPOINTS` after every displacement ("the number of k-points is changed on the
fly"). It is unclear whether the k points of the undisplaced structure come back before
the final eigenvalue write (`main.F:5494`). If they do not, `kpoint_coords` holds the
lower-symmetry set of the last displacement, with more rows than NKPTS.

Check it with one small run, e.g., bulk Si with `IBRION = 6` and the default ISYM.
Compare `setup/dimensions/NKPTS` with the length of `kpoint_coords`, and check whether
the eigenvalues belong to the undisplaced structure.

- If they agree, delete this file.
- If they differ, decide whether `KpointModel` should store NKPTS as a field of its
  own (named for the undisplaced irreducible set and read from
  `setup/dimensions/NKPTS`). Either way, the `num_kpoints_total` docstring must say
  that after finite differences it counts the k points of the last displacement. A
  new field is a schema bump.
