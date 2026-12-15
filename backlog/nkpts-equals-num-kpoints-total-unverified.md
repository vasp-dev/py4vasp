# Check NKPTS against `KpointModel.num_kpoints_total` in three more cases

The database dropped `RunInfoModel.nkpts` (read from `setup/dimensions/NKPTS`) because
`KpointModel.num_kpoints_total` holds the same count: it is
`len(results/electron_eigenvalues/kpoint_coords)`, which VASP writes from `kpoints%vkpt`
(`src/vhdf5.F` in VASP), the k-point set NKPTS counts. `run_info.read()` still reports
`nkpts`, and the docstrings of `num_kpoints_total` and `Kpoint.number_kpoints` say that
it equals NKPTS.

## Already checked

The testsuite runs in `~/SCRATCH/setup-writers-database/py4vasp-testdata/` (VASP branch
`setup-writers-database`, 2026-12-10) agree: `Kpoint.number_kpoints()` equals NKPTS in
all seven. Together they cover automatic grids with symmetry (`ISYM = 2`, collinear and
noncollinear), symmetry switched off (`ISYM = 0`), and a GW run with `LHFCALC = T` and
`ISYM = 3`. That GW run also writes `kpoint_coords_full` (27 points) next to the 4
irreducible ones, so the field counts the irreducible set, not the full grid.

## Still open

None of those files has one of these, so run one small calculation each and compare
`setup/dimensions/NKPTS` with the length of `kpoint_coords`:

- a line-mode band structure (`input/kpoints/mode` = line),
- a run with zero-weight k points, e.g., a hybrid band structure that adds the path
  with weight 0 to the regular grid,
- a `KPOINTS_OPT` run (`LKPOINTS_OPT = T`). NKPTS should match the default set, not
  `results/electron_eigenvalues_kpoints_opt`.

If a case differs, add NKPTS to `KpointModel` under a name that says what it counts,
read it from `setup/dimensions/NKPTS`, and say in both docstrings when the counts
differ. That is a schema bump. If all agree, delete this file.
