# Check on real files that NKPTS equals `KpointModel.num_kpoints_total`

The database dropped `RunInfoModel.nkpts` (read from `setup/dimensions/NKPTS`) because
`KpointModel.num_kpoints_total` should hold the same count: it is
`len(results/electron_eigenvalues/kpoint_coords)`, which VASP writes from `kpoints%vkpt`
(`src/vhdf5.F` in VASP), the k-point set NKPTS counts. `run_info.read()` still reports
`nkpts`, and the docstrings of `num_kpoints_total` and `Kpoint.number_kpoints` now say
that it equals NKPTS.

This rests on reading the VASP source. No VASP build that writes `/setup` was available,
so it was never compared on output files. Once one is, run five small calculations and
compare `setup/dimensions/NKPTS` with the length of `kpoint_coords`:

- an automatic grid with symmetry,
- the same grid with `ISYM = -1`,
- a line-mode band structure,
- a hybrid run with zero-weight k points,
- a `KPOINTS_OPT` run (NKPTS should match the default set, not the `kpoints_opt` one).

If a case differs, add NKPTS to `KpointModel` under a name that says what it counts,
read it from `setup/dimensions/NKPTS`, and say in both docstrings when the counts
differ. That is a schema bump.
