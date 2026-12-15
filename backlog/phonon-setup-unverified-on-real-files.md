# Check `setup/phonons` on a real file once VASP 6.7 writes it

The database stores the setup of the phonons with the phonon quantities
(`PhononModeModel.method`/`num_modes`, `PhononBandModel.method`/`num_qpoints`/
`num_branches`), read from `setup/phonons/*`. The writer, `WRITE_PHONON_SETUP` in
`src/phonon.F` of VASP, exists only on the unmerged `hdf5-combined` branch (commit
`fb2e1fe4b`, to become VASP 6.7.0). Its source was compared with py4vasp: the paths,
the scalar int32 and trimmed string datasets, the two values of `method` and the order
(q points first) of `results/phonons/frequencies` all match. No file written by such a
build existed, so once one does, run a finite-difference and a linear-response
calculation with a dispersion, and one that reads the force constants
(`LPHON_READ_FORCE_CONSTANTS`), and check that `phonon.mode` and `phonon.band` store
what `setup/phonons` holds.

Also report to VASP: for `IBRION = 6` with selective dynamics, `num_modes` counts the
free directions, but `FINITE_DIFF_ID` (`finite_diff.F`) sets `DOF = 3 * NIONS` and writes
that many eigenvalues to `results/linear_response/dynmat`. Either the setup writer or
`IBRION = 6` should account for `LSDYN` the same way. py4vasp documents the difference
in `PhononModeModel.num_modes` and does not compare the two.
