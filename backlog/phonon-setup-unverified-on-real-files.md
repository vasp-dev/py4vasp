# Check on real files what `setup/phonons` holds

The database stores the setup of the phonons with the phonon quantities:
`PhononModeModel.method` and `num_modes` (default source of `phonon_mode`, i.e.
`results/linear_response/dynmat`), and `PhononBandModel.method`, `num_qpoints` and
`num_branches`. They are read from `setup/phonons/*`; the band falls back to the shape of
the dispersion when the setup is missing.

None of this was compared on output files: no VASP build that writes `setup/phonons` was
available, and the VASP checkouts at hand do not contain its writer. Only
`NUM_BRANCHES = 3 * NUM_PRIM_ATOMS` in `phonon.F` was confirmed. Once such a build exists,
run a finite-difference (`IBRION = 6`) and a linear-response (`IBRION = 8`) calculation,
each with and without a phonon dispersion, and check:

- `method` is exactly "finite differences" or "linear response" (blank padding aside).
- `num_modes` equals the number of eigenvalues in `results/linear_response/dynmat`, and
  `dynmat` is written for finite differences too. If not, `PhononModeModel.num_modes`
  should fall back to that length, or be documented as differing.
- `num_qpoints` and `num_branches` equal the shape of `results/phonons/frequencies`.
- Which of the datasets VASP writes when there is no dispersion; the band then has no
  data at all, but the mode should still get `method`.
