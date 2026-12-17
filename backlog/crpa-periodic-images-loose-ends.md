# Loose ends of the image correction in the Ohno fit

`effective_coulomb.fit_ohno` and `plot` with specific radii remove the interaction with
the periodic images that the finite k-point mesh causes. VASP sets the G=0 component of
the interaction to the Madelung constant of the supercell (`SET_FSG` in `fock.F`, divided
by the dielectric constant in `XI_COULOMB` in `chi.F`), so the potential of the images
vanishes at R=0 and follows from the lattice, the mesh, and the dielectric function.

## Needs a change in VASP

- **The low-scaling algorithms do not write the dielectric function.** `CRPAR` and
  `CRPARK` write it to the OUTCAR and the vasprun.xml (`DUMP_HEAD_GG` in `GG_base.F`) but
  not to the HDF5 file. Then, `image_correction="auto"` estimates it from the decay of the
  interaction, which assumes an isotropic material. Writing it to `results/crpa` for every
  algorithm would also give it a better name: currently, py4vasp reads
  `results/linear_response/rpa_dielectric_function`, which only for cRPA excludes the
  screening in the correlated subspace.
- **Wigner-Seitz truncation.** VASP plans to truncate the Coulomb potential so that the
  images do not interact. Then "auto" must behave like "none", for which the HDF5 file has
  to contain whether the potential is truncated.
- **NWRITE >= 3 may spoil the dielectric function.** `DUMP_RESPONSE` in `chi_base.F` then
  also runs for q≠0 and overwrites the dataset with arrays it did not initialize. py4vasp
  only notices if the numbers are not positive. Found by reading the code.

## Can be done in py4vasp

- **HFRCUT is not detected.** A nonzero value replaces the Madelung constant, so the
  correction is wrong. The documentation says so, but `input/incar/HFRCUT` is available
  and "auto" could raise an error.
- **The data without the images is not accessible.** `plot` shows the data of VASP or the
  fit. To judge the fit by eye or to use the interaction between neighboring sites in a
  model, one needs the corrected data. `_OhnoFitter` computes it already.
- **A poor fit raises no warning.** For the projector and the weighted cRPA of NiO, the
  interaction does not have the form of the Ohno potential. A user has to notice it from
  "rms" and the two dielectric constants.
- **Anisotropic materials.** The images take the anisotropy of the dielectric function
  into account, but the Ohno potential only depends on the distance. It was tested only
  with synthetic data.
- **All cells are listed individually.** `plot` with `radius=...` contains every cell of
  the supercell in the order of VASP, so equivalent neighbors appear repeatedly.
