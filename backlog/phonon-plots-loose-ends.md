# Loose ends of the phonon plots

Found by a simulated user who read only the generated documentation and `help()`:

- **The projections of `phonon.band` are not fractions.** `PhononBandHandler._projections`
  adds up the absolute values of the components of the eigenvector. The sum over all atoms
  is about 4 instead of 1 for the demo data and depends on the orientation of the axes.
  Squared values would add up to 1, like the projections of `band`. The docstring describes
  the present behavior; decide whether to change it, because it modifies every fat band.
- **`phonon.mode.selections()` lists only the modes "1" and "2"** although the demo data
  has 21 modes, so a user concludes that there are only two.
- **A misspelled source** like `phonon.mode.plot("disperson")` is reported as a mode that
  does not exist; `did_you_mean` could suggest "dispersion".
- **`phonon.band.to_frame`** returns one column per band (`Sr.weight0`, ...) without units
  and labels of the **q** points, and the weights are multiplied by *width*. Compare
  `band.to_frame`, which returns one row per band and point.
- **`calculation.phonon.modes`** raises an error that does not list the quantities of the
  group.
- `fermi_energy` is described precisely for `dos` (absolute, in eV, placed at 0) but not
  for `band`.
