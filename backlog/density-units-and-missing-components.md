# What the numbers of a density plot mean is not documented

Found by a simulated user who exported contour plots with `to_frame`:

- **Units.** Neither `read`, `to_numpy` nor `to_contour` of `density` says whether the
  charge is in e/Å³ or multiplied by the volume of the cell like in CHGCAR. The same holds
  for the current density and the chemical shift (ppm?). Without it the exported data cannot be integrated.
- **Missing components are zero.** `calculation.density.to_contour("3", c=0)` of a
  nonpolarized calculation gives zeros without a warning, `to_quiver` raises an error.
- **Plots cannot be identified.** The contour plots have no label for the color bar, no
  title, and do not show which component or which height of the plane they display.
