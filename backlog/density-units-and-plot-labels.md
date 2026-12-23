# What the numbers of a density plot mean is not documented

Found by a simulated user who exported contour plots with `to_frame`:

- **Units.** Neither `read`, `to_numpy` nor `to_contour` of `density` says whether the
  charge is in e/Å³ or multiplied by the volume of the cell like in CHGCAR. The same holds
  for the current density and the chemical shift (ppm?). Without it the exported data cannot be integrated.
- **Plots cannot be identified.** The contour plots have no label for the color bar, no
  title, and do not show which component or which height of the plane they display.
