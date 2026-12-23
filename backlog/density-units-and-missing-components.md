# What the numbers of a density plot mean is not documented

Found by a simulated user who exported contour plots with `to_frame`:

- **Units.** Neither `read`, `to_numpy` nor `to_contour` of `density` says whether the
  charge is in e/Å³ or multiplied by the volume of the cell like in CHGCAR. The same holds
  for the current density. Without it the exported data cannot be integrated.
- **Scalar current density.** `current_density.to_contour` shows the length of the full 3d
  vector while `to_quiver` shows the components in the plane. The docstring of
  `to_contour` does not say so.
- **Missing components are zero.** `calculation.density.to_contour("3", c=0)` of a
  nonpolarized calculation gives zeros without a warning, `to_quiver` raises an error.
- **Examples without the data.** The `to_quiver` example of `density` fails for the default
  `demo.calculation()`, and the "collinear" one contains no density. Name the selection
  that works ("noncollinear") in the example.
