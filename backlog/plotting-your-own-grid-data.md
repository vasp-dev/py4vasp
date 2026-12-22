# Plotting your own data on a plane or in the cell

Found by a simulated user who read only the generated documentation and wanted a map of
their own scalar and vector data with `py4vasp.graph.Contour`:

- **Hard to find.** Neither the start page, nor the overview of `plot`, nor "Common tasks"
  mention that one can plot own data on a plane (`Contour`) or as isosurface (`View`).
- **`Lattice` is an "alias of `Plane`"** without a link, and `cell`, `cut`, and
  `axis_labels` are not explained on the page or in `help(Lattice)`.
- **Wrong input is drawn or fails with a message of numpy.** Vector data of the shape
  (n1, n2, 2) or (3, n1, n2) gives a meaningless figure without a message. A
  `color_scheme` that does not exist falls back to the default (`GridQuantity` refuses an
  unknown scheme). A list as `data`, an array as `lattice`, and a number as `color_limits`
  raise Python errors that do not name the argument.
  See also `contour-supercell-is-not-validated.md`.
- **Vector fields:** `color_limits` and `colorbar_label` are ignored. The default of
  `scale_arrows` rescales every figure by its longest arrow, so two figures look equally
  strong; the page should say that comparing needs the same `scale_arrows`.
  `max_number_arrows` counts the arrows of the whole supercell.
- **Contour lines:** one cannot choose the levels, and nothing says so.
- **`View`:** the page does not explain how to save an image. NGL needs the axis of the
  steps, but the error does not suggest `quantity[None]`.
- `GridQuantity` and `Isosurface` describe every field twice, in the docstring of the
  class (for `help()`) and at the fields.
- `Density.selections` lists aliases like "kinetic_energy, kinetic_energy, and
  kinetic_energy_density".
