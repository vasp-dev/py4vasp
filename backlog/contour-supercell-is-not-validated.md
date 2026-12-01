# The supercell of a contour or quiver plot is not validated

The 3d views (`to_view` of structure, density, ...) check `supercell` and explain what
is wrong. The 2d plots (`to_contour`, `to_quiver` of density, potential, current_density,
nics, band, and `partial_density.to_stm`) take whatever they get and fail later with
numpy's words, some only when the figure is drawn:

| supercell | 2d plot | 3d view |
|---|---|---|
| `np.ceil(np.array([1.5, 1.2]))` (integer-valued floats) | `to_plotly()` raises "'numpy.float64' object cannot be interpreted as an integer" | accepted |
| three numbers for a plane | "operands could not be broadcast together with shapes (2,) (3,)" | n/a |
| `[0, 2]` or `[-1, 2]` | warnings, then "Number of samples ... must be non-negative" or "negative dimensions are not allowed" when drawn | "must repeat the cell at least once along every direction" |
| `[2.5, 2]` | TypeError when drawn | "contains noninteger values" |

The 2d plots should parse the supercell like the 3d views do: accept integer-valued
floats, and raise IncorrectUsage naming `supercell` and "one or two integers for a
plane" otherwise, when the routine is called rather than when the figure is drawn.
