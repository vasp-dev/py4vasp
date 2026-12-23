# Loose ends of the quantities on a grid

Found by a simulated user who copied the examples of `density`, `potential`, `nics`, and
`current_density` from the generated documentation and varied them. The random example data
is covered in `quantities-without-showcase-data.md`.

- **White is not zero in a contour plot.** The default colors blue-white-red span the
  minimum to the maximum of the data (`Contour._get_color_range`), so a magnetization from
  -31 to 17 is white at -7 and small negative values are red. Use symmetric limits if the
  data crosses zero, like the color scheme "symmetric" of an isosurface.
- **The plane is the nearest one of the grid** and the plot does not say which one it is.
  A cut `a=30` is accepted and means 0.
- **Errors.** `potential.to_quiver("hartree", c=0)` says that "hartree" is not a selection
  and lists it among the allowed ones. The potential of a calculation without one names
  the missing dipole corrections instead of the INCAR tag to set.
- `current_density` has no 3d plot and `exciton.density` no `to_contour`; the pages do not
  say so.
