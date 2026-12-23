# Loose ends of the spin texture

Found by a simulated user who read only the documentation:

- `band.to_quiver("x~y(band=1:3)")` raises a bare `TypeError` about `Group`. Either sum
  the bands or explain that only a single band can be selected.
- `"x(band=1)"` and `"x, y"` report only that `x` could not be parsed. Mention that two
  components joined by `~` are needed.
- The arrows show the projection of the selected components onto the plane of the k-points.
  The label "x~z" does not tell that a spin along z is invisible if the plane is
  perpendicular to z. Consider plotting the selected components without projection.
- "Common tasks" in `py4vasp.calculation` does not mention the spin texture.

The position of the arrows is discussed in plane-plots-draw-points-off-the-grid.md.
