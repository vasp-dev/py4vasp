# Loose ends of rotating a cut plane with `normal`

Found by a simulated user who cut the density of a body-centred tetragonal Sr2TiO4
cell, where no lattice vector lies along a Cartesian axis.

- **"auto" gives up with a misleading message.** The docstring says "auto" lets
  py4vasp choose "a close Cartesian axis if it can find any", which reads as a graceful
  fallback. For a plane normal along (1, 1, 0) it raises IncorrectUsage: "You did not
  specify the Cartesian direction ... Please pass the additional argument *normal*",
  although the user passed `normal="auto"`. Say that auto found no axis close to the
  normal (and print the normal), suggest x, y, or z, and describe in the docstring when
  auto gives up.
- **The orientation after the rotation is undocumented.** Which Cartesian axes end up
  horizontal and vertical (normal "x" shows y and z, "y" shows x and z, "z" shows x and
  y) and where the origin lies is not stated, and the plotly figure has no axis titles.
  The user could check the result only by rotating the lattice vectors by hand.
