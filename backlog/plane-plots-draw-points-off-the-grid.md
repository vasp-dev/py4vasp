# Contour and quiver plots do not draw the data at the points where it was computed

`Graph.to_frame` exports the true grid points `i/n` of a contour or quiver plot. The
plots differ from them in two ways:

- **Quivers on oblique cells.** With the default `traces_as_periodic=False`,
  `Contour._quiver_arrows` shifts the arrows by half the length of each grid step along x
  and y, not by half a step along each lattice vector as the heatmap does. For vectors
  (4, 0) and (-1.5, 3) on a 4x7 grid the first arrow is centered at (0.500, 0.240) instead
  of (0.393, 0.214), so arrows on top of a contour of the same cell do not line up with it.
- **Spin textures of shifted meshes.** `BandHandler.to_quiver` uses only the number of
  k-points and assumes that the mesh starts at Γ. For a mesh with a shift, e.g. an even
  Monkhorst-Pack one, both the plot and `to_frame` place the arrows at `i/n` instead of
  `(i + 0.5)/n`. Take the offset from the coordinates of the k-points.
