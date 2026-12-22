# A contour graph cannot be exported to a dataframe

`calc.density.to_contour(c=0.5).to_frame()` (and therefore `to_csv`) stops with
`AttributeError: 'Contour' object has no attribute 'x'`, because `Graph.to_frame`
assumes every trace is a `Series`. The same holds for `to_quiver` and `to_stm`. Either
export the grid of a contour (x, y and the value at each point, or the lattice
coordinates) or raise `exception.NotImplemented` with a message that points to `read()`.
Found while documenting `to_matplotlib`, which refuses contours for now.
