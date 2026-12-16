# `Series.interpolation` has no step option

`Series.interpolation` accepts `"linear"` (default) and `"spline"`. A `"step"` value, which
draws a staircase, was deliberately left out of the first version. It suits
histogram-like data, e.g., a binned distribution or occupations.

Adding it is one entry in `_LINE_SHAPES` in `src/py4vasp/_third_party/graph/series.py`
plus a test. Decide first which plotly shape it maps to: `"hv"` (the step happens at the
next point) or `"hvh"` (the step happens halfway between points, centered on the data). The
area bands of weighted series may need the same corner handling as the spline.
