# Figure export without Chrome

`to_image` now saves images on machines without a browser: with the default
`backend="auto"` it warns and draws the image with matplotlib when plotly's export
through kaleido and Chrome fails, and `backend="matplotlib"` skips plotly. What is left:

1. **`scripts/error_analysis.py` calls `write_image` directly.** Route it through
   `Graph.to_image` so that it works on compute nodes, too.

2. **Several panels in one figure.** The standard band structure next to its density of
   states cannot be drawn: `+` refuses graphs with different y labels and
   `to_matplotlib` always creates its own figure. An optional `axes` argument (draw into
   the given matplotlib axes) would let users arrange py4vasp graphs in their own
   subplots; the legend would then belong to those axes.
