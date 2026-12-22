# Figure export without Chrome

`to_image` saves a figure through plotly and kaleido. Kaleido 1.x needs a Chrome-like
browser, and headless cluster nodes have none: `write_image` stops with
"Kaleido requires Google Chrome to be installed". Even chrome-headless-shell fails on
Rocky/RHEL 8 compute nodes, because they lack `libgbm.so.1` (mesa-libgbm); a browser
that starts and dies raises choreographer's `BrowserFailedError` instead.

`Graph.to_matplotlib()` and `<quantity>.to_matplotlib()` now draw every graph made of
`Series` with matplotlib, imitating the plotly figure. What is left:

1. **Contours in matplotlib.** A graph with a `Contour` (`to_contour`, `to_stm`,
   `to_quiver` of density, potential, nics, current density, ...) is not drawn yet.
   Reuse the backend-neutral helpers of `Contour` (`_interpolate_data_if_necessary`,
   `_get_color_range`, `_get_color_scale`, `_create_unit_cell`,
   `_label_unit_cell_vectors`, the quiver subsampling): heatmap as `pcolormesh` on the
   interpolated grid, isolevels as `contourf` + `contour` with `clabel`, the plotly color
   scales as `LinearSegmentedColormap`, the unit cell outline, several contours in one
   graph, and quiver plots with `max_number_arrows` and `scale_arrows`.
2. **Fallback in `to_image`.** Add `backend="auto" | "plotly" | "matplotlib"` to
   `Graph.to_image` and `Mixin.to_image`. With "auto", catch plotly's RuntimeError about
   Chrome and choreographer's `BrowserFailedError`, warn that the image is drawn with
   matplotlib and why, and save `to_matplotlib()` with `savefig`. If no route is left
   (matplotlib missing), raise `exception.ModuleNotInstalled` naming `BROWSER_PATH`,
   chrome-headless-shell plus libgbm, `backend="matplotlib"` and `to_csv`/`to_frame`.
   Document "saving figures on clusters" in `docs/_index.rst`, and route
   `scripts/error_analysis.py`, which calls `write_image` directly, through `to_image`.

3. **Several panels in one figure.** The standard band structure next to its density of
   states cannot be drawn: `+` refuses graphs with different y labels and
   `to_matplotlib` always creates its own figure. An optional `axes` argument (draw into
   the given matplotlib axes) would let users arrange py4vasp graphs in their own
   subplots; the legend would then belong to those axes.

Before each PR, render every figure kind with both backends and compare them side by
side, as was done for the series.
