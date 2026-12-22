# Figure export without Chrome

`to_image` saves a figure through plotly and kaleido. Kaleido 1.x needs a Chrome-like
browser, and headless cluster nodes have none: `write_image` stops with
"Kaleido requires Google Chrome to be installed". Even chrome-headless-shell fails on
Rocky/RHEL 8 compute nodes, because they lack `libgbm.so.1` (mesa-libgbm); a browser
that starts and dies raises choreographer's `BrowserFailedError` instead.

`Graph.to_matplotlib()` and `<quantity>.to_matplotlib()` now draw every graph with
matplotlib, lines as well as contour, heatmap, and quiver plots, imitating the plotly
figure. What is left:

1. **Fallback in `to_image`.** Add `backend="auto" | "plotly" | "matplotlib"` to
   `Graph.to_image` and `Mixin.to_image`. With "auto", catch plotly's RuntimeError about
   Chrome and choreographer's `BrowserFailedError`, warn that the image is drawn with
   matplotlib and why, and save `to_matplotlib()` with `savefig`. If no route is left
   (matplotlib missing), raise `exception.ModuleNotInstalled` naming `BROWSER_PATH`,
   chrome-headless-shell plus libgbm, `backend="matplotlib"` and `to_csv`/`to_frame`.
   Document "saving figures on clusters" in `docs/_index.rst`, and route
   `scripts/error_analysis.py`, which calls `write_image` directly, through `to_image`.

2. **Several panels in one figure.** The standard band structure next to its density of
   states cannot be drawn: `+` refuses graphs with different y labels and
   `to_matplotlib` always creates its own figure. An optional `axes` argument (draw into
   the given matplotlib axes) would let users arrange py4vasp graphs in their own
   subplots; the legend would then belong to those axes.

Before each PR, render every figure kind with both backends and compare them side by
side, as was done for the series.
