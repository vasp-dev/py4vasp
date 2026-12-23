# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import copy
import importlib.abc
import importlib.util
import itertools
import os
import sys
import uuid
import warnings
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional

import numpy as np

from py4vasp import exception
from py4vasp._config import VASP_COLORS
from py4vasp._third_party.graph.contour import Contour, _plotly_step
from py4vasp._third_party.graph.series import Series, _format_plotly_number
from py4vasp._third_party.graph.trace import Trace
from py4vasp._util import convert, import_, merge

go = import_.optional("plotly.graph_objects")
pio = import_.optional("plotly.io")
subplots = import_.optional("plotly.subplots")
mpl = import_.optional("matplotlib")
mpl_figure = import_.optional("matplotlib.figure")
pd = import_.optional("pandas")

_vasp_template_registered = False
# plotly draws a figure without a width this wide
_PLOTLY_DEFAULT_WIDTH = 700
_PLOTLY_DEFAULT_HEIGHT = 450
# plotly measures in pixels, matplotlib in points (1/72 inch) of a 100 dpi figure
_PX = 72 / 100
_PLOTLY_TEXT_COLOR = (51 / 255,) * 3
# the size in pixels of the markers in the legend of plotly
_LEGEND_MARKER_SIZE = 10
# The ggplot2 template of plotly translated to matplotlib, so that both figures look
# alike: gray background, white grid, no frame, and the same sizes.
_PLOTLY_LOOK = {
    "font.size": 12 * _PX,
    "text.color": _PLOTLY_TEXT_COLOR,
    "axes.facecolor": (237 / 255,) * 3,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.labelsize": 14 * _PX,
    "axes.labelcolor": _PLOTLY_TEXT_COLOR,
    "axes.titlesize": 17 * _PX,
    "axes.titlecolor": _PLOTLY_TEXT_COLOR,
    "axes.spines.left": False,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.spines.bottom": False,
    "grid.color": "white",
    "grid.linewidth": 1 * _PX,
    "xtick.color": _PLOTLY_TEXT_COLOR,
    "ytick.color": _PLOTLY_TEXT_COLOR,
    "xtick.labelsize": 12 * _PX,
    "ytick.labelsize": 12 * _PX,
    "xtick.major.size": 5 * _PX,
    "ytick.major.size": 5 * _PX,
    "xtick.major.width": 1 * _PX,
    "ytick.major.width": 1 * _PX,
    "legend.frameon": False,
    "legend.fontsize": 12 * _PX,
    "legend.labelspacing": 1.0,
    "legend.handlelength": 2.5,
    "lines.linewidth": 2 * _PX,
    "lines.markeredgewidth": 0,
}

IMAGE_FORMATS = (".png", ".jpg", ".jpeg", ".webp", ".svg", ".pdf")


def _register_vasp_template():
    """Register the "vasp" plotly template and make it the default.

    Called lazily the first time a figure is produced so that importing the graph
    module does not force plotly to load. Subsequent calls are no-ops.
    """
    global _vasp_template_registered
    if _vasp_template_registered:
        return
    axis_format = {"showexponent": "all", "exponentformat": "power"}
    contour = copy.copy(pio.templates["ggplot2"].data.contour[0])
    begin_red = [0, VASP_COLORS["red"]]
    middle_white = [0.5, "white"]
    end_blue = [1, VASP_COLORS["blue"]]
    contour.colorscale = [begin_red, middle_white, end_blue]
    data = {"contour": (contour,)}
    colorway = list(VASP_COLORS.values())
    layout = {"colorway": colorway, "xaxis": axis_format, "yaxis": axis_format}
    pio.templates["vasp"] = go.layout.Template(data=data, layout=layout)
    pio.templates["ggplot2"].layout.shapedefaults = {}
    pio.templates.default = "ggplot2+vasp"
    _vasp_template_registered = True


class _PlotlyTemplateHook(importlib.abc.MetaPathFinder):
    """Make the VASP template plotly's default as soon as plotly is imported.

    Before the imports were made lazy, importing py4vasp imported plotly and set
    "ggplot2+vasp" as the global default template, so every plotly figure in the
    session was VASP-styled. To keep `import py4vasp` fast (the command-line tools
    never touch plotly) while preserving that behavior, this finder is installed
    at import time. It loads nothing itself; it wraps the real loader so that once
    plotly finishes importing -- in whatever order relative to py4vasp -- the
    template is registered, then removes itself.
    """

    def find_spec(self, fullname, path, target=None):
        if fullname != "plotly" and not fullname.startswith("plotly."):
            return None
        # Resolve the real spec without recursing into this finder.
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            spec = None
        finally:
            if self not in sys.meta_path:
                sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        if not hasattr(spec.loader, "exec_module"):
            return None
        original_exec_module = spec.loader.exec_module

        def exec_module(module):
            original_exec_module(module)
            _register_after_plotly_import()

        spec.loader.exec_module = exec_module
        return spec


def _register_after_plotly_import():
    try:
        _register_vasp_template()
    except Exception:
        # plotly may still be mid-import (a submodule not ready yet); stay armed
        # and retry on the next plotly import until registration succeeds.
        return
    _remove_plotly_template_hook()


def _remove_plotly_template_hook():
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if not isinstance(finder, _PlotlyTemplateHook)
    ]


def _install_plotly_template_hook():
    if _vasp_template_registered:
        return
    if "plotly" in sys.modules:
        # plotly was imported before py4vasp; register now (not re-entrant here).
        try:
            _register_vasp_template()
            return
        except Exception:
            pass
    if not any(isinstance(finder, _PlotlyTemplateHook) for finder in sys.meta_path):
        sys.meta_path.insert(0, _PlotlyTemplateHook())


_install_plotly_template_hook()


@dataclass(slots=True)
class Graph(Sequence):
    """A flexible container for creating and managing data visualization graphs.

    The Graph class provides a comprehensive interface for creating, customizing, and
    exporting data visualizations. It supports single or multiple data series, interactive
    plotting with Plotly, and various export formats including images, CSV and pandas
    DataFrames.

    This class acts as both a container for data series and a configuration object for
    plot properties such as axis labels, ranges, sizes, and titles. It implements the
    Sequence protocol, allowing iteration and indexing over the contained series.

    Key Features
    ------------
    - Support for single or multiple data series
    - Interactive visualization using Plotly
    - Customizable axis labels, ranges, and tick positions
    - Configurable figure dimensions
    - Subplot support for organizing multiple plots vertically
    - Secondary y-axis support for comparing series with different scales
    - Export capabilities to images, CSV, pandas DataFrame, and Plotly figures
    - Automatic color cycling for multiple series
    - Contour plot support with aspect ratio handling

    Notes
    -----
    - The fields of a graph, e.g. xrange or the data of its series, can be changed
      after creation, but setting an attribute that is not a field raises an
      AttributeError, so that a typo does not pass silently.
    - Graphs can be combined using the + operator, which merges series and reconciles
      compatible settings.
    - When using subplots, all series must have the subplot attribute set to a positive
      integer indicating the subplot row number.
    - Colorbars are automatically positioned to avoid overlap with the legend.
    - For contour plots, axes are hidden and aspect ratios are locked to maintain
      spatial relationships.

    See Also
    --------
    :class:`~py4vasp.graph.Series` : The primary data series type for line and scatter plots.
    :class:`~py4vasp.graph.Contour` : A specialized series type for contour and heatmap visualizations.

    Examples
    --------
    Create a simple graph and modify its properties:

    >>> import py4vasp
    >>> import numpy as np
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> y = np.array([2, 4, 6, 8, 10])
    >>> graph = py4vasp.plot(x, y, "my data")
    >>> graph.xlabel = "Time (s)"
    >>> graph.ylabel = "Temperature (K)"
    >>> graph.title = "Temperature vs Time"
    >>> graph.show()

    Modify the axis ranges to zoom into a specific region:

    >>> x = np.linspace(0, 10, 100)
    >>> y = np.sin(x)
    >>> graph = py4vasp.plot(x, y, "sine wave")
    >>> graph.xrange = (2, 8)
    >>> graph.yrange = (-0.5, 0.5)
    >>> graph.show()

    Customize the figure size:

    >>> x = np.array([1, 2, 3])
    >>> y = np.array([4, 5, 6])
    >>> graph = py4vasp.plot(x, y, "data")
    >>> graph.xsize = 1200
    >>> graph.ysize = 800
    >>> graph.show()

    Add custom tick positions and labels:

    >>> x = np.array([0, 1, 2, 3])
    >>> y = np.array([1, 4, 9, 16])
    >>> graph = py4vasp.plot(x, y, "squares")
    >>> graph.xticks = {0: "start", 1: "one", 2: "two", 3: "end"}
    >>> graph.show()

    Combine multiple series and modify the combined graph:

    >>> x = np.linspace(0, 2*np.pi, 50)
    >>> y1 = np.sin(x)
    >>> y2 = np.cos(x)
    >>> graph1 = py4vasp.plot(x, y1, "sin")
    >>> graph2 = py4vasp.plot(x, y2, "cos")
    >>> combined = graph1 + graph2
    >>> combined.xlabel = "Angle (rad)"
    >>> combined.ylabel = "Amplitude"
    >>> combined.title = "Trigonometric Functions"
    >>> combined.show()
    """

    series: Trace | Sequence[Trace]
    "One or more data series (e.g., Series, Contour, or Trace objects) to be displayed in the graph."
    xlabel: Optional[str] = None
    "Label for the x-axis. For subplots, provide a list of labels corresponding to each subplot."
    xrange: Optional[tuple] = None
    "Tuple specifying the visible range of the x-axis as (min, max)."
    xticks: Optional[dict] = None
    "Dictionary mapping tick positions (keys) to their labels (values) for the x-axis."
    xscale: Optional[str] = None
    'Scale of the x-axis, e.g. "log". Defaults to None (plotly\'s automatic linear scale).'
    xsize: Optional[int] = 720
    "Width of the figure in pixels."
    ylabel: Optional[str] = None
    "Label for the y-axis. For subplots, provide a list of labels corresponding to each subplot."
    yrange: Optional[tuple] = None
    "Tuple specifying the visible range of the y-axis as (min, max)."
    yscale: Optional[str] = None
    'Scale of the y-axis, e.g. "log". Defaults to None (plotly\'s automatic linear scale).'
    y2label: Optional[str] = None
    "Label for the secondary y-axis (only applicable when series use the secondary y-axis)."
    y2scale: Optional[str] = None
    'Scale of the secondary y-axis, e.g. "log". Defaults to None (automatic linear scale).'
    ysize: Optional[int] = 540
    "Height of the figure in pixels."
    title: Optional[str] = None
    "Title displayed at the top of the graph."

    def __post_init__(self):
        if self._subplot_on:
            if not all(series.subplot for series in self):
                message = "If subplot is used it has to be set for all data in the series and has to be larger 0"
                raise exception.IncorrectUsage(message)
            if len(np.atleast_1d(self.xlabel)) > len(self):
                message = "Subplot was used with more xlabels than number of subplots. Please check your input"
                raise exception.IncorrectUsage(message)
            if len(np.atleast_1d(self.ylabel)) > len(self):
                message = "Subplot was used with more ylabels than number of subplots. Please check your input"
                raise exception.IncorrectUsage(message)

    def __add__(self, other):
        """Combine two graphs into one, so that several calculations share a figure.

        This is how you overlay the same quantity from a convergence study: read each
        calculation, plot it, label it, and sum the graphs. The series of both graphs
        are concatenated and every other field is reconciled -- a field that only one
        graph sets is taken over, and one that both set has to agree.

        Parameters
        ----------
        other : Graph
            The graph whose series are appended to the ones of this graph.

        Returns
        -------
        Graph
            A new graph with the series of both. The original graphs are unchanged.

        Raises
        ------
        py4vasp.exception.IncorrectUsage
            If the two graphs disagree on a field they both set, for example because
            they plot different quantities and therefore carry a different ylabel.

        Examples
        --------
        Overlay the density of states of two calculations. :py:meth:`label` names each
        contribution, because otherwise both series are called "total"

        >>> from py4vasp import demo
        >>> coarse = demo.calculation()
        >>> dense = demo.calculation()
        >>> graph = coarse.dos.plot().label("coarse") + dense.dos.plot().label("dense")
        >>> [series.label for series in graph]
        ['coarse', 'dense']

        The axis labels and the tick positions come along with the graphs, so there is
        nothing left to retype before showing it

        >>> graph.show()

        A combined graph is saved like any other, here as png next to the coarse
        calculation

        >>> filename = coarse.path() / "comparison.png"
        >>> graph.to_image(filename)
        >>> print("The graph is saved to", filename)
        The graph is saved to ...comparison.png

        For more than two, sum them. ``sum`` needs the first graph as its start value,
        because there is no empty graph to add the others to

        >>> graphs = [coarse.dos.plot().label("coarse"), dense.dos.plot().label("dense")]
        >>> sum(graphs[1:], graphs[0]).ylabel
        'DOS (1/eV)'
        """
        series = tuple(copy.deepcopy(trace) for trace in (*self, *other))
        return Graph(series, **_merge_fields(self, other))

    def __getitem__(self, index):
        return np.atleast_1d(self.series)[index]

    def __len__(self):
        return np.atleast_1d(self.series).size

    def to_plotly(self) -> "go.Figure":
        """Convert the graph to a plotly figure for interactive visualization and customization.

        This method transforms the internal graph representation into a Plotly Figure object,
        which enables interactive plotting, customization, and export capabilities. The resulting
        figure includes all traces, shapes, and annotations from the graph, properly organized
        into subplots if multiple rows are specified.

        Once converted to a Plotly figure, you can:
        - Display the graph interactively in Jupyter notebooks or web browsers
        - Further customize the layout, colors, fonts, and other visual properties
        - Export to various formats (HTML, PNG, PDF, SVG)
        - Add additional traces, annotations, or modify existing elements
        - Save the figure for later use or sharing

        Returns
        -------
        go.Figure
            A Plotly Figure object containing all graph elements (traces, shapes, annotations)
            with the configured legend settings.

        Examples
        --------
        >>> import py4vasp
        >>> # Example 1: Display an interactive plot in a Jupyter notebook
        >>> graph = py4vasp.plot(x=[1, 2, 3], y=[4, 5, 6], label="my data")
        >>> fig = graph.to_plotly()
        >>> fig.show()

        >>> # Example 2: Customize the figure after conversion
        >>> graph = py4vasp.plot(x=[1, 2, 3], y=[4, 5, 6], label="my data")
        >>> fig = graph.to_plotly()
        >>> fig.update_layout(title="Custom Title", template="plotly_dark")
        Figure(...)
        >>> fig.update_xaxes(title_text="Custom X Label")
        Figure(...)
        >>> fig.show()

        >>> # Example 3: Export the figure to an HTML file in a new temporary directory
        >>> import pathlib, tempfile
        >>> path = pathlib.Path(tempfile.mkdtemp())
        >>> print("The figure is written to", path)
        The figure is written to ...
        >>> graph = py4vasp.plot(x=[1, 2, 3], y=[4, 5, 6], label="my data")
        >>> fig = graph.to_plotly()
        >>> fig.write_html(path / "my_graph.html")
        """
        _register_vasp_template()
        figure = self._make_plotly_figure()
        for trace, options in self._generate_plotly_traces():
            if options.get("row") is None:
                figure.add_trace(trace)
            else:
                figure.add_trace(trace, row=options["row"], col=1)
            for shape in options.get("shapes", ()):
                figure.add_shape(**shape)
            for annotation in options.get("annotations", ()):
                figure.add_annotation(**annotation)
        self._set_legend(figure)
        return figure

    def to_matplotlib(self) -> "mpl_figure.Figure":
        """Convert the graph to a matplotlib figure.

        This draws the same graph as :py:meth:`to_plotly` with matplotlib instead of
        plotly. Use it if you want to refine the figure with the matplotlib tools you
        already know, for example for a publication. Saving a matplotlib figure as an
        image does not require a web browser, unlike the image export of plotly. The
        size of the figure in pixels is the same as for plotly, i.e., set
        :py:attr:`xsize` and :py:attr:`ysize` to change it.

        The figure is not managed by ``matplotlib.pyplot``, so it does not accumulate
        in its list of open figures. For the same reason ``plt.savefig`` and
        ``plt.show`` do not see it: save it with ``figure.savefig``. In a Jupyter
        notebook, run ``%matplotlib inline`` once; then the figure is displayed when it
        is the result of a cell. The legend belongs to the figure, not to the axes, so
        remove it with ``figure.legends[0].remove()`` before you add your own with
        ``axes.legend()``. Lines and labels that you add later use your own matplotlib
        settings rather than the look of plotly.

        Contour, heatmap, and quiver plots keep the shape of the unit cell. Their plot is
        the first axes of the figure, followed by one colorbar per contour or heatmap.

        Returns
        -------
        matplotlib.figure.Figure
            A matplotlib figure with the data and the settings of the graph.

        Raises
        ------
        py4vasp.exception.NotImplemented
            If the graph contains a marker symbol that matplotlib lacks or a spline
            through x values that are not numbers.

        Examples
        --------
        Convert a graph to matplotlib and adjust it with the methods of matplotlib

        >>> import py4vasp
        >>> graph = py4vasp.plot(x=[1, 2, 3], y=[4, 5, 6], label="my data")
        >>> figure = graph.to_matplotlib()
        >>> axes = figure.axes[0]
        >>> axes.set_ylabel("energy (eV)")
        Text(...)

        Save the figure as an image in a new temporary directory

        >>> import pathlib, tempfile
        >>> path = pathlib.Path(tempfile.mkdtemp())
        >>> figure.savefig(path / "my_graph.png")
        >>> (path / "my_graph.png").exists()
        True
        """
        with mpl.rc_context(_PLOTLY_LOOK):
            figure = self._make_matplotlib_figure()
            all_axes = self._make_matplotlib_axes(figure)
            self._set_matplotlib_scales(all_axes)
            colorbars = []
            for series in self._series_with_colors():
                axes = self._select_matplotlib_axes(series, all_axes)
                mappable = series._draw_matplotlib(axes)
                if mappable is not None:
                    colorbars.append((mappable, series))
            self._set_matplotlib_margins(all_axes)
            self._set_matplotlib_axes_options(all_axes)
            self._set_matplotlib_color_axis(figure, all_axes)
            # matplotlib puts the latest colorbar closest to the plot, plotly the first
            for mappable, series in reversed(colorbars):
                _add_matplotlib_colorbar(figure, all_axes, mappable, series)
            self._set_matplotlib_legend(figure, all_axes)
            self._set_matplotlib_number_format(all_axes)
        return figure

    def _set_matplotlib_number_format(self, all_axes):
        for axes in all_axes:
            _set_plotly_number_format(axes.yaxis)
            # a secondary y axis shares the x axis and its custom ticks
            custom_xticks = self.xticks and (
                not self._subplot_on or axes is all_axes[0]
            )
            if not custom_xticks:
                _set_plotly_number_format(axes.xaxis)

    def _set_matplotlib_margins(self, all_axes):
        if self._any_are_contour():
            # plotly makes room for the labels of the unit cell
            return
        # like plotly, lines reach the edge of the x axis, markers keep a distance
        if not any(
            isinstance(series, Series) and series._shows_markers() for series in self
        ):
            for axes in all_axes:
                axes.margins(x=0)

    def _make_matplotlib_figure(self):
        dpi = 100
        width = self.xsize or _PLOTLY_DEFAULT_WIDTH
        height = self.ysize or _PLOTLY_DEFAULT_HEIGHT
        figure = mpl_figure.Figure(
            figsize=(width / dpi, height / dpi), dpi=dpi, layout="constrained"
        )
        # plotly leaves more space around the plot than matplotlib
        padding = 25 / dpi
        figure.get_layout_engine().set(w_pad=padding, h_pad=padding)
        return figure

    def _make_matplotlib_axes(self, figure):
        if self._subplot_on:
            rows = max(series.subplot for series in self)
            return list(figure.subplots(rows, 1, squeeze=False)[:, 0])
        axes = figure.add_subplot()
        if self._any_have_secondary_y_axis():
            return [axes, axes.twinx()]
        return [axes]

    def _select_matplotlib_axes(self, series, all_axes):
        if self._subplot_on:
            return all_axes[series.subplot - 1]
        if isinstance(series, Series) and series.y2:
            return all_axes[1]
        return all_axes[0]

    def _set_matplotlib_axes_options(self, all_axes):
        # like plotly, the title, ticks, and ranges apply to the first axes
        first = all_axes[0]
        first.set_title(self.title or "")
        if self._any_are_contour():
            # like plotly, keep the shape of the cell by widening the range
            first.set_aspect("equal", adjustable="datalim")
        if self._all_are_contour():
            # plotly hides the axes, but not the background, of a contour plot
            first.tick_params(
                which="both",
                bottom=False,
                left=False,
                labelbottom=False,
                labelleft=False,
            )
            first.grid(False)
            self._set_matplotlib_ranges(first)
            return
        if self.xticks:
            first.set_xticks(list(self.xticks), list(self.xticks.values()))
        self._set_matplotlib_ranges(first)
        if self._subplot_on:
            self._set_matplotlib_subplot_labels(all_axes)
        else:
            self._set_matplotlib_single_plot_labels(all_axes)

    def _set_matplotlib_ranges(self, axes):
        if self.xrange:
            axes.set_xlim(self.xrange)
        if self.yrange:
            axes.set_ylim(self.yrange)

    def _set_matplotlib_subplot_labels(self, all_axes):
        xlabels = np.atleast_1d(self.xlabel)
        ylabels = np.atleast_1d(self.ylabel)
        for axes, xlabel in zip(all_axes, xlabels):
            axes.set_xlabel(xlabel or "")
        for axes, ylabel in zip(all_axes, ylabels):
            axes.set_ylabel(ylabel or "")

    def _set_matplotlib_single_plot_labels(self, all_axes):
        first, *secondary = all_axes
        first.set_xlabel(self.xlabel or "")
        first.set_ylabel(self.ylabel or "")
        for axes in secondary:
            axes.set_ylabel(self.y2label or "")

    def _set_matplotlib_scales(self, all_axes):
        # set before drawing, because splines are computed on the scaled axes
        first, *others = all_axes
        if self.xscale:
            first.set_xscale(self.xscale)
        if self._subplot_on:
            return
        if self.yscale:
            first.set_yscale(self.yscale)
        for axes in others:
            if self.y2scale:
                axes.set_yscale(self.y2scale)

    def _set_matplotlib_color_axis(self, figure, all_axes):
        # like the coloraxis of plotly, all series colored by weight share one scale
        colored = [
            item
            for axes in all_axes
            for item in axes.collections
            if isinstance(item, mpl.collections.PathCollection)
            and item.get_array() is not None
        ]
        if not colored:
            return
        weights = np.concatenate([item.get_array() for item in colored])
        weights = weights[np.isfinite(weights)]
        if weights.size == 0:
            return
        for item in colored:
            item.set_clim(weights.min(), weights.max())
        colorbar = figure.colorbar(colored[0], ax=all_axes)
        colorbar.outline.set_visible(False)

    def _set_matplotlib_legend(self, figure, all_axes):
        if self._subplot_on:
            # plotly shows no legend for subplots
            return
        handles, labels = [], []
        for axes in all_axes:
            more_handles, more_labels = axes.get_legend_handles_labels()
            handles += more_handles
            labels += more_labels
        # py4vasp asks plotly to show every labeled series, even a single one
        if not handles:
            return
        legend = figure.legend(handles, labels, loc="outside right upper")
        for handle in legend.legend_handles:
            if (
                isinstance(handle, mpl.lines.Line2D)
                and handle.get_linestyle() != "None"
            ):
                # plotly draws the line in the legend thicker than in the plot
                handle.set_linewidth(4 * _PX)
            if isinstance(handle, mpl.collections.PathCollection):
                # like itemsizing="constant" in plotly, show one size for all markers
                handle.set_sizes([(_LEGEND_MARKER_SIZE * _PX) ** 2])

    def show(self):
        """Display the graph in an interactive viewer.

        This method renders the graph using an interactive plotting backend, allowing
        you to visualize and explore the data. The graph will open in your default
        viewer, typically a web browser or an integrated notebook interface.

        The visualization supports interactive features such as zooming, panning,
        hovering over data points to see values, and toggling legend entries to
        show or hide specific data series.

        Examples
        --------
        Create and display a simple graph:

        >>> import numpy as np
        >>> import py4vasp
        >>> x = np.array([1, 2, 3])
        >>> y = np.array([4, 5, 6])
        >>> graph = py4vasp.plot(x, y, "my data")
        >>> graph.show()

        Display a graph after customizing its appearance:

        >>> x = np.array([1, 2, 3])
        >>> y = np.array([4, 5, 6])
        >>> graph = py4vasp.plot(x, y, "my data")
        >>> graph.xlabel = "Time (s)"
        >>> graph.ylabel = "Temperature (K)"
        >>> graph.show()

        In Jupyter notebooks, the graph will be embedded inline, while in scripts
        it will open in a separate browser window.
        """
        self.to_plotly().show()

    def label(self, new_label: str) -> "Graph":
        """Apply a new label to all series within.

        If there is only a single series, the label will replace the current one. If there
        are more than one, the new label will be prefixed to the existing ones.

        This modifies the graph in place *and* returns it, so that it can be chained onto
        the call that produced the graph. Because the graph is modified rather than
        copied, labeling the same graph twice compounds: a single series ends up with
        the second label alone, several series end up with both prefixed
        (``'second first original'``). Give each calculation its own graph rather than
        labeling one graph repeatedly.

        Parameters
        ----------
        new_label
            The new label added to the series.

        Returns
        -------
        Graph
            This graph, with every series relabeled.

        Examples
        --------
        Replace the current label with a new one for a single series.

        >>> import numpy as np
        >>> import py4vasp
        >>> x = np.array([1, 2, 3])
        >>> y = np.array([4, 5, 6])
        >>> graph = py4vasp.plot(x, y, "old label")
        >>> graph.label("new label")
        Graph(series=[Series(..., label='new label', ...)], ...)

        Prefix the current label with a new one for multiple series.

        >>> x = np.array([1, 2, 3])
        >>> y = np.array([4, 5, 6])
        >>> graph = py4vasp.plot(x, y, "one") + py4vasp.plot(x, y, "two")
        >>> graph.label("prefix")
        Graph(series=[Series(..., label='prefix one', ...), Series(..., label='prefix two', ...)], ...)
        """
        self.series = [self._make_label(series, new_label) for series in self]
        return self

    def _make_label(self, series, new_label):
        if len(self) > 1:
            new_label = f"{new_label} {series.label}"
        return replace(series, label=new_label)

    def _ipython_display_(self):
        self.to_plotly()._ipython_display_()

    def _generate_plotly_traces(self):
        for series in self._series_with_colors():
            yield from series.to_plotly()

    def _series_with_colors(self):
        colors_without_dark = (
            color for name, color in VASP_COLORS.items() if name != "dark"
        )
        colors = itertools.cycle(colors_without_dark)
        for series in self:
            yield _set_color_if_not_present(series, colors)

    def _make_plotly_figure(self):
        figure = self._figure_with_one_or_two_y_axes()
        self._set_xaxis_options(figure)
        self._set_yaxis_options(figure)
        figure.layout.title.text = self.title
        if not self.title:
            # plotly reserves space for a title at the top; without one use the same
            # margin as plotly's default on the left and bottom
            figure.layout.margin.t = 80
        if self.xsize:
            figure.layout.width = self.xsize
        figure.layout.height = self.ysize
        figure.layout.legend.itemsizing = "constant"
        return figure

    def _figure_with_one_or_two_y_axes(self):
        if self._subplot_on:
            max_row = max(series.subplot for series in self)
            figure = subplots.make_subplots(rows=max_row, cols=1)
            figure.update_layout(showlegend=False)
            return figure
        elif self._any_have_secondary_y_axis():
            return subplots.make_subplots(specs=[[{"secondary_y": True}]])
        else:
            return go.Figure()

    def _any_have_secondary_y_axis(self):
        return any(isinstance(series, Series) and series.y2 for series in self)

    def _set_legend(self, figure):
        default_colorbar_x = 1.02
        colorbar_spacing = 0.18
        subplot_colorbars = defaultdict(list)

        # Step 1: Group colorbars by subplot (based on axis mapping)
        for trace in figure.data:
            if hasattr(trace, "colorbar") and trace.colorbar:
                xaxis = getattr(trace, "xaxis", "x")
                yaxis = getattr(trace, "yaxis", "y")
                subplot_key = f"{xaxis}_{yaxis}"
                subplot_colorbars[subplot_key].append(trace)

        max_colorbar_x = 1.0  # Track global maximum x for legend placement

        # Step 2: Assign x-positions to colorbars, per subplot
        for colorbar_list in subplot_colorbars.values():
            for i, trace in enumerate(colorbar_list):
                cb = trace.colorbar
                # If user hasn't explicitly set `x`, place them with spacing
                if not hasattr(cb, "x") or cb.x is None:
                    cb.x = default_colorbar_x + i * colorbar_spacing
                max_colorbar_x = max(max_colorbar_x, cb.x)

        # Step 3: Place legend safely to the right of all colorbars, or clear of the
        # secondary y-axis title (which sits on the right) if there is one. The right
        # margin auto-expands to fit the shifted legend.
        if max_colorbar_x > 1.0:
            legend_x = max_colorbar_x + colorbar_spacing
            figure.update_layout(
                legend=dict(x=legend_x, y=1.0, xanchor="left", yanchor="top")
            )
            figure.update_layout(margin=dict(r=120))
        elif self._any_have_secondary_y_axis():
            # push the legend clear of the secondary y-axis title on the right and widen
            # the margin so the (potentially long) labels are not clipped
            figure.update_layout(
                legend=dict(x=1.13, y=1.0, xanchor="left", yanchor="top")
            )
            figure.update_layout(margin=dict(r=200))
        else:
            figure.update_layout(margin=dict(r=120))

    def _set_xaxis_options(self, figure):
        if self._subplot_on:
            # setting xlabels for subplots
            for row, xlabel in enumerate(np.atleast_1d(self.xlabel)):
                # row indices start @ 1 in plotly
                figure.update_xaxes(title_text=xlabel, row=row + 1, col=1)
        else:
            figure.layout.xaxis.title.text = self.xlabel
        if self.xticks:
            figure.layout.xaxis.tickmode = "array"
            figure.layout.xaxis.tickvals = tuple(self.xticks.keys())
            figure.layout.xaxis.ticktext = self._xtick_labels()
        if self.xrange:
            figure.layout.xaxis.range = self.xrange
        if self.xscale:
            figure.layout.xaxis.type = self.xscale
        if self._all_are_contour():
            figure.layout.xaxis.visible = False

    def _xtick_labels(self):
        # empty labels will be overwritten by plotly so we put a single space in them
        return tuple(
            convert.math_to_unicode(label) if label else " "
            for label in self.xticks.values()
        )

    def _set_yaxis_options(self, figure):
        if self._subplot_on:
            # setting ylabels for subplots
            for row, ylabel in enumerate(np.atleast_1d(self.ylabel)):
                figure.update_yaxes(title_text=ylabel, row=row + 1, col=1)
        else:
            figure.layout.yaxis.title.text = self.ylabel
            if self.yscale:
                figure.layout.yaxis.type = self.yscale
            if self.y2label:
                figure.layout.yaxis2.title.text = self.y2label
            if self.y2scale and self._any_have_secondary_y_axis():
                figure.layout.yaxis2.type = self.y2scale
        if self.yrange:
            figure.layout.yaxis.range = self.yrange
        if self._all_are_contour():
            figure.layout.yaxis.visible = False
        if self._any_are_contour():
            figure.layout.yaxis.scaleanchor = "x"

    def _all_are_contour(self):
        return all(isinstance(series, Contour) for series in self)

    def _any_are_contour(self):
        return any(isinstance(series, Contour) for series in self)

    def to_frame(self) -> "pd.DataFrame":
        """Convert graph to a pandas dataframe.

        Every series will have at least two columns, named after the series name
        with the suffix x and y. Additionally, if weights are provided, they will
        also be written out as another column. If a series does not have a name, a
        name will be generated based on a uuid. If several series share a name, a number
        is appended to the repeated ones, e.g. "charge.x" and "charge_2.x"; use
        :py:meth:`label` to choose the names yourself. Shorter series are padded with NaN.

        A contour plot has one row for every grid point and the columns x, y, and value.
        The positions x and y are the coordinates in the plane of the plot, in Å for a
        cut through the unit cell and in 1/Å for one through the reciprocal cell. The
        values are the data of the graph at these points, neither interpolated nor
        limited to the range of the colors. A quiver plot has the columns u and v in
        place of value for the components of the vector along x and y. All vectors are
        included with their original length, even if the plot shows fewer or rescaled
        arrows.

        The points along the second lattice vector of the plane follow each other, i.e.,
        for a grid of n1 times n2 points ``reshape(n1, n2)`` recovers the grid from a
        column. If the plot shows a supercell, n1 and n2 count the points in all of its
        cells.

        By default, the plot draws the data about half a grid spacing away from these
        positions, so that the colors fill the unit cell exactly. Set
        ``graph.series[0].traces_as_periodic = True`` to draw it at the positions of the
        dataframe, e.g., to combine it with other data.

        Returns
        -------
        -
            A pandas dataframe with columns for each series in the graph

        Examples
        --------
        Convert a graph with a single series to a dataframe:

        >>> import numpy as np
        >>> import py4vasp
        >>> from py4vasp.graph import Graph, Series
        >>> graph = py4vasp.plot(x=[1, 2, 3], y=[4, 5, 6], label="data")
        >>> df = graph.to_frame()
        >>> print(df)
           data.x  data.y
        0       1       4
        1       2       5
        2       3       6

        Convert a graph with multiple series to a dataframe:

        >>> graph = Graph(series=[
        ...     Series(x=[1, 2], y=[3, 4], label="series1"),
        ...     Series(x=[1, 2], y=[5, 6], label="series2")
        ... ])
        >>> df = graph.to_frame()
        >>> print(df)
           series1.x  series1.y  series2.x  series2.y
        0          1          3          1          5
        1          2          4          2          6

        Convert a graph with weighted series to a dataframe:

        >>> graph = Graph(series=Series(x=[1, 2], y=[3, 4], weight=[0.5, 0.8], label="weighted"))
        >>> df = graph.to_frame()
        >>> print(df)
           weighted.x  weighted.y  weighted.weight
        0           1           3              0.5
        1           2           4              0.8

        Convert a contour plot to a dataframe. Here, the plane is spanned by two lattice
        vectors of 4 Å and 3 Å with two and three grid points, respectively

        >>> from py4vasp.graph import Contour, Lattice
        >>> lattice = Lattice(vectors=np.array([[4.0, 0.0], [0.0, 3.0]]))
        >>> data = np.array([[1, 2, 3], [4, 5, 6]])
        >>> graph = Graph(Contour(data=data, lattice=lattice, label="density"))
        >>> print(graph.to_frame())
           density.x  density.y  density.value
        0        0.0        0.0              1
        1        0.0        1.0              2
        2        0.0        2.0              3
        3        2.0        0.0              4
        4        2.0        1.0              5
        5        2.0        2.0              6
        """
        df = pd.DataFrame()
        for series in np.atleast_1d(self.series):
            _df = self._create_and_populate_df(series)
            df = df.join(_number_repeated_label(_df, df.columns), how="outer")
        return df

    def to_csv(self, filename: str | Path) -> None:
        """Export graph data to a CSV file.

        This method saves all series data in the graph to a CSV file. Each series
        will have columns for x and y values, named after the series label. If weights
        are provided, they will also be included as additional columns. Contour plots
        are saved as one line for every grid point, see :py:meth:`to_frame`.

        Parameters
        ----------
        filename
            Path to the output CSV file. A relative path is relative to the current
            working directory and "~" is expanded to your home directory.

        Raises
        ------
        py4vasp.exception.FileAccessError
            If the directory the file should be written to does not exist.

        Examples
        --------
        The files below are written to a new temporary directory, which is printed so
        that you can look at them

        >>> import numpy as np
        >>> import py4vasp
        >>> from py4vasp.graph import Graph
        >>> import pathlib, tempfile
        >>> path = pathlib.Path(tempfile.mkdtemp())
        >>> print("The files are written to", path)
        The files are written to ...

        Export a simple graph to CSV:

        >>> x = np.array([1, 2, 3])
        >>> y = np.array([4, 5, 6])
        >>> graph = py4vasp.plot(x, y, "my data")
        >>> graph.to_csv(str(path / "output.csv"))
        >>> with open(path / "output.csv") as f:
        ...     print(f.read())
        my_data.x,my_data.y
        1,4
        2,5
        3,6

        Export a graph with multiple series:

        >>> x = np.array([1, 2, 3])
        >>> y1 = np.array([4, 5, 6])
        >>> y2 = np.array([7, 8, 9])
        >>> graph = py4vasp.plot(x, y1, "series 1") + py4vasp.plot(x, y2, "series 2")
        >>> graph.to_csv(path / "multi_series.csv")
        >>> with open(path / "multi_series.csv") as f:
        ...     print(f.read())
        series_1.x,series_1.y,series_2.x,series_2.y
        1,4,1,7
        2,5,2,8
        3,6,3,9

        Export a graph with weighted data:

        >>> from py4vasp.graph import Series
        >>> x = np.array([1, 2, 3])
        >>> y = np.array([4, 5, 6])
        >>> weight = np.array([0.1, 0.2, 0.3])
        >>> series = Series(x=x, y=y, weight=weight, label="weighted data")
        >>> graph = Graph(series=series)
        >>> graph.to_csv(path / "weighted_output.csv")
        >>> with open(path / "weighted_output.csv") as f:
        ...     print(f.read())
        weighted_data.x,weighted_data.y,weighted_data.weight
        1,4,0.1
        2,5,0.2
        3,6,0.3
        """
        path = resolve_output_path(filename, Path.cwd())
        df = self.to_frame()
        df.to_csv(path, index=False)

    def to_image(self, filename: str | Path, *, backend: str = "auto") -> None:
        """Save the graph as an image file.

        The format is deduced from the extension of the filename; the raster formats
        png, jpg (or jpeg) and webp and the vector formats svg and pdf are supported,
        in upper or lower case. The size of the image is the
        size of the figure, i.e., set :py:attr:`xsize` and :py:attr:`ysize` (in pixels)
        to change it. For a figure in print, prefer svg or pdf: a larger size enlarges
        the canvas but not the fonts, so it does not make a raster image sharper. This
        works for every graph, in particular for one combined from several calculations
        with the ``+`` operator.

        Parameters
        ----------
        filename
            Path to the output image. Unlike the ``to_image`` method of the
            quantities, a relative path is relative to the current working directory,
            because a graph does not know which calculation it came from. "~" is
            expanded to your home directory.
        backend
            How the image is drawn. "plotly" exports the figure of :py:meth:`to_plotly`,
            which needs the package kaleido and a web browser such as Chrome.
            "matplotlib" saves the figure of :py:meth:`to_matplotlib`, which needs no
            browser but looks a little different. "auto" tries plotly and, if it
            cannot export images, e.g. on a compute node without a browser, warns
            and uses matplotlib.

        Raises
        ------
        py4vasp.exception.IncorrectUsage
            If the filename has no extension or one that is not a supported format,
            e.g. eps, which the image export of plotly no longer provides, or if the
            backend is not one of "auto", "plotly", or "matplotlib".
        py4vasp.exception.FileAccessError
            If the directory the image should be saved to does not exist.
        py4vasp.exception.ModuleNotInstalled
            If the chosen backend cannot save images, e.g. "plotly" finds no web
            browser, or, for "auto", if plotly cannot export images and matplotlib is
            not installed. The message lists the ways to make the export work.
        py4vasp.exception.NotImplemented
            If matplotlib draws the image but cannot draw this graph, e.g. a spline
            through x values that are not numbers.

        Warns
        -----
        UserWarning
            If "auto" falls back to matplotlib; the warning says why plotly failed.
            It appears once: for the rest of the Python session, "auto" draws with
            matplotlib without trying plotly again.

        Examples
        --------
        The images below are saved to a new temporary directory, which is printed so
        that you can look at them

        >>> import py4vasp
        >>> import pathlib, tempfile
        >>> path = pathlib.Path(tempfile.mkdtemp())
        >>> print("The images are saved to", path)
        The images are saved to ...

        Save a simple graph as png:

        >>> graph = py4vasp.plot(x=[1, 2, 3], y=[4, 5, 6], label="my data")
        >>> graph.to_image(path / "graph.png")
        >>> (path / "graph.png").exists()
        True

        Save two graphs combined into one figure as a vector graphic:

        >>> first = py4vasp.plot(x=[1, 2, 3], y=[4, 5, 6], label="first")
        >>> second = py4vasp.plot(x=[1, 2, 3], y=[6, 5, 4], label="second")
        >>> (first + second).to_image(path / "combined.svg")
        >>> (path / "combined.svg").exists()
        True

        Draw the image with matplotlib, e.g. in a script on a compute node without a
        web browser, where the default would warn and fall back to matplotlib:

        >>> graph.to_image(path / "graph_matplotlib.png", backend="matplotlib")
        >>> (path / "graph_matplotlib.png").exists()
        True
        """
        check_image_format(filename)
        check_image_backend(backend)
        path = resolve_output_path(filename, Path.cwd())
        if backend == "plotly":
            self._write_image_with_plotly(path)
        elif backend == "matplotlib":
            _raise_error_if_matplotlib_is_missing()
            self.to_matplotlib().savefig(path)
        else:
            self._write_image_with_any_backend(path)

    def _write_image_with_plotly(self, path):
        reason = self._try_writing_with_plotly(path)
        if reason is not None:
            message = f"""\
Could not save the image with plotly because {reason}.
You can
  * pass backend="matplotlib" to draw the image with matplotlib instead;
  * {_HOW_TO_FIX_PLOTLY_EXPORT}"""
            raise exception.ModuleNotInstalled(message)

    def _write_image_with_any_backend(self, path):
        if _PlotlyExport.failure is None:
            reason = _reason_plotly_cannot_export() or self._try_writing_with_plotly(
                path
            )
            if reason is None:
                return
            if not import_.is_imported(mpl):
                raise exception.ModuleNotInstalled(_no_route_to_an_image(reason))
            figure = self._draw_matplotlib_instead_of_plotly(reason)
            _PlotlyExport.failure = reason
            message = f"""\
Could not save the image with plotly because {reason}.
py4vasp draws the image with matplotlib instead, so it may differ a little from the
plotly figure, and does so for the rest of this Python session without trying plotly
again. Pass backend="matplotlib" to skip trying plotly."""
            warnings.warn(message, UserWarning, stacklevel=_stacklevel_of_the_user())
        else:
            figure = self.to_matplotlib()
        figure.savefig(path)

    def _draw_matplotlib_instead_of_plotly(self, reason):
        try:
            return self.to_matplotlib()
        except exception.NotImplemented as error:
            message = f"""\
Could not save the image with plotly because {reason}.
py4vasp cannot draw it with matplotlib instead: {error}"""
            raise exception.NotImplemented(message) from error

    def _try_writing_with_plotly(self, path):
        try:
            self.to_plotly().write_image(path)
        except (RuntimeError, TimeoutError) as error:
            reason = _reason_of_failed_export(error)
            if reason is None:
                raise
            return reason

    def _create_and_populate_df(self, series):
        if isinstance(series, Contour):
            return self._create_df_of_contour(series)
        df = pd.DataFrame()
        df[self._name_column(series, "x", None)] = series.x
        for idx, series_y in enumerate(np.atleast_2d(series.y)):
            df[self._name_column(series, "y", idx)] = series_y
        if series.weight is not None:
            assert series.weight.ndim == series.y.ndim
            for idx, series_weight in enumerate(np.atleast_2d(series.weight)):
                df[self._name_column(series, "weight", idx)] = series_weight
        return df

    def _create_df_of_contour(self, contour):
        prefix = _column_prefix(contour.label) or f"contour_{uuid.uuid1()}"
        columns = contour._to_columns()
        return pd.DataFrame({f"{prefix}.{key}": columns[key] for key in columns})

    def _name_column(self, series, suffix, idx=None):
        if series.label:
            text_suffix = f"{_column_prefix(series.label)}.{suffix}"
        else:
            text_suffix = "series_" + str(uuid.uuid1())
        if series.y.ndim == 1 or idx is None:
            return text_suffix
        else:
            return f"{text_suffix}{idx}"

    @property
    def _subplot_on(self):
        has_subplot = lambda series: isinstance(series, Series) and series.subplot
        return any(has_subplot(series) for series in self)


def _number_repeated_label(df, existing_columns):
    # e.g. a contour and the quiver of the same quantity have the same label
    renamed = df
    for number in itertools.count(2):
        if existing_columns.intersection(renamed.columns).empty:
            return renamed
        prefix_and_key = (column.rpartition(".") for column in df.columns)
        renamed = df.set_axis(
            [f"{prefix}_{number}.{key}" for prefix, _, key in prefix_and_key], axis=1
        )


def _column_prefix(label):
    return label.replace(" ", "_") if label else ""


def _plotly_colorbar_locator(mappable, plot_height):
    vmin, vmax = mappable.get_clim()
    if isinstance(mappable.norm, mpl.colors.BoundaryNorm):
        # a contour plot of constant data shows only its value
        low, _, high = mappable.norm.boundaries
        return mpl.ticker.FixedLocator([0.5 * (low + high)])
    if isinstance(mappable, mpl.contour.ContourSet) and len(mappable.levels) > 3:
        # plotly labels every level, or every 2nd, 5th, 10th, ..., at most 8 of them
        size = mappable.levels[2] - mappable.levels[1]
        count = lambda step: np.floor(vmax / step) - np.ceil(vmin / step) + 1
        factors = (
            factor * 10**exponent
            for exponent in itertools.count()
            for factor in (1, 2, 5)
        )
        step = next(factor * size for factor in factors if count(factor * size) <= 8)
    else:
        # plotly asks for one tick per 24 pixels, at least 5 and at most 10 ticks
        number_ticks = np.clip(plot_height / 24, 4, 9) + 1
        step = _plotly_step((vmax - vmin) / number_ticks)
    return mpl.ticker.MultipleLocator(step)


# the prefixes plotly writes for powers of thousand, with B(illion) instead of G
_SI_PREFIXES = {-15: "f", -12: "p", -9: "n", -6: "μ", -3: "m", 3: "k", 6: "M", 9: "B"}
_SI_PREFIXES[12] = "T"


def _plotly_colorbar_formatter(vmin, vmax):
    # like plotly, write very small or large numbers with a prefix, e.g., 20μ or 3k
    largest = max(abs(vmin), abs(vmax))
    exponent = np.floor(np.log10(largest) + 0.01) if largest > 0 else 0
    if abs(exponent) <= 3:
        return _format_plotly_number
    exponent = 3 * round((exponent - 1) / 3)
    if exponent not in _SI_PREFIXES:
        return _format_plotly_number

    def format_with_prefix(value, _position=None):
        if value == 0:
            return "0"
        mantissa = _format_plotly_number(value / 10.0**exponent)
        return f"{mantissa}{_SI_PREFIXES[exponent]}"

    return format_with_prefix


def _set_plotly_number_format(axis):
    # dates and text bring their own formatter, keep it
    is_number = isinstance(axis.get_major_formatter(), mpl.ticker.ScalarFormatter)
    if axis.get_scale() == "linear" and is_number:
        axis.set_major_formatter(_format_plotly_number)
    elif axis.get_scale() == "log":
        # within a decade plotly labels the ticks 2, 3, ... instead of 2 x 10^0
        axis.set_minor_formatter(mpl.ticker.LogFormatter(labelOnlyBase=False))


def _add_matplotlib_colorbar(figure, all_axes, mappable, contour):
    # like the colorbar of plotly's ggplot2 template: 30 px wide, as high as the plot,
    # without an outline, and short ticks inside the bar
    # plotly keeps margins of 80 px, but at least a short colorbar remains
    plot_height = max((figure.get_figheight() * figure.dpi) - 160, 30)
    # the bands of a contour plot are as high as the values they span
    is_contour = isinstance(mappable, mpl.contour.ContourSet)
    spacing = "proportional" if is_contour else "uniform"
    options = {"aspect": plot_height / 30, "pad": 0.04, "spacing": spacing}
    colorbar = figure.colorbar(mappable, ax=all_axes, **options)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(direction="in", length=6 * _PX, color=(237 / 255,) * 3)
    colorbar.set_label(contour.colorbar_label or "")
    colorbar.locator = _plotly_colorbar_locator(mappable, plot_height)
    colorbar.formatter = _plotly_colorbar_formatter(*mappable.get_clim())


def _set_color_if_not_present(series, color_iterator):
    if isinstance(series, Contour):
        return series
    if not series.color:
        series = replace(series, color=next(color_iterator))
    return series


Graph._fields = tuple(field.name for field in fields(Graph))


def _merge_fields(left_graph, right_graph):
    return {
        field.name: _merge_field(left_graph, right_graph, field.name)
        for field in fields(Graph)
        if field.name != "series"
    }


def _merge_field(left_graph, right_graph, field_name):
    left_field = getattr(left_graph, field_name)
    right_field = getattr(right_graph, field_name)
    # two calculations of the same quantity agree to the last digits at best, so a
    # field that holds numbers -- the axis ticks and ranges -- is compared numerically
    return merge.merge_field_or_raise(
        left_field, right_field, field_name, "graphs", equal=merge.values_close
    )


def expand_home(filename):
    'Return filename as path with a leading "~" or "~user" expanded.'
    try:
        return Path(filename).expanduser()
    except RuntimeError:
        message = f"""\
Cannot write to "{filename}" because its home directory is unknown. Please check the
user name after "~" or pass the full path instead."""
        raise exception.FileAccessError(message)


def resolve_output_path(filename, directory):
    """Return the path a file is written to; a relative filename is relative to
    directory and "~" is expanded to the home directory."""
    path = expand_home(filename)
    if not path.is_absolute():
        path = Path(directory) / path
    if not path.parent.is_dir():
        message = f"""\
Cannot write to "{path}" because the directory "{path.parent}" does not exist. Please
create the directory first or choose a different filename."""
        raise exception.FileAccessError(message)
    return path


IMAGE_BACKENDS = ("auto", "plotly", "matplotlib")


def _raise_error_if_matplotlib_is_missing():
    if import_.is_imported(mpl):
        return
    message = """\
Saving an image with backend="matplotlib" requires the package matplotlib. Please
install it, e.g., with `pip install matplotlib` or `pip install py4vasp-core[plot]`."""
    raise exception.ModuleNotInstalled(message)


_HOW_TO_FIX_PLOTLY_EXPORT = """\
make the image export of plotly work: it needs the packages plotly and kaleido
    and a web browser such as Chrome. `plotly_get_chrome` downloads one; set the
    environment variable BROWSER_PATH to use a browser you installed yourself, e.g.,
    chrome-headless-shell. On Linux, the browser needs system libraries such as
    libgbm.so.1."""


def _no_route_to_an_image(reason):
    return f"""\
Could not save the image with plotly because {reason}.
py4vasp would draw the image with matplotlib instead, but matplotlib is not installed.
You can
  * install matplotlib, e.g., with `pip install matplotlib` or
    `pip install py4vasp-core[plot]`;
  * save the data with to_csv or to_frame and plot it with another program;
  * {_HOW_TO_FIX_PLOTLY_EXPORT}"""


def _browser_path():
    browser_path = os.environ.get("BROWSER_PATH")
    return f" (BROWSER_PATH={browser_path})" if browser_path else ""


def _stacklevel_of_the_user():
    "Count the frames up to the first one outside of py4vasp, i.e., the user's code."
    py4vasp_directory = str(Path(__file__).parents[2]) + os.sep
    frame = sys._getframe(1)
    stacklevel = 1
    while frame is not None and frame.f_code.co_filename.startswith(py4vasp_directory):
        frame = frame.f_back
        stacklevel += 1
    return stacklevel


class _PlotlyExport:
    # the reason plotly could not export an image in this Python session, if it failed
    failure = None


def _reason_plotly_cannot_export():
    if not import_.is_imported(go):
        return "the package plotly is not installed"
    return None


def _reason_of_failed_export(error):
    "Explain why plotly failed to export an image or return None for other errors."
    error_types = {type_.__name__ for type_ in type(error).__mro__}
    browser = _browser_path()
    if "BrowserFailedError" in error_types:
        return (
            f"the web browser it uses{browser} failed to start; on a cluster the "
            "browser often lacks a system library such as libgbm.so.1"
        )
    if "BrowserClosedError" in error_types:
        return f"the web browser it uses{browser} closed while exporting the image"
    if isinstance(error, TimeoutError):
        return "the image export through its web browser timed out"
    if "Google Chrome" in str(error) or "ChromeNotFoundError" in error_types:
        return (
            "it needs a web browser such as Chrome to export images and found "
            f"none{browser}"
        )
    if "Kaleido package" in str(error):
        return "the package kaleido it needs to export images is not installed"
    return None


def check_image_backend(backend):
    "Raise an error unless backend is one of the ways to draw an image."
    if backend in IMAGE_BACKENDS:
        return
    message = f"""Cannot save the image with the backend "{backend}". Please choose one of
{", ".join(f'"{name}"' for name in IMAGE_BACKENDS)}."""
    raise exception.IncorrectUsage(message)


def check_image_format(filename):
    "Raise an error unless the extension of filename is a format plotly can export."
    if Path(filename).suffix.lower() in IMAGE_FORMATS:
        return
    message = f"""\
Cannot save the image "{filename}". The format of the image is deduced from the
extension of the filename, so please end it with one of the supported extensions
{", ".join(IMAGE_FORMATS)}."""
    raise exception.IncorrectUsage(message)
