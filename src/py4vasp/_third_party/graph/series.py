# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import colorsys
import re
from dataclasses import dataclass, fields
from typing import Generator, Optional, Tuple, Union

import numpy as np

from py4vasp import exception
from py4vasp._third_party.graph import trace
from py4vasp._util import import_

go = import_.optional("plotly.graph_objects")
mcolors = import_.optional("matplotlib.colors")

# Map py4vasp's friendly marker names onto plotly symbols so that the plotly vocabulary
# does not leak into the public interface. Unknown names are passed through unchanged.
_SYMBOL_ALIASES = {
    "o": "circle",
    "*": "star",
    "s": "square",
    "^": "triangle-up",
    "v": "triangle-down",
    "x": "x",
    "d": "diamond",
    "+": "cross",
}

# The same symbols in matplotlib; keys are the plotly names after applying the aliases.
_MATPLOTLIB_MARKERS = {
    "circle": "o",
    "star": "*",
    "square": "s",
    "triangle-up": "^",
    "triangle-down": "v",
    "x": "X",
    "diamond": "D",
    "cross": "P",
    "hexagon": "h",
    "pentagon": "p",
    "triangle-left": "<",
    "triangle-right": ">",
}
# plotly draws these symbols larger or smaller than the nominal size of the marker;
# measured by comparing images of both backends
_MATPLOTLIB_MARKER_SCALE = {"diamond": 0.93, "star": 1.4, "x": 1.16, "cross": 1.2}
# plotly measures sizes in pixels, matplotlib in points (1/72 inch) of a 100 dpi figure
_PIXEL_TO_POINT = 72 / 100
_PLOTLY_DEFAULT_MARKER_SIZE = 6
# plotly.js draws lines with fewer points than this with markers
_PLOTLY_LINES_ONLY = 20
# plotly draws the area of a fatband half transparent
_AREA_OPACITY = 0.5
# plotly draws markers scaled by weight (bubbles) slightly transparent
_BUBBLE_OPACITY = 0.7
# the sequential color scale of plotly's ggplot2 template used for weight_mode="color"
_SEQUENTIAL_COLORS = ((20, 44, 66), (90, 179, 244))

# Map py4vasp's interpolation names onto plotly line shapes for the same reason.
_LINE_SHAPES = {"linear": "linear", "spline": "spline"}


@dataclass
class Marker:
    """Style of the markers drawn for a series.

    Parameters
    ----------
    symbol : str
        Which marker to draw. Use one of the friendly names "o" (circle), "*" (star),
        "s" (square), "^" (triangle-up), "v" (triangle-down), "x" (cross), "d" (diamond),
        or "+" (plus).
    size : Optional[float]
        The size of the marker. If not set, a default size is used.
    """

    symbol: str
    size: Optional[float] = None


@dataclass(slots=True)
class Series(trace.Trace):
    """Represents a single series in a graph.

    A Series object encapsulates x-y data for plotting, with support for multiple plot
    types (lines, areas, scatter points) and customization options.

    Examples
    --------
    Create a simple line plot:

    >>> import numpy as np
    >>> import py4vasp
    >>> from py4vasp.graph import Series
    >>> x = np.linspace(0, 10, 100)
    >>> y = np.sin(x)
    >>> series = Series(x=x, y=y, label="Sine wave")
    >>> py4vasp.graph.Graph(series).show()

    Create scatter plot with custom color and marker:

    >>> series = Series(x=[1, 2, 3], y=[4, 5, 6], label="Data", color="blue",
    ...     marker="circle")
    >>> py4vasp.graph.Graph(series).show()

    Add weighted points (size based on weight):

    >>> series = Series(x=[1, 2, 3], y=[4, 5, 6], weight=[10, 20, 30],
    ...     weight_mode="size")
    >>> py4vasp.graph.Graph(series).show()

    Add hover annotations:

    >>> series = Series(x=[1, 2, 3], y=[4, 5, 6], annotations={
    ...     "Temperature": [20, 25, 30], "Unit": "°C"})
    >>> py4vasp.graph.Graph(series).show()

    Plot multiple lines (2D y data):

    >>> y_multi = np.array([[1, 2, 3], [4, 5, 6]])
    >>> series = Series(x=[0, 1, 2], y=y_multi, label="Multi-line")
    >>> py4vasp.graph.Graph(series).show()

    Draw a smooth curve through the data points instead of straight segments:

    >>> series = Series(x=[0, 1, 2, 3], y=[0, 1, 0, 1], label="Smooth")
    >>> series.interpolation = "spline"
    >>> py4vasp.graph.Graph(series).show()

    Create area plot with uncertainty:

    >>> series = Series(x=[1, 2, 3], y=[10, 20, 15], weight=[2, 3, 2.5],
    ...     color="rgba(255,0,0,0.3)")
    >>> py4vasp.graph.Graph(series).show()
    """

    x: np.ndarray
    """The x coordinates of the series. Every series keeps its own copy of x, y and
    weight, so you can change them in place, e.g. ``series.x -= shift``, without
    affecting the other series of a graph or the data you created the series from."""
    y: np.ndarray
    """The y coordinates of the series. If the data is 2-dimensional, multiple lines are
    generated with a common entry in the legend."""
    label: Optional[str] = None
    """A label for the series used in the legend."""
    weight: Optional[np.ndarray] = None
    """Optional weights that modify the plot according to weight_mode. Can be used to
    show uncertainty bands, scale marker sizes, or color-code points."""
    weight_mode: str = "size"
    """Controls how weights affect the visualization:
    - 'size': Adjusts the size of markers based on weight values
    - 'color': Adjusts the color of markers based on weight values (uses coloraxis)
    """
    annotations: Optional[dict] = None
    """Optional metadata dictionary for hover text. Keys are labels and values are either
    scalars (same for all points) or arrays matching the length of x coordinates.
    Displayed on hover as key-value pairs."""
    y2: bool = False
    """If True, plot this series on a secondary y-axis (right side)."""
    subplot: Optional[int] = None
    """Subplot index for this series. If specified, the series is plotted in a separate
    subplot rather than overlaid with others."""
    color: Optional[str] = None
    """The color used for this series. Accepts any valid CSS color string, including
    rgba() for transparency in area plots."""
    marker: Optional[Union[str, Marker]] = None
    """Marker style for scatter plots. If None, displays as a line plot. May be a
    :class:`Marker` or, as a shorthand, a symbol string (see :class:`Marker`)."""
    show_legend: bool = True
    """If False, this series is not given its own entry in the legend. Useful to let
    several series share a single legend entry."""
    interpolation: str = "linear"
    """How the line is drawn between consecutive data points:
    - 'linear': straight segments, i.e., exactly the data (default)
    - 'spline': a smooth curve through all data points

    This only changes how the series looks. Exported data (to_frame, to_csv) is the
    original data either way. A series with a marker has no line, so it requires
    'linear'. Note that a spline may overshoot near sharp features,
    e.g., a density of states can dip slightly below zero at a band edge."""

    def __post_init__(self):
        # copy the data, so that changing one series in place leaves the others alone
        self.x = np.array(self.x)
        self.y = np.array(self.y)
        if len(self.x) != self.y.shape[-1]:
            message = "The length of the two plotted components is inconsistent."
            raise exception.IncorrectUsage(message)
        if self.weight is not None:
            self.weight = np.array(self.weight)
            if len(self.x) != self.weight.shape[-1]:
                message = "The length of weight and plot is inconsistent."
                raise exception.IncorrectUsage(message)
        self._raise_error_if_annotations_length_incorrect()

    def _raise_error_if_annotations_length_incorrect(self):
        if self.annotations is None:
            return
        for key, value in self.annotations.items():
            if np.ndim(value) == 0:
                continue
            if len(value) != len(self.x):
                message = f"The length of annotation '{key}' must be 1 or match the length of x."
                raise exception.IncorrectUsage(message)

    def __eq__(self, other):
        if not isinstance(other, Series):
            return NotImplemented
        return all(
            np.array_equal(getattr(self, field.name), getattr(other, field.name))
            for field in fields(self)
        )

    def to_plotly(self) -> Generator[Tuple["go.Scatter", dict], None, None]:
        """
        Convert the series data to Plotly trace format.

        This method generates Plotly trace objects from the series data, yielding each
        trace along with its subplot configuration. The first trace is marked specially
        to handle legend display correctly.

        Yields
        ------
        tuple
            A tuple containing:

            - trace (plotly.graph_objs trace object): The Plotly trace object created
              from the series data.
            - config (dict): A dictionary with subplot configuration, containing the row
              number.

        Notes
        -----
        The y-data is converted to at least a 2D array to ensure consistent handling
        of both single and multiple series. Only the first trace is marked as such
        to control legend behavior in Plotly.

        Examples
        --------
        >>> from py4vasp.graph import Series
        >>> series = Series(x=[1, 2, 3], y=[4, 5, 6], subplot=1)
        >>> for trace, config in series.to_plotly():
        ...     print(f"Trace type: {type(trace).__name__}, Row: {config['row']}")
        Trace type: Scatter, Row: 1

        >>> series = Series(x=[1, 2, 3], y=[[4, 5, 6], [7, 8, 9]], subplot=2)
        >>> traces = list(series.to_plotly())
        >>> len(traces)
        2
        >>> traces[0][1]['row']
        2
        """
        first_trace = True
        for item in enumerate(np.atleast_2d(np.array(self.y))):
            yield self._make_trace(*item, first_trace), {"row": self.subplot}
            first_trace = False

    def _make_trace(self, index, y, first_trace):
        self._raise_error_if_markers_are_interpolated()
        weight = self._get_weight(index)
        if self._is_line():
            specific_options = self._options_line(y)
        elif self._is_area():
            specific_options = self._options_area(y, weight)
        elif self.weight_mode == "size":
            specific_options = self._options_scaled_points(y, weight)
        else:
            specific_options = self._options_colored_points(y, weight)
        return go.Scatter(**self._common_options(first_trace), **specific_options)

    def _raise_error_if_markers_are_interpolated(self):
        if self.marker is None or self._line_shape() == "linear":
            return
        message = f"A series with a marker draws no line, so the interpolation '{self.interpolation}' cannot be applied. Please remove the marker or set the interpolation to 'linear'."
        raise exception.IncorrectUsage(message)

    def _get_weight(self, index):
        if self.weight is None:
            return None
        elif self.weight.ndim == 1:
            return self.weight
        else:
            return self.weight[index]

    def _is_line(self):
        return (self.weight is None) and (self.marker is None)

    def _is_area(self):
        return (self.weight is not None) and (self.marker is None)

    def _marker_symbol_and_size(self):
        marker = (
            Marker(symbol=self.marker) if isinstance(self.marker, str) else self.marker
        )
        symbol = _SYMBOL_ALIASES.get(marker.symbol, marker.symbol)
        return symbol, marker.size

    def _options_line(self, y):
        return {
            "x": self.x,
            "y": y,
            "line": {"color": self.color, "shape": self._line_shape()},
        }

    def _options_area(self, y, weight):
        x = self.x
        upper = y + weight
        lower = y - weight
        line_shape = self._line_shape()
        if line_shape == "spline":
            # The band is a single outline, so the spline would also round the edge at
            # the last data point. Repeating the points there keeps that edge straight.
            x, lower, upper = (np.append(edge, edge[-1:]) for edge in (x, lower, upper))
        return {
            "x": np.concatenate((x, x[::-1])),
            "y": np.concatenate((lower, upper[::-1])),
            "mode": "none",
            "line": {"shape": line_shape},
            "fill": "toself",
            "fillcolor": self.color,
            "opacity": 0.5,
        }

    def _line_shape(self):
        if self.interpolation not in _LINE_SHAPES:
            allowed = ", ".join(f"'{name}'" for name in _LINE_SHAPES)
            message = f"The interpolation '{self.interpolation}' is not supported. Please use one of {allowed}."
            raise exception.IncorrectUsage(message)
        return _LINE_SHAPES[self.interpolation]

    def _options_scaled_points(self, y, weight):
        symbol, size = self._marker_symbol_and_size()
        marker = {"symbol": symbol, "color": self.color}
        if weight is not None:
            marker.update(size=weight, sizemode="area")
        elif size is not None:
            marker["size"] = size
        return {"x": self.x, "y": y, "mode": "markers", "marker": marker}

    def _options_colored_points(self, y, weight):
        symbol, _ = self._marker_symbol_and_size()
        return {
            "x": self.x,
            "y": y,
            "mode": "markers",
            "marker": {"symbol": symbol, "color": weight, "coloraxis": "coloraxis"},
        }

    def _common_options(self, first_trace):
        return {
            "name": self.label,
            "text": self._convert_annotations(),
            "legendgroup": self.label,
            "showlegend": first_trace and self.show_legend,
            "yaxis": "y2" if self.y2 else "y",
        }

    def _convert_annotations(self):
        if self.annotations is None:
            return None
        return [self._convert_annotation(index_) for index_ in range(len(self.x))]

    def _convert_annotation(self, index_):
        return "<br>".join(
            f"{key}: {self._get_element(value, index_)}"
            for key, value in self.annotations.items()
        )

    def _get_element(self, array_or_scalar, index_):
        if np.ndim(array_or_scalar) == 0:
            return array_or_scalar
        return array_or_scalar[index_]

    def _generate_shapes(self):
        return ()

    def _draw_matplotlib(self, axes):
        # the counterpart of to_plotly used by Graph.to_matplotlib
        self._raise_error_if_markers_are_interpolated()
        for index, y in enumerate(np.atleast_2d(self.y)):
            label = self._matplotlib_label(first_trace=index == 0)
            weight = self._get_weight(index)
            if self._is_line():
                self._draw_matplotlib_line(axes, y, label)
            elif self._is_area():
                self._draw_matplotlib_area(axes, y, weight, label)
            elif self.weight_mode == "size":
                self._draw_matplotlib_scaled_points(axes, y, weight, label)
            else:
                self._draw_matplotlib_colored_points(axes, y, weight, label)

    def _draw_matplotlib_line(self, axes, y, label):
        style = self._matplotlib_line_style()
        x, y, data_points = self._interpolate_matplotlib(axes, self.x, y)
        if "marker" in style:
            style["markevery"] = data_points
        axes.plot(x, y, color=_matplotlib_color(self.color), label=label, **style)

    def _draw_matplotlib_area(self, axes, y, weight, label):
        red, green, blue, alpha = mcolors.to_rgba(_matplotlib_color(self.color))
        color = (red, green, blue, alpha * _AREA_OPACITY)
        lower = y - weight
        upper = y + weight
        if self._line_shape() == "linear":
            axes.fill_between(
                self.x, lower, upper, color=color, linewidth=0, label=label
            )
            return
        # Same outline as for plotly: the points at the last data point are repeated so
        # that the spline keeps the edge there straight.
        x, lower, upper = (
            np.append(edge, edge[-1:]) for edge in (self.x, lower, upper)
        )
        outline_x = np.concatenate((x, x[::-1]))
        outline_y = np.concatenate((lower, upper[::-1]))
        outline_x, outline_y, _ = self._interpolate_matplotlib(
            axes, outline_x, outline_y
        )
        axes.fill(outline_x, outline_y, color=color, linewidth=0, label=label)

    def _interpolate_matplotlib(self, axes, x, y):
        # returns the drawn curve and the indices of the data points on it
        if self._line_shape() == "linear":
            return x, y, None
        if not np.issubdtype(np.asarray(x).dtype, np.number):
            message = f"The interpolation '{self.interpolation}' requires numerical x values to be drawn with matplotlib. Please convert x to numbers or use to_plotly."
            raise exception.NotImplemented(message)
        # plotly computes the spline in pixels, i.e., after the scale of the axes (e.g.
        # a logarithm) and in proportion to the size of the axes
        transforms = (axes.xaxis.get_transform(), axes.yaxis.get_transform())
        points = np.array(
            [
                transform.transform(np.asarray(values, dtype=float))
                for transform, values in zip(transforms, (x, y))
            ]
        ).T
        runs = _finite_runs(points)
        if not runs:
            return x, y, None
        span = _span(*np.concatenate([points[run] for run in runs]).T)
        scale = np.array((axes.bbox.width, axes.bbox.height)) / span
        curve, data_points = _plotly_spline_with_gaps(points, runs, scale)
        x, y = (
            transform.inverted().transform(values)
            for transform, values in zip(transforms, curve.T)
        )
        return x, y, data_points

    def _draw_matplotlib_scaled_points(self, axes, y, weight, label):
        if weight is None:
            self._draw_matplotlib_line(axes, y, label)
            return
        # plotly scales the area of the marker: its diameter is sqrt(2 weight) pixels
        marker, diameter = self._matplotlib_marker(size=np.sqrt(2 * weight))
        size = diameter**2
        color = _matplotlib_color(self.color)
        axes.scatter(
            self.x,
            y,
            s=size,
            marker=marker,
            color=color,
            alpha=_BUBBLE_OPACITY,
            linewidths=0,
            label=label,
        )

    def _draw_matplotlib_colored_points(self, axes, y, weight, label):
        if weight is None:
            # nothing to color, so draw the markers in the color of the series
            self._draw_matplotlib_line(axes, y, label)
            return
        # like plotly, use the default size, because the color shows the weight
        marker, diameter = self._matplotlib_marker(size=_PLOTLY_DEFAULT_MARKER_SIZE)
        size = diameter**2
        colormap = mcolors.LinearSegmentedColormap.from_list(
            "sequential", [np.array(color) / 255 for color in _SEQUENTIAL_COLORS]
        )
        axes.scatter(
            self.x,
            y,
            s=size,
            marker=marker,
            c=weight,
            cmap=colormap,
            linewidths=0,
            label=label,
        )

    def _matplotlib_line_style(self):
        if self.marker is not None:
            marker, size = self._matplotlib_marker()
            return {"linestyle": "none", "marker": marker, "markersize": size}
        if self._shows_markers():
            return {
                "marker": "o",
                "markersize": _PLOTLY_DEFAULT_MARKER_SIZE * _PIXEL_TO_POINT,
            }
        return {}

    def _shows_markers(self):
        if self.marker is not None:
            return True
        # plotly.js adds markers to a line with few points, e.g., a single point
        return self._is_line() and len(self.x) < _PLOTLY_LINES_ONLY

    def _matplotlib_marker(self, size=None):
        # returns the matplotlib marker and its diameter in points; the size is given
        # in pixels and defaults to the one of the marker
        symbol, nominal_size = self._marker_symbol_and_size()
        if size is None:
            size = nominal_size or _PLOTLY_DEFAULT_MARKER_SIZE
        if symbol not in _MATPLOTLIB_MARKERS:
            known = ", ".join(f"'{name}'" for name in _SYMBOL_ALIASES)
            message = f"The marker '{symbol}' cannot be drawn with matplotlib. Please use one of {known} or use to_plotly."
            raise exception.NotImplemented(message)
        scale = _PIXEL_TO_POINT * _MATPLOTLIB_MARKER_SCALE.get(symbol, 1)
        return _MATPLOTLIB_MARKERS[symbol], size * scale

    def _matplotlib_label(self, first_trace):
        # matplotlib leaves labels starting with an underscore out of the legend
        if first_trace and self.show_legend and self.label:
            return self.label
        return "_nolegend_"


# the number of points drawn between two data points of a spline
_SPLINE_SAMPLES = 16
# plotly uses a centripetal Catmull-Rom spline with a smoothing of 1
_CATMULL_ROM_EXPONENT = 0.5


def _finite_runs(points):
    # indices of the consecutive points without a missing value
    finite = np.isfinite(points).all(axis=1)
    edges = np.diff(np.concatenate(([0], finite.astype(int), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [np.arange(start, end) for start, end in zip(starts, ends)]


def _plotly_spline_with_gaps(points, runs, scale):
    # like plotly, a missing value interrupts the curve and each part is smooth
    pieces = []
    data_points = []
    offset = 0
    gap = np.full((1, 2), np.nan)
    for run in runs:
        piece = _plotly_spline(points[run] * scale) / scale
        step = _SPLINE_SAMPLES if len(run) >= 3 else 1
        data_points.extend(offset + step * np.arange(len(run)))
        pieces += [piece, gap]
        offset += len(piece) + 1
    return np.concatenate(pieces[:-1]), data_points


def _span(x, y):
    span = np.array((np.ptp(x), np.ptp(y)))
    return np.where(span > 0, span, 1)


def _plotly_spline(points):
    """Sample the spline that plotly draws through the points (in pixels).

    This follows smoothopen of plotly.js: quadratic Bézier curves to the first and from
    the last interior point and cubic ones in between, with control points from the
    tangents at the interior points."""
    if len(points) < 3:
        return points
    tangents = [
        _plotly_tangent(*points[index - 1 : index + 2])
        for index in range(1, len(points) - 1)
    ]
    segments = [(points[0], tangents[0][0], points[1])]
    for index in range(2, len(points) - 1):
        control = (tangents[index - 2][1], tangents[index - 1][0])
        segments.append((points[index - 1], *control, points[index]))
    segments.append((points[-2], tangents[-1][1], points[-1]))
    curve = [points[:1]]
    for segment in segments:
        curve.append(_sample_bezier(segment)[1:])
    return np.concatenate(curve)


def _plotly_tangent(previous, current, next_):
    before = previous - current
    after = next_ - current
    length_before = np.linalg.norm(before) ** _CATMULL_ROM_EXPONENT
    length_after = np.linalg.norm(after) ** _CATMULL_ROM_EXPONENT
    numerator = length_after**2 * before - length_before**2 * after
    denominator_before = 3 * length_after * (length_before + length_after)
    denominator_after = 3 * length_before * (length_before + length_after)
    shift_before = numerator / denominator_before if denominator_before else 0
    shift_after = numerator / denominator_after if denominator_after else 0
    return current + shift_before, current - shift_after


def _sample_bezier(control_points):
    t = np.linspace(0, 1, _SPLINE_SAMPLES + 1)[:, np.newaxis]
    degree = len(control_points) - 1
    binomial = {2: (1, 2, 1), 3: (1, 3, 3, 1)}[degree]
    return sum(
        coefficient * (1 - t) ** (degree - index) * t**index * point
        for index, (coefficient, point) in enumerate(zip(binomial, control_points))
    )


_CSS_RGB = re.compile(r"rgba?\(([^)]*)\)")
_CSS_HSL = re.compile(r"hsla?\(([^)]*)\)")


def _matplotlib_color(color):
    """Translate a plotly (CSS) color into one matplotlib understands. Names and hex
    codes are shared, only the functional notations rgb(...) and hsl(...) differ."""
    if color is None:
        return None
    color_without_spaces = color.replace(" ", "")
    if match := _CSS_RGB.fullmatch(color_without_spaces):
        red, green, blue, *alpha = (float(value) for value in match.group(1).split(","))
        return (red / 255, green / 255, blue / 255, *alpha)
    if match := _CSS_HSL.fullmatch(color_without_spaces):
        hue, saturation, lightness, *alpha = match.group(1).split(",")
        rgb = colorsys.hls_to_rgb(
            float(hue) / 360,
            float(lightness.rstrip("%")) / 100,
            float(saturation.rstrip("%")) / 100,
        )
        return (*rgb, *(float(value) for value in alpha))
    return color


Series._fields = tuple(field.name for field in fields(Series))


def _format_plotly_number(value, _position=None):
    # like plotly, no trailing zeros and a proper minus sign
    if value == 0:
        return "0"
    return f"{value:g}".replace("-", "\N{MINUS SIGN}")
