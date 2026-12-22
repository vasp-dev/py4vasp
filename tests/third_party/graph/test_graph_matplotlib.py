# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import numpy as np
import pytest

from py4vasp import _config, exception
from py4vasp._third_party.graph import Contour, Graph, Marker, Series
from py4vasp._util import slicing

mpl = pytest.importorskip("matplotlib")
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


def legend_labels(figure):
    return [text.get_text() for legend in figure.legends for text in legend.texts]


def test_returns_matplotlib_figure(parabola):
    figure = Graph(parabola).to_matplotlib()
    assert isinstance(figure, Figure)
    assert len(figure.axes) == 1


def test_simple_line(parabola, Assert):
    figure = Graph(parabola).to_matplotlib()
    (line,) = figure.axes[0].lines
    x, y = line.get_data()
    Assert.allclose(x, parabola.x)
    Assert.allclose(y, parabola.y)
    assert line.get_label() == parabola.label
    first_color = _config.VASP_COLORS["purple"]
    assert mcolors.same_color(line.get_color(), first_color)


def test_colors_cycle_like_plotly(parabola, two_lines):
    figure = Graph((parabola, two_lines)).to_matplotlib()
    colors = [line.get_color() for line in figure.axes[0].lines]
    assert mcolors.same_color(colors[0], _config.VASP_COLORS["purple"])
    assert mcolors.same_color(colors[1], _config.VASP_COLORS["cyan"])
    assert mcolors.same_color(colors[2], _config.VASP_COLORS["cyan"])


@pytest.mark.parametrize(
    "color, expected",
    [
        ("red", (1, 0, 0, 1)),
        ("#3E70EA", mcolors.to_rgba("#3E70EA")),
        ("rgb(255, 0, 0)", (1, 0, 0, 1)),
        ("rgba(0,0,255,0.3)", (0, 0, 1, 0.3)),
    ],
)
def test_custom_color(parabola, color, expected, Assert):
    parabola.color = color
    figure = Graph(parabola).to_matplotlib()
    (line,) = figure.axes[0].lines
    Assert.allclose(mcolors.to_rgba(line.get_color(), line.get_alpha()), expected)


def test_multiple_lines_share_one_legend_entry(two_lines, parabola):
    figure = Graph((two_lines, parabola)).to_matplotlib()
    lines = figure.axes[0].lines
    assert len(lines) == 3
    assert legend_labels(figure) == [two_lines.label, parabola.label]


def test_single_series_has_legend(parabola):
    # py4vasp asks plotly to show the legend entry, even for a single series
    figure = Graph(parabola).to_matplotlib()
    assert legend_labels(figure) == [parabola.label]


def test_no_legend_without_labels(parabola):
    parabola.label = None
    figure = Graph(parabola).to_matplotlib()
    assert figure.legends == []


def test_hide_legend_entry(parabola, two_lines):
    two_lines.show_legend = False
    figure = Graph((parabola, two_lines)).to_matplotlib()
    assert legend_labels(figure) == [parabola.label]


def test_series_without_label_is_not_in_legend(parabola, two_lines):
    parabola.label = None
    third = Series(x=[0, 1], y=[1, 0], label="third")
    figure = Graph((parabola, two_lines, third)).to_matplotlib()
    assert legend_labels(figure) == [two_lines.label, third.label]


def test_graph_fields(parabola):
    graph = Graph(
        parabola,
        xlabel="x label",
        ylabel="y label",
        title="the title",
        xrange=(0.5, 1.5),
        yrange=(-1, 3),
    )
    axes = graph.to_matplotlib().axes[0]
    assert axes.get_xlabel() == "x label"
    assert axes.get_ylabel() == "y label"
    assert axes.get_title() == "the title"
    assert axes.get_xlim() == (0.5, 1.5)
    assert axes.get_ylim() == (-1, 3)


def test_default_scale_is_linear(parabola):
    axes = Graph(parabola).to_matplotlib().axes[0]
    assert axes.get_xscale() == "linear"
    assert axes.get_yscale() == "linear"


def test_log_scale(parabola):
    parabola.x = parabola.x + 1
    parabola.y = parabola.y + 1
    axes = Graph(parabola, xscale="log", yscale="log").to_matplotlib().axes[0]
    assert axes.get_xscale() == "log"
    assert axes.get_yscale() == "log"


@pytest.mark.parametrize("xsize, ysize", [(720, 540), (1200, 400)])
def test_size_in_pixels(parabola, xsize, ysize, Assert):
    figure = Graph(parabola, xsize=xsize, ysize=ysize).to_matplotlib()
    Assert.allclose(figure.get_size_inches() * figure.dpi, (xsize, ysize))


def test_does_not_use_pyplot(parabola):
    # a figure outside of pyplot needs no display and is not kept alive by pyplot
    plt = pytest.importorskip("matplotlib.pyplot")
    before = plt.get_fignums()
    Graph(parabola).to_matplotlib()
    assert plt.get_fignums() == before


def test_custom_xticks(parabola):
    xticks = {0.1: "X", 0.3: "Y", 0.4: "", 0.8: "Z"}
    axes = Graph(parabola, xticks=xticks).to_matplotlib().axes[0]
    assert tuple(axes.get_xticks()) == tuple(xticks)
    assert [label.get_text() for label in axes.get_xticklabels()] == list(
        xticks.values()
    )


def test_latex_xticks_are_kept(parabola):
    # matplotlib renders "$...$" itself, so unlike plotly they need no conversion
    xticks = {0.0: r"$\Gamma$", 0.5: "X", 1.0: r"M|$\Gamma$"}
    axes = Graph(parabola, xticks=xticks).to_matplotlib().axes[0]
    labels = [label.get_text() for label in axes.get_xticklabels()]
    assert labels == list(xticks.values())


def test_marker_draws_no_line(sine):
    (line,) = Graph(sine).to_matplotlib().axes[0].lines
    assert line.get_linestyle() == "None"
    assert line.get_marker() == "o"
    # plotly draws markers 6 pixels wide, matplotlib measures in points (1/72 inch)
    assert line.get_markersize() == pytest.approx(6 * 72 / 100)


@pytest.mark.parametrize(
    "symbol, expected",
    [
        ("o", "o"),
        ("*", "*"),
        ("s", "s"),
        ("^", "^"),
        ("v", "v"),
        ("x", "X"),
        ("d", "D"),
        ("+", "P"),
        ("circle", "o"),
        ("star", "*"),
        ("diamond", "D"),
    ],
)
def test_marker_symbol(parabola, symbol, expected):
    parabola.marker = symbol
    (line,) = Graph(parabola).to_matplotlib().axes[0].lines
    assert line.get_marker() == expected


@pytest.mark.parametrize(
    "symbol, scale",
    [("o", 1), ("s", 1), ("^", 1), ("d", 0.93), ("*", 1.4), ("x", 1.16), ("+", 1.2)],
)
def test_marker_symbol_and_size(parabola, symbol, scale):
    # plotly draws some symbols larger or smaller than the nominal size; the scale
    # was measured by comparing the images of both backends
    parabola.marker = Marker(symbol=symbol, size=7)
    (line,) = Graph(parabola).to_matplotlib().axes[0].lines
    assert line.get_markersize() == pytest.approx(7 * 72 / 100 * scale)


def assert_band_outline(collection, series, weight):
    vertices = collection.get_paths()[0].vertices
    for x, lower, upper in zip(series.x, series.y - weight, series.y + weight):
        at_x = vertices[np.isclose(vertices[:, 0], x)]
        assert np.isclose(at_x[:, 1], lower).any()
        assert np.isclose(at_x[:, 1], upper).any()


def test_fatband(fatband, Assert):
    figure = Graph(fatband).to_matplotlib()
    axes = figure.axes[0]
    assert len(axes.lines) == 0
    (area,) = axes.collections
    assert_band_outline(area, fatband, fatband.weight)
    # like plotly, the area is half transparent
    expected_color = mcolors.to_rgba(_config.VASP_COLORS["purple"], alpha=0.5)
    Assert.allclose(area.get_facecolor()[0], expected_color)
    assert area.get_label() == fatband.label


def test_two_fatbands_share_legend_entry(two_fatbands, parabola):
    figure = Graph((two_fatbands, parabola)).to_matplotlib()
    areas = figure.axes[0].collections
    assert len(areas) == 2
    for area, y, weight in zip(areas, two_fatbands.y, two_fatbands.weight):
        assert_band_outline(area, Series(two_fatbands.x, y), weight)
    assert legend_labels(figure) == [two_fatbands.label, parabola.label]


def test_fatband_transparency_multiplies(fatband, Assert):
    fatband.color = "rgba(255,0,0,0.4)"
    (area,) = Graph(fatband).to_matplotlib().axes[0].collections
    Assert.allclose(area.get_facecolor()[0], (1, 0, 0, 0.2))


def test_fatband_with_marker(fatband, Assert):
    fatband.marker = "o"
    (points,) = Graph(fatband).to_matplotlib().axes[0].collections
    Assert.allclose(points.get_offsets(), np.array((fatband.x, fatband.y)).T)
    # plotly scales the area of the marker with the weight: the diameter is
    # sqrt(2 weight) pixels; matplotlib expects the area in points squared
    Assert.allclose(points.get_sizes(), 2 * fatband.weight * (72 / 100) ** 2)
    assert points.get_label() == fatband.label
    # plotly draws markers scaled by weight (bubbles) slightly transparent
    assert points.get_alpha() == pytest.approx(0.7)


def test_legend_markers_have_constant_size(fatband):
    fatband.marker = "o"
    (legend,) = Graph(fatband).to_matplotlib().legends
    (handle,) = legend.legend_handles
    # like itemsizing="constant" in plotly, the legend does not show the weight
    assert handle.get_sizes() == pytest.approx([(10 * 72 / 100) ** 2])


def test_weight_mode_color(two_fatbands, Assert):
    two_fatbands.marker = "*"
    two_fatbands.weight_mode = "color"
    figure = Graph(two_fatbands).to_matplotlib()
    main_axes, colorbar_axes = figure.axes
    points = main_axes.collections
    assert len(points) == 2
    for collection, y, weight in zip(points, two_fatbands.y, two_fatbands.weight):
        Assert.allclose(collection.get_offsets(), np.array((two_fatbands.x, y)).T)
        Assert.allclose(collection.get_array(), weight)
        # all series share one color axis like in plotly
        Assert.allclose(collection.get_clim(), (0, two_fatbands.weight.max()))
    star_scale = 1.4  # plotly draws a star larger than its nominal size
    expected_size = (6 * 72 / 100 * star_scale) ** 2
    Assert.allclose(points[0].get_sizes(), expected_size)
    # the colors follow the sequential scale of plotly's ggplot2 template
    colormap = points[0].get_cmap()
    Assert.allclose(colormap(0.0)[:3], np.array((20, 44, 66)) / 255)
    Assert.allclose(colormap(1.0)[:3], np.array((90, 179, 244)) / 255)


def test_secondary_yaxis(parabola, sine, Assert):
    sine.y2 = True
    graph = Graph([parabola, sine], ylabel="first", y2label="secondary yaxis label")
    figure = graph.to_matplotlib()
    first, second = figure.axes
    (line,) = first.lines
    Assert.allclose(line.get_ydata(), parabola.y)
    (line,) = second.lines
    Assert.allclose(line.get_ydata(), sine.y)
    assert first.get_ylabel() == "first"
    assert second.get_ylabel() == "secondary yaxis label"
    # the twin axis shares the x axis and sits on the right
    assert second.get_shared_x_axes().joined(first, second)
    assert second.yaxis.get_label_position() == "right"
    assert legend_labels(figure) == [parabola.label, sine.label]


def test_secondary_yaxis_log_scale(parabola, sine):
    sine.y2 = True
    sine.y = sine.y + 2
    graph = Graph([parabola, sine], y2scale="log")
    first, second = graph.to_matplotlib().axes
    assert first.get_yscale() == "linear"
    assert second.get_yscale() == "log"


def test_secondary_yaxis_settings_without_series(parabola):
    graph = Graph(parabola, y2label="unused", y2scale="log")
    assert len(graph.to_matplotlib().axes) == 1


@pytest.fixture
def subplot():
    x1 = np.linspace(0, 10)
    x2 = np.linspace(-3, 3)
    return Series(x1, x1**2, "first", subplot=1), Series(x2, x2**3, "second", subplot=2)


def test_subplot(subplot, Assert):
    graph = Graph(subplot)
    graph.xlabel = ("first x-axis", "second x-axis")
    graph.ylabel = ("first y-axis", "second y-axis")
    figure = graph.to_matplotlib()
    assert len(figure.axes) == 2
    for axes, series, xlabel, ylabel in zip(
        figure.axes, subplot, graph.xlabel, graph.ylabel
    ):
        (line,) = axes.lines
        Assert.allclose(line.get_xdata(), series.x)
        Assert.allclose(line.get_ydata(), series.y)
        assert axes.get_xlabel() == xlabel
        assert axes.get_ylabel() == ylabel
    # the subplots are stacked from top to bottom
    top, bottom = (axes.get_position().y0 for axes in figure.axes)
    assert top > bottom
    # like plotly, a graph with subplots has no legend
    assert figure.legends == []


def test_subplot_with_fewer_labels(subplot):
    graph = Graph(subplot, xlabel="only x", ylabel=None)
    first, second = graph.to_matplotlib().axes
    assert first.get_xlabel() == "only x"
    assert second.get_xlabel() == ""
    assert first.get_ylabel() == second.get_ylabel() == ""


def test_subplot_ranges_apply_to_first_axes(subplot):
    # plotly sets the range of the first x and y axis only
    graph = Graph(subplot, xrange=(1, 2), yrange=(3, 4))
    first, second = graph.to_matplotlib().axes
    assert first.get_xlim() == (1, 2)
    assert first.get_ylim() == (3, 4)
    assert second.get_xlim() != (1, 2)


def contains_points(curve, points):
    return all(np.isclose(curve, point).all(axis=1).any() for point in points)


def test_spline_passes_through_data_points(two_lines):
    two_lines.y = np.array((np.sin(two_lines.x), np.cos(two_lines.x)))
    two_lines.interpolation = "spline"
    lines = Graph(two_lines).to_matplotlib().axes[0].lines
    assert len(lines) == 2
    for line, y in zip(lines, two_lines.y):
        curve = np.array(line.get_data()).T
        assert len(curve) > len(two_lines.x)
        assert contains_points(curve, np.array((two_lines.x, y)).T)


def test_spline_follows_plotly():
    series = Series(x=[0, 1, 2], y=[0, 1, 0], interpolation="spline")
    (line,) = Graph(series).to_matplotlib().axes[0].lines
    curve = np.array(line.get_data()).T
    # plotly.js draws a quadratic Bézier curve from (0, 0) to (1, 1) with the control
    # point (2/3, 1), for any scaling of the axes because the points are symmetric;
    # halfway it passes through 1/4 (0, 0) + 1/2 (2/3, 1) + 1/4 (1, 1)
    assert contains_points(curve, [(7 / 12, 3 / 4)])
    # the spline is horizontal at the peak, so it does not overshoot there
    assert np.max(curve[:, 1]) == pytest.approx(1)


def test_spline_of_a_straight_line_is_straight(Assert):
    x = np.linspace(0, 1, 5)
    series = Series(x=x, y=2 * x + 1, interpolation="spline")
    (line,) = Graph(series).to_matplotlib().axes[0].lines
    xdata, ydata = line.get_data()
    Assert.allclose(ydata, 2 * xdata + 1)


def test_spline_area_has_straight_ends(fatband, Assert):
    fatband.interpolation = "spline"
    axes = Graph(fatband).to_matplotlib().axes[0]
    (area,) = axes.patches
    outline = area.get_xy()
    lower = np.array((fatband.x, fatband.y - fatband.weight)).T
    upper = np.array((fatband.x, fatband.y + fatband.weight)).T
    assert contains_points(outline, lower)
    assert contains_points(outline, upper)
    # plotly repeats the points at the end of the band, so that the edge is straight
    at_end = outline[np.isclose(outline[:, 0], fatband.x[-1])]
    assert np.isclose(at_end[:, 1], lower[-1, 1]).any()
    assert np.isclose(at_end[:, 1], upper[-1, 1]).any()
    assert np.all(outline[:, 0] <= fatband.x[-1] + 1e-10)
    expected_color = mcolors.to_rgba(_config.VASP_COLORS["purple"], alpha=0.5)
    Assert.allclose(area.get_facecolor(), expected_color)
    assert area.get_label() == fatband.label


def test_unknown_interpolation_raises(parabola):
    parabola.interpolation = "cubic"
    with pytest.raises(exception.IncorrectUsage):
        Graph(parabola).to_matplotlib()


def test_spline_interpolation_of_markers_raises(sine):
    sine.interpolation = "spline"
    with pytest.raises(exception.IncorrectUsage):
        Graph(sine).to_matplotlib()


def test_looks_like_plotly(parabola, sine, Assert):
    # plotly uses the ggplot2 template: gray background, white grid, no frame, and
    # sizes in pixels, which are 0.72 points in a figure with 100 dpi
    graph = Graph((parabola, sine), xlabel="x", ylabel="y", title="title")
    figure = graph.to_matplotlib()
    axes = figure.axes[0]
    Assert.allclose(mcolors.to_rgb(axes.get_facecolor()), np.array((237,) * 3) / 255)
    assert all(not spine.get_visible() for spine in axes.spines.values())
    gridline = axes.xaxis.get_gridlines()[0]
    assert gridline.get_visible()
    assert mcolors.same_color(gridline.get_color(), "white")
    dark = np.array((51,) * 3) / 255
    Assert.allclose(mcolors.to_rgb(axes.xaxis.label.get_color()), dark)
    assert axes.xaxis.label.get_fontsize() == pytest.approx(14 * 0.72)
    assert axes.title.get_fontsize() == pytest.approx(17 * 0.72)
    assert axes.get_xticklabels()[0].get_fontsize() == pytest.approx(12 * 0.72)
    line, markers = axes.lines
    assert line.get_linewidth() == pytest.approx(2 * 0.72)
    assert markers.get_markeredgewidth() == 0
    (legend,) = figure.legends
    assert not legend.get_frame_on()


def test_lines_fill_the_x_axis(parabola, sine):
    # like plotly, there is no margin along x for lines, but there is for markers
    xmin, xmax = Graph(parabola).to_matplotlib().axes[0].get_xlim()
    assert (xmin, xmax) == (parabola.x.min(), parabola.x.max())
    xmin, xmax = Graph(sine).to_matplotlib().axes[0].get_xlim()
    assert xmin < sine.x.min() and xmax > sine.x.max()


def test_tick_labels_without_trailing_zeros(parabola):
    # like plotly: 1 instead of 1.0, and a proper minus sign
    parabola.y = parabola.y - 1
    figure = Graph(parabola).to_matplotlib()
    figure.canvas.draw()
    labels = [label.get_text() for label in figure.axes[0].get_yticklabels()]
    assert "1" in labels
    assert "−1" in labels
    assert "0" in labels
    assert not any(label.endswith(".0") for label in labels)


def test_log_axis_keeps_its_labels(parabola):
    parabola.y = parabola.y + 1
    figure = Graph(parabola, yscale="log").to_matplotlib()
    figure.canvas.draw()
    labels = [label.get_text() for label in figure.axes[0].get_yticklabels()]
    assert any("10^" in label for label in labels)


def test_legend_lines_are_thick(parabola, sine):
    figure = Graph((parabola, sine)).to_matplotlib()
    (legend,) = figure.legends
    line, markers = legend.legend_handles
    # plotly draws the line in the legend thicker than in the plot
    assert line.get_linewidth() == pytest.approx(4 * 72 / 100)
    assert markers.get_linestyle() == "None"


@pytest.mark.parametrize(
    "number_points, has_markers", [(1, True), (19, True), (20, False)]
)
def test_short_lines_have_markers(number_points, has_markers):
    # plotly.js draws lines with fewer than 20 points with markers, so that a single
    # point, e.g. the energy of a single step, is visible
    x = np.arange(number_points)
    (line,) = Graph(Series(x, x**2, "line")).to_matplotlib().axes[0].lines
    assert line.get_linestyle() == "-"
    if has_markers:
        assert line.get_marker() == "o"
        assert line.get_markersize() == pytest.approx(6 * 72 / 100)
    else:
        assert line.get_marker() in ("None", None, "")


def test_short_lines_keep_margin_along_x():
    x = np.arange(5)
    xmin, xmax = Graph(Series(x, x**2, "line")).to_matplotlib().axes[0].get_xlim()
    assert xmin < 0 and xmax > 4


def test_short_spline_marks_only_data_points(Assert):
    series = Series(x=[0, 1, 2, 3], y=[0, 1, 0, 1], interpolation="spline")
    (line,) = Graph(series).to_matplotlib().axes[0].lines
    marked = line.get_xydata()[line.get_markevery()]
    Assert.allclose(marked, np.array((series.x, series.y)).T)


def test_log_axis_labels_minor_ticks_with_plain_numbers(parabola):
    # within a decade plotly labels the ticks 2, 3, ... instead of 2 x 10^0
    parabola.x = parabola.x + 1
    figure = Graph(parabola, xscale="log").to_matplotlib()
    figure.canvas.draw()
    labels = [label.get_text() for label in figure.axes[0].get_xticklabels(minor=True)]
    assert "2" in labels
    assert not any("times" in label for label in labels)


@pytest.mark.parametrize("with_series", [False, True])
def test_contour_is_not_implemented(parabola, with_series):
    contour = Contour(
        data=np.linspace(0, 1, 12).reshape((3, 4)),
        lattice=slicing.Plane(np.diag([4.0, 3.0]), cut="c"),
        label="contour",
    )
    traces = (parabola, contour) if with_series else contour
    with pytest.raises(exception.NotImplemented, match="to_image"):
        Graph(traces).to_matplotlib()


def drawn_labels(axis):
    axis.axes.figure.canvas.draw()
    return [label.get_text() for label in axis.get_ticklabels()]


def test_xticks_with_secondary_yaxis(parabola, sine):
    sine.y2 = True
    xticks = {0: "G", 1: "X", 2: "M"}
    figure = Graph((parabola, sine), xticks=xticks).to_matplotlib()
    for axes in figure.axes:
        assert drawn_labels(axes.xaxis) == list(xticks.values())


def test_dates_keep_their_labels():
    x = np.arange("2026-01-01", "2026-01-11", dtype="datetime64[D]")
    figure = Graph(Series(x, np.arange(10), "dates")).to_matplotlib()
    labels = drawn_labels(figure.axes[0].xaxis)
    assert any("2026" in label or "01-" in label for label in labels)


def test_strings_keep_their_labels():
    figure = Graph(Series(["a", "b", "c"], [1, 2, 3], "text")).to_matplotlib()
    assert drawn_labels(figure.axes[0].xaxis) == ["a", "b", "c"]


def test_spline_of_empty_series():
    series = Series(x=[], y=[], label="empty", interpolation="spline")
    (line,) = Graph(series).to_matplotlib().axes[0].lines
    assert len(line.get_xdata()) == 0


def test_spline_with_gap(Assert):
    # like plotly, a missing value splits the curve and each part is smooth
    x = np.arange(10.0)
    y = np.sin(x)
    y[5] = np.nan
    series = Series(x=x, y=y, label="gap", interpolation="spline")
    (line,) = Graph(series).to_matplotlib().axes[0].lines
    curve = np.array(line.get_data()).T
    finite = np.isfinite(y)
    assert contains_points(curve, np.array((x[finite], y[finite])).T)
    drawn = curve[np.isfinite(curve).all(axis=1)]
    assert not np.any((drawn[:, 0] > 4) & (drawn[:, 0] < 6))


def test_spline_on_log_axis():
    # plotly computes the spline in pixels, i.e., after the logarithm; for these
    # points the curve passes through the same point as in test_spline_follows_plotly
    series = Series(x=[1, 10, 100], y=[1, 10, 1], interpolation="spline")
    (line,) = Graph(series, xscale="log").to_matplotlib().axes[0].lines
    curve = np.array(line.get_data()).T
    assert contains_points(curve, [(10 ** (7 / 12), 1 + 9 * 3 / 4)])


def test_short_spline_with_gap_marks_data_points(Assert):
    x = np.arange(7.0)
    y = np.array([0, 1, 0, np.nan, 1, 0, 1])
    series = Series(x=x, y=y, interpolation="spline")
    (line,) = Graph(series).to_matplotlib().axes[0].lines
    marked = line.get_xydata()[line.get_markevery()]
    finite = np.isfinite(y)
    Assert.allclose(marked, np.array((x[finite], y[finite])).T)


def test_spline_with_dates_is_not_implemented():
    x = np.arange("2026-01-01", "2026-01-05", dtype="datetime64[D]")
    series = Series(x, [0, 1, 0, 1], "dates", interpolation="spline")
    with pytest.raises(exception.NotImplemented):
        Graph(series).to_matplotlib()


def test_size_defaults_like_plotly(parabola, Assert):
    # without a size plotly draws a figure 700 pixels wide and 450 high
    figure = Graph(parabola, xsize=None, ysize=None).to_matplotlib()
    Assert.allclose(figure.get_size_inches() * figure.dpi, (700, 450))


def test_weight_mode_color_ignores_missing_values(two_fatbands, Assert):
    two_fatbands.marker = "o"
    two_fatbands.weight_mode = "color"
    two_fatbands.weight[0, 0] = np.nan
    points = Graph(two_fatbands).to_matplotlib().axes[0].collections
    finite = two_fatbands.weight[np.isfinite(two_fatbands.weight)]
    Assert.allclose(points[0].get_clim(), (finite.min(), finite.max()))


def test_weight_mode_color_without_data():
    series = Series([], [], "empty", weight=[], marker="o", weight_mode="color")
    figure = Graph(series).to_matplotlib()
    assert len(figure.axes[0].collections) == 1


def test_weight_mode_color_without_weight(sine, recwarn):
    # without a weight there is nothing to color, so draw markers in the series color
    sine.weight_mode = "color"
    sine.color = "red"
    (line,) = Graph(sine).to_matplotlib().axes[0].lines
    assert mcolors.same_color(line.get_color(), "red")
    assert len(recwarn) == 0


@pytest.mark.parametrize(
    "color, expected",
    [("hsl(120, 100%, 25%)", (0, 0.5, 0, 1)), ("hsla(0,100%,50%,0.5)", (1, 0, 0, 0.5))],
)
def test_hsl_color(parabola, color, expected, Assert):
    parabola.color = color
    (line,) = Graph(parabola).to_matplotlib().axes[0].lines
    Assert.allclose(mcolors.to_rgba(line.get_color(), line.get_alpha()), expected)


@pytest.mark.parametrize(
    "symbol, expected",
    [
        ("hexagon", "h"),
        ("pentagon", "p"),
        ("triangle-left", "<"),
        ("triangle-right", ">"),
    ],
)
def test_more_plotly_markers(parabola, symbol, expected):
    parabola.marker = symbol
    (line,) = Graph(parabola).to_matplotlib().axes[0].lines
    assert line.get_marker() == expected


def test_unknown_marker_is_not_implemented(parabola):
    parabola.marker = "star-triangle-up-open"
    with pytest.raises(exception.NotImplemented, match="star-triangle-up-open"):
        Graph(parabola).to_matplotlib()
