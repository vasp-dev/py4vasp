# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses

import numpy as np
import pytest

from py4vasp import _config, exception
from py4vasp._third_party.graph import Graph

mpl = pytest.importorskip("matplotlib")
from matplotlib.collections import (  # noqa: E402
    LineCollection,
    PathCollection,
    QuadMesh,
)
from matplotlib.contour import ContourSet  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402


@pytest.fixture
def heatmap(rectangle_contour):
    return dataclasses.replace(rectangle_contour, isolevels=False)


def plotted_grid(contour):
    # the grid plotly receives for this contour
    lattice = np.diag(contour.supercell) @ contour.lattice.vectors
    data = np.tile(contour.data, contour.supercell).T
    return contour._interpolate_data_if_necessary(lattice, data)


def only(items, kind):
    (item,) = [item for item in items if isinstance(item, kind)]
    return item


def check_mesh_centers(mesh, x, y, Assert):
    edges = mesh.get_coordinates()
    Assert.allclose(0.5 * (edges[0, :-1, 0] + edges[0, 1:, 0]), x)
    Assert.allclose(0.5 * (edges[:-1, 0, 1] + edges[1:, 0, 1]), y)


def colorbar_axes(figure):
    return [axes for axes in figure.axes if hasattr(axes, "_colorbar")]


def test_heatmap(heatmap, Assert):
    figure = Graph(heatmap).to_matplotlib()
    mesh = only(figure.axes[0].collections, QuadMesh)
    x, y, z = plotted_grid(heatmap)
    Assert.allclose(mesh.get_array().reshape(z.shape), z)
    check_mesh_centers(mesh, x, y, Assert)
    Assert.allclose(mesh.get_clim(), heatmap._get_color_range(z))


@pytest.mark.parametrize("periodic", [False, True])
def test_heatmap_interpolated_on_a_tilted_cell(tilted_contour, periodic, Assert):
    pytest.importorskip("scipy")
    tilted_contour.traces_as_periodic = periodic
    figure = Graph(tilted_contour).to_matplotlib()
    mesh = only(figure.axes[0].collections, QuadMesh)
    x, y, z = plotted_grid(tilted_contour)
    drawn = mesh.get_array().reshape(z.shape)
    # plotly leaves the points outside of the data empty
    assert np.array_equal(np.ma.getmaskarray(drawn), np.isnan(z))
    Assert.allclose(drawn[np.isfinite(z)], z[np.isfinite(z)])
    check_mesh_centers(mesh, x, y, Assert)


def test_heatmap_with_color_limits(heatmap, Assert):
    heatmap.color_limits = (2, None)
    figure = Graph(heatmap).to_matplotlib()
    mesh = only(figure.axes[0].collections, QuadMesh)
    Assert.allclose(mesh.get_clim(), (2, np.max(heatmap.data)))


@pytest.mark.parametrize("label", [None, "e/Å³"])
def test_heatmap_colorbar(heatmap, label, Assert):
    heatmap.colorbar_label = label
    heatmap.data = np.linspace(-1, 1, heatmap.data.size).reshape(heatmap.data.shape)
    figure = Graph(heatmap).to_matplotlib()
    (axes,) = colorbar_axes(figure)
    colorbar = axes._colorbar
    assert colorbar.mappable is only(figure.axes[0].collections, QuadMesh)
    assert axes.get_ylabel() == (label or "")
    assert not colorbar.outline.get_visible()
    # plotly labels -1, -0.5, 0, ... rather than matplotlib's -1, -0.8, -0.6, ...
    figure.canvas.draw()
    Assert.allclose(visible_ticks(colorbar), np.linspace(-1, 1, 5))


def visible_ticks(colorbar):
    ticks = colorbar.get_ticks()
    low, high = sorted(colorbar.ax.get_ylim())
    tolerance = 1e-9 * (high - low)
    return ticks[(ticks >= low - tolerance) & (ticks <= high + tolerance)]


def axis_is_hidden(axis):
    ticks = axis.get_major_ticks()
    labels_hidden = not any(tick.label1.get_visible() for tick in ticks)
    lines_hidden = not any(tick.tick1line.get_visible() for tick in ticks)
    grid_hidden = not any(line.get_visible() for line in axis.get_gridlines())
    return labels_hidden and lines_hidden and grid_hidden


def test_contour_hides_axes_and_keeps_aspect_ratio(heatmap):
    figure = Graph(heatmap, xlabel="x", ylabel="y").to_matplotlib()
    axes = figure.axes[0]
    figure.canvas.draw()
    # like plotly, the axes and their titles are invisible but the background is not
    assert axis_is_hidden(axes.xaxis)
    assert axis_is_hidden(axes.yaxis)
    assert axes.get_xlabel() == axes.get_ylabel() == ""
    assert axes.patch.get_visible()
    assert axes.get_aspect() == 1
    # plotly widens the range rather than shrinking the plot
    assert axes.get_adjustable() == "datalim"


def test_contour_with_series_shows_axes(heatmap, parabola):
    figure = Graph((heatmap, parabola), xlabel="x").to_matplotlib()
    axes = figure.axes[0]
    figure.canvas.draw()
    assert not axis_is_hidden(axes.xaxis)
    assert axes.get_xlabel() == "x"
    assert axes.get_aspect() == 1


def legend_labels(figure):
    return [text.get_text() for legend in figure.legends for text in legend.texts]


def test_contour_is_not_in_legend(heatmap, parabola):
    assert legend_labels(Graph(heatmap).to_matplotlib()) == []
    figure = Graph((heatmap, parabola)).to_matplotlib()
    assert legend_labels(figure) == [parabola.label]


def test_weights_do_not_share_the_scale_of_the_contour(heatmap, sine, Assert):
    sine.weight = np.linspace(0, 0.5, len(sine.x))
    sine.weight_mode = "color"
    figure = Graph((heatmap, sine)).to_matplotlib()
    scatter = only(figure.axes[0].collections, PathCollection)
    Assert.allclose(scatter.get_clim(), (0, 0.5))
    assert len(colorbar_axes(figure)) == 2


def test_contour_with_secondary_yaxis(heatmap, sine):
    sine.y2 = True
    figure = Graph((heatmap, sine)).to_matplotlib()
    figure.canvas.draw()
    assert len(figure.axes) == 3


SCHEMES = ("auto", "monochrome", "stm", "positive", "negative", "sequential")
SCHEMES += ("diverging", "default", "unknown")


@pytest.mark.parametrize("color_scheme", SCHEMES)
def test_color_scheme(heatmap, color_scheme):
    heatmap.color_scheme = color_scheme
    heatmap.data = heatmap.data - 3
    figure = Graph(heatmap).to_matplotlib()
    colormap = only(figure.axes[0].collections, QuadMesh).get_cmap()
    color_scale = plotly_color_scale(heatmap._get_color_scale(heatmap.data))
    for position, color in color_scale:
        # matplotlib looks the colors up in a table of 256 entries
        expected = mpl.colors.to_rgba(color)
        np.testing.assert_allclose(colormap(float(position)), expected, atol=0.01)


def test_stm_is_another_name_for_monochrome(heatmap):
    colormaps = []
    for heatmap.color_scheme in ("monochrome", "stm"):
        figure = Graph(heatmap).to_matplotlib()
        mesh = only(figure.axes[0].collections, QuadMesh)
        colormaps.append(mesh.get_cmap()(np.linspace(0, 1, 5)))
    np.testing.assert_allclose(colormaps[0], colormaps[1])


def plotly_color_scale(color_scale):
    if isinstance(color_scale, str):
        colors = pytest.importorskip("plotly.colors")
        color_scale = colors.get_colorscale(color_scale)
    return [(position, css_to_matplotlib(color)) for position, color in color_scale]


def css_to_matplotlib(color):
    if color.startswith("rgb("):
        return tuple(float(value) / 255 for value in color[4:-1].split(","))
    return color


def filled_and_lines(axes):
    contours = [item for item in axes.collections if isinstance(item, ContourSet)]
    (filled,) = [item for item in contours if item.filled]
    (lines,) = [item for item in contours if not item.filled]
    return filled, lines


def test_isolevels(rectangle_contour, Assert):
    figure = Graph(rectangle_contour).to_matplotlib()
    filled, lines = filled_and_lines(figure.axes[0])
    # plotly draws 15 levels at most, steps by 1, 2, or 5 times a power of ten, and
    # skips the levels at the minimum and maximum
    levels = np.arange(1, 10)
    Assert.allclose(lines.levels, levels)
    Assert.allclose(filled.levels, [0, *levels, 10])
    # each band takes the color in its middle; the outer bands take the end colors
    colormap = _matplotlib_colormap_of(rectangle_contour)
    expected_colors = colormap(np.linspace(0, 1, len(levels) + 1))
    Assert.allclose(filled.get_facecolor(), expected_colors)
    assert mpl.colors.same_color(lines.get_edgecolor(), ["black"] * len(levels))
    Assert.allclose(lines.get_linewidth(), np.full(len(levels), 0.5 * 0.72))


def _matplotlib_colormap_of(contour):
    from py4vasp._third_party.graph.contour import _matplotlib_colormap

    return _matplotlib_colormap(contour._get_color_scale(contour.data))


def test_isolevels_like_plotly(rectangle_contour, Assert):
    x = np.linspace(0, 2 * np.pi, rectangle_contour.data.shape[0], endpoint=False)
    rectangle_contour.data = np.outer(np.cos(x), np.ones(18))
    figure = Graph(rectangle_contour).to_matplotlib()
    _, lines = filled_and_lines(figure.axes[0])
    # levels of plotly for data between -1 and 1
    Assert.allclose(lines.levels, np.linspace(-0.8, 0.8, 9))
    (axes,) = colorbar_axes(figure)
    figure.canvas.draw()
    Assert.allclose(visible_ticks(axes._colorbar), np.linspace(-0.8, 0.8, 5))


def test_isolevels_colorbar(rectangle_contour, Assert):
    figure = Graph(rectangle_contour).to_matplotlib()
    filled, _ = filled_and_lines(figure.axes[0])
    (axes,) = colorbar_axes(figure)
    assert axes._colorbar.mappable is filled
    # like plotly, the bands are as high as the values they span
    assert axes._colorbar.spacing == "proportional"
    Assert.allclose(axes.get_ylim(), (0, 10))
    # plotly labels every second level if there are too many
    figure.canvas.draw()
    Assert.allclose(visible_ticks(axes._colorbar), np.arange(0, 11, 2))


@pytest.mark.parametrize("show_contour_values", [None, False, True])
def test_isolevels_show_values(rectangle_contour, show_contour_values):
    rectangle_contour.show_contour_values = show_contour_values
    figure = Graph(rectangle_contour).to_matplotlib()
    _, lines = filled_and_lines(figure.axes[0])
    assert bool(lines.labelTexts) == bool(show_contour_values)
    for text in lines.labelTexts:
        assert "." not in text.get_text()


def test_isolevels_with_gaps(tilted_contour):
    pytest.importorskip("scipy")
    tilted_contour.isolevels = True
    tilted_contour.traces_as_periodic = True
    figure = Graph(tilted_contour).to_matplotlib()
    filled, _ = filled_and_lines(figure.axes[0])
    assert len(filled.levels) > 2


@pytest.mark.parametrize("value", [0, 2.5])
def test_isolevels_of_constant_data(rectangle_contour, value, Assert):
    rectangle_contour.data = np.full_like(rectangle_contour.data, value)
    figure = Graph(rectangle_contour).to_matplotlib()
    mesh = only(figure.axes[0].collections, QuadMesh)
    # without any level, plotly fills everything with the lowest color
    colormap = _matplotlib_colormap_of(rectangle_contour)
    drawn = mesh.to_rgba(mesh.get_array())
    Assert.allclose(drawn, np.broadcast_to(colormap(0.0), drawn.shape))
    (axes,) = colorbar_axes(figure)
    figure.canvas.draw()
    Assert.allclose(visible_ticks(axes._colorbar), [value])


def test_isolevels_not_in_legend(rectangle_contour, parabola):
    figure = Graph((rectangle_contour, parabola)).to_matplotlib()
    assert legend_labels(figure) == [parabola.label]


@pytest.mark.parametrize("kind", ["heatmap", "rectangle_contour"])
def test_unit_cell(kind, request, Assert):
    contour = request.getfixturevalue(kind)
    contour.supercell = (2, 3)
    figure = Graph(contour).to_matplotlib()
    axes = figure.axes[0]
    cell = only(axes.patches, Polygon)
    # like plotly, outline the unit cell, not the supercell
    a, b = contour.lattice.vectors
    Assert.allclose(cell.get_xy()[:4], [(0, 0), a, a + b, b])
    assert cell.get_closed()
    assert not cell.get_fill()
    assert mpl.colors.same_color(cell.get_edgecolor(), _config.VASP_COLORS["dark"])
    Assert.allclose(cell.get_linewidth(), 2 * 0.72)
    # plotly draws shapes above the data
    assert all(cell.get_zorder() > item.get_zorder() for item in axes.collections)


def test_unit_cell_hidden(heatmap):
    heatmap.show_cell = False
    figure = Graph(heatmap).to_matplotlib()
    assert len(figure.axes[0].patches) == 0


def test_labels_of_lattice_vectors(tilted_contour, Assert):
    pytest.importorskip("scipy")
    figure = Graph(tilted_contour).to_matplotlib()
    texts = figure.axes[0].texts
    expected = tilted_contour._label_unit_cell_vectors()
    assert [text.get_text() for text in texts] == ["a", "c"]
    for text, annotation in zip(texts, expected):
        Assert.allclose(text.xy, (annotation["x"], annotation["y"]))
        # plotly shifts the labels by pixels, matplotlib by points
        shift = 0.72 * np.array((annotation["xshift"], annotation["yshift"]))
        Assert.allclose(text.xyann, shift)
        assert text.get_ha() == "center"
        assert text.get_va() == "center"


def test_no_labels_without_cut(heatmap):
    heatmap.lattice.cut = None
    figure = Graph(heatmap).to_matplotlib()
    assert len(figure.axes[0].texts) == 0


def test_several_contours(heatmap, rectangle_contour, tilted_contour):
    pytest.importorskip("scipy")
    rectangle_contour.colorbar_label = "second"
    tilted_contour.colorbar_label = "third"
    graph = Graph((heatmap, rectangle_contour, tilted_contour))
    figure = graph.to_matplotlib()
    figure.canvas.draw()
    # like plotly, all contours share one plot and the first colorbar is the closest
    axes, *colorbars = figure.axes
    assert len(axes.collections) > 3
    positions = [colorbar.get_position().x0 for colorbar in colorbars]
    labels = [colorbar.get_ylabel() for colorbar in colorbars]
    order = np.argsort(positions)
    assert [labels[index] for index in order] == ["", "second", "third"]
    assert positions[order[0]] > axes.get_position().x1


QUIVERS = ("simple_quiver", "dense_quiver", "complex_quiver")


@pytest.mark.parametrize("kind", QUIVERS)
@pytest.mark.parametrize("periodic", [False, True])
def test_quiver(kind, periodic, request, Assert):
    quiver = request.getfixturevalue(kind)
    quiver.traces_as_periodic = periodic
    quiver.max_number_arrows = 100 if kind == "dense_quiver" else None
    figure = Graph(quiver).to_matplotlib()
    arrows = only(figure.axes[0].collections, LineCollection)
    segments = arrows.get_segments()
    expected = plotly_arrows(quiver)
    assert len(segments) == len(expected)
    for segment, polyline in zip(segments, expected):
        Assert.allclose(segment, polyline)
    assert mpl.colors.same_color(arrows.get_color(), _config.VASP_COLORS["dark"])
    Assert.allclose(arrows.get_linewidth(), 2 * 0.72)


def plotly_arrows(quiver):
    pytest.importorskip("plotly")
    (trace,) = Graph(quiver).to_plotly().data
    points = np.array([trace.x, trace.y], dtype=float).T
    # plotly separates the lines by None, i.e., NaN
    breaks = np.flatnonzero(np.isnan(points[:, 0]))
    lines = [line[~np.isnan(line[:, 0])] for line in np.split(points, breaks)]
    return [line for line in lines if len(line) > 0]


def test_quiver_has_no_colorbar_and_no_legend(simple_quiver, heatmap):
    figure = Graph(simple_quiver).to_matplotlib()
    assert colorbar_axes(figure) == []
    assert legend_labels(figure) == []
    figure = Graph((heatmap, simple_quiver)).to_matplotlib()
    assert len(colorbar_axes(figure)) == 1
    assert legend_labels(figure) == []


def test_isolevels_keep_up_to_eight_ticks(rectangle_contour, Assert):
    # plotly keeps the ticks on every level, if there are at most 8 of them
    rectangle_contour.data = np.linspace(-22, 18, rectangle_contour.data.size).reshape(
        rectangle_contour.data.shape
    )
    figure = Graph(rectangle_contour).to_matplotlib()
    (axes,) = colorbar_axes(figure)
    figure.canvas.draw()
    Assert.allclose(visible_ticks(axes._colorbar), np.arange(-20, 16, 5))


@pytest.mark.parametrize(
    "scale, expected",
    [
        (1e-15, ["0.2f", "0.4f", "0.6f", "0.8f", "1f"]),
        (1e-4, ["20μ", "40μ", "60μ", "80μ", "100μ"]),
        (1e-3, ["0.0002", "0.0004", "0.0006", "0.0008", "0.001"]),
        (1, ["0.2", "0.4", "0.6", "0.8", "1"]),
        (1e4, ["2k", "4k", "6k", "8k", "10k"]),
        (1e7, ["2M", "4M", "6M", "8M", "10M"]),
        (1e10, ["2B", "4B", "6B", "8B", "10B"]),
    ],
)
def test_colorbar_labels_use_prefixes_like_plotly(heatmap, scale, expected):
    data = scale * np.linspace(0, 1, heatmap.data.size)
    heatmap.data = data.reshape(heatmap.data.shape)
    figure = Graph(heatmap).to_matplotlib()
    (axes,) = colorbar_axes(figure)
    figure.canvas.draw()
    assert visible_labels(axes) == ["0", *expected]


def visible_labels(axes):
    low, high = sorted(axes.get_ylim())
    tolerance = 1e-9 * (high - low)
    locations = axes.yaxis.get_majorticklocs()
    labels = [label.get_text() for label in axes.get_yticklabels()]
    visible = lambda location: low - tolerance <= location <= high + tolerance
    return [text for loc, text in zip(locations, labels) if visible(loc)]


def test_values_on_a_level_count_as_above_it(rectangle_contour):
    # cos(x) sin(y) is exactly 0 along whole rows of the grid
    x = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    y = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    rectangle_contour.data = np.outer(np.cos(x), np.sin(y))
    figure = Graph(rectangle_contour).to_matplotlib()
    _, lines = filled_and_lines(figure.axes[0])
    (zero,) = np.flatnonzero(np.isclose(lines.levels, 0))
    path = lines.get_paths()[zero]
    starts = np.flatnonzero(path.codes == path.MOVETO)
    pieces = np.split(path.vertices, starts[1:])
    # rounding errors must not break the zero line into many short dashes
    length = lambda piece: np.sum(np.linalg.norm(np.diff(piece, axis=0), axis=1))
    assert min(length(piece) for piece in pieces) > 1


def test_isolevels_colorbar_follows_color_limits(rectangle_contour, Assert):
    rectangle_contour.color_limits = (2, 7)
    figure = Graph(rectangle_contour).to_matplotlib()
    filled, _ = filled_and_lines(figure.axes[0])
    (axes,) = colorbar_axes(figure)
    # like plotly, the colorbar spans the color limits; data beyond them takes the
    # colors at the ends of the scale
    Assert.allclose(axes.get_ylim(), (2, 7))
    Assert.allclose(filled.levels[[0, -1]], (2, 7))


@pytest.mark.parametrize("limits", [(0, 1.2), (-0.3, 0.3), (0.2, 0.6), (0, 0.7)])
def test_isolevels_with_round_limits(rectangle_contour, limits, Assert):
    # plotly's last level may differ from the limit by rounding errors only
    rectangle_contour.color_limits = limits
    figure = Graph(rectangle_contour).to_matplotlib()
    filled, lines = filled_and_lines(figure.axes[0])
    Assert.allclose(filled.levels[[0, -1]], limits)
    assert np.all(np.diff(filled.levels) > 0)
    assert len(filled.get_facecolor()) == len(filled.levels) - 1


def test_inverted_color_limits(rectangle_contour, Assert):
    rectangle_contour.color_limits = (8, 2)
    figure = Graph(rectangle_contour).to_matplotlib()
    filled, _ = filled_and_lines(figure.axes[0])
    Assert.allclose(filled.levels[[0, -1]], (2, 8))


def test_isolevels_leave_infinite_values_empty(rectangle_contour, Assert):
    rectangle_contour.data[3, 4] = np.inf
    figure = Graph(rectangle_contour).to_matplotlib()
    filled, _ = filled_and_lines(figure.axes[0])
    Assert.allclose(filled.levels[[0, -1]], (0, 10))
    # like plotly, no band covers the infinite value at the center of its cell
    for band in filled.get_paths():
        assert not band.contains_point((0.7, 0.9))


@pytest.mark.parametrize("shape", [(1, 5), (5, 1)])
def test_isolevels_of_a_single_line(rectangle_contour, shape):
    rectangle_contour.data = np.linspace(0, 1, 5).reshape(shape)
    figure = Graph(rectangle_contour).to_matplotlib()
    figure.canvas.draw()


def test_small_figure(heatmap, tmp_path):
    figure = Graph(heatmap, ysize=150).to_matplotlib()
    figure.savefig(tmp_path / "small.png")


def test_heatmaps_below_contours(rectangle_contour, heatmap):
    figure = Graph((rectangle_contour, heatmap)).to_matplotlib()
    filled, _ = filled_and_lines(figure.axes[0])
    mesh = only(figure.axes[0].collections, QuadMesh)
    # plotly draws heatmaps below the other contours, whatever their order
    assert mesh.get_zorder() < filled.get_zorder()


def test_ranges_of_contours(heatmap, Assert):
    figure = Graph(heatmap, xrange=(1, 2), yrange=(0.5, 3)).to_matplotlib()
    figure.canvas.draw()
    axes = figure.axes[0]
    # the aspect ratio widens one of the ranges
    xlow, xhigh = axes.get_xlim()
    ylow, yhigh = axes.get_ylim()
    assert xlow <= 1 and xhigh >= 2 and ylow <= 0.5 and yhigh >= 3
    assert xhigh - xlow < 3 and yhigh - ylow < 3.5
