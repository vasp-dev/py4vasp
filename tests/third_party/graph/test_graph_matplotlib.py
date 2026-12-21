# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import numpy as np
import pytest

from py4vasp import _config
from py4vasp._third_party.graph import Graph, Marker, Series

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


def test_single_series_has_no_legend(parabola):
    # plotly only shows a legend if there is more than one entry
    figure = Graph(parabola).to_matplotlib()
    assert figure.legends == []
    assert figure.axes[0].get_legend() is None


def test_hide_legend_entry(parabola, two_lines):
    two_lines.show_legend = False
    figure = Graph((parabola, two_lines)).to_matplotlib()
    assert figure.legends == []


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


def test_marker_symbol_and_size(parabola):
    parabola.marker = Marker(symbol="*", size=7)
    (line,) = Graph(parabola).to_matplotlib().axes[0].lines
    assert line.get_marker() == "*"
    assert line.get_markersize() == pytest.approx(7 * 72 / 100)
