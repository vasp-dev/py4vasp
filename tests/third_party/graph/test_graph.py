# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
import pathlib
import re
import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pytest

from py4vasp import _config, exception
from py4vasp._third_party.graph import Contour, Graph, Marker, Mixin, Series
from py4vasp._third_party.graph.graph import resolve_output_path
from py4vasp._util import import_, slicing

px = import_.optional("plotly.express")


@pytest.fixture
def subplot():
    x1 = np.linspace(0, 10)
    y1 = x1**2
    x2 = np.linspace(-3, 3)
    y2 = x2**3
    return Series(x1, y1, subplot=1), Series(x2, y2, subplot=2)


@pytest.mark.parametrize(
    "color_scheme",
    [
        "monochrome",
        "stm",
        "auto",
        "sequential",
        "diverging",
        "positive",
        "negative",
    ],
)
def test_contour_color_scheme(color_scheme):
    pytest.importorskip("plotly")
    contour = Contour(
        data=np.linspace(0, 10, 20 * 18).reshape((20, 18)),
        lattice=slicing.Plane(np.diag([4.0, 3.6]), cut="c"),
        label="rectangle contour",
        color_scheme=color_scheme,
        isolevels=True,
    )
    assert color_scheme == contour.color_scheme
    graph = Graph(contour)
    fig = graph.to_plotly()
    expected_colorscales_dict = {
        "default": [
            (0, _config.VASP_COLORS["blue"]),
            (0.5, "white"),
            (1, _config.VASP_COLORS["red"]),
        ],
        "auto": px.colors.sequential.Reds,
        "positive": px.colors.sequential.Reds,
        "negative": px.colors.sequential.Blues_r,
        "sequential": px.colors.sequential.Viridis,
        "diverging": px.colors.diverging.RdBu_r,
        "monochrome": px.colors.sequential.turbid_r,
        "stm": px.colors.sequential.turbid_r,
    }
    expected_colorscale = expected_colorscales_dict.get(
        color_scheme, expected_colorscales_dict.get("default", None)
    )
    try:
        assert (fig.data[0].colorscale == expected_colorscale) or (
            [s[1] for s in fig.data[0].colorscale] == expected_colorscale
        )
    except AssertionError:
        raise NotImplementedError(
            f"Color scheme {color_scheme} diverges from expectation:"
            + "\nExpected vs. actual:\n"
            + "\n".join(
                [
                    "\t" + f"{expect_cs}" + "\t" + f"{actual_cs}" + "\n"
                    for expect_cs, actual_cs in zip(
                        expected_colorscale, fig.data[0].colorscale
                    )
                ]
            )
        )


@pytest.mark.parametrize(
    "color_limits", [None, (None, None), (-9, None), (None, 9), (-11, 11)]
)
def test_contour_color_limits(color_limits):
    pytest.importorskip("plotly")
    contour = Contour(
        data=np.linspace(-10, 10, 20 * 18).reshape((20, 18)),
        lattice=slicing.Plane(np.diag([4.0, 3.6]), cut="c"),
        label="rectangle contour",
        color_limits=color_limits,
        isolevels=True,
    )
    assert color_limits == contour.color_limits
    graph = Graph(contour)
    expected_zmin = -10
    expected_zmax = 10
    if color_limits is not None:
        _zmin, _zmax = color_limits
        if _zmin is not None:
            expected_zmin = _zmin
        if _zmax is not None:
            expected_zmax = _zmax
    fig = graph.to_plotly()
    assert fig.data[0].zmin == expected_zmin
    assert fig.data[0].zmax == expected_zmax


@pytest.mark.parametrize("units", ["", None, "px", "m/s"])
def test_contour_colorbar_label(units):
    pytest.importorskip("plotly")
    contour = Contour(
        data=np.linspace(0, 10, 20 * 18).reshape((20, 18)),
        lattice=slicing.Plane(np.diag([4.0, 3.6]), cut="c"),
        label="rectangle contour",
        colorbar_label=units,
        isolevels=True,
    )
    assert units == contour.colorbar_label
    graph = Graph(contour)
    fig = graph.to_plotly()
    if units != "":
        assert fig.data[0].colorbar.title.text == units
    else:
        assert fig.data[0].colorbar.title.text == None


def test_basic_graph(parabola, Assert):
    pytest.importorskip("plotly")
    graph = Graph(parabola)
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    compare_series(fig.data[0], parabola, Assert)


def test_two_series(parabola, sine, Assert):
    pytest.importorskip("plotly")
    for graph in (Graph([parabola, sine]), Graph(parabola) + Graph(sine)):
        fig = graph.to_plotly()
        assert len(fig.data) == 2
        for converted, original in zip(fig.data, [parabola, sine]):
            compare_series(converted, original, Assert)


def compare_series(converted, original, Assert):
    Assert.allclose(converted.x, original.x)
    Assert.allclose(converted.y, original.y)
    assert converted.name == original.label


def test_axis_label(parabola):
    pytest.importorskip("plotly")
    graph = Graph(parabola)
    graph.xlabel = "xaxis label"
    graph.ylabel = "yaxis label"
    fig = graph.to_plotly()
    assert fig.layout.xaxis.title.text == graph.xlabel
    assert fig.layout.yaxis.title.text == graph.ylabel


def test_secondary_yaxis(parabola, sine, Assert):
    pytest.importorskip("plotly")
    sine.y2 = True
    graph = Graph([parabola, sine])
    graph.y2label = "secondary yaxis label"
    fig = graph.to_plotly()
    assert fig.layout.yaxis2.title.text == graph.y2label
    assert len(fig.data) == 2
    assert fig.data[1].yaxis == "y2"
    # the legend is pushed clear of the secondary y-axis title on the right, with a
    # wider right margin so the labels are not clipped
    assert fig.layout.legend.x > 1.05
    assert fig.layout.margin.r > 120


def test_single_yaxis_uses_default_legend(parabola, sine):
    pytest.importorskip("plotly")
    fig = Graph([parabola, sine]).to_plotly()
    # no secondary axis: keep plotly's default legend placement
    assert fig.layout.legend.x is None


def test_default_axis_scale_is_linear(parabola):
    pytest.importorskip("plotly")
    fig = Graph(parabola).to_plotly()
    assert fig.layout.xaxis.type in (None, "linear")
    assert fig.layout.yaxis.type in (None, "linear")


def test_log_scale_axes(parabola):
    pytest.importorskip("plotly")
    graph = Graph(parabola, xscale="log", yscale="log")
    fig = graph.to_plotly()
    assert fig.layout.xaxis.type == "log"
    assert fig.layout.yaxis.type == "log"


def test_secondary_yaxis_log_scale(parabola, sine):
    pytest.importorskip("plotly")
    sine.y2 = True
    graph = Graph([parabola, sine], y2scale="log")
    fig = graph.to_plotly()
    assert fig.layout.yaxis2.type == "log"


def test_scale_preserved_on_merge(parabola, sine):
    pytest.importorskip("plotly")
    merged = Graph(parabola, yscale="log") + Graph(sine, yscale="log")
    assert merged.yscale == "log"
    assert merged.to_plotly().layout.yaxis.type == "log"


def check_legend_group(converted, original, first_trace):
    assert converted.legendgroup == original.label
    assert converted.showlegend == first_trace


def test_two_lines(two_lines, Assert):
    pytest.importorskip("plotly")
    graph = Graph(two_lines)
    fig = graph.to_plotly()
    assert len(fig.data) == 2
    first_trace = True
    for converted, y in zip(fig.data, two_lines.y):
        original = Series(x=two_lines.x, y=y, label=two_lines.label)
        compare_series(converted, original, Assert)
        check_legend_group(converted, original, first_trace)
        if first_trace:
            color = converted.line.color
            assert color is not None
            hex_color_regex = "^#(?:[0-9a-fA-F]{3}){1,2}$"
            assert re.match(hex_color_regex, color), f"'{color}' is not a hex color"
        assert converted.line.color == color
        first_trace = False


def compare_series_with_weight(converted, original, Assert):
    upper = original.y + original.weight
    lower = original.y - original.weight
    expected = Series(
        x=np.concatenate((original.x, original.x[::-1])),
        y=np.concatenate((lower, upper[::-1])),
        label=original.label,
    )
    compare_series(converted, expected, Assert)
    assert converted.mode == "none"
    assert converted.fill == "toself"
    assert converted.fillcolor is not None
    assert converted.opacity == 0.5


def test_fatband(fatband, Assert):
    pytest.importorskip("plotly")
    graph = Graph(fatband)
    fig = graph.to_plotly()
    compare_series_with_weight(fig.data[0], fatband, Assert)


def test_two_fatbands(two_fatbands, Assert):
    pytest.importorskip("plotly")
    graph = Graph(two_fatbands)
    fig = graph.to_plotly()
    assert len(fig.data) == 2
    first_trace = True
    for converted, y, w in zip(fig.data, two_fatbands.y, two_fatbands.weight):
        original = Series(x=two_fatbands.x, y=y, weight=w, label=two_fatbands.label)
        compare_series_with_weight(converted, original, Assert)
        check_legend_group(converted, original, first_trace)
        if first_trace:
            assert converted.fillcolor is not None
            color = converted.fillcolor
        assert converted.fillcolor == color
        first_trace = False


def test_simple_with_marker(sine):
    pytest.importorskip("plotly")
    graph = Graph(sine)
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    assert fig.data[0].mode == "markers"
    assert fig.data[0].marker.size is None


def test_marker_symbol(parabola):
    pytest.importorskip("plotly")
    series = dataclasses.replace(parabola, marker=Marker(symbol="*"))
    fig = Graph(series).to_plotly()
    assert fig.data[0].mode == "markers"
    assert fig.data[0].marker.symbol == "star"  # friendly name mapped to plotly


def test_marker_symbol_and_size(parabola):
    pytest.importorskip("plotly")
    series = dataclasses.replace(parabola, marker=Marker(symbol="*", size=7))
    fig = Graph(series).to_plotly()
    assert fig.data[0].marker.symbol == "star"
    assert fig.data[0].marker.size == 7


def test_marker_string_shorthand(parabola):
    pytest.importorskip("plotly")
    series = dataclasses.replace(parabola, marker="o")
    fig = Graph(series).to_plotly()
    assert fig.data[0].mode == "markers"
    assert fig.data[0].marker.symbol == "circle"


def test_default_interpolation_is_linear(parabola):
    pytest.importorskip("plotly")
    assert parabola.interpolation == "linear"
    fig = Graph(parabola).to_plotly()
    assert fig.data[0].line.shape == "linear"


def test_spline_interpolation(two_lines):
    pytest.importorskip("plotly")
    two_lines.interpolation = "spline"
    fig = Graph(two_lines).to_plotly()
    assert [trace.line.shape for trace in fig.data] == ["spline", "spline"]


def test_spline_interpolation_area(two_fatbands):
    pytest.importorskip("plotly")
    two_fatbands.interpolation = "spline"
    fig = Graph(two_fatbands).to_plotly()
    assert [trace.line.shape for trace in fig.data] == ["spline", "spline"]


def test_unknown_interpolation_raises(parabola):
    pytest.importorskip("plotly")
    parabola.interpolation = "cubic"
    with pytest.raises(exception.IncorrectUsage, match="'linear', 'spline'"):
        Graph(parabola).to_plotly()


def test_spline_interpolation_area_has_straight_ends(fatband, Assert):
    # repeating the points where the outline turns around keeps the spline from
    # bulging past the last data point
    pytest.importorskip("plotly")
    fatband.interpolation = "spline"
    fig = Graph(fatband).to_plotly()
    x, y, weight = fatband.x, fatband.y, fatband.weight
    lower = np.append(y - weight, (y - weight)[-1])
    upper = np.append(y + weight, (y + weight)[-1])
    x = np.append(x, x[-1])
    Assert.allclose(fig.data[0].x, np.concatenate((x, x[::-1])))
    Assert.allclose(fig.data[0].y, np.concatenate((lower, upper[::-1])))


@pytest.mark.parametrize("weighted", (False, True))
@pytest.mark.parametrize("weight_mode", ("size", "color"))
def test_spline_interpolation_of_markers_raises(sine, weighted, weight_mode):
    pytest.importorskip("plotly")
    weight = sine.y if weighted else None
    series = dataclasses.replace(sine, weight=weight, weight_mode=weight_mode)
    series.interpolation = "spline"
    with pytest.raises(exception.IncorrectUsage, match="marker"):
        Graph(series).to_plotly()


def test_spline_does_not_change_exported_data(parabola, Assert):
    pytest.importorskip("pandas")
    expected = Graph(parabola).to_frame()
    parabola.interpolation = "spline"
    Assert.allclose(Graph(parabola).to_frame(), expected)


def test_hide_legend_entry(parabola, sine):
    pytest.importorskip("plotly")
    hidden = dataclasses.replace(sine, show_legend=False)
    fig = Graph([parabola, hidden]).to_plotly()
    assert fig.data[0].showlegend is True
    assert fig.data[1].showlegend is False


def test_fatband_with_marker(fatband, Assert):
    pytest.importorskip("plotly")
    with_marker = dataclasses.replace(fatband, marker="o")
    graph = Graph(with_marker)
    fig = graph.to_plotly()
    assert fig.layout.legend.itemsizing == "constant"
    assert len(fig.data) == 1
    compare_series(fig.data[0], fatband, Assert)
    assert fig.data[0].mode == "markers"
    assert fig.data[0].marker.sizemode == "area"
    Assert.allclose(fig.data[0].marker.size, fatband.weight)


def test_two_fatband_with_marker(two_fatbands, Assert):
    pytest.importorskip("plotly")
    with_marker = dataclasses.replace(two_fatbands, marker="o")
    graph = Graph(with_marker)
    fig = graph.to_plotly()
    assert fig.layout.legend.itemsizing == "constant"
    assert len(fig.data) == 2
    for converted, y, w in zip(fig.data, two_fatbands.y, two_fatbands.weight):
        original = Series(x=two_fatbands.x, y=y, label=two_fatbands.label)
        compare_series(converted, original, Assert)
        assert converted.mode == "markers"
        Assert.allclose(converted.marker.size, w)


def test_weight_mode_color(two_fatbands, Assert):
    pytest.importorskip("plotly")
    fatbands = dataclasses.replace(two_fatbands, marker="o", weight_mode="color")
    graph = Graph(fatbands)
    fig = graph.to_plotly()
    assert fig.layout.legend.itemsizing == "constant"
    assert len(fig.data) == 2
    for converted, y, w in zip(fig.data, two_fatbands.y, two_fatbands.weight):
        original = Series(x=two_fatbands.x, y=y, label=two_fatbands.label)
        compare_series(converted, original, Assert)
        assert converted.mode == "markers"
        Assert.allclose(converted.marker.color, w)
        assert converted.marker.coloraxis == "coloraxis"


def test_custom_xticks(parabola):
    pytest.importorskip("plotly")
    graph = Graph(parabola)
    graph.xticks = {0.1: "X", 0.3: "Y", 0.4: "", 0.8: "Z"}
    fig = graph.to_plotly()
    assert fig.layout.xaxis.tickmode == "array"
    assert fig.layout.xaxis.tickvals == (0.1, 0.3, 0.4, 0.8)
    assert fig.layout.xaxis.ticktext == ("X", "Y", " ", "Z")
    # empty ticks should be replace by " " because otherwise plotly will replace them


def test_latex_xticks_converted_to_unicode(parabola):
    pytest.importorskip("plotly")
    graph = Graph(parabola)
    graph.xticks = {0.0: r"$\Gamma$", 0.5: "X", 1.0: r"M|$\Gamma$"}
    fig = graph.to_plotly()
    # plotly delegates "$...$" to MathJax, which breaks the figure in JupyterLab
    assert fig.layout.xaxis.ticktext == ("Γ", "X", "M|Γ")


def test_title(parabola):
    pytest.importorskip("plotly")
    graph = Graph(parabola)
    graph.title = "title"
    fig = graph.to_plotly()
    assert fig.layout.title.text == graph.title
    assert fig.layout.margin.t is None  # plotly's default leaves room for the title


def test_no_title_has_same_top_margin_as_other_sides(parabola):
    pytest.importorskip("plotly")
    fig = Graph(parabola).to_plotly()
    assert fig.layout.margin.t == 80  # plotly's default left and bottom margin


def test_merging_of_fields_of_graph(sine, parabola):
    skipped_fields = ("series", "xsize", "ysize")
    init_all_fields = {
        field.name: field.name
        for field in dataclasses.fields(Graph)
        if field.name not in skipped_fields
    }
    graph1 = Graph(sine, **init_all_fields)
    graph2 = Graph(parabola)
    for field in dataclasses.fields(Graph):
        if field.name in skipped_fields:
            continue
        # if only one side is defined, use that one
        graph = graph1 + graph2
        assert getattr(graph, field.name) == field.name
        graph = graph2 + graph1
        assert getattr(graph, field.name) == field.name
        # if both sides are defined, they need to be identical
        graph = graph1 + dataclasses.replace(graph2, **{field.name: field.name})
        assert getattr(graph, field.name) == field.name
        # if they are not an error is raised
        with pytest.raises(exception.IncorrectUsage):
            graph1 + dataclasses.replace(graph2, **{field.name: "other"})
        with pytest.raises(exception.IncorrectUsage):
            dataclasses.replace(graph2, **{field.name: "other"}) + graph1


def test_merging_of_numpy_field_values(parabola):
    graph1 = Graph(parabola, xrange=np.array([0.0, 1.0]))
    graph2 = Graph(parabola, xrange=np.array([0.0, 1.0]))
    merged = graph1 + graph2
    assert np.array_equal(merged.xrange, np.array([0.0, 1.0]))

    with pytest.raises(exception.IncorrectUsage):
        graph1 + Graph(parabola, xrange=np.array([0.0, 2.0]))


def test_adding_graphs_leaves_the_originals_alone(parabola, sine):
    left, right = Graph(parabola), Graph(sine)
    merged = left + right
    for series in merged:
        series.x[:] += 1.0
    assert np.array_equal(left.series.x, np.linspace(0, 2, 50))
    assert np.array_equal(right.series.x, np.linspace(0, np.pi, 50))


def test_subplot(subplot):
    pytest.importorskip("plotly")
    graph = Graph(subplot)
    graph.xlabel = ("first x-axis", "second x-axis")
    graph.ylabel = ("first y-axis", "second y-axis")
    fig = graph.to_plotly()
    assert fig.data[0].xaxis == "x"
    assert fig.data[0].yaxis == "y"
    assert fig.layout.xaxis1.title.text == graph.xlabel[0]
    assert fig.layout.yaxis.title.text == graph.ylabel[0]
    assert fig.data[1].xaxis == "x2"
    assert fig.data[1].yaxis == "y2"
    assert fig.layout.xaxis2.title.text == graph.xlabel[1]
    assert fig.layout.yaxis2.title.text == graph.ylabel[1]


def test_subplot_label_lengths(subplot):
    with pytest.raises(exception.IncorrectUsage):
        Graph(subplot, xlabel=("1", "2", "3"))
    with pytest.raises(exception.IncorrectUsage):
        Graph(subplot, ylabel=("1", "2", "3"))


def test_mixture_subplot_raises_error(parabola, subplot):
    with pytest.raises(exception.IncorrectUsage):
        Graph((parabola,) + subplot)


def test_non_numpy_data(non_numpy, Assert):
    pytest.importorskip("plotly")
    graph = Graph(non_numpy)
    fig = graph.to_plotly()
    assert len(fig.data) == len(non_numpy)
    for converted, original in zip(fig.data, non_numpy):
        Assert.allclose(converted.x, np.array(original.x))
        Assert.allclose(converted.y, np.array(original.y))


def test_add_label_to_single_line(parabola, Assert):
    graph = Graph(parabola).label("new label")
    assert len(graph.series) == 1
    Assert.allclose(graph.series[0].x, parabola.x)
    Assert.allclose(graph.series[0].y, parabola.y)
    assert graph.series[0].label == "new label"
    assert parabola.label == "parabola"


def test_add_label_to_multiple_lines(parabola, sine, Assert):
    graph = Graph([parabola, sine]).label("new label")
    assert len(graph.series) == 2
    Assert.allclose(graph.series[0].x, parabola.x)
    Assert.allclose(graph.series[0].y, parabola.y)
    assert graph.series[0].label == "new label parabola"
    Assert.allclose(graph.series[1].x, sine.x)
    Assert.allclose(graph.series[1].y, sine.y)
    assert graph.series[1].label == "new label sine"


def test_annotations(parabola, Assert):
    pytest.importorskip("plotly")
    num_points = len(parabola.x)
    metadata = np.linspace(-1, 1, num_points)
    parabola.annotations = {
        "index": [str(i) for i in range(num_points)],
        "meta": metadata,
        "constant": 12,
    }
    fig = Graph(parabola).to_plotly()
    assert len(fig.data) == 1
    expected_text = [
        f"index: {i}<br>meta: {z}<br>constant: 12" for i, z in enumerate(metadata)
    ]
    Assert.allclose(fig.data[0].text, expected_text)


def test_incorrect_annotations_length():
    x = np.linspace(0, 1)
    y = x**2
    annotations = {"incorrect_length": np.linspace(0, 1, len(x) + 1)}
    with pytest.raises(exception.IncorrectUsage):
        Series(x, y, annotations=annotations)


def test_convert_parabola_to_frame(parabola, Assert):
    pytest.importorskip("pandas")
    graph = Graph(parabola)
    df = graph.to_frame()
    Assert.allclose(df["parabola.x"], parabola.x)
    Assert.allclose(df["parabola.y"], parabola.y)


def test_convert_sequence_parabola_to_frame(parabola, sine, Assert):
    pytest.importorskip("pandas")
    sequence = [parabola, sine]
    graph = Graph(sequence)
    df = graph.to_frame()
    Assert.allclose(df["parabola.x"], parabola.x)
    Assert.allclose(df["parabola.y"], parabola.y)
    Assert.allclose(df["sine.x"], sine.x)
    Assert.allclose(df["sine.y"], sine.y)


def test_convert_multiple_lines(two_lines, Assert):
    pytest.importorskip("pandas")
    graph = Graph(two_lines)
    df = graph.to_frame()
    assert len(df.columns) == 3
    Assert.allclose(df["two_lines.x"], two_lines.x)
    Assert.allclose(df["two_lines.y0"], two_lines.y[0])
    Assert.allclose(df["two_lines.y1"], two_lines.y[1])


def test_convert_two_fatbands_to_frame(two_fatbands, Assert):
    pytest.importorskip("pandas")
    graph = Graph(two_fatbands)
    df = graph.to_frame()
    Assert.allclose(df["two_fatbands.x"], two_fatbands.x)
    Assert.allclose(df["two_fatbands.y0"], two_fatbands.y[0])
    Assert.allclose(df["two_fatbands.y1"], two_fatbands.y[1])
    Assert.allclose(df["two_fatbands.weight0"], two_fatbands.weight[0])
    Assert.allclose(df["two_fatbands.weight1"], two_fatbands.weight[1])


def test_write_csv(tmp_path, two_fatbands, non_numpy, Assert):
    pytest.importorskip("pandas")
    import pandas as pd

    sequence = [two_fatbands, *non_numpy]
    graph = Graph(sequence)
    graph.to_csv(tmp_path / "filename.csv")
    ref = graph.to_frame()
    actual = pd.read_csv(tmp_path / "filename.csv")
    ref_rounded = np.round(ref.values, 12)
    actual_rounded = np.round(actual.values, 12)
    Assert.allclose(ref_rounded, actual_rounded)


def grid_positions(contour):
    # the points where VASP computed the data, the second lattice vector runs fastest
    a, b = np.asarray(contour.lattice.vectors)
    *_, number_a, number_b = contour.data.shape
    repeat_a, repeat_b = contour.supercell
    positions = [
        i / number_a * a + j / number_b * b
        for i in range(repeat_a * number_a)
        for j in range(repeat_b * number_b)
    ]
    return np.transpose(positions)


@pytest.mark.parametrize("name", ["rectangle_contour", "tilted_contour"])
@pytest.mark.parametrize("supercell", [(1, 1), (2, 3)])
def test_convert_contour_to_frame(name, supercell, request, Assert):
    pytest.importorskip("pandas")
    contour = request.getfixturevalue(name)
    contour.supercell = supercell
    df = Graph(contour).to_frame()
    label = contour.label.replace(" ", "_")
    assert list(df.columns) == [f"{label}.x", f"{label}.y", f"{label}.value"]
    x, y = grid_positions(contour)
    Assert.allclose(df[f"{label}.x"], x)
    Assert.allclose(df[f"{label}.y"], y)
    Assert.allclose(df[f"{label}.value"], np.tile(contour.data, supercell).flatten())


def test_contour_frame_does_not_depend_on_drawing(rectangle_contour):
    pd = pytest.importorskip("pandas")
    expected = Graph(rectangle_contour).to_frame()
    rectangle_contour.isolevels = False
    rectangle_contour.traces_as_periodic = True
    rectangle_contour.color_limits = (2, 3)
    pd.testing.assert_frame_equal(Graph(rectangle_contour).to_frame(), expected)


def test_convert_contours_and_series_to_frame(
    rectangle_contour, tilted_contour, parabola, Assert
):
    pytest.importorskip("pandas")
    df = Graph([rectangle_contour, parabola, tilted_contour]).to_frame()
    assert len(df.columns) == 8
    assert len(df) == 2 * tilted_contour.data.size
    actual = df["rectangle_contour.value"].dropna()
    Assert.allclose(actual, rectangle_contour.data.flatten())
    Assert.allclose(df["parabola.y"].dropna(), parabola.y)


def test_convert_repeated_labels_to_frame(rectangle_contour, simple_quiver, Assert):
    pytest.importorskip("pandas")
    simple_quiver.label = rectangle_contour.label = "same label"
    graph = Graph([rectangle_contour, simple_quiver, rectangle_contour])
    df = graph.to_frame()
    assert list(df.columns) == [
        *("same_label.x", "same_label.y", "same_label.value"),
        *("same_label_2.x", "same_label_2.y", "same_label_2.u", "same_label_2.v"),
        *("same_label_3.x", "same_label_3.y", "same_label_3.value"),
    ]
    actual = df["same_label_2.u"].dropna()
    Assert.allclose(actual, simple_quiver.data[0].flatten())


def test_repeated_label_does_not_replace_another_label(parabola):
    pytest.importorskip("pandas")
    labels = ("line", "line 2", "line")
    lines = [dataclasses.replace(parabola, label=label) for label in labels]
    df = Graph(lines).to_frame()
    prefixes = [column.split(".")[0] for column in df.columns]
    assert prefixes == 2 * ["line"] + 2 * ["line_2"] + 2 * ["line_3"]


def test_convert_contour_without_label_to_frame(rectangle_contour):
    pytest.importorskip("pandas")
    rectangle_contour.label = ""
    df = Graph([rectangle_contour, rectangle_contour]).to_frame()
    assert len(set(df.columns)) == 6
    suffixes = [column.split(".")[-1] for column in df.columns]
    assert suffixes == 2 * ["x", "y", "value"]


@pytest.mark.parametrize("name", ["simple_quiver", "dense_quiver", "complex_quiver"])
def test_convert_quiver_to_frame(name, request, Assert):
    pytest.importorskip("pandas")
    quiver = request.getfixturevalue(name)
    # these change only which arrows are drawn and how long they are
    quiver.max_number_arrows = 5
    quiver.scale_arrows = 0.1
    df = Graph(quiver).to_frame()
    assert list(df.columns) == [f"quiver_plot.{key}" for key in ("x", "y", "u", "v")]
    x, y = grid_positions(quiver)
    Assert.allclose(df["quiver_plot.x"], x)
    Assert.allclose(df["quiver_plot.y"], y)
    u, v = quiver.data
    Assert.allclose(df["quiver_plot.u"], np.tile(u, quiver.supercell).flatten())
    Assert.allclose(df["quiver_plot.v"], np.tile(v, quiver.supercell).flatten())


def test_write_csv_of_contour(tmp_path, tilted_contour, simple_quiver, Assert):
    pd = pytest.importorskip("pandas")
    graph = Graph([tilted_contour, simple_quiver])
    graph.to_csv(tmp_path / "contour.csv")
    actual = pd.read_csv(tmp_path / "contour.csv")
    expected = graph.to_frame()
    assert list(actual.columns) == list(expected.columns)
    Assert.allclose(actual.values, expected.values)


def test_convert_different_length_series_to_frame(parabola, two_lines, Assert):
    pytest.importorskip("pandas")
    sequence = [two_lines, parabola]
    graph = Graph(sequence)
    df = graph.to_frame()
    assert len(df) == max(len(parabola.x), len(two_lines.x))
    Assert.allclose(df["parabola.x"], parabola.x)
    Assert.allclose(df["parabola.y"], parabola.y)
    pad_weight = len(parabola.x) - len(two_lines.x)
    pad_nan = np.repeat(np.nan, pad_weight)
    padded_two_lines_x = np.hstack((two_lines.x, pad_nan))
    padded_two_lines_y = np.hstack((two_lines.y, np.vstack((pad_nan, pad_nan))))
    Assert.allclose(df["two_lines.x"], padded_two_lines_x)
    Assert.allclose(df["two_lines.y0"], padded_two_lines_y[0])
    Assert.allclose(df["two_lines.y1"], padded_two_lines_y[1])


def test_ipython_display(parabola):
    pytest.importorskip("plotly")
    with patch("plotly.graph_objs.Figure._ipython_display_") as mock_display:
        graph = Graph(parabola)
        graph._ipython_display_()
        mock_display.assert_called_once()


def test_show(parabola):
    pytest.importorskip("plotly")
    with patch("plotly.graph_objs.Figure.show") as mock_show:
        graph = Graph(parabola)
        graph.show()
        mock_show.assert_called_once()


def test_series_rejects_nonexisting_attribute(parabola):
    with pytest.raises(AttributeError):
        parabola.nonexisting = "not possible"
    parabola.label = "changed"
    parabola.x = parabola.x + 1.0
    assert parabola.label == "changed"


def test_graph_rejects_nonexisting_attribute(parabola):
    graph = Graph(parabola)
    with pytest.raises(AttributeError):
        graph.nonexisting = "not possible"
    graph.xrange = (0, 1)
    assert graph.xrange == (0, 1)


def test_normal_series_does_not_set_contour_layout(parabola):
    pytest.importorskip("plotly")
    graph = Graph(parabola)
    fig = graph.to_plotly()
    assert fig.layout.xaxis.visible is None
    assert fig.layout.yaxis.visible is None
    assert fig.layout.yaxis.scaleanchor is None


def test_contour(rectangle_contour, Assert):
    pytest.importorskip("plotly")
    graph = Graph(rectangle_contour)
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    # plotly expects y-x order
    Assert.allclose(fig.data[0].z, rectangle_contour.data.T)
    # shift because the points define the centers of the rectangles
    Assert.allclose(fig.data[0].x, np.linspace(0, 4, 20, endpoint=False) + 0.1)
    Assert.allclose(fig.data[0].y, np.linspace(0, 3.6, 18, endpoint=False) + 0.1)
    assert fig.data[0].name == rectangle_contour.label
    assert fig.data[0].autocontour
    # text explicitly that it is False to prevent None passing the test
    assert fig.layout.xaxis.visible == False
    assert fig.layout.yaxis.visible == False
    assert len(fig.layout.shapes) == 1
    check_unit_cell(fig.layout.shapes[0], x="4.0", y="3.6", zero="0.0")
    check_annotations(rectangle_contour.lattice, fig.layout.annotations, Assert)
    assert fig.layout.yaxis.scaleanchor == "x"


def test_contour_with_periodic_traces(rectangle_contour, Assert):
    pytest.importorskip("plotly")
    rectangle_contour.traces_as_periodic = True
    graph = Graph(rectangle_contour)
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    # plotly expects y-x order
    xdim, ydim = rectangle_contour.data.T.shape
    x_indices = np.arange(0, xdim + 1) % xdim
    y_indices = np.arange(0, ydim + 1) % ydim
    expected_data = rectangle_contour.data.T[np.ix_(x_indices, y_indices)]
    Assert.allclose(fig.data[0].z, expected_data)
    # shift because the points define the centers of the rectangles
    Assert.allclose(fig.data[0].x, np.linspace(0, 4, 21, endpoint=True))
    Assert.allclose(fig.data[0].y, np.linspace(0, 3.6, 19, endpoint=True))
    check_unit_cell(fig.layout.shapes[0], x="4.0", y="3.6", zero="0.0")
    check_annotations(rectangle_contour.lattice, fig.layout.annotations, Assert)


def test_contour_supercell(rectangle_contour, Assert):
    pytest.importorskip("plotly")
    supercell = np.asarray((3, 5))
    rectangle_contour.supercell = supercell
    graph = Graph(rectangle_contour)
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    # plotly expects y-x order
    assert all(fig.data[0].z.T.shape == supercell * rectangle_contour.data.shape)
    assert len(fig.data[0].x) == 60
    assert len(fig.data[0].y) == 90
    assert len(fig.layout.shapes) == 1
    check_unit_cell(fig.layout.shapes[0], x="4.0", y="3.6", zero="0.0")
    check_annotations(rectangle_contour.lattice, fig.layout.annotations, Assert)


def test_contour_supercell_with_periodic_traces(rectangle_contour, Assert):
    pytest.importorskip("plotly")
    supercell = np.asarray((3, 5))
    rectangle_contour.traces_as_periodic = True
    rectangle_contour.supercell = supercell
    graph = Graph(rectangle_contour)
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    # plotly expects y-x order
    assert all(
        fig.data[0].z.T.shape
        == np.array([ls + 1 for ls in supercell * rectangle_contour.data.shape])
    )
    assert len(fig.data[0].x) == 61
    assert len(fig.data[0].y) == 91
    assert len(fig.layout.shapes) == 1
    check_unit_cell(fig.layout.shapes[0], x="4.0", y="3.6", zero="0.0")
    check_annotations(rectangle_contour.lattice, fig.layout.annotations, Assert)


@pytest.mark.parametrize("show_contour_values", [True, False, None])
def test_contour_show_contour_values(rectangle_contour, show_contour_values):
    pytest.importorskip("plotly")
    rectangle_contour.show_contour_values = show_contour_values
    graph = Graph(rectangle_contour)
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    assert fig.data[0].contours.showlabels == show_contour_values


def test_legend_positioning(parabola, sine, Assert):
    pytest.importorskip("plotly")
    graph = Graph([sine, parabola])
    fig = graph.to_plotly()
    assert len(fig.data) == 2
    assert (
        fig.layout.legend.x is None
    )  # actually at 1.02, but plotly does not expose this until set explicitly


def test_contour_legend_with_colorbar(rectangle_contour, parabola, Assert):
    pytest.importorskip("plotly")
    graph = Graph([rectangle_contour, parabola])
    fig = graph.to_plotly()
    assert len(fig.data) == 2
    assert hasattr(fig.data[0], "colorbar") and fig.data[0].colorbar
    assert hasattr(fig.data[0].colorbar, "x")
    assert fig.data[0].colorbar.x == 1.02
    assert fig.layout.legend.x == pytest.approx(fig.data[0].colorbar.x + 0.18, abs=1e-6)


def check_unit_cell(unit_cell, x, y, zero):
    assert unit_cell.type == "path"
    assert unit_cell.path == f"M 0 0 L {x} {zero} L {x} {y} L {zero} {y} Z"
    assert unit_cell.line.color == _config.VASP_COLORS["dark"]


def check_annotations(lattice, annotations, Assert):
    assert len(lattice.vectors) == len(annotations)
    first, second = lattice.vectors
    sign = np.sign(first[0] * second[1] - first[1] * second[0])
    labels = "abc".replace(lattice.cut, "")
    for vector, label, annotation in zip(lattice.vectors, labels, annotations):
        assert annotation.showarrow == False
        assert annotation.text == label
        Assert.allclose((annotation.x, annotation.y), 0.5 * vector)
        expected_shift = sign * 10 * vector[::-1] / np.linalg.norm(vector)
        Assert.allclose((annotation.xshift, -annotation.yshift), expected_shift)
        sign *= -1


def check_colorscale(fig, data, expect_diverging, Assert):
    tolerance = 1e-10
    if expect_diverging:
        expected_colorscale = px.colors.diverging.RdBu_r
    elif np.min(data.data) < -tolerance and np.max(data.data) > tolerance:
        expected_colorscale = px.colors.sequential.RdBu_r
    elif np.max(data.data) <= tolerance:
        expected_colorscale = px.colors.sequential.Blues_r
    elif np.min(data.data) >= -tolerance:
        expected_colorscale = px.colors.sequential.Reds
    else:
        raise ValueError(
            f"Unexpected data range: {np.min(data.data)}, {np.max(data.data)}"
        )
    finite = np.isfinite(fig.data[0].z)
    assert len(fig.data[0].colorscale) == len(
        expected_colorscale
    ), f"Unexpected colorscale lengths ({len(fig.data[0].colorscale)} vs. {len(expected_colorscale)}) for EXPECTED: min: {np.min(data.data)}, max: {np.max(data.data)}, ACTUAL: min: {np.min(fig.data[0].z[finite])}, max: {np.max(fig.data[0].z[finite])}"
    for actual, expected in zip(fig.data[0].colorscale, expected_colorscale):
        assert (
            actual[1] == expected
        ), f"Unexpected colorscale values for min: {np.min(data.data)}, max: {np.max(data.data)}"


def check_basic_tilted_contour(
    curr_contour, with_periodic_traces: bool, Assert, expected_lengths=[]
) -> Graph:
    curr_contour.traces_as_periodic = with_periodic_traces
    curr_contour.color_scheme = "auto"
    graph = Graph(curr_contour)
    fig = graph.to_plotly()
    if not with_periodic_traces:
        first, second = curr_contour.lattice.vectors
        area_cell = abs(first[0] * second[1] - first[1] * second[0])
        points_per_area = curr_contour.data.size / area_cell
        points_per_line = np.sqrt(points_per_area) * curr_contour._interpolation_factor
        lengths = np.array(expected_lengths)
        expected_shape = np.ceil(points_per_line * lengths).astype(int)
        expected_average = np.average(curr_contour.data)
        expected_data = curr_contour.data

        assert all(fig.data[0].z.T.shape == expected_shape)
        assert fig.data[0].x.size == expected_shape[0]
        assert fig.data[0].y.size == expected_shape[1]
    else:
        xdim, ydim = curr_contour.data.shape
        x_indices = np.arange(0, xdim + 1) % xdim
        y_indices = np.arange(0, ydim + 1) % ydim
        expected_data = curr_contour.data[np.ix_(x_indices, y_indices)]
        expected_average = np.average(expected_data.data)

    assert len(fig.data) == 1
    check_annotations(curr_contour.lattice, fig.layout.annotations, Assert)
    # plotly expects y-x order
    finite = np.isfinite(fig.data[0].z)
    actual_average = np.average(fig.data[0].z[finite])
    if np.abs(actual_average) > 2e-3:
        assert np.isclose(
            actual_average,
            expected_average,
            rtol=1e-1 if with_periodic_traces else 1e-2,
        )
    else:
        assert np.isclose(actual_average, expected_average, atol=2e-3)
    assert np.any(finite)
    assert len(fig.layout.shapes) == 0
    return fig, expected_data


def test_contour_interpolate(tilted_contour, Assert):
    pytest.importorskip("plotly")
    fig, expected_data = check_basic_tilted_contour(
        tilted_contour, False, Assert, expected_lengths=[6, 9]
    )
    check_colorscale(fig, expected_data, False, Assert)


def test_contour_interpolate_with_periodic_traces(tilted_contour, Assert):
    pytest.importorskip("plotly")
    fig, expected_data = check_basic_tilted_contour(tilted_contour, True, Assert)
    check_colorscale(fig, expected_data, False, Assert)


def test_contour_interpolate_with_periodic_function(
    tilted_contour_with_sin_cos, Assert
):
    pytest.importorskip("plotly")
    fig, expected_data = check_basic_tilted_contour(
        tilted_contour_with_sin_cos, False, Assert, expected_lengths=[8, 16]
    )
    check_colorscale(fig, expected_data, False, Assert)


def test_contour_interpolate_with_periodic_function_and_traces(
    tilted_contour_with_sin_cos, Assert
):
    pytest.importorskip("plotly")
    fig, expected_data = check_basic_tilted_contour(
        tilted_contour_with_sin_cos, True, Assert
    )
    check_colorscale(fig, expected_data, False, Assert)


def test_mix_contour_and_series(two_lines, rectangle_contour):
    pytest.importorskip("plotly")
    graph = Graph([rectangle_contour, two_lines])
    fig = graph.to_plotly()
    assert len(fig.data) == 3
    assert fig.layout.xaxis.visible is None
    assert fig.layout.yaxis.visible is None
    assert fig.layout.yaxis.scaleanchor == "x"


def test_simple_quiver(simple_quiver, Assert):
    pytest.importorskip("plotly")
    graph = Graph(simple_quiver)
    assert simple_quiver.max_number_arrows is None
    expected_positions, dx, dy = compute_positions(simple_quiver)
    work = simple_quiver.scale_arrows * simple_quiver.data.T.reshape(-1, 2)
    expected_positions -= 0.5 * work
    expected_positions = expected_positions + 0.5 * np.array([dx, dy])
    expected_tips = expected_positions + work
    expected_barb_length = 0.3 * np.linalg.norm(work, axis=-1).flatten()
    #
    fig = graph.to_plotly()
    data_size = simple_quiver.data.size // 2
    assert len(fig.data) == 1
    actual = split_data(fig.data[0], data_size, Assert)
    assert len(fig.layout.shapes) == 1
    check_unit_cell(fig.layout.shapes[0], x="3", y="5", zero="0")
    check_annotations(simple_quiver.lattice, fig.layout.annotations, Assert)
    assert fig.layout.yaxis.scaleanchor == "x"
    assert fig.data[0].line.color == _config.VASP_COLORS["dark"]
    Assert.allclose(actual.positions, expected_positions)
    Assert.allclose(actual.tips, expected_tips)
    Assert.allclose(actual.barb_length, expected_barb_length)


def test_simple_quiver_with_periodic_traces(simple_quiver, Assert):
    pytest.importorskip("plotly")
    simple_quiver.traces_as_periodic = True
    graph = Graph(simple_quiver)
    assert simple_quiver.max_number_arrows is None
    expected_positions, _, _ = compute_positions(simple_quiver, periodic=True)
    xdim, ydim, _ = simple_quiver.data.T.shape
    x_indices = np.arange(0, xdim + 1) % xdim
    y_indices = np.arange(0, ydim + 1) % ydim
    expected_data = simple_quiver.data.T[np.ix_(x_indices, y_indices)]
    work = simple_quiver.scale_arrows * expected_data.reshape(-1, 2)
    assert work.shape == expected_positions.shape
    expected_positions -= 0.5 * work
    expected_tips = expected_positions + work
    expected_barb_length = 0.3 * np.linalg.norm(work, axis=-1).flatten()
    #
    fig = graph.to_plotly()
    data_size = expected_data.size // 2
    assert len(fig.data) == 1
    actual = split_data(fig.data[0], data_size, Assert)
    assert len(fig.layout.shapes) == 1
    check_unit_cell(fig.layout.shapes[0], x="3", y="5", zero="0")
    check_annotations(simple_quiver.lattice, fig.layout.annotations, Assert)
    assert fig.layout.yaxis.scaleanchor == "x"
    assert fig.data[0].line.color == _config.VASP_COLORS["dark"]
    Assert.allclose(actual.positions, expected_positions)
    Assert.allclose(actual.tips, expected_tips)
    Assert.allclose(actual.barb_length, expected_barb_length)


@pytest.mark.parametrize("max_number_arrows", (1025, 1024, 680))
def test_dense_quiver(dense_quiver, max_number_arrows, Assert):
    pytest.importorskip("plotly")
    dense_quiver.max_number_arrows = max_number_arrows
    if max_number_arrows == 1024:
        expected_shape = (28, 25)
        subsampling = (3, 3)
    elif max_number_arrows == 1025:
        expected_shape = (41, 25)
        subsampling = (2, 3)
    elif max_number_arrows == 680:
        expected_shape = (28, 19)
        subsampling = (3, 4)
    else:
        raise NotImplemented
    graph = Graph(dense_quiver)
    work = dense_quiver.scale_arrows * dense_quiver.data
    work = np.block([[work, work, work], [work, work, work]]).T
    # remember that a and b are transposed
    work = work[:: subsampling[1], :: subsampling[0]]
    expected_positions, dx, dy = compute_positions(dense_quiver, subsampling)
    expected_positions -= 0.5 * work.reshape(expected_positions.shape)
    expected_positions = expected_positions + 0.5 * np.array([dx, dy])
    expected_tips = expected_positions + work.reshape(expected_positions.shape)
    expected_barb_length = 0.3 * np.linalg.norm(work, axis=-1).flatten()
    data_size = np.prod(expected_shape)
    #
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    actual = split_data(fig.data[0], data_size, Assert)
    Assert.allclose(actual.positions, expected_positions)
    Assert.allclose(actual.tips, expected_tips)
    Assert.allclose(actual.barb_length, expected_barb_length)


@pytest.mark.parametrize("max_number_arrows", (1025, 1024, 680))
def test_dense_quiver_with_periodic_traces(dense_quiver, max_number_arrows, Assert):
    pytest.importorskip("plotly")
    dense_quiver.traces_as_periodic = True
    dense_quiver.max_number_arrows = max_number_arrows
    if max_number_arrows == 1024:
        expected_shape = (28, 26)
        subsampling = (3, 3)
    elif max_number_arrows == 1025:
        expected_shape = (42, 26)
        subsampling = (2, 3)
    elif max_number_arrows == 680:
        expected_shape = (28, 19)
        subsampling = (3, 4)
    else:
        raise NotImplemented
    graph = Graph(dense_quiver)
    work = dense_quiver.scale_arrows * dense_quiver.data
    work = np.tile(work, (1, dense_quiver.supercell[0], dense_quiver.supercell[1]))
    # expand work
    zdim, ydim, xdim = work.shape
    z_indices = np.arange(0, zdim)
    x_indices = np.arange(0, xdim + 1) % xdim
    y_indices = np.arange(0, ydim + 1) % ydim
    work = work[np.ix_(z_indices, y_indices, x_indices)]
    work = np.transpose(work, (2, 1, 0))
    # remember that a and b are transposed
    work = work[:: subsampling[1], :: subsampling[0]]
    expected_positions, dx, dy = compute_positions(
        dense_quiver, subsampling, periodic=True
    )
    expected_positions -= 0.5 * work.reshape(expected_positions.shape)
    expected_tips = expected_positions + work.reshape(expected_positions.shape)
    expected_barb_length = 0.3 * np.linalg.norm(work, axis=-1).flatten()
    data_size = np.prod(expected_shape)
    #
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    actual = split_data(fig.data[0], data_size, Assert)
    Assert.allclose(actual.positions, expected_positions)
    Assert.allclose(actual.tips, expected_tips)
    Assert.allclose(actual.barb_length, expected_barb_length)


def test_complex_quiver(complex_quiver, Assert):
    pytest.importorskip("plotly")
    graph = Graph(complex_quiver)
    expected_scale = 0.10015332542313245
    work = expected_scale * complex_quiver.data
    work = np.block([[work, work], [work, work], [work, work]]).T
    expected_positions, dx, dy = compute_positions(complex_quiver)
    expected_positions -= 0.5 * work.reshape(expected_positions.shape)
    expected_positions = expected_positions + 0.5 * np.array([dx, dy])
    expected_tips = expected_positions + work.reshape(expected_positions.shape)
    expected_barb_length = 0.3 * np.linalg.norm(work, axis=-1).flatten()
    data_size = np.prod(complex_quiver.supercell) * complex_quiver.data.size // 2
    #
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    actual = split_data(fig.data[0], data_size, Assert)
    Assert.allclose(actual.positions, expected_positions)
    Assert.allclose(actual.tips, expected_tips)
    Assert.allclose(actual.barb_length, expected_barb_length)
    assert len(fig.layout.annotations) == 0


def test_complex_quiver_with_periodic_traces(complex_quiver, Assert):
    pytest.importorskip("plotly")
    complex_quiver.traces_as_periodic = True
    graph = Graph(complex_quiver)
    expected_scale = 0.10015332542313245
    work = expected_scale * complex_quiver.data
    work = np.tile(work, (1, complex_quiver.supercell[0], complex_quiver.supercell[1]))
    # expand work
    zdim, ydim, xdim = work.shape
    z_indices = np.arange(0, zdim)
    x_indices = np.arange(0, xdim + 1) % xdim
    y_indices = np.arange(0, ydim + 1) % ydim
    work = work[np.ix_(z_indices, y_indices, x_indices)]
    work = np.transpose(work, (2, 1, 0))
    expected_positions, dx, dy = compute_positions(complex_quiver, periodic=True)
    work = work.reshape(expected_positions.shape)
    assert work.shape == expected_positions.shape
    expected_positions -= 0.5 * work
    expected_tips = expected_positions + work
    expected_barb_length = 0.3 * np.linalg.norm(work, axis=-1).flatten()
    data_size = work.shape[0]
    #
    fig = graph.to_plotly()
    assert len(fig.data) == 1
    actual = split_data(fig.data[0], data_size, Assert)
    Assert.allclose(actual.positions, expected_positions)
    Assert.allclose(actual.tips, expected_tips)
    Assert.allclose(actual.barb_length, expected_barb_length)
    assert len(fig.layout.annotations) == 0


def test_width_and_height(parabola):
    pytest.importorskip("plotly")
    fig = Graph(parabola).to_plotly()
    assert fig.layout.width == 720
    assert fig.layout.height == 540
    fig = Graph(parabola, xsize=800, ysize=600).to_plotly()
    assert fig.layout.width == 800
    assert fig.layout.height == 600


def test_range_for_x_and_y_axis(parabola, Assert):
    pytest.importorskip("plotly")
    fig = Graph(parabola).to_plotly()
    assert fig.layout.xaxis.range is None
    assert fig.layout.yaxis.range is None
    graph = Graph(parabola, xrange=[-1.5, 7.2], yrange=(2.1, 4.3))
    fig = graph.to_plotly()
    Assert.allclose(fig.layout.xaxis.range, graph.xrange)
    Assert.allclose(fig.layout.yaxis.range, graph.yrange)


@dataclasses.dataclass
class ContourData:
    positions: np.ndarray = None
    tips: np.ndarray = None
    barb_length: np.ndarray = None


def compute_positions(contour, subsampling=(1, 1), periodic=False):
    step_a = np.divide(contour.lattice.vectors[0], contour.data.shape[1])
    step_b = np.divide(contour.lattice.vectors[1], contour.data.shape[2])
    shape = np.multiply(contour.supercell, contour.data.shape[1:])
    # remember that the data is transposed
    range_a = range(0, shape[0] + (1 if periodic else 0), subsampling[0])
    range_b = range(0, shape[1] + (1 if periodic else 0), subsampling[1])
    dx = np.linalg.norm(step_a)
    dy = np.linalg.norm(step_b)
    return np.array([a * step_a + b * step_b for b in range_b for a in range_a]), dx, dy


def split_data(data, data_size, Assert):
    actual = ContourData()
    assert data.mode == "lines"
    # The data contains first a line between each grid point and the tip of the arrow;
    # each of the lines are separated by a None. The second part is the tip of the arrow
    # consisting of two lines; again tips are separated by None.
    assert len(data.x) == len(data.y) == 7 * data_size
    # first element contains positions
    slice_ = slice(0, 3 * data_size, 3)
    actual.positions = np.array((data.x[slice_], data.y[slice_])).T
    # second element of both parts contain the tip of the arrows
    slice_ = slice(1, 3 * data_size, 3)
    actual.tips = np.array((data.x[slice_], data.y[slice_])).T
    slice_ = slice(3 * data_size + 1, None, 4)
    other_tips = np.array((data.x[slice_], data.y[slice_])).T
    Assert.allclose(other_tips, actual.tips)
    # third element of first part and fourth element of second part should be None (=separator)
    slice_ = slice(2, 3 * data_size, 3)
    assert all(element is None for element in data.x[slice_])
    assert all(element is None for element in data.y[slice_])
    slice_ = slice(3 * data_size + 3, None, 4)
    assert all(element is None for element in data.x[slice_])
    assert all(element is None for element in data.y[slice_])
    # the first and third element of the second part contain the barb of the arrow
    slice_ = slice(3 * data_size, None, 4)
    barb = np.array((data.x[slice_], data.y[slice_])).T
    actual.barb_length = np.linalg.norm(barb - actual.tips, axis=-1)
    slice_ = slice(3 * data_size + 2, None, 4)
    other_barb = np.array((data.x[slice_], data.y[slice_])).T
    other_barb_length = np.linalg.norm(other_barb - actual.tips, axis=-1)
    Assert.allclose(other_barb_length, actual.barb_length, tolerance=10)
    return actual


def test_no_common_names():
    assert set(Graph._fields).intersection(Series._fields) == set()


def test_importing_graph_does_not_import_plotly():
    # Importing the graph module must not pull in plotly; that cost is deferred
    # until a figure is actually produced.
    code = "import sys, py4vasp._third_party.graph; assert 'plotly' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_vasp_template_registered_when_plotting(parabola):
    pytest.importorskip("plotly")
    import plotly.io as pio

    Graph(parabola).to_plotly()
    assert "vasp" in pio.templates
    assert "vasp" in pio.templates.default


@pytest.mark.parametrize(
    "imports",
    [
        "import py4vasp; import plotly.io as pio",
        "import plotly.io as pio; import py4vasp",
        "import py4vasp; import plotly.express as px; import plotly.io as pio",
    ],
)
def test_importing_plotly_sets_vasp_default_template(imports):
    # Regardless of whether a py4vasp figure was ever produced, once plotly is
    # imported the VASP template becomes the global default -- so plain plotly
    # figures look the same whether or not a py4vasp plot came first.
    pytest.importorskip("plotly")
    code = (
        imports
        + "; assert pio.templates.default == 'ggplot2+vasp', pio.templates.default"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_merging_xticks_ignores_rounding(parabola):
    # two calculations of the same path put the ticks at the same place, but the
    # last digits of the positions depend on the order the numbers were added up
    ticks = {0.0: "Γ", 0.23558375495067466: "M", 0.643626783882669: "Γ"}
    rounded = {0.0: "Γ", 0.23558375495068118: "M", 0.6436267838826868: "Γ"}
    merged = Graph(parabola, xticks=ticks) + Graph(parabola, xticks=rounded)
    assert merged.xticks == ticks


def test_merging_xticks_of_different_paths_raises_error(parabola):
    ticks = {0.0: "Γ", 0.25: "M", 0.75: "Γ"}
    other = {0.0: "Γ", 0.3: "M", 0.75: "Γ"}
    with pytest.raises(exception.IncorrectUsage):
        Graph(parabola, xticks=ticks) + Graph(parabola, xticks=other)


def test_merging_xticks_with_different_labels_raises_error(parabola):
    ticks = {0.0: "Γ", 0.25: "M", 0.75: "Γ"}
    other = {0.0: "Γ", 0.25: "K", 0.75: "Γ"}
    with pytest.raises(exception.IncorrectUsage):
        Graph(parabola, xticks=ticks) + Graph(parabola, xticks=other)


def test_merging_xticks_of_different_length_raises_error(parabola):
    ticks = {0.0: "Γ", 0.25: "M", 0.75: "Γ"}
    other = {0.0: "Γ", 0.25: "M"}
    with pytest.raises(exception.IncorrectUsage):
        Graph(parabola, xticks=ticks) + Graph(parabola, xticks=other)


def test_merging_numeric_range_ignores_rounding(parabola):
    graph = Graph(parabola, xrange=(0.0, 1.0))
    merged = graph + Graph(parabola, xrange=(0.0, 1.0000000000000002))
    assert merged.xrange == (0.0, 1.0)


@pytest.mark.parametrize("filename", ["graph.png", pathlib.Path("graph.svg")])
@pytest.mark.usefixtures("plotly_is_installed")
def test_to_image(parabola, filename):
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        graph.to_image(filename)
        to_plotly.assert_called_once_with()
        expected = pathlib.Path.cwd() / filename
        to_plotly.return_value.write_image.assert_called_once_with(expected)


@pytest.mark.parametrize("extension", ["png", "jpg", "jpeg", "webp", "svg", "pdf"])
def test_to_image_with_matplotlib(parabola, tmp_path, extension):
    pytest.importorskip("matplotlib")
    graph = Graph(parabola)
    filename = tmp_path / f"graph.{extension}"
    with patch.object(Graph, "to_plotly") as to_plotly:
        graph.to_image(filename, backend="matplotlib")
        to_plotly.assert_not_called()
    assert filename.stat().st_size > 0


def test_to_image_with_matplotlib_keeps_the_size(parabola, tmp_path):
    pytest.importorskip("matplotlib")
    from PIL import Image

    graph = Graph(parabola, xsize=500, ysize=300)
    graph.to_image(tmp_path / "graph.png", backend="matplotlib")
    # like plotly, the image has the size of the graph in pixels
    assert Image.open(tmp_path / "graph.png").size == (500, 300)


def test_to_image_with_plotly(parabola):
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        graph.to_image("graph.png", backend="plotly")
        expected = pathlib.Path.cwd() / "graph.png"
        to_plotly.return_value.write_image.assert_called_once_with(expected)


def test_to_image_rejects_unknown_backend(parabola):
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        with pytest.raises(exception.IncorrectUsage, match="auto.*plotly.*matplotlib"):
            graph.to_image("graph.png", backend="bokeh")
        to_plotly.assert_not_called()


@pytest.fixture
def plotly_is_installed():
    # the tests replace plotly by a mock, so they also run where plotly is missing
    with patch(
        "py4vasp._third_party.graph.graph._reason_plotly_cannot_export"
    ) as check:
        check.return_value = None
        yield


def browser_failed_error():
    errors = pytest.importorskip("choreographer.errors")
    message = "libgbm.so.1: cannot open shared object file"
    return errors.BrowserFailedError(message)


def browser_closed_error():
    errors = pytest.importorskip("choreographer.errors")
    return errors.BrowserClosedError("the browser closed")


# the errors plotly raises when it cannot export images and the reason py4vasp reports
PLOTLY_EXPORT_ERRORS = {
    "no Chrome": (
        lambda: RuntimeError("\n\nKaleido requires Google Chrome to be installed."),
        "Chrome",
    ),
    "browser fails": (browser_failed_error, "browser.*failed to start.*libgbm"),
    "no kaleido": (
        lambda: RuntimeError("Image export requires the Kaleido package, v1.0.0"),
        "kaleido",
    ),
    "browser closes": (browser_closed_error, "browser.*closed"),
    "timeout": (TimeoutError, "timed out"),
}


@pytest.mark.parametrize("error", PLOTLY_EXPORT_ERRORS.keys())
@pytest.mark.usefixtures("plotly_is_installed")
def test_to_image_falls_back_to_matplotlib(parabola, tmp_path, error):
    pytest.importorskip("matplotlib")
    make_error, reason = PLOTLY_EXPORT_ERRORS[error]
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        to_plotly.return_value.write_image.side_effect = make_error()
        with pytest.warns(UserWarning, match=rf"(?s){reason}.*matplotlib.*differ"):
            graph.to_image(tmp_path / "graph.png")
    assert (tmp_path / "graph.png").stat().st_size > 0


def test_to_image_falls_back_to_matplotlib_without_plotly(parabola, tmp_path):
    pytest.importorskip("matplotlib")
    graph = Graph(parabola)
    missing = import_.optional("py4vasp_missing_module")
    with patch("py4vasp._third_party.graph.graph.go", missing):
        with patch.object(Graph, "to_plotly") as to_plotly:
            with pytest.warns(UserWarning, match=r"(?s)plotly.*matplotlib.*differ"):
                graph.to_image(tmp_path / "graph.png")
            to_plotly.assert_not_called()
    assert (tmp_path / "graph.png").stat().st_size > 0


@pytest.fixture
def without_matplotlib():
    missing = import_.optional("py4vasp_missing_module")
    with patch("py4vasp._third_party.graph.graph.mpl", missing):
        with patch("py4vasp._third_party.graph.graph.mpl_figure", missing):
            yield


@pytest.mark.parametrize("error", PLOTLY_EXPORT_ERRORS.keys())
@pytest.mark.usefixtures("plotly_is_installed")
def test_to_image_without_any_backend(parabola, tmp_path, error, without_matplotlib):
    make_error, reason = PLOTLY_EXPORT_ERRORS[error]
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        to_plotly.return_value.write_image.side_effect = make_error()
        with pytest.raises(exception.ModuleNotInstalled) as error_info:
            graph.to_image(tmp_path / "graph.png")
    message = str(error_info.value)
    assert re.search(f"(?s){reason}", message)
    for hint in ["matplotlib", "py4vasp-core[plot]", "BROWSER_PATH"]:
        assert hint in message
    for hint in ["chrome-headless-shell", "libgbm.so.1", "to_csv", "to_frame"]:
        assert hint in message
    assert not (tmp_path / "graph.png").exists()


def test_to_image_without_plotly_and_matplotlib(parabola, tmp_path, without_matplotlib):
    graph = Graph(parabola)
    missing = import_.optional("py4vasp_missing_module")
    with patch("py4vasp._third_party.graph.graph.go", missing):
        with pytest.raises(
            exception.ModuleNotInstalled, match="(?s)plotly.*matplotlib"
        ):
            graph.to_image(tmp_path / "graph.png")


def test_to_image_with_matplotlib_requires_it(parabola, tmp_path, without_matplotlib):
    graph = Graph(parabola)
    with pytest.raises(exception.ModuleNotInstalled, match=r"matplotlib.*\[plot\]"):
        graph.to_image(tmp_path / "graph.png", backend="matplotlib")


@pytest.mark.usefixtures("plotly_is_installed")
def test_fallback_names_the_browser_path(parabola, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("BROWSER_PATH", "/my/chrome")
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        to_plotly.return_value.write_image.side_effect = RuntimeError("Google Chrome")
        with pytest.warns(UserWarning, match="BROWSER_PATH=/my/chrome"):
            graph.to_image(tmp_path / "graph.png")


@pytest.mark.usefixtures("plotly_is_installed")
def test_fallback_fails_if_matplotlib_cannot_draw_the_graph(parabola, tmp_path):
    pytest.importorskip("matplotlib")
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        to_plotly.return_value.write_image.side_effect = RuntimeError("Google Chrome")
        with patch.object(Graph, "to_matplotlib") as to_matplotlib:
            to_matplotlib.side_effect = exception.NotImplemented("cannot draw x")
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with pytest.raises(exception.NotImplemented) as error_info:
                    graph.to_image(tmp_path / "graph.png")
    message = str(error_info.value)
    assert re.search("(?s)Chrome.*cannot draw x", message)
    assert not (tmp_path / "graph.png").exists()


@pytest.mark.usefixtures("plotly_is_installed")
def test_to_image_keeps_other_errors_of_plotly(parabola, tmp_path):
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        to_plotly.return_value.write_image.side_effect = RuntimeError("other")
        with pytest.raises(RuntimeError, match="other"):
            graph.to_image(tmp_path / "graph.png")
    assert not (tmp_path / "graph.png").exists()


@pytest.mark.parametrize("error", PLOTLY_EXPORT_ERRORS.keys())
def test_to_image_with_plotly_does_not_fall_back(parabola, tmp_path, error):
    make_error, reason = PLOTLY_EXPORT_ERRORS[error]
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        to_plotly.return_value.write_image.side_effect = make_error()
        with pytest.raises(exception.ModuleNotInstalled) as error_info:
            graph.to_image(tmp_path / "graph.png", backend="plotly")
    message = str(error_info.value)
    assert re.search(f"(?s){reason}", message)
    assert 'backend="matplotlib"' in message
    assert not (tmp_path / "graph.png").exists()


class ParabolaQuantity(Mixin):
    def __init__(self, graph, path):
        self._graph = graph
        self._path = path

    def to_graph(self):
        return self._graph


@pytest.mark.parametrize("via", ["graph", "quantity"])
@pytest.mark.usefixtures("plotly_is_installed")
def test_fallback_warns_at_the_line_of_the_user(parabola, tmp_path, via):
    pytest.importorskip("matplotlib")
    graph = Graph(parabola)
    quantity = ParabolaQuantity(graph, tmp_path)
    with patch.object(Graph, "to_plotly") as to_plotly:
        to_plotly.return_value.write_image.side_effect = RuntimeError("Google Chrome")
        with pytest.warns(UserWarning) as record:
            if via == "graph":
                graph.to_image(tmp_path / "graph.png")
            else:
                quantity.to_image(filename="graph.png")
    assert [warning.filename for warning in record] == [__file__]


@pytest.mark.usefixtures("plotly_is_installed")
def test_fallback_warns_once_and_skips_plotly_afterwards(parabola, tmp_path):
    pytest.importorskip("matplotlib")
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        to_plotly.return_value.write_image.side_effect = RuntimeError("Google Chrome")
        with pytest.warns(UserWarning, match="rest of this Python session") as record:
            graph.to_image(tmp_path / "first.png")
            graph.to_image(tmp_path / "second.png")
        to_plotly.assert_called_once()
    assert len(record) == 1
    assert (tmp_path / "second.png").stat().st_size > 0


def test_to_image_of_combined_graph(parabola, sine):
    pytest.importorskip("plotly")
    graph = Graph(parabola) + Graph(sine)
    with patch("plotly.graph_objs.Figure.write_image", autospec=True) as write_image:
        graph.to_image("combined.png")
        figure, filename = write_image.call_args.args
        assert filename == pathlib.Path.cwd() / "combined.png"
        assert [trace.name for trace in figure.data] == [parabola.label, sine.label]


@pytest.mark.parametrize("filename", ["graph", "graph.txt", "graph.eps", "graph.json"])
def test_to_image_rejects_unsupported_extension(parabola, filename):
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        with pytest.raises(exception.IncorrectUsage, match=r"\.png.*\.pdf"):
            graph.to_image(filename)
        to_plotly.assert_not_called()


@pytest.mark.usefixtures("plotly_is_installed")
def test_to_image_accepts_uppercase_extension(parabola):
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        graph.to_image("graph.PNG")
        expected = pathlib.Path.cwd() / "graph.PNG"
        to_plotly.return_value.write_image.assert_called_once_with(expected)


@pytest.mark.usefixtures("plotly_is_installed")
def test_to_image_expands_home(parabola, fake_home):
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        graph.to_image("~/graph.png")
        expected = fake_home / "graph.png"
        to_plotly.return_value.write_image.assert_called_once_with(expected)


def test_to_image_rejects_missing_directory(parabola, tmp_path):
    graph = Graph(parabola)
    with patch.object(Graph, "to_plotly") as to_plotly:
        with pytest.raises(exception.FileAccessError):
            graph.to_image(tmp_path / "missing" / "graph.png")
        to_plotly.assert_not_called()


def test_to_csv_expands_home(parabola, fake_home):
    pytest.importorskip("pandas")
    Graph(parabola).to_csv("~/graph.csv")
    assert (fake_home / "graph.csv").exists()


def test_to_csv_rejects_missing_directory(parabola, tmp_path):
    with pytest.raises(exception.FileAccessError):
        Graph(parabola).to_csv(tmp_path / "missing" / "graph.csv")


def test_resolve_output_path_relative_to_directory(tmp_path):
    actual = resolve_output_path("image.png", tmp_path)
    assert actual == tmp_path / "image.png"


def test_resolve_output_path_keeps_absolute_path(tmp_path):
    filename = tmp_path / "image.png"
    actual = resolve_output_path(filename, tmp_path / "other")
    assert actual == filename


def test_resolve_output_path_expands_home(tmp_path, fake_home):
    actual = resolve_output_path("~/image.png", tmp_path / "other")
    assert actual == fake_home / "image.png"


def test_resolve_output_path_rejects_unknown_user(tmp_path):
    with pytest.raises(exception.FileAccessError, match="nouser"):
        resolve_output_path("~nouser_py4vasp/image.png", tmp_path)


def test_resolve_output_path_rejects_missing_directory(tmp_path):
    with pytest.raises(exception.FileAccessError, match="missing"):
        resolve_output_path("missing/image.png", tmp_path)


@pytest.mark.parametrize("field", ("x", "y", "weight"))
def test_series_copies_input_arrays(field):
    data = np.linspace(0, 1, 5)
    first = Series(x=data, y=data, weight=data)
    second = Series(x=data, y=data, weight=data)
    getattr(first, field)[:] -= 1.0
    assert np.array_equal(data, np.linspace(0, 1, 5))
    assert np.array_equal(getattr(second, field), data)
