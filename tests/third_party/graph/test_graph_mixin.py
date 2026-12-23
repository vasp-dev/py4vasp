# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import inspect
import pickle
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from py4vasp import exception
from py4vasp._third_party import graph

GRAPH = MagicMock(spec=graph.Graph)


class ExampleGraph(graph.Mixin):
    _path = Path("folder")

    def to_graph(self):
        GRAPH.reset_mock()
        return GRAPH


@pytest.fixture(autouse=True)
def existing_output_directory(tmp_path, monkeypatch):
    # the files are written to the path of the quantity, which must exist
    monkeypatch.setattr(ExampleGraph, "_path", tmp_path)
    monkeypatch.setattr(WithArguments, "_path", tmp_path)


def test_is_abstract_class():
    with pytest.raises(TypeError):
        graph.Mixin()


def test_plot_wraps_to_graph():
    example = ExampleGraph()
    assert example.plot() == example.to_graph()


def test_converting_graph_to_plotly():
    example = ExampleGraph()
    fig = example.to_plotly()
    GRAPH.to_plotly.assert_called_once_with()
    assert fig == GRAPH.to_plotly.return_value


def test_converting_graph_to_matplotlib():
    example = ExampleGraph()
    figure = example.to_matplotlib()
    GRAPH.to_matplotlib.assert_called_once_with()
    assert figure == GRAPH.to_matplotlib.return_value


def test_convert_graph_to_frame():
    example = ExampleGraph()
    df = example.to_frame()
    GRAPH.to_frame.assert_called_once_with()
    assert df == GRAPH.to_frame.return_value


def test_convert_graph_to_csv():
    example = ExampleGraph()
    example.to_csv()
    GRAPH.to_frame.assert_called_once_with()
    full_path = example._path / "example_graph.csv"
    df = GRAPH.to_frame.return_value
    df.to_csv.assert_called_once_with(full_path, index=False)


def test_converting_graph_to_csv_expands_home(fake_home):
    example = ExampleGraph()
    example.to_csv(filename="~/example.csv")
    df = GRAPH.to_frame.return_value
    df.to_csv.assert_called_once_with(fake_home / "example.csv", index=False)


def test_converting_graph_to_csv_rejects_missing_directory():
    example = ExampleGraph()
    GRAPH.reset_mock()
    with pytest.raises(exception.FileAccessError):
        example.to_csv(filename="missing/example.csv")
    GRAPH.to_frame.assert_not_called()


def test_converting_graph_to_image():
    example = ExampleGraph()
    example.to_image()
    GRAPH.to_image.assert_called_once_with(
        example._path / "example_graph.png", backend="auto"
    )


def test_converting_graph_to_csv_with_relative_filename():
    example = ExampleGraph()
    example.to_csv(filename="example.csv")
    full_path = example._path / "example.csv"
    GRAPH.to_frame.assert_called_once_with()
    df = GRAPH.to_frame.return_value
    df.to_csv.assert_called_once_with(full_path, index=False)


def test_converting_graph_to_csv_with_absolute_filename():
    example = ExampleGraph()
    basedir_path = example._path.absolute()
    full_path = basedir_path / "example.csv"
    example.to_csv(filename=full_path)
    GRAPH.to_frame.assert_called_once_with()
    df = GRAPH.to_frame.return_value
    df.to_csv.assert_called_once_with(full_path, index=False)


def test_converting_graph_to_image_with_filename():
    example = ExampleGraph()
    example.to_image(filename="example.jpg")
    GRAPH.to_image.assert_called_once_with(
        example._path / "example.jpg", backend="auto"
    )


def test_converting_graph_to_image_with_backend():
    example = ExampleGraph()
    example.to_image(filename="example.png", backend="matplotlib")
    path = example._path / "example.png"
    GRAPH.to_image.assert_called_once_with(path, backend="matplotlib")


def test_converting_graph_to_image_rejects_unknown_backend():
    example = ExampleGraph()
    GRAPH.reset_mock()
    with pytest.raises(exception.IncorrectUsage):
        example.to_image(filename="example.png", backend="bokeh")
    GRAPH.to_image.assert_not_called()


def test_converting_graph_to_image_with_absolute_filename(tmp_path):
    example = ExampleGraph()
    full_path = tmp_path / "elsewhere" / "example.jpg"
    full_path.parent.mkdir()
    example.to_image(filename=full_path)
    GRAPH.to_image.assert_called_once_with(full_path, backend="auto")


def test_converting_graph_to_image_expands_home(fake_home):
    example = ExampleGraph()
    example.to_image(filename="~/example.png")
    GRAPH.to_image.assert_called_once_with(fake_home / "example.png", backend="auto")


@pytest.mark.parametrize("method", ["to_image", "to_csv"])
def test_saving_rejects_unknown_user(method):
    example = ExampleGraph()
    with pytest.raises(exception.FileAccessError):
        getattr(example, method)(filename="~nouser_py4vasp/example.png")


def test_converting_graph_to_image_rejects_missing_directory():
    example = ExampleGraph()
    GRAPH.reset_mock()
    with pytest.raises(exception.FileAccessError):
        example.to_image(filename="missing/example.png")
    GRAPH.to_image.assert_not_called()


@pytest.mark.parametrize("filename", ["example", "example.txt", "example.eps"])
def test_converting_graph_to_image_rejects_unsupported_extension(filename):
    example = ExampleGraph()
    GRAPH.reset_mock()
    with pytest.raises(exception.IncorrectUsage):
        example.to_image(filename=filename)
    GRAPH.to_image.assert_not_called()


@pytest.mark.parametrize(
    "method, filename",
    [
        ("to_image", "example.jpg"),
        ("to_image", Path("example.PNG")),
        ("to_csv", "a.csv"),
    ],
)
def test_filename_passed_positionally_points_to_the_keyword(method, filename):
    # Graph.to_image takes the filename positionally, so users try that here, too;
    # here the positional arguments select what is plotted
    example = WithArguments()
    GRAPH.reset_mock()
    with pytest.raises(exception.IncorrectUsage, match="filename="):
        getattr(example, method)(filename)
    GRAPH.to_plotly.assert_not_called()
    GRAPH.to_frame.assert_not_called()


class WithArguments(graph.Mixin):
    _path = Path("/absolute/path")

    def to_graph(self, mandatory, optional=None):
        GRAPH.reset_mock()
        GRAPH.arguments = {"mandatory": mandatory, "optional": optional}
        return GRAPH


def test_arguments_passed_by_plot():
    example = WithArguments()
    graph = example.plot("only mandatory")
    assert graph.arguments == {"mandatory": "only mandatory", "optional": None}
    graph = example.plot("first", "second")
    assert graph.arguments == {"mandatory": "first", "optional": "second"}
    graph = example.plot(optional="foo", mandatory="bar")
    assert graph.arguments == {"mandatory": "bar", "optional": "foo"}


def test_arguments_passed_by_to_plotly():
    example = WithArguments()
    example.to_plotly("only mandatory")
    assert GRAPH.arguments == {"mandatory": "only mandatory", "optional": None}
    example.to_plotly("first", "second")
    assert GRAPH.arguments == {"mandatory": "first", "optional": "second"}
    example.to_plotly(optional="foo", mandatory="bar")
    assert GRAPH.arguments == {"mandatory": "bar", "optional": "foo"}


def test_arguments_passed_by_to_matplotlib():
    example = WithArguments()
    example.to_matplotlib("only mandatory")
    assert GRAPH.arguments == {"mandatory": "only mandatory", "optional": None}
    example.to_matplotlib("first", "second")
    assert GRAPH.arguments == {"mandatory": "first", "optional": "second"}
    example.to_matplotlib(optional="foo", mandatory="bar")
    assert GRAPH.arguments == {"mandatory": "bar", "optional": "foo"}


def test_arguments_passed_by_to_image():
    example = WithArguments()
    example.to_image("only mandatory")
    assert GRAPH.arguments == {"mandatory": "only mandatory", "optional": None}
    example.to_image("first", "second", filename="example.png")
    assert GRAPH.arguments == {"mandatory": "first", "optional": "second"}
    example.to_image(optional="foo", mandatory="bar")
    assert GRAPH.arguments == {"mandatory": "bar", "optional": "foo"}


class MultipleGraphs(graph.Mixin):
    _path = Path("./relative_path")

    def to_graph(self):
        series = [graph.Series([1], [2], "foo"), graph.Series([3], [4], "bar")]
        return {
            "first": graph.Graph(graph.Series([5], [6], "ignored")),
            "second": graph.Graph(series),
        }


def test_multiple_graphs_merged_by_plot():
    example = MultipleGraphs()
    result = example.plot()
    assert len(result) == 3
    assert result[0].label == "first"
    assert result[1].label == "second foo"
    assert result[2].label == "second bar"


class Documented(graph.Mixin):
    _path = Path("folder")

    def to_graph(self, selection: str | None = None, *, width: float = 0.5):
        """Draw the example.

        Parameters
        ----------
        selection
            Choose what is drawn.
        width
            The width of the lines.

        Returns
        -------
        -
            Not part of the parameters.
        """


FORWARDED = ("plot", "to_plotly", "to_matplotlib", "to_frame")


@pytest.mark.parametrize("name", FORWARDED)
def test_signature_shows_arguments_of_to_graph(name):
    signature = inspect.signature(getattr(Documented, name))
    expected = inspect.signature(Documented.to_graph)
    assert signature.parameters == expected.parameters
    generic = inspect.signature(getattr(graph.Mixin, name))
    assert signature.return_annotation == generic.return_annotation
    bound = inspect.signature(getattr(Documented(), name))
    assert list(bound.parameters) == ["selection", "width"]


@pytest.mark.parametrize("name", FORWARDED)
def test_documentation_describes_parameters_of_to_graph(name):
    documentation = inspect.getdoc(getattr(Documented, name))
    generic = inspect.getdoc(getattr(graph.Mixin, name))
    assert documentation.splitlines()[0] == generic.splitlines()[0]
    assert "selection\n    Choose what is drawn." in documentation
    assert "width\n    The width of the lines." in documentation
    assert documentation.count("Parameters\n----------") == 1
    assert "*args" not in documentation
    assert "Not part of the parameters" not in documentation
    assert ("Returns\n-------" in documentation) == ("Returns\n-------" in generic)


def test_annotations_given_as_strings_are_resolved():
    # they refer to the module of to_graph, where the names may differ
    class Postponed(graph.Mixin):
        def to_graph(self, path: "Path | None" = None, other: "Undefined" = None):
            pass

    parameters = inspect.signature(Postponed.plot).parameters
    assert parameters["path"].annotation == Path | None
    assert parameters["other"].annotation == "Undefined"


def test_generic_routines_are_not_modified():
    assert list(inspect.signature(graph.Mixin.plot).parameters) == [
        "self",
        "args",
        "kwargs",
    ]
    assert "*args" in graph.Mixin.plot.__doc__


@pytest.mark.parametrize("name", FORWARDED)
def test_undocumented_to_graph_leaves_no_wrong_parameters(name):
    documentation = inspect.getdoc(getattr(WithArguments, name))
    assert "Parameters\n----------" not in documentation
    assert list(inspect.signature(getattr(WithArguments, name)).parameters) == [
        "self",
        "mandatory",
        "optional",
    ]


def test_specialized_routine_is_kept():
    class Specialized(Documented):
        def plot(self, color):
            "Specialized plot."

        def to_graph(self, color):
            "Specialized graph."

    class Child(Specialized):
        def to_graph(self, other):
            "Another graph."

    assert Specialized.plot.__doc__ == Child.plot.__doc__ == "Specialized plot."
    assert list(inspect.signature(Child.to_frame).parameters) == ["self", "other"]


def test_routine_can_be_disabled():
    class Disabled(graph.Mixin):
        to_frame = None

        def to_graph(self, selection):
            pass

    assert Disabled.to_frame is None
    assert list(inspect.signature(Disabled.plot).parameters) == ["self", "selection"]


def test_routines_belong_to_the_class_that_documents_them():
    assert pickle.loads(pickle.dumps(Documented.plot)) is Documented.plot
    assert Documented.plot.__qualname__ == "Documented.plot"
    assert Documented.plot is not ExampleGraph.plot
