# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
import types
from unittest.mock import patch

import numpy as np
import pytest

from py4vasp import exception
from py4vasp._calculation.dielectric_function import (
    DielectricFunction,
    DielectricFunctionHandler,
)
from py4vasp._raw.definition import unique_selections
from py4vasp._raw.models import DielectricFunctionModel

# The sources read accepts. Taken from the schema rather than spelled out, so this stays
# the same list the dispatcher checks a selection against when VASP gains a new source.
SOURCES = list(unique_selections("dielectric_function"))


@pytest.fixture
def electronic(raw_data):
    raw_electronic = raw_data.dielectric_function("electron")
    electronic = DielectricFunction.from_data(raw_electronic)
    electronic.ref = types.SimpleNamespace()
    electronic.ref.raw_data = raw_electronic
    electronic.ref.energies = raw_electronic.energies
    to_complex = lambda data: data[..., 0] + 1j * data[..., 1]
    electronic.ref.dielectric_function = to_complex(raw_electronic.dielectric_function)
    electronic.ref.current_current = to_complex(raw_electronic.current_current)
    return electronic


@pytest.fixture
def ionic(raw_data):
    raw_ionic = raw_data.dielectric_function("ion")
    ionic = DielectricFunction.from_data(raw_ionic)
    ionic.ref = types.SimpleNamespace()
    ionic.ref.raw_data = raw_ionic
    ionic.ref.energies = raw_ionic.energies
    to_complex = lambda data: data[..., 0] + 1j * data[..., 1]
    ionic.ref.dielectric_function = to_complex(raw_ionic.dielectric_function)
    ionic.ref.q_point = raw_ionic.q_point
    return ionic


@pytest.fixture
def q_point(raw_data):
    raw_q_point = raw_data.dielectric_function("q_point")
    q_point = DielectricFunction.from_data(raw_q_point)
    q_point.ref = types.SimpleNamespace()
    q_point.ref.energies = raw_q_point.energies
    to_complex = lambda data: data[..., 0] + 1j * data[..., 1]
    q_point.ref.dielectric_function = to_complex(raw_q_point.dielectric_function)
    q_point.ref.q_point = raw_q_point.q_point
    return q_point


def test_electronic_read(electronic, Assert):
    check_dielectric_read(electronic, Assert)


def test_ionic_read(ionic, Assert):
    check_dielectric_read(ionic, Assert)


def test_q_point_read(q_point, Assert):
    check_dielectric_read(q_point, Assert)


def check_dielectric_read(dielectric_function, Assert):
    for method in (dielectric_function.read, dielectric_function.to_dict):
        actual = method()
        reference = dielectric_function.ref
        Assert.allclose(actual["energies"], reference.energies)
        Assert.allclose(actual["dielectric_function"], reference.dielectric_function)
        if hasattr(reference, "current_current"):
            Assert.allclose(actual["current_current"], reference.current_current)
        else:
            assert "current_current" not in actual
        if hasattr(reference, "q_point"):
            Assert.allclose(actual["q_point"], reference.q_point)
        else:
            assert "q_point" not in actual


def test_electronic_read_default_is_unchanged(electronic, Assert):
    # selecting a direction must not change what a bare read returns, or every script
    # that indexes the 3x3 tensor breaks silently
    actual = electronic.read()
    assert actual["dielectric_function"].shape == (3, 3, len(electronic.ref.energies))
    Assert.allclose(actual["dielectric_function"], electronic.ref.dielectric_function)
    Assert.allclose(actual["current_current"], electronic.ref.current_current)


def test_electronic_read_direction(electronic, Assert):
    check_read_direction(electronic, Assert)


def test_ionic_read_direction(ionic, Assert):
    check_read_direction(ionic, Assert)


def check_read_direction(dielectric_function, Assert):
    tensor = dielectric_function.ref.dielectric_function
    energies = dielectric_function.ref.energies
    for method in (dielectric_function.read, dielectric_function.to_dict):
        isotropic_average = method("isotropic")
        assert sorted(isotropic_average) == ["energies", "isotropic"]
        Assert.allclose(isotropic_average["energies"], energies)
        Assert.allclose(isotropic_average["isotropic"], isotropic(tensor))
        for direction in ("xx", "yy", "zz", "xy", "yz", "xz"):
            single = method(direction)
            assert sorted(single) == ["energies", direction]
            Assert.allclose(single[direction], get_direction(tensor, direction))
        # several directions at once, the way the plot routine already accepts them
        several = method("xx, yy")
        assert sorted(several) == ["energies", "xx", "yy"]
        Assert.allclose(several["xx"], get_direction(tensor, "xx"))
        Assert.allclose(several["yy"], get_direction(tensor, "yy"))


def test_read_complex_part(electronic, Assert):
    # selections() advertises the complex entry for read as well as for plot, so every
    # one of its values has to come back as the real spectrum of that part
    tensor = electronic.ref.dielectric_function
    Assert.allclose(electronic.read("Re")["Re"], isotropic(tensor).real)
    Assert.allclose(electronic.read("real")["Re"], isotropic(tensor).real)
    Assert.allclose(electronic.read("Im")["Im"], isotropic(tensor).imag)
    Assert.allclose(electronic.read("imag")["Im"], isotropic(tensor).imag)
    xx = get_direction(tensor, "xx")
    Assert.allclose(electronic.read("xx(Re)")["Re_xx"], xx.real)
    Assert.allclose(electronic.read("xx(Im)")["Im_xx"], xx.imag)


def test_read_complex_part_of_a_qpoint(q_point, Assert):
    # a dielectric function at finite q has no tensor, so the complex entry is the only
    # thing besides the source that its selections() offers for read
    spectrum = q_point.ref.dielectric_function
    Assert.allclose(q_point.read("Re")["Re"], spectrum.real)
    Assert.allclose(q_point.read("imag")["Im"], spectrum.imag)


def test_read_direction_keeps_the_complex_value(electronic, Assert):
    # the selector treats real and imaginary as two more choices to average over, so a
    # spectrum that forgot to select both comes back as their mean and loses the phase
    spectrum = electronic.read("xx")["xx"]
    assert np.iscomplexobj(spectrum)
    Assert.allclose(spectrum, get_direction(electronic.ref.dielectric_function, "xx"))


@dataclasses.dataclass
class Plot:
    x: np.ndarray
    y: np.ndarray
    label: str


def test_electronic_plot_default(electronic, Assert):
    plots = [
        Plot(
            x=electronic.ref.energies,
            y=isotropic(electronic.ref.dielectric_function).real,
            label=expected_plot_name("Re", "isotropic", "density"),
        ),
        Plot(
            x=electronic.ref.energies,
            y=isotropic(electronic.ref.dielectric_function).imag,
            label=expected_plot_name("Im", "isotropic", "density"),
        ),
    ]
    fig = electronic.plot()
    check_figure_contains_plots(fig, plots, Assert)


def test_ionic_plot_default(ionic, Assert):
    plots = [
        Plot(
            x=ionic.ref.energies,
            y=isotropic(ionic.ref.dielectric_function).real,
            label=expected_plot_name("Re", "isotropic"),
        ),
        Plot(
            x=ionic.ref.energies,
            y=isotropic(ionic.ref.dielectric_function).imag,
            label=expected_plot_name("Im", "isotropic"),
        ),
    ]
    fig = ionic.plot()
    check_figure_contains_plots(fig, plots, Assert)


def test_q_point_plot_default(q_point, Assert):
    plots = [
        Plot(
            x=q_point.ref.energies,
            y=q_point.ref.dielectric_function.real,
            label=expected_plot_name("Re", "q=[0,1/3,0.707]"),
        ),
        Plot(
            x=q_point.ref.energies,
            y=q_point.ref.dielectric_function.imag,
            label=expected_plot_name("Im", "q=[0,1/3,0.707]"),
        ),
    ]
    fig = q_point.plot()
    check_figure_contains_plots(fig, plots, Assert)


def test_electronic_plot_component(electronic, Assert):
    density_plots = [
        Plot(
            x=electronic.ref.energies,
            y=isotropic(electronic.ref.dielectric_function).real,
            label=expected_plot_name("Re", "isotropic", "density"),
        ),
        Plot(
            x=electronic.ref.energies,
            y=isotropic(electronic.ref.dielectric_function).imag,
            label=expected_plot_name("Im", "isotropic", "density"),
        ),
    ]
    current_plots = [
        Plot(
            x=electronic.ref.energies,
            y=isotropic(electronic.ref.current_current).real,
            label=expected_plot_name("Re", "isotropic", "current"),
        ),
        Plot(
            x=electronic.ref.energies,
            y=isotropic(electronic.ref.current_current).imag,
            label=expected_plot_name("Im", "isotropic", "current"),
        ),
    ]
    fig = electronic.plot("density")
    check_figure_contains_plots(fig, density_plots, Assert)
    fig = electronic.plot("current")
    check_figure_contains_plots(fig, current_plots, Assert)


def test_electronic_plot_direction(electronic, Assert):
    directions = ("xx", "yy", "zz", "xy", "yz", "xz")
    for direction in directions:
        reference = get_direction(electronic.ref.dielectric_function, direction)
        plots = [
            Plot(
                x=electronic.ref.energies,
                y=reference.real,
                label=expected_plot_name("Re", direction, "density"),
            ),
            Plot(
                x=electronic.ref.energies,
                y=reference.imag,
                label=expected_plot_name("Im", direction, "density"),
            ),
        ]
        fig = electronic.plot(direction)
        check_figure_contains_plots(fig, plots, Assert)


def test_ionic_plot_direction(ionic, Assert):
    directions = ("xx", "yy", "zz", "xy", "yz", "xz")
    for direction in directions:
        reference = get_direction(ionic.ref.dielectric_function, direction)
        plots = [
            Plot(
                x=ionic.ref.energies,
                y=reference.real,
                label=expected_plot_name("Re", direction),
            ),
            Plot(
                x=ionic.ref.energies,
                y=reference.imag,
                label=expected_plot_name("Im", direction),
            ),
        ]
        fig = ionic.plot(direction)
        check_figure_contains_plots(fig, plots, Assert)


def test_electronic_plot_real_or_imag(electronic, Assert):
    real_plot = Plot(
        x=electronic.ref.energies,
        y=isotropic(electronic.ref.dielectric_function).real,
        label=expected_plot_name("Re", "isotropic", "density"),
    )
    imag_plot = Plot(
        x=electronic.ref.energies,
        y=isotropic(electronic.ref.dielectric_function).imag,
        label=expected_plot_name("Im", "isotropic", "density"),
    )
    for real in ("real", "Re"):
        fig = electronic.plot(real)
        check_figure_contains_plots(fig, [real_plot], Assert)
    for imag in ("imaginary", "imag", "Im"):
        fig = electronic.plot(imag)
        check_figure_contains_plots(fig, [imag_plot], Assert)


def test_ionic_plot_real_or_imag(ionic, Assert):
    real_plot = Plot(
        x=ionic.ref.energies,
        y=isotropic(ionic.ref.dielectric_function).real,
        label=expected_plot_name("Re", "isotropic"),
    )
    imag_plot = Plot(
        x=ionic.ref.energies,
        y=isotropic(ionic.ref.dielectric_function).imag,
        label=expected_plot_name("Im", "isotropic"),
    )
    for real in ("real", "Re"):
        fig = ionic.plot(real)
        check_figure_contains_plots(fig, [real_plot], Assert)
    for imag in ("imaginary", "imag", "Im"):
        fig = ionic.plot(imag)
        check_figure_contains_plots(fig, [imag_plot], Assert)


def test_electronic_plot_nested(electronic, Assert):
    plots = [
        Plot(
            x=electronic.ref.energies,
            y=get_direction(electronic.ref.dielectric_function, "xx").real,
            label=expected_plot_name("Re", "xx", "density"),
        ),
        Plot(
            x=electronic.ref.energies,
            y=get_direction(electronic.ref.current_current, "xy").imag,
            label=expected_plot_name("Im", "xy", "current"),
        ),
        Plot(
            x=electronic.ref.energies,
            y=get_direction(electronic.ref.current_current, "yz").imag,
            label=expected_plot_name("Im", "yz", "current"),
        ),
        Plot(
            x=electronic.ref.energies,
            y=isotropic(electronic.ref.dielectric_function).real,
            label=expected_plot_name("Re", "isotropic", "density"),
        ),
        Plot(
            x=electronic.ref.energies,
            y=isotropic(electronic.ref.current_current).real,
            label=expected_plot_name("Re", "isotropic", "current"),
        ),
    ]
    selection = "density(Re(xx)) Im(current(xy,yz)) Re(density,current)"
    fig = electronic.plot(selection)
    check_figure_contains_plots(fig, plots, Assert)


def test_ionic_plot_nested(ionic, Assert):
    plots = [
        Plot(
            x=ionic.ref.energies,
            y=get_direction(ionic.ref.dielectric_function, "xx").real,
            label=expected_plot_name("Re", "xx"),
        ),
        Plot(
            x=ionic.ref.energies,
            y=get_direction(ionic.ref.dielectric_function, "xx").imag,
            label=expected_plot_name("Im", "xx"),
        ),
        Plot(
            x=ionic.ref.energies,
            y=get_direction(ionic.ref.dielectric_function, "zz").real,
            label=expected_plot_name("Re", "zz"),
        ),
        Plot(
            x=ionic.ref.energies,
            y=get_direction(ionic.ref.dielectric_function, "zz").imag,
            label=expected_plot_name("Im", "zz"),
        ),
    ]
    selection = "xx zz(Re,Im)"
    fig = ionic.plot(selection)
    check_figure_contains_plots(fig, plots, Assert)


def test_incorrect_direction_raises_error(electronic):
    with pytest.raises(exception.IncorrectUsage):
        electronic.plot("incorrect")
    with pytest.raises(exception.IncorrectUsage):
        electronic.read("incorrect")


def test_absent_component_raises_error(ionic):
    # an ionic dielectric function has no current-current correlation, and selections()
    # says so. Offering it anyway indexes past the component axis, which the averaging
    # selector answers with NaN rather than an error -- silent, and wrong.
    assert ionic.selections()["components"] == ["density"]
    with pytest.raises(exception.IncorrectUsage):
        ionic.read("current")
    with pytest.raises(exception.IncorrectUsage):
        ionic.plot("current")


def test_component_selection_for_qpoint_raises_error(q_point):
    # a dielectric function at finite q is a scalar, so it has no direction to select
    with pytest.raises(exception.IncorrectUsage):
        q_point.plot("xx")
    with pytest.raises(exception.IncorrectUsage):
        q_point.read("xx")


def isotropic(tensor):
    return np.trace(tensor) / 3


def get_direction(tensor, direction):
    lookup = {"x": 0, "y": 1, "z": 2}
    i = lookup[direction[0]]
    j = lookup[direction[1]]
    return 0.5 * (tensor[i, j] + tensor[j, i])


def expected_plot_name(real_or_imag, direction, component=None):
    parts = (real_or_imag,)
    if component is not None:
        parts += (component,)
    if direction != "isotropic":
        parts += (direction,)
    return "_".join(parts)


def check_figure_contains_plots(fig, references, Assert):
    assert fig.xlabel == "Energy (eV)"
    assert fig.ylabel == "dielectric function ϵ"
    assert len(fig.series) == len(references)
    for data, ref in zip(fig.series, references):
        Assert.allclose(data.x, ref.x)
        Assert.allclose(data.y, ref.y)
        assert data.label == ref.label


@patch.object(DielectricFunction, "to_graph")
def test_electronic_to_plotly(mock_plot, electronic):
    fig = electronic.to_plotly("selection")
    mock_plot.assert_called_once_with("selection")
    graph = mock_plot.return_value
    graph.to_plotly.assert_called_once()
    assert fig == graph.to_plotly.return_value


def test_electronic_to_image(electronic):
    check_to_image(electronic, None, "dielectric_function.png")
    custom_filename = "custom.jpg"
    check_to_image(electronic, custom_filename, custom_filename)


def test_ionic_to_image(ionic):
    check_to_image(ionic, None, "dielectric_function.png")
    custom_filename = "custom.jpg"
    check_to_image(ionic, custom_filename, custom_filename)


def check_to_image(dielectric_function, filename_argument, expected_filename):
    with patch.object(DielectricFunction, "plot") as plot:
        dielectric_function.to_image("args", filename=filename_argument, key="word")
        plot.assert_called_once_with("args", key="word")
        fig = plot.return_value
        expected_path = dielectric_function.path / expected_filename
        fig.to_image.assert_called_once_with(expected_path, backend="auto")


def test_electronic_selections(electronic):
    assert electronic.selections() == {
        "dielectric_function": SOURCES,
        "components": ["density", "current"],
        "directions": ["isotropic", "xx", "yy", "zz", "xy", "xz", "yz"],
        "complex": ["real", "Re", "imag", "Im"],
    }


def test_ionic_selections(ionic):
    assert ionic.selections() == {
        "dielectric_function": SOURCES,
        "components": ["density"],
        "directions": ["isotropic", "xx", "yy", "zz", "xy", "xz", "yz"],
        "complex": ["real", "Re", "imag", "Im"],
    }


def test_q_point_selections(q_point):
    # a dielectric function at finite q carries no tensor, so it offers no direction to
    # select -- but read still takes a source, which is the selection users need to find
    assert q_point.selections() == {
        "dielectric_function": SOURCES,
        "complex": ["real", "Re", "imag", "Im"],
    }


def test_electronic_print(electronic, format_):
    actual, _ = format_(electronic)
    reference = f"""\
dielectric function:
    energies: [0.00, 1.00] 50 points
    components: density, current
    directions: isotropic, xx, yy, zz, xy, xz, yz"""
    assert actual == {"text/plain": reference}


def test_ionic_print(ionic, format_):
    actual, _ = format_(ionic)
    reference = f"""\
dielectric function:
    energies: [0.00, 1.00] 50 points
    directions: isotropic, xx, yy, zz, xy, xz, yz"""
    assert actual == {"text/plain": reference}


def test_q_point_print(q_point, format_):
    actual, _ = format_(q_point)
    reference = f"""\
dielectric function:
    energies: [0.00, 2.00] 50 points
    q-point: [0.000, 0.333, 0.707]"""
    assert actual == {"text/plain": reference}


def _check_to_database(dielectric_function):
    handler = DielectricFunctionHandler.from_data(dielectric_function.ref.raw_data)
    db_data: DielectricFunctionModel = handler.to_database()
    assert isinstance(db_data, DielectricFunctionModel)
    assert db_data.energy_min == float(np.min(dielectric_function.ref.energies))
    assert db_data.energy_max == float(np.max(dielectric_function.ref.energies))

    for fld in dataclasses.fields(DielectricFunctionModel):
        if fld.name.startswith("__"):
            assert isinstance(getattr(db_data, fld.name), str)
        elif fld.name.endswith("index"):
            assert isinstance(getattr(db_data, fld.name), int)
        else:
            assert getattr(db_data, fld.name) is None or isinstance(
                getattr(db_data, fld.name), float
            )


def test_to_database_electronic(electronic):
    _check_to_database(electronic)


def test_to_database_ionic(ionic):
    _check_to_database(ionic)


def test_print_writes_to_stdout(electronic, capsys):
    assert electronic.print() is None
    assert capsys.readouterr().out == str(electronic) + "\n"


def test_factory_methods(raw_data, check_factory_methods):
    data = raw_data.dielectric_function("electron")
    check_factory_methods(DielectricFunction, data)
