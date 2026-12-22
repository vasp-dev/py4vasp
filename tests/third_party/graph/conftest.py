# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import numpy as np
import pytest

from py4vasp._third_party.graph import Contour, Series
from py4vasp._third_party.graph import graph as graph_module
from py4vasp._util import slicing


@pytest.fixture
def parabola():
    x = np.linspace(0, 2, 50)
    return Series(x=x, y=x**2, label="parabola")


@pytest.fixture
def sine():
    x = np.linspace(0, np.pi, 50)
    return Series(x=x, y=np.sin(x), label="sine", marker="o")


@pytest.fixture
def two_lines():
    x = np.linspace(0, 3, 30)
    y = np.linspace((0, 4), (1, 3), 30).T
    return Series(x=x, y=y, label="two lines")


@pytest.fixture
def fatband():
    x = np.linspace(-1, 1, 40)
    return Series(x=x, y=np.abs(x), weight=x**2, label="fatband")


@pytest.fixture
def two_fatbands():
    x = np.linspace(0, 3, 30)
    y = np.array((x**2, x**3))
    weight = np.sqrt(y)
    return Series(x=x, y=y, weight=weight, label="two fatbands")


@pytest.fixture
def non_numpy():
    x = (1, 2, 3)
    y = (4, 5, 6)
    return Series(x, y), Series(list(x), list(y))


@pytest.fixture
def rectangle_contour():
    return Contour(
        data=np.linspace(0, 10, 20 * 18).reshape((20, 18)),
        lattice=slicing.Plane(np.diag([4.0, 3.6]), cut="c"),
        label="rectangle contour",
        isolevels=True,
    )


@pytest.fixture
def tilted_contour():
    return Contour(
        data=np.linspace(0, 5, 16 * 20).reshape((16, 20)),
        lattice=slicing.Plane(np.array([[2, 3], [2, -3]]), cut="b"),
        label="tilted contour",
        supercell=(2, 1),
        show_cell=False,
    )


@pytest.fixture
def tilted_contour_with_sin_cos():
    xvals = np.linspace(0, 2.0 * np.pi, 16, endpoint=False)
    yvals = np.linspace(0, 2.0 * np.pi, 20, endpoint=False)
    X, Y = np.meshgrid(xvals, yvals)
    Z = np.sin(X + np.pi / 4) * np.cos(Y + np.pi / 4)
    return Contour(
        data=Z,
        lattice=slicing.Plane(np.array([[2, 4], [2, -4]]), cut="b"),
        label="tilted contour",
        supercell=(2, 2),
        show_cell=False,
    )


@pytest.fixture
def simple_quiver():
    return Contour(
        data=np.array([[(y, x) for x in range(3)] for y in range(5)]).T,
        lattice=slicing.Plane(np.diag((3, 5)), cut="a"),
        label="quiver plot",
        scale_arrows=1.7,
    )


@pytest.fixture
def dense_quiver():
    return Contour(
        data=np.linspace(-4, 2, 2 * 41 * 25).reshape((2, 41, 25)),
        lattice=slicing.Plane(np.diag((4, 2)), cut="b"),
        supercell=(2, 3),
        label="quiver plot",
        scale_arrows=0.5,
    )


@pytest.fixture
def complex_quiver():
    return Contour(
        data=np.linspace(-3, 3, 2 * 12 * 10).reshape((2, 12, 10)),
        lattice=slicing.Plane([[3, 2], [-3, 2]]),  # cut not set
        label="quiver plot",
        supercell=(3, 2),
    )


@pytest.fixture(autouse=True)
def forget_failed_image_export(monkeypatch):
    # to_image remembers for the rest of the session that plotly cannot export images
    monkeypatch.setattr(graph_module._PlotlyExport, "failure", None)
