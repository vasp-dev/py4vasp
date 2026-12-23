# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import os
import shutil
from unittest.mock import patch

import numpy as np
import pytest

from py4vasp._third_party.graph import Graph
from py4vasp._third_party.graph import graph as graph_module
from py4vasp.scripts import error_analysis


class ErrorAnalysis:
    def get_energy_error_per_atom(self):
        return np.array([0.1, 0.3, 0.2])

    def get_force_rmse(self):
        return np.array([0.4, 0.5, 0.6])

    def get_stress_rmse(self):
        return np.array([0.9, 0.7, 0.8])


def test_error_analysis():
    if shutil.which("error-analysis") is None:
        pytest.skip("error-analysis entry point not installed (py4vasp-core)")
    errcode = os.system("error-analysis --help")
    assert errcode == 0


def test_plot_without_browser(tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(graph_module._PlotlyExport, "failure", None)
    filename = tmp_path / "errors.pdf"
    no_browser = RuntimeError("Kaleido requires Google Chrome to be installed.")
    with patch("plotly.graph_objs.Figure.write_image", side_effect=no_browser):
        with pytest.warns(UserWarning, match="matplotlib"):
            error_analysis.make_plot(ErrorAnalysis(), pdf=True, graph_name=filename)
    assert filename.read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize("show", [False, True])
def test_plot_is_shown_only_on_request(show):
    with patch.object(Graph, "show") as show_graph:
        graph = error_analysis.make_plot(ErrorAnalysis(), show=show)
    assert show_graph.call_count == show
    assert graph.ylabel[0] == "error energy [eV/atom]"
    np.testing.assert_allclose([series.y for series in graph], reference_errors())


def reference_errors():
    analysis = ErrorAnalysis()
    return [
        analysis.get_energy_error_per_atom(),
        analysis.get_force_rmse(),
        analysis.get_stress_rmse(),
    ]
