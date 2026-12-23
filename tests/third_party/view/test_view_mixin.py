# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import inspect
from unittest.mock import MagicMock

import pytest

from py4vasp._third_party import view

VIEW = MagicMock(spec=view.View)


class ExampleView(view.Mixin):
    def to_view(self):
        VIEW.reset_mock()
        return VIEW


def test_is_abstract_class():
    with pytest.raises(TypeError):
        view.Mixin()


def test_plot_wraps_to_view():
    example = ExampleView()
    assert example.plot() == example.to_view()


def test_converting_view_to_ngl():
    example = ExampleView()
    widget = example.to_ngl()
    VIEW.to_ngl.assert_called_once_with()
    assert widget == VIEW.to_ngl.return_value


class WithArguments(view.Mixin):
    def to_view(self, mandatory, optional=None):
        VIEW.reset_mock()
        VIEW.arguments = {"mandatory": mandatory, "optional": optional}
        return VIEW


def test_arguments_passed_by_plot():
    example = WithArguments()
    view = example.plot("only mandatory")
    assert view.arguments == {"mandatory": "only mandatory", "optional": None}
    view = example.plot("first", "second")
    assert view.arguments == {"mandatory": "first", "optional": "second"}
    view = example.plot(optional="foo", mandatory="bar")
    assert view.arguments == {"mandatory": "bar", "optional": "foo"}


def test_arguments_passed_by_to_ngl():
    example = WithArguments()
    example.to_ngl("only mandatory")
    assert VIEW.arguments == {"mandatory": "only mandatory", "optional": None}
    example.to_ngl("first", "second")
    assert VIEW.arguments == {"mandatory": "first", "optional": "second"}
    example.to_ngl(optional="foo", mandatory="bar")
    assert VIEW.arguments == {"mandatory": "bar", "optional": "foo"}


class Documented(view.Mixin):
    def to_view(self, supercell: int | None = None, **user_options):
        """Show the example.

        Parameters
        ----------
        supercell
            Replicate the cell.
        user_options
            Passed on.

        Returns
        -------
        View
            Not part of the parameters.
        """


FORWARDED = ("plot", "to_ngl", "to_vasp_viewer")


@pytest.mark.parametrize("name", FORWARDED)
def test_signature_shows_arguments_of_to_view(name):
    signature = inspect.signature(getattr(Documented, name))
    expected = inspect.signature(Documented.to_view)
    assert signature.parameters == expected.parameters
    generic = inspect.signature(getattr(view.Mixin, name))
    assert signature.return_annotation == generic.return_annotation


@pytest.mark.parametrize("name", FORWARDED)
def test_documentation_describes_parameters_of_to_view(name):
    documentation = inspect.getdoc(getattr(Documented, name))
    generic = inspect.getdoc(getattr(view.Mixin, name))
    assert documentation.splitlines()[0] == generic.splitlines()[0]
    assert "supercell\n    Replicate the cell." in documentation
    assert "user_options\n    Passed on." in documentation
    assert documentation.count("Returns\n-------") == 1
    assert "Not part of the parameters" not in documentation
