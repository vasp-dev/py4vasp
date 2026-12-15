# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import pytest

from py4vasp import demo, exception
from py4vasp._util.describe import Combination, _frames, _missing, combinable


@pytest.fixture(scope="module")
def calculation(tmp_path_factory):
    return demo.calculation(tmp_path_factory.mktemp("combinable") / "data")


def routines(combinations):
    return {(entry["quantity"], entry["method"]) for entry in combinations}


def test_views_add_to_views(calculation):
    actual = routines(combinable(calculation, "structure", "to_view"))
    expected = {
        ("density", "to_view"),
        ("force", "to_view"),
        ("phonon.mode", "to_view"),
    }
    assert expected <= actual
    assert all(method == "to_view" for _, method in actual)


def test_contour_quiver_and_stm_add_to_each_other(calculation):
    actual = routines(combinable(calculation, "density", "to_contour"))
    assert actual == {
        ("current_density", "to_contour"),
        ("current_density", "to_quiver"),
        ("nics", "to_contour"),
        ("partial_density", "to_stm"),
        ("potential", "to_contour"),
    }


def test_other_routines_of_the_same_quantity_are_offered(calculation):
    actual = routines(combinable(calculation, "current_density", "to_quiver"))
    assert ("current_density", "to_contour") in actual


@pytest.mark.parametrize(
    "quantity, method",
    (("dos", "to_graph"), ("dos", "plot"), ("optics", "absorption")),
)
def test_line_plots_are_not_combined(calculation, quantity, method):
    assert combinable(calculation, quantity, method) == []


def test_routine_whose_result_does_not_add_combines_with_nothing(calculation):
    assert combinable(calculation, "structure", "read") == []


def test_leaves_out_itself_and_unavailable_routines(calculation):
    actual = routines(combinable(calculation, "structure", "plot"))
    assert ("structure", "to_view") not in actual
    assert ("local_moment", "to_view") not in actual  # the demo has no local moments


def test_plot_is_offered_as_the_routine_it_calls(calculation):
    actual = routines(combinable(calculation, "density", "to_view"))
    assert ("structure", "to_view") in actual
    assert not any(method == "plot" for _, method in actual)


@pytest.mark.parametrize(
    "quantity, method", (("no_such", "to_view"), ("dos", "no_such"))
)
def test_unknown_quantity_or_method(calculation, quantity, method):
    with pytest.raises(exception.IncorrectUsage):
        combinable(calculation, quantity, method)


def test_every_combination_has_the_keys_of_its_typed_dictionary(calculation):
    for entry in combinable(calculation, "structure", "to_view"):
        keys = set(entry)
        assert Combination.__required_keys__ <= keys <= set(Combination.__annotations__)


def by_routine(combinations):
    return {(entry["quantity"], entry["method"]): entry for entry in combinations}


def test_arguments_both_routines_take_are_shared(calculation):
    arguments = {"c": 0.5, "supercell": 2, "normal": "x"}
    combinations = combinable(calculation, "density", "to_contour", arguments=arguments)
    actual = by_routine(combinations)
    assert actual["current_density", "to_quiver"]["arguments"] == arguments
    assert actual["partial_density", "to_stm"]["arguments"] == {"supercell": 2}


def test_arguments_only_the_current_routine_takes_are_not_shared(calculation):
    arguments = {"ion_types": ["Ba", "Ti", "O"], "supercell": [2, 1, 1]}
    combinations = combinable(calculation, "structure", "to_view", arguments=arguments)
    actual = by_routine(combinations)
    assert actual["density", "to_view"]["arguments"] == {"supercell": [2, 1, 1]}


def test_without_arguments_none_are_shared(calculation):
    for entry in combinable(calculation, "structure", "to_view"):
        assert entry["arguments"] == {}


@pytest.mark.parametrize("source", ("tau", "kinetic_energy"))
def test_source_of_the_same_name_is_shared(tmp_path, source):
    calculation = demo.calculation(tmp_path / "data", selection="noncollinear")
    combinations = combinable(calculation, "density", "to_contour", source=source)
    actual = by_routine(combinations)
    assert actual["density", "to_quiver"]["source"] == "tau"
    assert actual["potential", "to_quiver"]["source"] == "default"


def test_without_the_source_the_first_one_with_data_is_read(calculation):
    actual = by_routine(combinable(calculation, "density", "to_contour"))
    assert actual["current_density", "to_quiver"]["source"] == "nmr"
    assert actual["potential", "to_contour"]["source"] == "default"


def test_unknown_source(calculation):
    with pytest.raises(exception.IncorrectUsage, match="kpoints_opt") as error:
        combinable(calculation, "density", "to_contour", source="kpoints_opt")
    assert error.value.field == "source"


def test_fields_the_shared_arguments_leave_empty_are_missing(calculation):
    actual = by_routine(combinable(calculation, "partial_density", "to_stm"))
    assert actual["density", "to_contour"]["missing"] == ["cut"]


def test_shared_arguments_fill_the_fields(calculation):
    arguments = {"c": 0.5}
    for entry in combinable(calculation, "density", "to_contour", arguments=arguments):
        assert entry["missing"] == []


def test_required_argument_is_missing_by_its_name():
    fields = [
        {"name": "laser", "required": True},
        {"name": "width", "required": False},
        {"name": "selection", "required": True},
    ]
    description = {"fields": fields, "groups": {}}
    assert _missing(description, {}) == ["laser", "selection"]
    assert _missing(description, {"laser": 2.0}) == ["selection"]


@pytest.mark.parametrize("steps, shared", (("2:8", "2:8"), (3, "3")))
def test_routines_with_steps_share_them(calculation, steps, shared):
    actual = by_routine(combinable(calculation, "structure", "to_view", steps=steps))
    assert actual["force", "to_view"]["steps"] == shared
    assert actual["force", "to_view"]["current_steps"] is None


@pytest.mark.parametrize("steps", ("2:8", "3"))
def test_steps_combine_with_a_single_frame_at_the_last_step(calculation, steps):
    actual = by_routine(combinable(calculation, "structure", "to_view", steps=steps))
    assert actual["density", "to_view"]["steps"] is None
    assert actual["density", "to_view"]["current_steps"] == "-1"


@pytest.mark.parametrize("steps", (None, "-1", "11", "11:12", -1))
def test_last_step_combines_with_a_single_frame(calculation, steps):
    actual = by_routine(combinable(calculation, "structure", "to_view", steps=steps))
    assert actual["density", "to_view"]["current_steps"] is None


def test_single_frame_combines_with_the_last_step(calculation):
    actual = by_routine(combinable(calculation, "density", "to_view"))
    assert actual["structure", "to_view"]["steps"] == "-1"
    assert actual["structure", "to_view"]["current_steps"] is None


def test_sources_of_different_lengths_combine_at_the_last_step(calculation):
    # the structure of the exciton holds 4 steps, the forces 12
    combinations = combinable(
        calculation, "structure", "to_view", source="exciton", steps="1:3"
    )
    actual = by_routine(combinations)
    assert actual["force", "to_view"]["steps"] == "-1"
    assert actual["force", "to_view"]["current_steps"] == "-1"


@pytest.mark.parametrize(
    "quantity, steps", (("structure", "12"), ("structure", "2::0"), ("density", "0"))
)
def test_steps_are_checked_like_call(calculation, quantity, steps):
    with pytest.raises(exception.IncorrectUsage) as error:
        combinable(calculation, quantity, "to_view", steps=steps)
    assert error.value.field == "steps"


def test_frames_count_back_from_the_last_step():
    assert _frames(None, None, None) == (-1,)
    assert _frames("slice", "2:4", 12) == (-10, -9)
    assert _frames("single", "3", 12) == (-9,)
    assert _frames("single", "2:4", 12) is None
    assert _frames("slice", "12", 12) is None
    assert _frames("slice", "-1", None) is None
