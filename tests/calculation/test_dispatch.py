# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import contextlib
import copy
import dataclasses
import gc
import pathlib
import pickle
import pydoc
import shutil
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from py4vasp import Calculation, _calculation, calculation, demo, exception, raw
from py4vasp._calculation.dispatch import (
    _REGISTRY,
    ArchiveSource,
    DataSource,
    DictSource,
    FileSource,
    Group,
    SelectionContext,
    TemporarySource,
    _complete_sources,
    _dispatch,
    _missing_data_message,
    _missing_datasets,
    _parse_selections,
    _result_has_data,
    _substitute_remaining_selection,
    check_single_step,
    count_steps,
    data_available,
    make_group,
    merge_default,
    merge_graphs,
    merge_strings,
    merge_to_database,
    quantity,
    slice_steps,
)
from py4vasp._raw.definition import DEFAULT_FILE


@contextlib.contextmanager
def _isolated_registry():
    """Restore _REGISTRY to its original state after the block."""
    saved = {k: dict(v) if isinstance(v, dict) else v for k, v in _REGISTRY.items()}
    try:
        yield
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(saved)


class TestDataSource:
    def test_access_yields_raw_data(self):
        raw_data = {"eigenvalues": np.array([1, 2, 3])}
        source = DataSource(raw_data)
        with source.access("band") as data:
            assert data is raw_data

    def test_access_ignores_quantity_name(self):
        raw_data = {"eigenvalues": np.array([1, 2, 3])}
        source = DataSource(raw_data)
        with source.access("anything") as data:
            assert data is raw_data

    def test_access_ignores_selection(self):
        raw_data = {"eigenvalues": np.array([1, 2, 3])}
        source = DataSource(raw_data)
        with source.access("band", selection="up") as data:
            assert data is raw_data

    def test_data_is_closed_after_access(self, raw_data):
        # tests/conftest.py makes the data in memory behave like the one of an HDF5 file
        raw_dos = raw_data.dos("Sr2TiO4")
        with DataSource(raw_dos).access("dos") as raw:
            energies = raw.energies
            assert np.array_equal(energies, raw_dos.energies)
            loaded = energies[:]
        assert np.array_equal(loaded, raw_dos.energies)
        for read in (np.array, len, lambda data: data[0], lambda data: data.shape):
            with pytest.raises(RuntimeError, match="closed"):
                read(energies)

    def test_nested_data_is_closed_after_access(self, raw_data):
        raw_self_energy = raw_data.electron_phonon_self_energy("default")
        with DataSource(raw_self_energy).access("electron_phonon_self_energy") as raw:
            in_list = raw.fan[0]
            in_link = raw.chemical_potential.carrier_den
        for data in (in_list, in_link):
            with pytest.raises(RuntimeError, match="closed"):
                data[0]
        raw_self_energy.fan[0][0]  # the data of the test itself remains readable


class TestDictSource:
    def test_access_by_quantity_name(self):
        raw_band = {"eigenvalues": np.array([1, 2, 3])}
        source = DictSource({"band": raw_band})
        with source.access("band") as data:
            assert data is raw_band

    def test_access_by_quantity_and_selection(self):
        raw_band_up = {"eigenvalues": np.array([1, 2])}
        raw_band_down = {"eigenvalues": np.array([3, 4])}
        source = DictSource(
            {
                ("band", "up"): raw_band_up,
                ("band", "down"): raw_band_down,
            }
        )
        with source.access("band", selection="up") as data:
            assert data is raw_band_up
        with source.access("band", selection="down") as data:
            assert data is raw_band_down

    def test_access_falls_back_to_quantity_without_selection(self):
        raw_band = {"eigenvalues": np.array([1, 2, 3])}
        source = DictSource({"band": raw_band})
        with source.access("band", selection="nonexistent") as data:
            assert data is raw_band

    def test_access_with_none_selection_uses_quantity_name(self):
        raw_band = {"eigenvalues": np.array([1, 2, 3])}
        source = DictSource({"band": raw_band})
        with source.access("band", selection=None) as data:
            assert data is raw_band


class TestParseSelections:
    def test_schema_source_returns_source_name(self):
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "foo")
        assert result == [SelectionContext("foo", None)]

    def test_schema_source_with_remaining_in_outer_position(self):
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "foo(bar)")
        assert result == [SelectionContext("foo", "bar")]

    def test_schema_source_in_inner_position_same_result(self):
        # "bar(foo)" and "foo(bar)" must produce the same SelectionContext because
        # the schema lookup scans the whole tuple, not just position 0.
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "bar(foo)")
        assert result == [SelectionContext("foo", "bar")]

    def test_no_schema_match_becomes_remaining(self):
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "bar(baz)")
        assert result == [SelectionContext(None, "bar(baz)")]

    def test_bare_default_with_implicit_default_is_ambiguous(self):
        with patch(
            "py4vasp._calculation.dispatch.schema_selections",
            return_value=["default", "foo"],
        ):
            with pytest.raises(exception.IncorrectUsage):
                _parse_selections("test_qty", "default, baz")

    def test_multiple_children_are_grouped(self):
        # "foo(bar,baz)" yields two tuples from Tree that both resolve to source
        # "foo"; they must be grouped into one SelectionContext.
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "foo(bar,baz)")
        assert result == [SelectionContext("foo", "bar, baz")]

    def test_mixed_known_and_unknown_tokens(self):
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "foo, bar")
        assert result == [
            SelectionContext("foo", None),
            SelectionContext(None, "bar"),
        ]

    def test_source_matching_is_case_insensitive(self):
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "FOO(bar)")
        assert result == [SelectionContext("foo", "bar")]

    def test_operation_in_child_becomes_remaining(self):
        # "foo(bar + baz)" → source "foo", remaining is the combined expression.
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "foo(bar + baz)")
        assert result == [SelectionContext("foo", "bar + baz")]

    def test_range_notation_as_remaining(self):
        # "foo(bar:baz)" → source "foo", remaining is the range expression.
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "foo(bar:baz)")
        assert result == [SelectionContext("foo", "bar:baz")]

    def test_source_in_inner_with_range_parent(self):
        # "bar:baz(foo)" → 'foo' is the source; 'bar:baz' is the remaining range.
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["foo"]
        ):
            result = _parse_selections("test_qty", "bar:baz(foo)")
        assert result == [SelectionContext("foo", "bar:baz")]

    def test_explicit_default_groups_with_unnamed_source(self):
        # a part without a source reads the default source, so both parts must end
        # up in one context; otherwise their results share the key "default" and one
        # silently overwrites the other
        with patch(
            "py4vasp._calculation.dispatch.schema_selections",
            return_value=["default", "foo"],
        ):
            result = _parse_selections("test_qty", "default(bar), baz")
        assert result == [SelectionContext("default", "bar, baz")]

    def test_selection_context_is_named_tuple(self):
        ctx = SelectionContext("source", "remainder")
        assert ctx.selection_name == "source"
        assert ctx.remaining_selection == "remainder"


class _FakeHandler:
    """Minimal handler for testing dispatch."""

    def __init__(self, raw_data):
        self._raw_data = raw_data

    @classmethod
    def from_data(cls, raw_data):
        return cls(raw_data)

    def read(self):
        return {"value": self._raw_data["value"]}

    def read_with_selection(self, selection):
        return {"value": self._raw_data["value"], "selection": selection}

    def read_with_args(self, scale=1):
        return {"value": self._raw_data["value"] * scale}


class TestDispatch:
    def test_dispatch_single_selection_none(self):
        raw = {"value": 42}
        source = DataSource(raw)
        results = _dispatch(
            source, "quantity", None, _FakeHandler.from_data, _FakeHandler.read
        )
        assert results == {"default": {"value": 42}}

    def test_dispatch_single_named_selection(self):
        raw = {"value": 10}
        source = DictSource({("quantity", "up"): raw})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["up"]
        ):
            results = _dispatch(
                source, "quantity", "up", _FakeHandler.from_data, _FakeHandler.read
            )
        assert results == {"up": {"value": 10}}

    def test_dispatch_multiple_selections(self):
        raw_a = {"value": 1}
        raw_b = {"value": 2}
        source = DictSource({("quantity", "a"): raw_a, ("quantity", "b"): raw_b})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["a", "b"]
        ):
            results = _dispatch(
                source, "quantity", "a, b", _FakeHandler.from_data, _FakeHandler.read
            )
        assert results == {"a": {"value": 1}, "b": {"value": 2}}

    def test_dispatch_forwards_extra_kwargs(self):
        raw = {"value": 5}
        source = DataSource(raw)
        results = _dispatch(
            source,
            "quantity",
            None,
            _FakeHandler.from_data,
            _FakeHandler.read_with_args,
            scale=3,
        )
        assert results == {"default": {"value": 15}}

    def test_dispatch_forwards_extra_args(self):
        raw = {"value": 5}
        source = DataSource(raw)
        results = _dispatch(
            source,
            "quantity",
            None,
            _FakeHandler.from_data,
            _FakeHandler.read_with_args,
            2,
        )
        assert results == {"default": {"value": 10}}

    def test_source_selector_is_stripped_before_handler_receives_selection(self):
        """Regression: when selection matches a schema source key (e.g. 'kpoints_opt'),
        the handler must receive the *remaining* selection (None here), not the raw
        source-key string.  Before the fix this caused an IncorrectUsage error because
        the projector tried to interpret 'kpoints_opt' as an orbital/atom selector."""
        received = {}

        class _RecordingHandler:
            def __init__(self, raw):
                self._raw = raw

            @classmethod
            def from_data(cls, raw):
                return cls(raw)

            def read_selection(self, selection):
                received["selection"] = selection
                return self._raw

        raw = {"value": 99}
        source = DictSource({("qty", "src"): raw})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["src"]
        ):
            _dispatch(
                source,
                "qty",
                "src",
                _RecordingHandler.from_data,
                _RecordingHandler.read_selection,
            )
        # After stripping the source key, the handler should see None, not "src"
        assert received["selection"] is None

    def test_non_source_selection_is_forwarded_unchanged(self):
        """Plain projector/content selections (not in the schema) must pass through
        to the handler unmodified."""
        received = {}

        class _RecordingHandler:
            def __init__(self, raw):
                self._raw = raw

            @classmethod
            def from_data(cls, raw):
                return cls(raw)

            def read_selection(self, selection):
                received["selection"] = selection
                return self._raw

        raw = {"value": 7}
        source = DataSource(raw)
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["src"]
        ):
            _dispatch(
                source,
                "qty",
                "atom",
                _RecordingHandler.from_data,
                _RecordingHandler.read_selection,
            )
        assert received["selection"] == "atom"

    def test_source_with_remaining_content_selection(self):
        """'src(atom)' → source='src', handler receives remaining='atom', not 'src(atom)'."""
        received = {}

        class _RecordingHandler:
            def __init__(self, raw):
                self._raw = raw

            @classmethod
            def from_data(cls, raw):
                return cls(raw)

            def read_selection(self, selection):
                received["selection"] = selection
                return self._raw

        raw = {"value": 3}
        source = DictSource({("qty", "src"): raw})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["src"]
        ):
            _dispatch(
                source,
                "qty",
                "src(atom)",
                _RecordingHandler.from_data,
                _RecordingHandler.read_selection,
            )
        assert received["selection"] == "atom"

    def test_selection_not_forwarded_when_handler_has_no_selection_param(self):
        """If the handler method has no `selection` parameter, a selection that
        matches a source routes to it; a leftover selection raises instead of
        silently falling back to the default source."""
        raw = {"value": 42}
        source = DataSource(raw)
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["src"]
        ):
            result = _dispatch(
                source,
                "quantity",
                "src",
                _FakeHandler.from_data,
                _FakeHandler.read,
            )
            assert result == {"src": {"value": 42}}
            with pytest.raises(exception.IncorrectUsage):
                _dispatch(
                    source,
                    "quantity",
                    "something",
                    _FakeHandler.from_data,
                    _FakeHandler.read,
                )

    def test_handler_with_selection_receives_remaining_selection(self):
        """If the handler method accepts `selection`, dispatch auto-forwards
        the remaining_selection."""
        raw = {"value": 5}
        source = DataSource(raw)
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["src"]
        ):
            result = _dispatch(
                source,
                "quantity",
                None,
                _FakeHandler.from_data,
                _FakeHandler.read_with_selection,
            )
        assert result == {"default": {"value": 5, "selection": None}}


@contextlib.contextmanager
def _patch_sources(sources):
    """Patch both the source enumeration and the parser to *sources*.

    ``merge_to_database`` enumerates ``schema_unique_selections`` to decide which
    sources to collect; ``_dispatch`` consults ``schema_selections`` to identify
    the source element while parsing. Patching both keeps the unit tests isolated
    from the real schema.
    """
    with (
        patch(
            "py4vasp._calculation.dispatch.schema_unique_selections",
            return_value=sources,
        ),
        patch("py4vasp._calculation.dispatch.schema_selections", return_value=sources),
    ):
        yield


class TestDispatchToDatabase:
    def test_default_selection_uses_quantity_name_as_key(self):
        raw = {"value": 42}
        source = DataSource(raw)
        with _patch_sources(["default"]):
            result = merge_to_database(
                source, "energy", _FakeHandler.from_data, _FakeHandler.read
            )
        assert result == {"energy": {"default": {"value": 42}}}

    def test_named_selection_becomes_inner_key(self):
        raw = {"value": 10}
        source = DictSource({("band", "kpoints_opt"): raw})
        with _patch_sources(["kpoints_opt"]):
            result = merge_to_database(
                source, "band", _FakeHandler.from_data, _FakeHandler.read
            )
        assert result == {"band": {"kpoints_opt": {"value": 10}}}

    def test_multiple_selections_produce_distinct_inner_keys(self):
        raw_a = {"value": 1}
        raw_b = {"value": 2}
        source = DictSource({("dos", "a"): raw_a, ("dos", "b"): raw_b})
        with _patch_sources(["a", "b"]):
            result = merge_to_database(
                source, "dos", _FakeHandler.from_data, _FakeHandler.read
            )
        assert result == {"dos": {"a": {"value": 1}, "b": {"value": 2}}}

    def test_leading_underscore_stripped_from_quantity_name(self):
        raw = {"value": 7}
        source = DataSource(raw)
        with _patch_sources(["default"]):
            result = merge_to_database(
                source, "_stoichiometry", _FakeHandler.from_data, _FakeHandler.read
            )
        assert "stoichiometry" in result
        assert "_stoichiometry" not in result

    def test_leading_underscore_stripped_with_named_selection(self):
        raw = {"value": 3}
        source = DictSource({("_CONTCAR", "sel"): raw})
        with _patch_sources(["sel"]):
            result = merge_to_database(
                source, "_CONTCAR", _FakeHandler.from_data, _FakeHandler.read
            )
        assert result == {"CONTCAR": {"sel": {"value": 3}}}

    def test_default_selection_is_inner_key(self):
        raw = {"value": 5}
        source = DataSource(raw)
        with _patch_sources(["default"]):
            result = merge_to_database(
                source, "force", _FakeHandler.from_data, _FakeHandler.read
            )
        assert set(result) == {"force"}
        assert set(result["force"]) == {"default"}

    def test_duplicate_source_results_collapse_to_default(self):
        # an in-memory DataSource yields the same data for every source, so the
        # non-default selections must collapse into the single default inner key
        raw = {"value": 99}
        source = DataSource(raw)
        with _patch_sources(["default", "final", "exciton"]):
            result = merge_to_database(
                source, "structure", _FakeHandler.from_data, _FakeHandler.read
            )
        assert result == {"structure": {"default": {"value": 99}}}

    def test_forwards_extra_kwargs_to_handler(self):
        raw = {"value": 4}
        source = DataSource(raw)
        with _patch_sources(["default"]):
            result = merge_to_database(
                source,
                "energy",
                _FakeHandler.from_data,
                _FakeHandler.read_with_args,
                scale=3,
            )
        assert result == {"energy": {"default": {"value": 12}}}


@dataclasses.dataclass
class _AllNoneDB:
    x: float = None
    y: float = None


@dataclasses.dataclass
class _PartialDB:
    x: float = None
    y: float = 1.0


@dataclasses.dataclass
class _HasFlagDB:
    has_value: bool = False
    value: float = None


class _AllNoneHandler:
    def __init__(self, raw_data):
        pass

    @classmethod
    def from_data(cls, raw_data):
        return cls(raw_data)

    def to_database(self):
        return _AllNoneDB()


class _EmptyDictHandler:
    def __init__(self, raw_data):
        pass

    @classmethod
    def from_data(cls, raw_data):
        return cls(raw_data)

    def to_database(self):
        return {}


class TestResultHasData:
    def test_all_none_dataclass_has_no_data(self):
        assert not _result_has_data(_AllNoneDB())

    def test_partially_filled_dataclass_has_data(self):
        assert _result_has_data(_PartialDB())

    def test_fully_filled_dataclass_has_data(self):
        assert _result_has_data(_PartialDB(x=0.0, y=1.0))

    def test_zero_value_counts_as_data(self):
        assert _result_has_data(_AllNoneDB(x=0.0))

    def test_empty_dict_has_no_data(self):
        assert not _result_has_data({})

    def test_non_empty_dict_has_data(self):
        assert _result_has_data({"key": "value"})

    def test_false_has_flag_counts_as_no_data(self):
        assert not _result_has_data(_HasFlagDB(has_value=False))

    def test_true_has_flag_counts_as_data(self):
        assert _result_has_data(_HasFlagDB(has_value=True))

    def test_dataclass_class_itself_treated_as_has_data(self):
        assert _result_has_data(_AllNoneDB)

    def test_non_dataclass_non_dict_treated_as_has_data(self):
        assert _result_has_data("some string")
        assert _result_has_data(42)


class TestMergeToDatabaseFilter:
    def test_all_none_dataclass_result_excluded(self):
        source = DataSource({"value": 42})
        result = merge_to_database(
            source, "quantity", _AllNoneHandler.from_data, _AllNoneHandler.to_database
        )
        assert result == {}

    def test_empty_dict_result_excluded(self):
        source = DataSource({"value": 42})
        result = merge_to_database(
            source,
            "quantity",
            _EmptyDictHandler.from_data,
            _EmptyDictHandler.to_database,
        )
        assert result == {}

    def test_partial_dataclass_result_included(self):
        class _PartialHandler:
            def __init__(self, raw_data):
                pass

            @classmethod
            def from_data(cls, raw_data):
                return cls(raw_data)

            def to_database(self):
                return _PartialDB()

        source = DataSource({})
        result = merge_to_database(
            source, "quantity", _PartialHandler.from_data, _PartialHandler.to_database
        )
        assert "quantity" in result
        assert isinstance(result["quantity"]["default"], _PartialDB)

    def test_non_empty_dict_result_included(self):
        source = DataSource({"value": 1})
        result = merge_to_database(
            source, "quantity", _FakeHandler.from_data, _FakeHandler.read
        )
        assert result == {"quantity": {"default": {"value": 1}}}


class TestSubstituteRemainingSelection:
    def test_replaces_first_arg_when_it_matches_original(self):
        assert _substitute_remaining_selection(("src",), "src", None) == (None,)

    def test_replaces_with_non_none_remaining(self):
        assert _substitute_remaining_selection(("src(a)",), "src(a)", "a") == ("a",)

    def test_leaves_trailing_args_intact(self):
        result = _substitute_remaining_selection(("src", 1.0), "src", None)
        assert result == (None, 1.0)

    def test_no_substitution_when_args_empty(self):
        assert _substitute_remaining_selection((), "src", None) == ()

    def test_no_substitution_when_args_differ(self):
        # args[0] is a different value — leave it alone
        result = _substitute_remaining_selection(("other",), "src", None)
        assert result == ("other",)

    def test_none_selection_is_a_noop(self):
        # Both original and remaining are None — result unchanged
        result = _substitute_remaining_selection((None,), None, None)
        assert result == (None,)


class TestMergeDefault:
    def test_single_selection_returns_result_directly(self):
        raw = {"value": 42}
        source = DataSource(raw)
        result = merge_default(
            source, "quantity", None, _FakeHandler.from_data, _FakeHandler.read
        )
        assert result == {"value": 42}

    def test_single_named_selection_returns_result_directly(self):
        raw = {"value": 7}
        source = DictSource({("quantity", "up"): raw})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["up"]
        ):
            result = merge_default(
                source, "quantity", "up", _FakeHandler.from_data, _FakeHandler.read
            )
        assert result == {"value": 7}

    def test_multiple_selections_returns_dict(self):
        raw_a = {"value": 1}
        raw_b = {"value": 2}
        source = DictSource({("quantity", "a"): raw_a, ("quantity", "b"): raw_b})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["a", "b"]
        ):
            result = merge_default(
                source, "quantity", "a, b", _FakeHandler.from_data, _FakeHandler.read
            )
        assert result == {"a": {"value": 1}, "b": {"value": 2}}

    def test_forwards_kwargs(self):
        raw = {"value": 5}
        source = DataSource(raw)
        result = merge_default(
            source,
            "quantity",
            None,
            _FakeHandler.from_data,
            _FakeHandler.read_with_args,
            scale=3,
        )
        assert result == {"value": 15}


class _GraphHandler:
    """Handler that returns Graph objects for merge_graphs tests."""

    def __init__(self, raw_data):
        self._raw_data = raw_data

    @classmethod
    def from_data(cls, raw_data):
        return cls(raw_data)

    def plot(self):
        from py4vasp._third_party.graph import Graph, Series

        x = self._raw_data["x"]
        y = self._raw_data["y"]
        return Graph(series=[Series(x=x, y=y, label="data")])


class TestMergeGraphs:
    def test_single_selection_returns_graph_directly(self):
        from py4vasp._third_party.graph import Graph

        raw = {"x": np.array([1, 2]), "y": np.array([3, 4])}
        source = DataSource(raw)
        result = merge_graphs(
            source, "quantity", None, _GraphHandler.from_data, _GraphHandler.plot
        )
        assert isinstance(result, Graph)
        assert len(result) == 1

    def test_multiple_selections_merges_graphs(self):
        from py4vasp._third_party.graph import Graph

        raw_a = {"x": np.array([1, 2]), "y": np.array([3, 4])}
        raw_b = {"x": np.array([5, 6]), "y": np.array([7, 8])}
        source = DictSource({("quantity", "a"): raw_a, ("quantity", "b"): raw_b})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["a", "b"]
        ):
            result = merge_graphs(
                source, "quantity", "a, b", _GraphHandler.from_data, _GraphHandler.plot
            )
        assert isinstance(result, Graph)
        assert len(result) == 2

    def test_multiple_selections_labels_series(self):
        raw_a = {"x": np.array([1, 2]), "y": np.array([3, 4])}
        raw_b = {"x": np.array([5, 6]), "y": np.array([7, 8])}
        source = DictSource({("quantity", "a"): raw_a, ("quantity", "b"): raw_b})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["a", "b"]
        ):
            result = merge_graphs(
                source, "quantity", "a, b", _GraphHandler.from_data, _GraphHandler.plot
            )
        labels = [s.label for s in result]
        assert "a" in labels
        assert "b" in labels


class _StringHandler:
    """Handler that returns strings for merge_single tests."""

    def __init__(self, raw_data):
        self._raw_data = raw_data

    @classmethod
    def from_data(cls, raw_data):
        return cls(raw_data)

    def __str__(self):
        return self._raw_data["text"]


class TestMergeStrings:
    def test_single_selection_returns_string_directly(self):
        raw = {"text": "hello"}
        source = DataSource(raw)
        result = merge_strings(
            source, "quantity", None, _StringHandler.from_data, _StringHandler.__str__
        )
        assert result == "hello"

    def test_multiple_selections_concatenates_with_newlines(self):
        raw_a = {"text": "first"}
        raw_b = {"text": "second"}
        source = DictSource({("quantity", "a"): raw_a, ("quantity", "b"): raw_b})
        with patch(
            "py4vasp._calculation.dispatch.schema_selections", return_value=["a", "b"]
        ):
            result = merge_strings(
                source,
                "quantity",
                "a, b",
                _StringHandler.from_data,
                _StringHandler.__str__,
            )
        assert "first" in result
        assert "second" in result


class _SpyData:
    """Array-like that reports whether all of its data was converted at once."""

    def __init__(self, array):
        self.array = array
        self.converted = False

    @property
    def ndim(self):
        return self.array.ndim

    def __len__(self):
        return len(self.array)

    def __getitem__(self, key):
        return self.array[key]

    def __array__(self, *args, **kwargs):
        self.converted = True
        return self.array


class TestSliceSteps:
    def test_none_returns_last_step(self):
        # 3 steps, each is a 2x2 matrix → shape (3, 2, 2), default_ndim=2
        data = np.arange(12).reshape(3, 2, 2)
        result = slice_steps(data, steps=None, default_ndim=2)
        np.testing.assert_array_equal(result, data[-1])

    def test_integer_returns_single_step(self):
        data = np.arange(12).reshape(3, 2, 2)
        result = slice_steps(data, steps=1, default_ndim=2)
        np.testing.assert_array_equal(result, data[1])

    def test_slice_returns_range_of_steps(self):
        data = np.arange(12).reshape(3, 2, 2)
        result = slice_steps(data, steps=slice(0, 2), default_ndim=2)
        np.testing.assert_array_equal(result, data[0:2])

    def test_no_step_dimension_passes_through(self):
        # Data has ndim == default_ndim, so there's no step dimension
        data = np.arange(6).reshape(2, 3)
        result = slice_steps(data, steps=None, default_ndim=2)
        np.testing.assert_array_equal(result, data)

    def test_no_step_dimension_with_integer_passes_through(self):
        data = np.arange(6).reshape(2, 3)
        result = slice_steps(data, steps=1, default_ndim=2)
        np.testing.assert_array_equal(result, data)

    def test_1d_data_with_steps(self):
        # 5 steps of scalar values → shape (5,), default_ndim=0
        data = np.array([10, 20, 30, 40, 50])
        result = slice_steps(data, steps=2, default_ndim=0)
        assert result == 30

    def test_1d_data_none_returns_last(self):
        data = np.array([10, 20, 30, 40, 50])
        result = slice_steps(data, steps=None, default_ndim=0)
        assert result == 50

    def test_1d_data_slice(self):
        data = np.array([10, 20, 30, 40, 50])
        result = slice_steps(data, steps=slice(1, 4), default_ndim=0)
        np.testing.assert_array_equal(result, np.array([20, 30, 40]))

    def test_does_not_read_unselected_steps(self):
        # VaspData reads from the file when it is converted, so a history must be
        # indexed instead of converted; otherwise every step is read to return one
        data = _SpyData(np.arange(12).reshape(3, 2, 2))
        result = slice_steps(data, steps=1, default_ndim=2)
        np.testing.assert_array_equal(result, data.array[1])
        assert not data.converted

    def test_no_step_dimension_returns_data_unchanged(self):
        data = _SpyData(np.arange(6).reshape(2, 3))
        assert slice_steps(data, steps=None, default_ndim=2) is data
        assert not data.converted

    def test_out_of_range_names_number_of_steps(self):
        # knowing how many steps there are is what tells the user which step to ask for
        data = np.zeros((3, 2, 2))
        with pytest.raises(exception.IncorrectUsage) as error:
            slice_steps(data, steps=7, default_ndim=2)
        assert "7" in str(error.value)
        assert "3" in str(error.value)


class TestCountSteps:
    def test_length_of_the_step_dimension(self):
        # VaspData reads from the file when it is converted, so only its shape may be
        # used to count the steps of a history
        data = _SpyData(np.arange(12).reshape(3, 2, 2))
        assert count_steps(data, default_ndim=2) == 3
        assert not data.converted

    def test_no_step_dimension_holds_a_single_step(self):
        data = _SpyData(np.arange(6).reshape(2, 3))
        assert count_steps(data, default_ndim=2) == 1
        assert not data.converted


class TestCheckSingleStep:
    @pytest.mark.parametrize("steps", [0, -1, 3, np.int64(2)])
    def test_integer_is_accepted(self, steps):
        result = check_single_step(steps)
        assert result == steps
        assert isinstance(result, int)

    @pytest.mark.parametrize("steps", [slice(0, 2), slice(None), True, None, "0", 1.0])
    def test_everything_else_is_rejected(self, steps):
        # a quantity reporting a single step cannot show more than one of them, and a
        # bool is an integer in Python but never a step the user meant
        with pytest.raises(exception.IncorrectUsage):
            check_single_step(steps)


class TestQuantityDecorator:
    def test_registers_top_level_quantity(self):
        with _isolated_registry():

            @quantity("test_band")
            class TestBand:
                pass

            assert "test_band" in _REGISTRY
            assert _REGISTRY["test_band"] is TestBand

    def test_stores_quantity_name_on_class(self):
        with _isolated_registry():

            @quantity("test_energy")
            class TestEnergy:
                pass

            assert TestEnergy._quantity_name == "test_energy"

    def test_stores_full_quantity_name_for_grouped_quantity(self):
        with _isolated_registry():

            @quantity("test_dos", group="test_phonon")
            class TestPhononDos:
                pass

            assert TestPhononDos._quantity_name == "test_phonon_test_dos"

    def test_registers_grouped_quantity(self):
        with _isolated_registry():

            @quantity("test_dos", group="test_phonon")
            class TestPhononDos:
                pass

            assert "test_phonon" in _REGISTRY
            assert isinstance(_REGISTRY["test_phonon"], dict)
            assert _REGISTRY["test_phonon"]["test_dos"] is TestPhononDos

    def test_multiple_quantities_in_same_group(self):
        with _isolated_registry():

            @quantity("test_dos", group="test_phonon2")
            class TestPhononDos2:
                pass

            @quantity("test_band", group="test_phonon2")
            class TestPhononBand2:
                pass

            assert _REGISTRY["test_phonon2"]["test_dos"] is TestPhononDos2
            assert _REGISTRY["test_phonon2"]["test_band"] is TestPhononBand2

    def test_decorator_returns_class_unchanged(self):
        with _isolated_registry():

            @quantity("test_unchanged")
            class TestUnchanged:
                def method(self):
                    return 42

            assert TestUnchanged().method() == 42

    def test_registry_is_clean_after_isolated_block(self):
        with _isolated_registry():

            @quantity("test_ephemeral")
            class Ephemeral:
                pass

        assert "test_ephemeral" not in _REGISTRY


class _FakeDispatcher:
    """Fake dispatcher for testing Group."""

    _quantity_name = "fake"

    def __init__(self, source, quantity_name="fake"):
        self.source = source
        self.quantity_name = quantity_name

    def read(self):
        return "read_result"


class _FakeDispatcher2:
    """Another fake dispatcher
    for testing Group. The second sentence is not part of the summary."""

    _quantity_name = "fake2"

    def __init__(self, source, quantity_name="fake2"):
        self.source = source
        self.quantity_name = quantity_name

    def plot(self):
        return "plot_result"


class TestGroup:
    QUANTITIES = {"fake": _FakeDispatcher, "fake2": _FakeDispatcher2}

    def test_attribute_access_instantiates_dispatcher(self):
        source = DataSource({"value": 1})
        group = Group(source, {"fake": _FakeDispatcher})
        result = group.fake
        assert isinstance(result, _FakeDispatcher)
        assert result.source is source

    def test_attribute_access_passes_quantity_name(self):
        source = DataSource({"value": 1})
        group = Group(source, {"fake": _FakeDispatcher})
        result = group.fake
        assert result.quantity_name == "fake"

    def test_attribute_access_passes_full_quantity_name_for_decorated_group(self):
        # Regression test: @quantity(name, group=group) must store the full
        # "group_name" so that Group passes the correct schema key to the
        # dispatcher constructor, not just the short member name.
        with _isolated_registry():

            @quantity("test_dos", group="test_phonon")
            class TestPhononDos:
                def __init__(self, source, quantity_name="test_phonon_test_dos"):
                    self.source = source
                    self.quantity_name = quantity_name

            source = DataSource({"value": 1})
            group = Group(source, _REGISTRY["test_phonon"])
            result = group.test_dos
            assert result.quantity_name == "test_phonon_test_dos"

    def test_multiple_quantities_in_group(self):
        source = DataSource({"value": 1})
        group = Group(source, {"fake": _FakeDispatcher, "fake2": _FakeDispatcher2})
        assert isinstance(group.fake, _FakeDispatcher)
        assert isinstance(group.fake2, _FakeDispatcher2)

    def test_tab_completion_lists_the_quantities(self):
        # the quickstart tells the user to hit Tab, and a group resolves its members
        # in __getattr__, so dir has to name them explicitly
        source = DataSource({"value": 1})
        group = Group(source, {"fake": _FakeDispatcher, "fake2": _FakeDispatcher2})
        assert [name for name in dir(group) if not name.startswith("_")] == [
            "fake",
            "fake2",
        ]

    def test_help_lists_the_quantities(self):
        # help describes the class of an object, so it has to know the quantities
        group = make_group("fakes", DataSource({"value": 1}), self.QUANTITIES)
        help_ = pydoc.render_doc(group, renderer=pydoc.plaintext)
        assert "calculation.fakes.fake" in help_
        assert "Fake dispatcher for testing Group." in help_
        assert "calculation.fakes.fake2" in help_
        assert "Another fake dispatcher for testing Group." in help_
        assert "second sentence" not in help_

    def test_quantity_without_docstring_is_listed(self):
        class Undocumented:
            pass

        group = make_group("fakes", DataSource(None), {"undocumented": Undocumented})
        assert "calculation.fakes.undocumented" in group.__doc__

    def test_groups_do_not_share_their_help(self):
        source = DataSource({"value": 1})
        first = make_group("first", source, {"fake": _FakeDispatcher})
        second = make_group("second", source, {"fake": _FakeDispatcher})
        assert isinstance(first, Group)
        assert "first" in first.__doc__ and "first" not in second.__doc__

    @pytest.mark.parametrize("name", _calculation.GROUPS)
    @pytest.mark.parametrize(
        "duplicate",
        [copy.copy, copy.deepcopy, lambda group: pickle.loads(pickle.dumps(group))],
    )
    def test_group_can_be_copied_and_pickled(self, name, duplicate):
        # e.g. to pass it to another process
        group = getattr(calculation, name)
        copied = duplicate(group)
        assert dir(copied) == dir(group)
        assert copied.__doc__ == group.__doc__
        member = _calculation.GROUPS[name][0]
        assert type(getattr(copied, member)) is type(getattr(group, member))

    @pytest.mark.parametrize("name", _calculation.GROUPS)
    def test_help_of_calculation_describes_the_group(self, name):
        group = getattr(calculation, name)
        for member in _calculation.GROUPS[name]:
            assert f"calculation.{name}.{member}" in type(group).__doc__

    def test_unknown_attribute_raises_attribute_error(self):
        source = DataSource({"value": 1})
        group = Group(source, {"fake": _FakeDispatcher})
        with pytest.raises(AttributeError):
            group.nonexistent


class TestFileSource:
    def test_path_returns_resolved_pathlib_path(self, tmp_path):
        source = FileSource(tmp_path)
        assert source.path == tmp_path.resolve()
        assert isinstance(source.path, pathlib.Path)

    def test_path_resolves_relative_path(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        source = FileSource(".")
        assert source.path == tmp_path.resolve()

    def test_access_delegates_to_raw_access(self, tmp_path):
        raw_data = object()
        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=raw_data)
        mock_ctx.__exit__ = MagicMock(return_value=False)
        source = FileSource(tmp_path)
        with patch(
            "py4vasp._calculation.dispatch._raw_module.access"
        ) as mock_raw_access:
            mock_raw_access.return_value = mock_ctx
            with source.access("band") as data:
                assert data is raw_data
            mock_raw_access.assert_called_once_with(
                "band", selection=None, path=source.path, file=None
            )

    def test_access_forwards_selection(self, tmp_path):
        raw_data = object()
        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=raw_data)
        mock_ctx.__exit__ = MagicMock(return_value=False)
        source = FileSource(tmp_path)
        with patch(
            "py4vasp._calculation.dispatch._raw_module.access"
        ) as mock_raw_access:
            mock_raw_access.return_value = mock_ctx
            with source.access("band", selection="kpoints_opt") as data:
                pass
            mock_raw_access.assert_called_once_with(
                "band", selection="kpoints_opt", path=source.path, file=None
            )

    def test_access_forwards_file_kwarg(self, tmp_path):
        raw_data = object()
        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=raw_data)
        mock_ctx.__exit__ = MagicMock(return_value=False)
        file_name = tmp_path / "vaspout.h5"
        source = FileSource(tmp_path, file=file_name)
        with patch(
            "py4vasp._calculation.dispatch._raw_module.access"
        ) as mock_raw_access:
            mock_raw_access.return_value = mock_ctx
            with source.access("energy") as data:
                pass
            mock_raw_access.assert_called_once_with(
                "energy", selection=None, path=source.path, file=file_name
            )

    def test_access_reads_from_group(self, batch_file, Assert):
        filename, references = batch_file
        for group, directory in references.items():
            source = FileSource(filename.parent, file=filename.name, group=group)
            assert source.path == filename.parent
            with source.access("structure") as actual:
                with FileSource(directory).access("structure") as expected:
                    Assert.same_raw_structure(actual, expected)

    def test_group_makes_the_same_data_available(self, batch_file):
        filename, references = batch_file
        for group, directory in references.items():
            source = FileSource(filename.parent, file=filename.name, group=group)
            actual = Calculation._from_source(source).is_available()
            assert actual == Calculation.from_path(directory).is_available()


class TestSourcePathProperty:
    def test_data_source_path_is_none(self):
        source = DataSource(object())
        assert source.path is None

    def test_dict_source_path_is_none(self):
        source = DictSource({})
        assert source.path is None


class TestDataAvailable:
    def test_required_data_available(self, raw_data):
        source = DataSource(raw_data.density("Sr2TiO4"))
        # density has only required fields (structure link + charge)
        assert data_available(source, "density")

    def test_missing_required_field(self, raw_data):
        density = raw_data.density("Sr2TiO4")
        density.charge = raw.VaspData(None)
        source = DataSource(density)
        assert not data_available(source, "density")

    def test_optional_field_enforced_by_name(self, raw_data):
        mode = raw_data.phonon_mode("dispersion")
        mode.qpoints = raw.VaspData(None)
        source = DataSource(mode)
        # an optional field is ignored unless its name is explicitly enforced
        assert data_available(source, "phonon_mode", selection="dispersion")
        assert not data_available(
            source, "phonon_mode", selection="dispersion", enforce_optional=["qpoints"]
        )

    def test_optional_present_when_enforced_by_name(self, raw_data):
        source = DataSource(raw_data.phonon_mode("dispersion"))
        assert data_available(
            source, "phonon_mode", selection="dispersion", enforce_optional=["qpoints"]
        )

    def test_linked_optional_enforced_by_name(self, raw_data):
        # density links to structure, whose optional symmetry is absent in the demo
        source = DataSource(raw_data.density("Sr2TiO4"))
        assert data_available(source, "density")
        assert not data_available(
            source, "density", enforce_optional_linked=["symmetry"]
        )

    def test_missing_linked_required_data(self, raw_data):
        density = raw_data.density("Sr2TiO4")
        density.structure.positions = raw.VaspData(None)
        source = DataSource(density)
        assert not data_available(source, "density")

    def test_missing_file_returns_false(self, tmp_path):
        source = FileSource(tmp_path)
        assert not data_available(source, "density")


class TestMissingDatasets:
    def test_complete_data_misses_nothing(self, raw_data):
        # the demo data stores plain numpy arrays, which count as present
        mode = raw_data.phonon_mode("Sr2TiO4")
        required, _ = _missing_datasets("phonon_mode", None, mode)
        assert required == []

    def test_each_dataset_listed_once(self, raw_data):
        # several links reach the same structure datasets
        mode = raw_data.phonon_mode("Sr2TiO4")
        _, optional = _missing_datasets("phonon_mode", None, mode)
        assert "input/incar/IDIPOL" in optional
        assert len(optional) == len(set(optional))

    def test_missing_required_dataset(self, raw_data):
        mode = raw_data.phonon_mode("Sr2TiO4")
        mode.frequencies = raw.VaspData(None)
        required, optional = _missing_datasets("phonon_mode", None, mode)
        assert required == ["results/linear_response/dynmat/eigenvalues"]
        assert "results/linear_response/dynmat/eigenvalues" not in optional

    def test_missing_dataset_of_linked_quantity(self, raw_data):
        density = raw_data.density("Sr2TiO4")
        density.structure.positions = raw.VaspData(None)
        required, _ = _missing_datasets("density", None, density)
        assert required == ["intermediate/ion_dynamics/position_ions"]

    def test_missing_optional_link_lists_its_datasets(self, raw_data):
        mode = raw_data.phonon_mode("dispersion")
        mode.qpoints = raw.VaspData(None)
        required, optional = _missing_datasets("phonon_mode", "dispersion", mode)
        assert required == []
        assert "input/qpoints/mode" in optional
        assert "results/phonons/qpoint_coords" in optional

    def test_unnamed_required_dataset_gives_no_list(self, raw_data):
        # the path of a required dataset depends on an index, so it cannot be named;
        # listing only the optional datasets would wrongly suggest the required are there
        current_density = raw_data.current_density("nmr")
        current_density.current_density = raw.VaspData(None)
        assert _missing_datasets("current_density", "nmr", current_density) is None

    def test_source_built_by_factory_cannot_be_listed(self, raw_data):
        structure = raw_data.structure("Sr2TiO4")
        assert _missing_datasets("structure", "poscar", structure) is None


class _RaisingSource:
    path = None

    def __init__(self, error):
        self._error = error

    @contextlib.contextmanager
    def access(self, quantity, selection=None):
        raise self._error
        yield


class TestCompleteSources:
    def _phonon_source(self, raw_data):
        default = raw_data.phonon_mode("Sr2TiO4")
        default.frequencies = raw.VaspData(None)
        dispersion = raw_data.phonon_mode("dispersion")
        return DictSource(
            {"phonon_mode": default, ("phonon_mode", "dispersion"): dispersion}
        )

    def test_other_complete_source(self, raw_data):
        source = self._phonon_source(raw_data)
        assert _complete_sources(source, "phonon_mode", exclude=None) == ["dispersion"]

    def test_excluded_source_is_skipped(self, raw_data):
        source = self._phonon_source(raw_data)
        assert _complete_sources(source, "phonon_mode", exclude="dispersion") == []

    def test_aliases_are_not_listed(self, raw_data):
        source = DataSource(raw_data.density("Sr2TiO4"))
        sources = _complete_sources(source, "density", exclude=None)
        assert "charge" not in sources
        assert "default" not in sources
        assert all(type(name) is str for name in sources)

    @pytest.mark.parametrize(
        "error",
        [
            FileNotFoundError(),
            exception.FileAccessError(),
            exception.OutdatedVaspVersion(),
        ],
    )
    def test_source_that_cannot_be_opened_is_incomplete(self, error):
        source = _RaisingSource(error)
        assert _complete_sources(source, "phonon_mode", exclude=None) == []

    def test_source_built_by_factory_is_not_complete(self, raw_data):
        # "poscar" has no datasets in the schema, so nothing proves it complete
        structure = raw_data.structure("Sr2TiO4")
        structure.positions = raw.VaspData(None)
        source = DataSource(structure)
        assert "poscar" not in _complete_sources(source, "structure", exclude=None)

    def test_unknown_quantity_has_no_sources(self, raw_data):
        source = DataSource(raw_data.density("Sr2TiO4"))
        assert _complete_sources(source, "not_a_quantity", exclude=None) == []


class TestMissingDataMessage:
    def test_required_names_quantity_source_and_datasets(self):
        missing = (["group/eigenvalues", "group/eigenvectors"], [])
        message = _missing_data_message("_phonon_mode", None, missing, ["dispersion"])
        assert "'phonon_mode'" in message
        assert "'_phonon_mode'" not in message
        assert "source 'default'" in message
        assert "group/eigenvalues, group/eigenvectors" in message

    @pytest.mark.parametrize(
        "missing, phrase",
        [
            ((["group/x"], []), "required dataset group/x is missing"),
            ((["group/x", "group/y"], []), "required datasets group/x, group/y are"),
            (([], ["group/x"]), "optional dataset group/x is absent"),
            (([], ["group/x", "group/y"]), "optional datasets group/x, group/y are"),
        ],
    )
    def test_singular_and_plural(self, missing, phrase):
        assert phrase in _missing_data_message("structure", None, missing, [])

    def test_required_names_explicit_source(self):
        missing = (["group/x"], [])
        message = _missing_data_message("band", "kpoints_opt", missing, ["default"])
        assert "source 'kpoints_opt'" in message

    def test_required_points_to_complete_source(self):
        missing = (["group/x"], [])
        message = _missing_data_message("phonon_mode", None, missing, ["dispersion"])
        assert "'dispersion'" in message
        assert 'selection="dispersion"' in message
        assert "INCAR" not in message

    def test_required_names_every_complete_source(self):
        missing = (["group/x"], [])
        complete = ["tau", "all_electron"]
        message = _missing_data_message("density", None, missing, complete)
        assert "'tau', 'all_electron'" in message
        assert 'selection="tau"' in message

    def test_required_without_complete_source_advises_on_vasp(self):
        missing = (["group/x"], [])
        message = _missing_data_message("born_effective_charge", None, missing, [])
        assert "No source of 'born_effective_charge'" in message
        assert "INCAR" in message
        assert "selection=" not in message

    def test_required_long_list_is_shortened(self):
        missing = ([f"group/{i}" for i in range(8)], [])
        message = _missing_data_message("structure", None, missing, [])
        assert "group/4" in message
        assert "group/5" not in message
        assert "and 3 more" in message

    def test_optional_lists_optional_datasets(self):
        missing = ([], ["input/qpoints/mode", "results/phonons/qpoint_coords"])
        message = _missing_data_message("phonon_mode", "dispersion", missing, [])
        assert "source 'dispersion'" in message
        assert "contains all required data" in message
        assert "input/qpoints/mode, results/phonons/qpoint_coords" in message
        assert "INCAR" in message
        assert "VASP finished" not in message
        assert "No source" not in message

    def test_optional_ignores_complete_sources(self):
        missing = ([], ["group/x"])
        message = _missing_data_message("phonon_mode", None, missing, ["dispersion"])
        assert "selection=" not in message

    def test_quantity_without_default_names_its_source(self):
        message = _missing_data_message("current_density", None, None, [])
        assert "source 'nmr'" in message
        assert "'default'" not in message

    def test_required_without_dataset_list(self):
        message = _missing_data_message("structure", "poscar", None, ["default"])
        assert "source 'poscar'" in message
        assert "datasets" not in message
        assert 'selection="default"' in message


class _FrequencyHandler:
    def __init__(self, raw_data):
        self._raw_data = raw_data

    def read(self):
        return np.asarray(self._raw_data.frequencies)

    def read_custom_error(self):
        raise exception.NoData("custom message")


class TestDispatchMissingData:
    def _source(self, raw_data, default_frequencies=None):
        default = raw_data.phonon_mode("Sr2TiO4")
        default.frequencies = raw.VaspData(default_frequencies)
        dispersion = raw_data.phonon_mode("dispersion")
        return DictSource(
            {"phonon_mode": default, ("phonon_mode", "dispersion"): dispersion}
        )

    def _read(self, source, method=_FrequencyHandler.read, selection=None):
        return _dispatch(source, "phonon_mode", selection, _FrequencyHandler, method)

    def test_names_missing_dataset_and_complete_source(self, raw_data):
        with pytest.raises(exception.NoData) as error:
            self._read(self._source(raw_data))
        message = str(error.value)
        assert "results/linear_response/dynmat/eigenvalues" in message
        assert 'selection="dispersion"' in message
        assert type(error.value) is exception.NoData
        assert error.value.__cause__ is None
        assert error.value.__suppress_context__

    def test_no_complete_source_advises_on_vasp(self, raw_data):
        default = raw_data.phonon_mode("Sr2TiO4")
        default.frequencies = raw.VaspData(None)
        source = DataSource(default)
        with patch("py4vasp._calculation.dispatch._complete_sources", return_value=[]):
            with pytest.raises(exception.NoData, match="INCAR"):
                self._read(source)

    def test_custom_no_data_is_unchanged(self, raw_data):
        source = self._source(raw_data, default_frequencies=np.zeros(3))
        with pytest.raises(exception.NoData, match="^custom message$"):
            self._read(source, _FrequencyHandler.read_custom_error)

    def test_source_failing_on_second_access_still_explains(self, raw_data):
        default = raw_data.phonon_mode("Sr2TiO4")
        default.frequencies = raw.VaspData(None)

        class _OnceSource:
            path = None
            calls = 0

            @contextlib.contextmanager
            def access(self, quantity, selection=None):
                self.calls += 1
                if self.calls > 1:
                    raise exception.FileAccessError("gone")
                yield default

        with pytest.raises(exception.NoData) as error:
            self._read(_OnceSource())
        message = str(error.value)
        assert "source 'default'" in message
        assert "datasets" not in message

    def test_unexplained_missing_data_keeps_generic_error(self, raw_data):
        with patch(
            "py4vasp._calculation.dispatch._missing_datasets", return_value=([], [])
        ):
            with pytest.raises(exception._DatasetNotFound):
                self._read(self._source(raw_data))

    def test_optional_data_does_not_check_other_sources(self, raw_data):
        with patch(
            "py4vasp._calculation.dispatch._missing_datasets",
            return_value=([], ["group/x"]),
        ):
            with patch("py4vasp._calculation.dispatch._complete_sources") as complete:
                with pytest.raises(exception.NoData, match="optional"):
                    self._read(self._source(raw_data))
        complete.assert_not_called()

    def test_database_does_not_explain(self, raw_data):
        with patch("py4vasp._calculation.dispatch._complete_sources") as complete:
            result = merge_to_database(
                self._source(raw_data),
                "phonon_mode",
                _FrequencyHandler,
                _FrequencyHandler.read,
            )
        complete.assert_not_called()
        assert set(result["phonon_mode"]) == {"dispersion"}


class TestIsAvailableInjected:
    def _calc(self, tmp_path):
        from py4vasp import demo

        return demo.calculation(tmp_path / "example")

    def test_injected_on_all_quantities(self, tmp_path):
        calc = self._calc(tmp_path)
        assert calc.density.is_available("default") is True
        assert calc.structure.is_available("default") is True
        assert calc.energy.is_available("default") is True

    def test_returns_false_when_quantity_absent(self, tmp_path):
        calc = self._calc(tmp_path)
        # piezoelectric_tensor is not part of the default demo data
        assert calc.piezoelectric_tensor.is_available("default") is False

    def test_method_argument_is_ignored_by_default(self, tmp_path):
        calc = self._calc(tmp_path)
        assert calc.density.is_available(
            "default", method="to_view"
        ) == calc.density.is_available("default")

    def test_default_does_not_enforce_optional(self, tmp_path):
        calc = self._calc(tmp_path)
        # energy uses the default _is_available, which lives in dispatch and so can be
        # observed through the patched is_available_raw (density has a custom one).
        with patch(
            "py4vasp._calculation.dispatch.is_available_raw", return_value=True
        ) as mock_available:
            calc.energy.is_available("default")
        _, kwargs = mock_available.call_args
        assert kwargs.get("enforce_optional", ()) == ()

    def test_selection_none_uses_primary_source(self, tmp_path):
        calc = self._calc(tmp_path)
        # None picks the primary source and returns a plain bool, as elsewhere
        assert calc.structure.is_available() is True

    def test_selection_list_returns_dict(self, tmp_path):
        calc = self._calc(tmp_path)
        # the demo calculation writes no POSCAR file
        result = calc.structure.is_available(["default", "poscar"])
        assert result == {"default": True, "poscar": False}

    def test_selection_list_applies_method_per_source(self, tmp_path):
        calc = self._calc(tmp_path)
        # density has no magnetization in the default demo, so to_quiver is unavailable
        result = calc.density.is_available(["default"], method="to_quiver")
        assert result == {"default": False}

    def test_public_is_available_hides_enforce_optional(self):
        import inspect

        from py4vasp._calculation.dispatch import is_available

        parameters = set(inspect.signature(is_available).parameters)
        assert parameters == {"self", "selection", "method"}


class TestIsAvailableSourceResolution:
    def _calc(self, tmp_path):
        from py4vasp import demo

        return demo.calculation(tmp_path / "example")

    def test_single_nondefault_source_resolves(self, tmp_path):
        # current_density's only schema source is "nmr" (no "default"); is_available
        # must resolve it rather than fail on the missing "default" source. Only the
        # methods taking a selection reach that source, so the check uses one of them.
        current_density = self._calc(tmp_path).current_density
        assert current_density.is_available("nmr", method="to_contour") is True
        # None resolves the sole "nmr" source rather than the missing "default"
        assert current_density.is_available(method="to_contour") is True
        assert current_density.is_available(["nmr"], method="to_contour") == {
            "nmr": True
        }


class TestArchiveSource:
    @staticmethod
    def make_archive(tmp_path, layout="directory", filename=None):
        """Create an archive containing an example calculation.

        With the layout "directory" the calculation is inside a folder of the archive,
        with the layout "flat" the files are at the root of the archive.
        """
        directory = tmp_path / "calculation" / "run"
        demo.calculation(directory)
        if filename is not None:
            (directory / DEFAULT_FILE).rename(directory / filename)
        (directory / "INCAR").write_text("ISMEAR = 0")
        (directory / "POSCAR").write_text("not really a POSCAR")
        (directory / "WAVECAR").write_text("py4vasp does not read this file")
        (directory / "vasprun.xml").write_text("py4vasp does not read this file")
        root = directory if layout == "flat" else directory.parent
        return pathlib.Path(shutil.make_archive(str(tmp_path / "archive"), "zip", root))

    @staticmethod
    def extraction_directory(source):
        """Determine the directory into which the archive is extracted."""
        with patch(
            "py4vasp._calculation.dispatch._raw_module.access"
        ) as mock_raw_access:
            mock_raw_access.return_value = MagicMock()
            with source.access("structure"):
                pass
        return mock_raw_access.call_args.kwargs["path"]

    def test_path_is_directory_of_archive(self, tmp_path):
        archive = self.make_archive(tmp_path)
        source = ArchiveSource(archive)
        # the extracted files are in a temporary directory, but the user should find
        # generated output next to the archive
        assert source.path == tmp_path.resolve()
        assert isinstance(source.path, pathlib.Path)

    @pytest.mark.parametrize("layout", ("flat", "directory"))
    def test_access_reads_data_from_archive(self, tmp_path, layout, Assert):
        archive = self.make_archive(tmp_path, layout)
        source = ArchiveSource(archive)
        reference = FileSource(tmp_path / "calculation" / "run")
        with source.access("structure") as actual:
            with reference.access("structure") as expected:
                Assert.same_raw_structure(actual, expected)

    def test_access_delegates_to_raw_access(self, tmp_path):
        archive = self.make_archive(tmp_path)
        source = ArchiveSource(archive)
        with patch(
            "py4vasp._calculation.dispatch._raw_module.access"
        ) as mock_raw_access:
            mock_raw_access.return_value = MagicMock()
            with source.access("band", selection="kpoints_opt"):
                pass
        arguments = mock_raw_access.call_args
        assert arguments.args == ("band",)
        assert arguments.kwargs["selection"] == "kpoints_opt"
        assert arguments.kwargs["file"] is None
        assert (arguments.kwargs["path"] / DEFAULT_FILE).is_file()

    def test_select_calculation_with_path(self, tmp_path, Assert):
        directory = tmp_path / "calculations"
        demo.calculation(directory / "first")
        demo.calculation(directory / "second")
        archive = shutil.make_archive(str(tmp_path / "archive"), "zip", directory)
        source = ArchiveSource(archive, path="second")
        reference = FileSource(directory / "second")
        with source.access("structure") as actual:
            with reference.access("structure") as expected:
                Assert.same_raw_structure(actual, expected)

    def test_archive_with_multiple_calculations_raises_error(self, tmp_path):
        directory = tmp_path / "calculations"
        demo.calculation(directory / "first")
        demo.calculation(directory / "second")
        archive = shutil.make_archive(str(tmp_path / "archive"), "zip", directory)
        source = ArchiveSource(archive)
        with pytest.raises(exception.IncorrectUsage):
            with source.access("structure"):
                pass

    def test_renamed_output_file(self, tmp_path, Assert):
        archive = self.make_archive(tmp_path, filename="backup.h5")
        source = ArchiveSource(archive, file="backup.h5")
        reference = FileSource(tmp_path / "calculation" / "run", file="backup.h5")
        with source.access("structure") as actual:
            with reference.access("structure") as expected:
                Assert.same_raw_structure(actual, expected)

    def test_only_files_read_by_py4vasp_are_extracted(self, tmp_path):
        archive = self.make_archive(tmp_path)
        source = ArchiveSource(archive)
        directory = self.extraction_directory(source)
        actual = sorted(path.name for path in directory.iterdir())
        assert actual == ["INCAR", "POSCAR", "vaspout.h5", "vaspwave.h5"]

    def test_archive_is_extracted_only_once(self, tmp_path):
        archive = self.make_archive(tmp_path)
        source = ArchiveSource(archive)
        assert self.extraction_directory(source) == self.extraction_directory(source)

    def test_renamed_output_file_with_directory(self, tmp_path, Assert):
        # the archive stores the file inside a directory, but py4vasp extracts the
        # files of the calculation next to each other
        archive = self.make_archive(tmp_path, filename="backup.h5")
        source = ArchiveSource(archive, file="run/backup.h5")
        reference = FileSource(tmp_path / "calculation" / "run", file="backup.h5")
        with source.access("structure") as actual:
            with reference.access("structure") as expected:
                Assert.same_raw_structure(actual, expected)

    def test_directory_without_files_read_by_py4vasp(self, tmp_path):
        directory = tmp_path / "calculations"
        demo.calculation(directory / "run")
        (directory / "documentation").mkdir()
        (directory / "documentation" / "README").write_text("not a calculation")
        archive = shutil.make_archive(str(tmp_path / "archive"), "zip", directory)
        source = ArchiveSource(archive, path="documentation")
        with pytest.raises(exception.FileAccessError) as error:
            with source.access("structure"):
                pass
        message = str(error.value)
        assert "documentation" in message
        assert "archive.zip" in message

    def test_temporary_directory_is_removed(self, tmp_path):
        archive = self.make_archive(tmp_path)
        source = ArchiveSource(archive)
        directory = self.extraction_directory(source)
        assert directory.is_dir()
        del source
        gc.collect()
        assert not directory.exists()


class TestTemporarySource:
    def test_path_is_new_empty_directory(self):
        source = TemporarySource()
        assert source.path.is_dir()
        assert list(source.path.iterdir()) == []
        assert source.path != TemporarySource().path

    def test_temporary_source_reads_like_file_source(self, tmp_path, Assert):
        reference = FileSource(tmp_path / "calculation")
        demo.calculation(reference.path)
        source = TemporarySource()
        shutil.copytree(reference.path, source.path, dirs_exist_ok=True)
        with source.access("structure") as actual:
            with reference.access("structure") as expected:
                Assert.same_raw_structure(actual, expected)

    def test_temporary_source_removes_directory_when_deleted(self):
        source = TemporarySource()
        directory = source.path
        del source
        gc.collect()
        assert not directory.exists()

    def test_deepcopy_of_temporary_source_keeps_directory_alive(self):
        source = TemporarySource()
        duplicate = copy.deepcopy(source)
        assert duplicate.path == source.path
        del source
        gc.collect()
        assert duplicate.path.is_dir()


def _all_registered_classes():
    """Yield (name, dispatcher class) for every quantity in the registry."""
    for name, entry in sorted(_REGISTRY.items()):
        if isinstance(entry, dict):
            for member, cls in sorted(entry.items()):
                yield f"{name}.{member}", cls
        else:
            yield name, entry


REGISTERED_CLASSES = list(_all_registered_classes())
QUANTITY_CLASSES = [cls for _, cls in REGISTERED_CLASSES]
QUANTITY_IDS = [name for name, _ in REGISTERED_CLASSES]


class TestPathInjected:
    """The public path property that base.Refinery provided for every quantity."""

    @pytest.mark.parametrize("cls", QUANTITY_CLASSES, ids=QUANTITY_IDS)
    def test_path_is_a_property(self, cls):
        assert isinstance(getattr(cls, "path", None), property)

    @pytest.mark.parametrize("cls", QUANTITY_CLASSES, ids=QUANTITY_IDS)
    def test_path_reports_calculation_directory(self, cls, tmp_path):
        assert cls.from_path(tmp_path).path == tmp_path.resolve()

    @pytest.mark.parametrize("cls", QUANTITY_CLASSES, ids=QUANTITY_IDS)
    def test_path_defaults_to_working_directory(self, cls):
        # in-memory data has no path, so py4vasp writes generated output to the cwd
        assert cls(source=DataSource(None)).path == pathlib.Path.cwd()

    def test_path_is_documented(self):
        structure = dict(REGISTERED_CLASSES)["structure"]
        expected = "Returns the path from which the output is obtained."
        assert structure.path.__doc__ == expected

    def test_missing_fallback_names_its_first_dataset(self, raw_data):
        # current VASP writes the flag to the first dataset of the Fallback
        run_info = raw_data.run_info("Sr2TiO4")
        run_info.selective_dynamics = raw.VaspData(None)
        _, optional = _missing_datasets("run_info", None, run_info)
        assert "setup/ionic/selective_dynamics" in optional
