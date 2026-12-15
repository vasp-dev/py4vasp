# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""The description of routines is a contract with the tools that read it.

Its version tells a tool which layout to expect. The test against the committed
snapshot fails when the layout changes without a new version. Regenerate the snapshot
with ``pytest tests/util/test_describe_version.py --update-schema-snapshot``.
"""

import json
from pathlib import Path

from py4vasp import __version__
from py4vasp._raw import models
from py4vasp._util import describe

SNAPSHOT_PATH = Path(__file__).parent / "describe_snapshot.json"
SERIES = ".".join(__version__.split(".")[:2])


def test_version_is_the_series_while_the_counter_is_zero(monkeypatch):
    monkeypatch.setattr(describe, "__ROUTINE_SCHEMA__", 0)
    assert describe.routine_schema_version() == SERIES


def test_version_carries_a_nonzero_counter(monkeypatch):
    monkeypatch.setattr(describe, "__ROUTINE_SCHEMA__", 3)
    version = describe.routine_schema_version()
    assert version == f"{SERIES}+routine.3"
    assert models.parse_schema_version(version, tag="routine") == (SERIES, 3)


def test_fingerprint_records_the_layout_of_the_description():
    fingerprint = describe.routine_schema_fingerprint()
    assert fingerprint["schema_version"] == describe.routine_schema_version()
    layout = fingerprint["models"]
    assert ["steps", "Optional[Literal[slice, single]]"] in layout["Routine"]
    assert ["default", "NotRequired[Any]"] in layout["Field"]
    assert ["arguments", "Optional[dict]"] in layout["call"]
    assert ["current_steps", "Optional[str]"] in layout["Combination"]
    assert ["steps", "Optional[Union[int, str]]"] in layout["combinable"]
    assert json.loads(json.dumps(fingerprint)) == fingerprint


def test_fingerprint_records_the_vocabularies_a_tool_switches_on():
    layout = describe.routine_schema_fingerprint()["models"]
    assert ["list", "items, length"] in layout["kind"]
    assert ["pair", "distinct, members"] in layout["axis"]
    assert ["aliases", ""] in layout["token"]
    assert ["pair", '"~"'] in layout["operators"]


def test_fingerprint_records_why_the_counter_moved(monkeypatch):
    reasons = {2: "The default of a number is given in the unit of the field."}
    monkeypatch.setattr(describe, "__ROUTINE_SEMANTIC_CHANGES__", reasons)
    changes = describe.routine_schema_fingerprint()["changes"]
    assert changes == {"2": reasons[2]}


def test_description_matches_snapshot(schema_snapshot):
    current = describe.routine_schema_fingerprint()
    schema_snapshot(SNAPSHOT_PATH, current, describe.SCHEMA_COUNTER)
