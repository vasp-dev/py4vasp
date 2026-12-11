# `run_info` is hard to find, and its JSON export loses the units

Found by a simulated user (documentation only) who was told that py4vasp summarizes
how a VASP run was set up and can export every setting as JSON. Once they reached
`help(calculation.run_info)` they succeeded; everything below happened before or after.

## Nothing leads to `run_info`

- No page under `docs/`, no line of `README.md`, and no entry of the "Common tasks" in
  the `py4vasp.calculation` docstring mentions `run_info`, the setup, or a JSON export.
  The user found it only because `calculation.selections(only_available=True)` of the
  demo lists it. Add a common task, e.g. "How do I see or archive how VASP was set up?"
  with `calculation.run_info.print()` and
  `json.dump(calculation.run_info.read()["extensions"], file)`.
- There is no command line interface for it (`py4vasp --help` lists `convert`,
  `generate`, `symmetrize`). Archiving the settings next to the results sounds like a
  shell workflow; either add a command or say in the docs that it is Python only.

## Selection hints are case sensitive

`run_info.read("PSTRESS")` answers 'It is a key of the run info: read()["PSTRESS"]',
but `read("pstress")`, `read("luse_vdw")`, or `read("VDW")` get only the generic
"not a source … takes no further selections" message, i.e., the hint is missing for
exactly the mistake that needs it. `_hint_at_existing_key` in
`src/py4vasp/_calculation/run_info.py` could compare ignoring case and name the right
spelling.

## The exported JSON has no units

`read()["extensions"]` keeps the values but drops the units VASP wrote
(`raw.SetupSection.units`), so an archived `"PSTRESS": 0.0` or `"POTIM": 0.5` cannot be
read without the docstring. Consider a units mapping next to the values, e.g.
`read()["units"]` with the same `{section: {KEY: unit}}` layout. The same question
applies to the database (see [units-in-the-schema-fingerprint]).

## What to archive is not said

The docs promise only that `read()["extensions"]` is plain JSON. `json.dumps(read())`
works as well (the core settings are Python scalars), but a user cannot tell whether
that is supported. The extensions also lack the identity of the run (VASP version,
system tag, exit status). Say which one to archive, or add a method that returns the
whole run info as JSON.

## Demo data that an expert distrusts

The demo prints `POTIM: 0.5 fs` and TEBEG/TEEND for an IBRION = 2 relaxation, where
POTIM scales the step. Make the demo's `/setup` consistent with the run it describes.
