# The database does not know whether a run used a machine-learned force field

Deferred from part 2 of the database sprint agreed with Zahed (VASP database),
[run-info-extensions-and-core-tags-in-database]. Zahed wants to filter and sort on the
machine-learned force field (MLFF) mode, `ML_MODE` (`train`, `run`, `refit`, `select`,
`none`), as a core field of `RunInfoModel`.

## Why it is not in part 2

The dataset the tag list pointed to, `setup/plugins/ML_MODE`, is a different tag: it is
`PLUGINS/ML_MODE` of the Python plugin interface (`none`, `run`, `delta`, `run-legacy`;
see `write_plugins` in VASP's `plugins.F`), not the MLFF mode. The MLFF code is fairly
separate from the rest of VASP and does not write its settings to `/setup` in
`vaspout.h5`, and that is not easy to change.

## What to do

- Find out on the VASP side whether and where the MLFF can write `ML_MODE` (and perhaps
  `ML_LMLFF`) to `vaspout.h5`, or whether py4vasp can take it from another source,
  e.g. `input/incar` or the `ML_LOGFILE`.
- Then add it like the other core settings: `raw.RunInfo`, the `run_info` source in
  `src/py4vasp/_raw/definition.py`, `_CORE_STRINGS` in
  `src/py4vasp/_calculation/run_info.py`, a print group, and `RunInfoModel`, with one
  bump of `__DB_SCHEMA__`.
- Do not store `setup/plugins/ML_MODE` under the name `ML_MODE`: a user would read the
  plugin mode as the MLFF mode. If the plugin mode is useful, it stays in the
  extensions (`read()["extensions"]["plugins"]["ML_MODE"]`).
