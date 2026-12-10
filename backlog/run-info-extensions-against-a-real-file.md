# Check the run_info extensions against a real `vaspout.h5`

`run_info.read()["extensions"]` is converted to plain JSON (lists, Python scalars,
NaN and ±Infinity become `None`) so that the VASP database can store it as one JSON
column. The tests use a synthetic h5 file
(`test_run_info_extension_of_every_kind_is_plain_json` in `tests/raw/test_read.py`)
with every kind of dataset the setup writer emits: int, real, logical (`dtype="bool"`)
and string scalars, int/real/logical vectors, string arrays, 2D arrays, keys repeated
in different sections, and `functional_<N>` subgroups.

No real file was available. The `setup_writer` build of VASP
(`~/code/setup_writer`, May 2026) reports version 6.6.0 and wrote no `/setup` group
for a small Si run, so `read.run_info_extension` refuses it.

## What to do

Once a VASP build writes `/setup` and `/metadata` (version ≥ 6.7.0):

- Run a calculation that sets many tags (spin polarization with `MAGMOM`, `LDAU`
  arrays, a hybrid functional with several `functional_<N>` subgroups, GW tags like
  `CSHIFT`/`ENCUTGW` that also exist in other sections) and read its extensions.
- Assert `json.dumps(extensions, allow_nan=False)` succeeds and that every dataset
  below `/setup` and `/metadata` appears as a key of its section.
- Look for dataset kinds the synthetic test does not cover (e.g. complex numbers,
  compound types, attributes other than `dtype`, `units`, `description`) and extend
  `_plain_json` in `src/py4vasp/_calculation/run_info.py` if needed.
- Consider adding a small real file as a test fixture.
