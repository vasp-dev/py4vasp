# INCAR: input side and keeping the parser in sync with VASP

`calculation.incar` reads the INCAR after a run: `parse.INCAR` (`src/py4vasp/_util/parse.py`)
ports VASP's reader (`incar_reader.F`), and `read()` types the values with what VASP
stored under `input/incar`. Left open:

- **Set up the input before a run.** The agreed shape is `calc.input.INCAR` (and
  `POSCAR`, `KPOINTS`) bound to the directory of the calculation, built on
  `py4vasp.control`, e.g. `calc.input.INCAR["ENCUT"] = 520`. `calc.incar` stays the
  read-only record of what VASP used. Writing needs the inverse of `parse.INCAR`;
  VASP's `incar_to_string` (`incar_reader.F:365`) shows how it quotes and escapes, and
  a round trip through `parse.INCAR` is the natural test.
- **Types without a run.** The source `"file"` returns every value as a string, because
  VASP decides the type only when a routine reads the tag. Typing them needs a table of
  the type of every tag; `/setup` of any vaspout.h5 holds one for the tags VASP knows.
  The same table would let `read("file")` warn about a misspelled tag before the run,
  which a user checking an INCAR expects (found by the user simulation).
- **Follow VASP's reader.** `parse.INCAR` ports the fixes of the VASP branch
  `incar-h5-uppercase` (commits ddb7f4f8b..807dccafd: comments before quotes, missing
  or misplaced closing quotation marks, `A/B {`, text after `}`, empty tag names, tabs,
  continuation before CRLF/CR). If that merge request changes before it lands, port the
  changes; its unit tests in `unit-test/test_incar.pf` are mirrored in
  `tests/util/test_parse.py`.
