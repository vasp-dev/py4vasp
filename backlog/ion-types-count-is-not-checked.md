# `ion_types` with the wrong number of names is accepted silently

`ion_types` relabels the ion types of a structure, one name per type. None of the
structure routines checks the number of names, and they fail in different ways:

- One name per *atom*, e.g. the list `read()["elements"]` returns, is accepted. The
  first names are spread over the counts of the types and the rest dropped: for
  Sr2TiO4 the labels `["Ba", "Ba", "Zr", "S", "S", "S", "S"]` give the elements
  Ba Ba Ba Zr Zr Zr Zr. Nothing warns, and the error is hard to spot in a large view.
- Too few names: `read(ion_types=["Ba", "Zr"])` returns 3 elements for 7 positions,
  and `to_POSCAR` writes the inconsistent lines "Ba Zr" / "2 1 4". `plot` raises, but
  its message ("Number of elements (3) inconsistent with number of positions (7)")
  speaks of numbers the user never passed.
- Too many names: `to_POSCAR` writes "Ba Zr S Se" / "2 1 4"; `plot` drops "Se".

All routines that take `ion_types` (`read`, `to_dict`, `to_view`, `plot`, `to_POSCAR`,
`to_ase`, `to_mdtraj`) should raise IncorrectUsage unless there is exactly one name per
type, e.g. "ion_types has 2 names, but the structure has 3 ion types (Sr, Ti, O)."
