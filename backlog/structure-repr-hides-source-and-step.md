# The repr of a structure hides its source and the selected step

The repr of a structure created with `calculation.structure.from_POSCAR(text)` claims
`Structure.from_path(PosixPath('<cwd>'))`, although nothing was read from the current
directory. Evaluating it gives another structure or an error.

`repr(structure[0])` equals `repr(structure)`, so the repr hides the selected step.
