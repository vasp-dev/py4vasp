# Loose ends of the band structure table and of replacing elements

Found by a simulated user who read only the documentation while validating the row order
of `Band.to_frame` and the check of the number of `ion_types`.

## Band structure as a table

- **No index of band and k-point.** The rows are ordered by k-point, but no column says
  which band or k-point a row belongs to. "Band 6 along the path" needs
  `groupby(...).cumcount()`, and k-points without a label can be picked only by comparing
  floating-point distances. Columns `band` and `kpoint` would solve both.
- **The labels depend on the source.** The default source labels Γ as `Γ`, the
  `kpoints_opt` source of the demo as `$[0 0 0]$`, so the same filter returns nothing.
- **`to_csv` accepts any suffix and no pandas options.** `filename="bands.xlsx"` writes
  CSV text, and `index=False` or `float_format` raise a bare `TypeError` about `to_frame`.

## Replacing elements with `ion_types`

- **Names are not checked.** `to_POSCAR(ion_types=["Ba", "Zx", "S"])` writes `Zx`;
  `to_ase` fails with a bare `KeyError`. Decide whether to warn or to raise for a name
  that is not an element, considering POTCAR variants and dummy names.
- **Hard to find.** Only the `ion_types` parameter and an example of `to_POSCAR` mention
  it; the "Common tasks" of `py4vasp.calculation` do not.
- **`py4vasp.control` has no page in the documentation**, although the examples of
  `to_POSCAR` use it, and `control.POSCAR.from_string` raises a bare `FileNotFoundError`
  if the directory does not exist.
