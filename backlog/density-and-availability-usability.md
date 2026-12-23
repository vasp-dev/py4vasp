# Selecting the magnetization and checking what is available

Found by a simulated user who read only the documentation, on the demo calculations.

- **Misspelled magnetization of a noncollinear density.** `density.plot("magnetisation")`
  suggests nothing and the valid selections it lists lack "magnetization", although
  "magnetization(3)" works. The list contains the internal "_density".
- **`m(3)` of a collinear density** answers "Conflicting keys 'm' and '3' act on the same
  index" instead of saying that a collinear magnetization has one component.
- **`density.is_available("m")` is False although there is a magnetization**, because the
  argument is a source. Raise an error for a selection that is not a source?
- **A path without a calculation has an empty listing.**
  `Calculation.from_path("typo").selections(only_available=True)` returns `{}`; a warning
  that there is no vaspout.h5 in this directory would name the reason.
- **Finding the listing.** "Common tasks" in `py4vasp.calculation` does not answer which
  results a directory contains.
- **Wrong argument names.** `dos.plot(efermi=1)` raises a bare TypeError about `to_graph`.
- **`fermi_energy=nan`** is accepted and shifts every energy to NaN.
