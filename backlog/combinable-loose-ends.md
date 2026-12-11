# Loose ends of offering routines that combine

`vasp.backend.combinable` lists the routines whose result adds with `+` to the result of
another routine. It decides from the types of the results and the descriptions of the
routines alone, so a tool can ask it without reading data. A few things it cannot tell
yet:

- **Line plots.** `Graph + Graph` refuses axes labeled differently
  (`merge.merge_field_or_raise`), and line plots of different quantities label their
  axes after their quantity, e.g. "DOS (1/eV)" next to "Energy (eV)". `combinable`
  therefore offers only contour, quiver, and STM graphs (`_PLANE_GRAPHS` in
  `_util/describe.py`). Line plots could join once py4vasp reconciles differing labels,
  e.g. as subplots or with a second y axis, or once a line plot declares its axes so
  that they can be compared without building the graph.
- **The structures themselves.** The check compares the steps, not the atoms and cells
  behind them. Two sources can hold different structures: the exciton density of the
  demo sits in another cell than the structure. An argument only one routine takes can
  also change the atoms, e.g. `ion_types` of `structure.to_view`. `View + View` then
  raises. Comparing the elements and the cell of each routine's structure would catch
  this, at the cost of reading them.
- **Planes in different spaces.** `band.to_quiver` draws the spin texture in reciprocal
  space but counts as a plane graph, so it is offered next to contours of the density in
  real space.
