# Check typical calls with a type checker in CI

The annotations of py4vasp's routines have two readers: tools that build a form from
them (through `Annotated` markers such as `slicing.Shape` and `slicing.Choices`), and
type checkers such as pyright and Pylance, which read the source annotations even though
py4vasp ships no `py.typed`. An annotation that is narrowed for a form can make a type
checker flag existing user code, e.g. `supercell=np.array([2, 2, 1])` against
`int | tuple[int, int, int] | None`.

`tests/calculation/test_public_routines.py::test_annotations_keep_accepting_what_they_accepted_before`
guards the parameters where this happened (`supercell`, `normal`, `omega`, `radius`,
`ion_types`). It covers only the parameters it lists, and it approximates what a type
checker accepts.

A stricter guard: a small file of typical user calls (numpy arrays, lists, a `str`
variable for a choice, ...) that CI checks with pyright. It needs pyright as a
development dependency, which is why it was left out so far.
