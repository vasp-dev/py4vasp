# `plot` shows only `(*args, **kwargs)` in help()

`plot` is the first routine a user tries, but `help(calculation.structure.plot)` (and
`to_ngl`, and `plot` of the other quantities) shows the signature `(*args, **kwargs)`
and a docstring that says "refer to the :meth:`to_view` method", with the Sphinx role
printed raw. A notebook user who looks for the supercell or the ion types with `plot?`
finds neither.

Give `plot` the signature and the parameter documentation of the routine it forwards to
(`to_view` or `to_graph`), e.g. by copying `__signature__` and the docstring when the
mixin defines it, so `help()`, tab completion, and the generated documentation show the
real parameters.
