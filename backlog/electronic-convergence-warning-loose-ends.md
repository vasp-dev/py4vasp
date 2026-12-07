# Electronic convergence warning: loose ends

`electronic_minimization.is_converged()` reads the VASP dataset
`/intermediate/ion_dynamics/electronic_minimization_converged` (1 = converged). Older
VASP versions do not write it; their `electronic_step_converged` claimed convergence for
every step, so py4vasp ignores it, reports every step as converged and warns.

- **Name the VASP version.** The warning says "VASP versions before this dataset was
  introduced". Once the VASP fix (branch `fix-h5-elmin-converged` of VASP) is released,
  name that version in the warning and in the `is_converged` docstring.
- **Warning location.** The warning is attributed to `_calculation/dispatch.py`, not to
  the user's line, because the call passes through a varying number of dispatch frames.
  A user cannot tell from the location which call triggered it. Either compute the
  stacklevel past the dispatch frames, or, on Python 3.12+, use `skip_file_prefixes`.
