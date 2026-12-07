# Electronic minimization: usability gaps

Found by a documentation-only user trial of `is_converged` on real VASP 6.6 runs (fcc Al,
ALGO = Normal and ALGO = All). All of these are on master as well.

- **`read()` docstring lists selections it rejects.** It names `iteration_number`,
  `free_energy`, ..., `difference_charge_density`, but the accepted tokens are the
  OSZICAR labels `N, E, dE, deps, ncg, rms, rms_c`. The error message then recommends
  `rms_c`, which an ALGO = All run rejects because its column is `ort`. The message
  should list the columns of this run, as `selections()` already does.
- **`print()` and `read()` do not show convergence**, so the obvious "let me look" path
  never reveals whether a step converged. A column or a line per ionic step would do.
- **Out-of-range step** (`electronic_minimization[5]` on a two-step run) raises a bare
  `IndexError: Index (5) out of range for (0-1)` instead of a py4vasp exception saying
  how many ionic steps exist.
- **`ort` reads NaN in the first step** where the file has 0.0, because the sanity
  threshold meant for rms(c) also applies to the orthonormality column.
- **`run_info` reports "how a run ended" but not whether the electronic minimization
  converged**, and on VASP 6.6.0 says "exit status: unknown (requires a newer VASP)".
  It is the first place users look for this.
