# `partial_density` returns the total for a spin that VASP did not compute

Without spin polarization, `calculation.partial_density.to_numpy("up")` and `"down"` both
return the total density instead of half of it, and `to_view("up")` draws it with the
label "up". Even a typo is accepted: `to_numpy("nonsense")` returns the total, because
`PartialDensityHandler.to_numpy` checks the selection only for spin-polarized data.
`bader_charge` uses the same method.

The existing tests (`test_non_polarized_to_numpy`, `test_split_bands_to_numpy`, and an STM
test) expect the total for "up" and "down", so decide first whether to keep that for STM
images. `density` raises NoData for a missing component. A typo should raise
IncorrectUsage in any case.

Found by the review of the same problem in `density`.
