# The hint for choosing a band in a spin texture does not parse

`calc.band.to_quiver("sigma_x~sigma_y")` without a band fails with "A band must be chosen,
but none are given. Please adapt your `selection` argument to include, e.g., `band[1]`."
Following the hint, `to_quiver("sigma_x~sigma_y(band[1])")` fails again: the selection
cannot be parsed. The working form is `band=1`, e.g. `"sigma_x~sigma_y(band=1)"`. Fix the
message (and check the docstring of `Band.to_quiver` uses the same form).
