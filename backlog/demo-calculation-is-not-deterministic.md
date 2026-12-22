# The demo calculation is not deterministic

docs/_index.rst calls `demo.calculation()` "a small, deterministic calculation", but some
of its data is random on every call: `demo.calculation().density.read()["charge"]`
differs between two fresh Python processes, and so do the contour plots made from it.
A user who saves a figure, changes a setting and saves it again cannot compare the two.
Seed the random data of the demo (or derive it from a fixed formula), or drop the claim.
