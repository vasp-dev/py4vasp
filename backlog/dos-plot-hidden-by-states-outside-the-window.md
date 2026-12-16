# States outside EMIN and EMAX hide the DOS plot

If EMIN or EMAX cut off part of the spectrum, VASP collects the remaining states in the
first or last point of the DOS. For NiO with EMIN = -6 the first point is about 1700/eV,
so `dos.plot()` scales the y axis to it and the actual DOS looks like a flat line.

Setting `graph.yrange` fixes the plot, but `dos.plot` does not mention it. Either
document this with an example or leave the collecting points out of the y range.

Found by a simulated user of the projections of dos and band.
