# The DOS gives no warning where it is incomplete

VASP computes the DOS only from the `NBANDS` bands of the calculation. Above the energy
where the highest band starts, i.e., the minimum over **k** of the highest band, states
of the bands left out are missing, so the DOS there is too small. With the default
`NBANDS` the DOS then trails off at the top of the energy mesh, which looks like a
physical feature. Users who plot the conduction bands, or an agent asked for a wide
energy window, read it as real.

`calculation.dos.plot()` should warn when the plotted range extends above that energy,
naming `NBANDS` as the fix.

The DOS data alone cannot tell: `raw.Dos` holds energies, DOS, Fermi energy and
projections, but no eigenvalues. The eigenvalues are in the same run
(`calculation.band.read()["bands"]`), so the warning needs either a raw field on `Dos`
pointing at them or a check across quantities. Decide first how this works for the
other DOS sources (`kpoints_opt`, `qp`, ...), whose bands come from a different
dataset.

Reported by an agent writing DOS evaluation examples, tested on py4vasp 0.11.3.
