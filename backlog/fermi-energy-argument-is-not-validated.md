# A wrong `fermi_energy` argument fails with a raw numpy error

`dos.read/plot/to_frame(fermi_energy=...)` and the same parameter of `band` subtract the
value from the energies without checking it. Plausible slips give errors that do not
say what to fix:

- the whole `calculation.bandgap.read()` dict: `TypeError: unsupported operand type(s)`
- the key as a string, `"valence_band_maximum"`: numpy `UFuncTypeError`
- `calculation.bandgap[:].read()["valence_band_maximum"]`, one value per step:
  `ValueError: operands could not be broadcast`

Check that the value is a real scalar and raise `exception.IncorrectUsage` otherwise,
e.g. "fermi_energy must be a single energy in eV; did you pass the whole bandgap
result?". Do it in one helper shared by `DosHandler` and `BandHandler`.

Passing an energy relative to the Fermi energy instead of an absolute one cannot be
caught this way, because it still lies inside the energy mesh. The docstring warns
about that.

Found by a simulated user and the code review of the Dos `fermi_energy` parameter.
