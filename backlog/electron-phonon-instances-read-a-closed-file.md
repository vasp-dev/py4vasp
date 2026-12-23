# Electron-phonon instances read from a closed file

`calculation.electron_phonon.self_energy[0]` returns an instance, but `print(instance)`,
`instance.to_dict()`, and `instance.fan()` raise `RuntimeError: Unable to synchronously get
dataspace`. The same happens for `mobility()`, `seebeck()`, `peltier()`,
`electronic_conductivity()`, `electronic_thermal_conductivity()`, and `figure_of_merit()`
of `electron_phonon.transport[0]`, i.e., for most of the documented examples.

`__getitem__` and `select` of `ElectronPhononSelfEnergy` and `ElectronPhononTransport`
create the instance inside of `with self._source.access(...)`. It keeps the lazy datasets
of the raw data, and the file is closed when the method returns. Check
`electron_phonon.bandgap` as well. The unit tests use `from_data` with arrays in memory and
cannot notice.

Let the instance open the source again whenever it reads, or load the data eagerly. Test
it on data written to an HDF5 file.
