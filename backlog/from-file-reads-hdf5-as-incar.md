# `Calculation.from_file("vaspout.h5").incar.read("file")` parses the HDF5 file as INCAR

The file passed to `from_file` replaces the file of every source, including the ones that
read a text file. For the INCAR, `read.incar_file` replaces characters it cannot decode,
so it parses the binary content without an error and prints thousands of warnings.
`is_available("file")` is also True, even if there is no INCAR. `_State._run_data_factory`
(`src/py4vasp/_raw/access.py`) already rejects text files for a calculation in a group; it
should do the same if the file is an HDF5 file.
