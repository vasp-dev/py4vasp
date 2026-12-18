# The demo data cannot show a parameter scan

`Batch` is meant for convergence scans, e.g. of ENCUT, but every
`py4vasp.demo.calculation()` contains the same total energy (-42.5 eV) and zero forces in
the last step. The other demo systems (`metal`, `collinear`, `surface`, `perovskite`)
contain no energy at all. A user who tries `Batch` on demo data therefore cannot check
that each name maps to the right run; in a user simulation this required editing
`intermediate/ion_dynamics/energies` with h5py.

Option: an argument of `demo.calculation` that varies the energies (and forces) along a
parameter, e.g. `demo.calculation(path, encut=500)`, so that the examples of `Batch` and
`BatchQuantity` show a converging energy. The showcase data must stay deterministic.
