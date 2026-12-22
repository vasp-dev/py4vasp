# Batch.from_many_paths is easy to misuse

A simulated user who read only the documentation ran into two problems:

- A wildcard also matches files although the documentation promises "all matching
  directories". `Batch.from_many_paths(scan="scan/*")` includes `scan/batch.h5`, and
  reading fails with a `FileAccessError` for `scan/batch.h5/vaspout.h5`.
- The docstrings of `from_many_paths` and `from_many_files` say "passing in a
  dictionary", but the methods take keyword arguments. Passing a dictionary raises a
  bare `TypeError`. An example with `name=path` and `**dictionary` would help.
