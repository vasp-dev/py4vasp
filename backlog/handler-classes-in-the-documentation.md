# The documentation shows the internal handler classes

The pages of the quantities use `automodule` with `:members:`, which includes every class
without a leading underscore. So most of them describe next to `Band` also the internal
`BandHandler` with nearly the same methods, and a reader cannot tell which one to use.

Either skip the classes registered as handlers with the `autodoc-skip-member` event in
`_sphinx/__init__.py` or document only the dispatcher and the public classes explicitly.
