# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)


class Quantity:
    """A class with the constructors all quantities share."""

    @classmethod
    def from_data(cls, raw_data):
        """The documentation leaves out this constructor."""

    @classmethod
    def from_file(cls, file):
        """The documentation leaves out this constructor."""

    @classmethod
    def from_path(cls, path=None):
        """The documentation leaves out this constructor."""

    def read(self):
        """This method follows the constructors."""

    @property
    def size(self):
        """This property follows the constructors."""


class Batch:
    """Users create this class with its constructors."""

    @classmethod
    def from_file(cls, file):
        """The documentation includes this constructor."""
