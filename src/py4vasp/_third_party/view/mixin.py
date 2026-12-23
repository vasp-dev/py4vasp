# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import abc
from typing import Any

from py4vasp._third_party.view.view import View
from py4vasp._util.forward import document_arguments

"""Use the Mixin for all quantities that define an option to produce a structure view.
This will automatically implement all the common functionality to visualize this data.turn this graphs into
different formats."""


class Mixin(abc.ABC):
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        names = ("plot", "to_ngl", "to_vasp_viewer")
        document_arguments(cls, Mixin, names, target="to_view")

    @abc.abstractmethod
    def to_view(self, *args, **kwargs) -> View:
        pass

    def plot(self, *args: Any, **kwargs: Any) -> View:
        """Visualize the quantity in the structure.

        This method takes the same arguments as :py:meth:`to_view` and returns the same
        result.

        Returns
        -------
        View
            A visualization of the quantity within the crystal structure.
        """
        return self.to_view(*args, **kwargs)

    def to_ngl(self, *args, **kwargs):
        """Convert the view to an NGL widget.

        This method takes the same arguments as :py:meth:`to_view` and converts the
        resulting View to an NGL widget.

        Returns
        -------
        NGLWidget
            A widget to display the structure and other quantities in the unit cell.
        """
        return self.to_view(*args, **kwargs).to_ngl()

    def to_vasp_viewer(self, *args, **kwargs):
        """Convert the view to a VASP Viewer widget.

        This method takes the same arguments as :py:meth:`to_view` and converts the
        resulting View to a VASP Viewer widget.

        Returns
        -------
        VASPViewerWidget
            A widget to display the structure and other quantities in the unit cell.
        """
        return self.to_view(*args, **kwargs).to_vasp_viewer()
