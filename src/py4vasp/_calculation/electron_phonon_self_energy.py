# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
from collections import abc

from py4vasp import exception, raw
from py4vasp._calculation.dispatch import (
    DataSource,
    is_available_raw,
    merge_default,
    merge_strings,
    quantity,
)
from py4vasp._calculation.electron_phonon_accumulator import ElectronPhononAccumulator
from py4vasp._calculation.electron_phonon_instance import ElectronPhononInstance
from py4vasp._util import check, convert


class SelfEnergyInstance(ElectronPhononInstance):
    """
    Represents a single instance of electron-phonon self-energy calculations.
    This class provides access to the electron-phonon self-energy data for a specific
    self-energy accumulator. It allows retrieval of various components of the
    self-energy, such as Debye-Waller and Fan terms.

    Examples
    --------
    >>> from py4vasp import calculation
    >>> instance = calculation.electron_phonon.self_energy[0]
    >>> print(instance)
    >>> data = instance.to_dict()
    >>> fan = instance.fan()
    """

    def __str__(self):
        """
        Return a string representation of the self energy instance.

        Returns
        -------
        str
            String representation including chemical potential and number of bands
            included in the sum.
        """
        return f"Electron-phonon self-energy instance {self.index + 1}:\n{self._metadata_string()}"

    def to_dict(self):
        """
        Convert the electron-phonon self-energy instance to a dictionary.

        Returns
        -------
        dict
            Dictionary containing metadata, eigenvalues, fan terms, debye_waller terms,
            and energies for this self-energy instance.
        """
        return {
            "metadata": self.read_metadata(),
            "eigenvalues": self.parent.eigenvalues(),
            "fan": self._get_fan(),
            "debye_waller": self._get_data("debye_waller"),
            "energies": self._get_data("energies"),
            "temperatures": self._get_data("temperatures"),
        }

    def _get_fan(self):
        return convert.to_complex(self._get_data("fan"))

    def fan(self):
        """
        Return the Fan contribution to the electron-phonon self-energy as a sparse tensor.

        Returns
        -------
        SparseTensor
            Sparse tensor containing Fan self-energy contributions for specific
            band, k-point, and spin combinations.
        """
        return self._make_sparse_tensor(self._get_fan())

    def debye_waller(self):
        """
        Return the Debye-Waller contribution to the electron-phonon self-energy as a sparse tensor.

        Returns
        -------
        SparseTensor
            Sparse tensor containing Debye-Waller self-energy contributions for specific
            band, k-point, and spin combinations.
        """
        return self._make_sparse_tensor(self._get_data("debye_waller"))

    def self_energy(self):
        """
        Return the total electron-phonon self-energy as a sparse tensor.

        Returns
        -------
        SparseTensor
            Sparse tensor containing the sum of Fan and Debye-Waller contributions
            for specific band, k-point, and spin combinations.
        """
        self_energy = self._get_fan() + self._get_data("debye_waller")
        return self._make_sparse_tensor(self_energy)

    def energies(self):
        """
        Return the energies at which the self energy was evaluated as a sparse tensor.

        Returns
        -------
        SparseTensor
            Sparse tensor containing energy values for specific band, k-point,
            and spin combinations.
        """
        return self._make_sparse_tensor(self._get_data("energies"))

    def _make_sparse_tensor(self, tensor_data):
        band_kpoint_spin_index = self._get_data("band_kpoint_spin_index").T - 1
        band_start = self._get_data("band_start")
        return SparseTensor(band_kpoint_spin_index, band_start, tensor_data)


class ElectronPhononSelfEnergyHandler(abc.Sequence):
    """Handler for electron-phonon self-energy data."""

    def __init__(self, raw_data: raw.ElectronPhononSelfEnergy):
        self._raw_data = raw_data

    @classmethod
    def from_data(
        cls, raw_data: raw.ElectronPhononSelfEnergy
    ) -> "ElectronPhononSelfEnergyHandler":
        return cls(raw_data)

    def _accumulator(self):
        return ElectronPhononAccumulator(self, self._raw_data)

    def __str__(self):
        return str(self._accumulator())

    def to_dict(self):
        return self._accumulator().to_dict()

    def selections(self):
        base_selections = {
            convert.quantity_name(self.__class__.__name__.replace("Handler", "")): [
                "default"
            ],
        }
        return self._accumulator().selections(base_selections)

    def chemical_potential_mu_tag(self):
        return self._accumulator().chemical_potential_mu_tag()

    def select(self, selection):
        indices = self._accumulator().select_indices(selection)
        return [SelfEnergyInstance(self, index) for index in indices]

    def _get_data(self, name, index):
        return self._accumulator().get_data(name, index)

    def eigenvalues(self):
        return self._raw_data.eigenvalues[:]

    def __getitem__(self, key):
        if 0 <= key < len(self._raw_data.valid_indices):
            return SelfEnergyInstance(self, key)
        raise IndexError("Index out of range for electron-phonon self energy instance.")

    def __len__(self):
        return len(self._raw_data.valid_indices)


@quantity("self_energy", group="electron_phonon")
class ElectronPhononSelfEnergy(abc.Sequence):
    """Access and analyze electron-phonon self-energy data.

    This class provides methods to access, select, and analyze the electron-phonon
    self-energy. It allows you to retrieve various quantities
    such as eigenvalues, Debye-Waller and Fan self-energies, and scattering
    approximations for different selections of bands, k-points, and spin channel.

    Main features:
        - Retrieve self-energy data for specific bands, k-points and spin channels.
        - Convert self-energy data to dictionaries for further analysis.
        - Iterate over all available self-energy instances.

    Examples
    --------
    >>> from py4vasp import calculation
    >>> print(calculation.electron_phonon.self_energy)
    >>> instance = calculation.electron_phonon.self_energy[0]
    >>> data = instance.to_dict()
    """

    def __init__(self, source, quantity_name: str = "electron_phonon_self_energy"):
        self._source = source
        self._quantity_name = quantity_name

    @classmethod
    def from_data(
        cls, raw_data: raw.ElectronPhononSelfEnergy
    ) -> "ElectronPhononSelfEnergy":
        return cls(source=DataSource(raw_data))

    def _handler_factory(self, raw):
        return ElectronPhononSelfEnergyHandler.from_data(raw)

    def print(self, selection: str | None = None) -> None:
        """Print a string representation of this quantity.

        Parameters
        ----------
        selection : str | None
            Select which source of the quantity is printed. If you select multiple
            sources, py4vasp prints one block per source.
        """
        print(self.__str__(selection))

    def __str__(self, selection: str | None = None) -> str:
        return merge_strings(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ElectronPhononSelfEnergyHandler.__str__,
        )

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))

    def read(self, selection: str | None = None) -> dict:
        """Return a dictionary that lists how many accumulators are available

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.

        Returns
        -------
        dict
            Dictionary containing information about the available accumulators.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ElectronPhononSelfEnergyHandler.to_dict,
        )

    def to_dict(self, selection: str | None = None) -> dict:
        """Convenient alias for :py:meth:`read`. Please read the documentation there."""
        return self.read(selection)

    def selections(self) -> dict:
        """Return a dictionary describing what options are available to read the electron self-energies.

        Returns
        -------
        dict
            Dictionary containing available selection options with their possible values.
            Keys include selection criteria like "nbands_sum", "scattering_approx", and
            "selfen_delta".
        """
        return merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            ElectronPhononSelfEnergyHandler.selections,
        )

    def chemical_potential_mu_tag(self, selection: str | None = None):
        """Return the chemical potential tag and values.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.

        Returns
        -------
        tuple
            A tuple containing (tag_name, values_array) where tag_name is a string
            describing the chemical potential parameter and values_array contains
            the numerical values.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ElectronPhononSelfEnergyHandler.chemical_potential_mu_tag,
        )

    def select(self, selection):
        """Return a list of SelfEnergyInstance objects matching the selection.

        Parameters
        ----------
        selection : str
            String representing the selection criteria (e.g., "nbands_sum",
            "scattering_approx", "selfen_delta") and the desired values for those
            properties

        Returns
        -------
        list[SelfEnergyInstance]
            Instances that match the selection criteria.
        """
        with self._source.access(self._quantity_name) as raw:
            instances = self._handler_factory(raw).select(selection)
        return [SelfEnergyInstance(self, instance.index) for instance in instances]

    def _get_data(self, name, index):
        return merge_default(
            self._source,
            self._quantity_name,
            None,
            self._handler_factory,
            ElectronPhononSelfEnergyHandler._get_data,
            name,
            index,
        )

    def eigenvalues(self, selection: str | None = None):
        """Return the eigenvalues from the raw data.

        Parameters
        ----------
        selection : str | None
            Select the source of the data. This quantity has only the default source;
            the argument exists for compatibility with older versions of py4vasp.

        Returns
        -------
        np.ndarray
            Array containing eigenvalues for all k-points, bands, and spin channels.
        """
        return merge_default(
            self._source,
            self._quantity_name,
            selection,
            self._handler_factory,
            ElectronPhononSelfEnergyHandler.eigenvalues,
        )

    def __getitem__(self, key):
        # the handler reads only while the source is open, but the user reads the data of
        # the instance later, so the instance gets this object to open the source again
        with self._source.access(self._quantity_name) as raw:
            instance = self._handler_factory(raw)[key]
        return SelfEnergyInstance(self, instance.index)

    def __len__(self):
        with self._source.access(self._quantity_name) as raw:
            return len(self._handler_factory(raw))

    def _is_available(self, raw_data, selection=None, method=None) -> bool:
        if not is_available_raw(self._quantity_name, raw_data, selection=selection):
            return False
        # VASP does not write the scattering approximation in every run; the instances
        # can still be read, but printing or listing them needs it
        reading = method in (None, "read", "to_dict")
        approximations = raw_data.scattering_approximation
        return reading or not any(map(check.is_none, approximations))


class SparseTensor:
    """
    A sparse tensor implementation for electron-phonon data.

    This class provides efficient storage and access to tensor data that is only
    defined for specific combinations of band, k-point, and spin indices.

    Parameters
    ----------
    band_kpoint_spin_index : array_like
        Index mapping for (band, kpoint, spin) combinations.
    band_start : int
        Starting band index for valid data.
    tensor : array_like
        The actual tensor data values in compressed form.
    """

    def __init__(self, band_kpoint_spin_index, band_start, tensor):
        self._band_kpoint_spin_index = band_kpoint_spin_index
        self._band_start = band_start
        self._tensor = tensor

    def _get_band_kpoint_spin_index(self, spin, kpoint, band):
        if 0 <= band < self._band_start:
            raise exception.IncorrectUsage(
                f"Band index {band} is not in valid range {self._band_range_string()}."
            )
        try:
            if band > 0:
                band -= self._band_start
            return self._band_kpoint_spin_index[band, kpoint, spin]
        except IndexError:
            raise exception.IncorrectUsage(
                f"Invalid indices: {spin=}, {kpoint=}, {band=}. "
                f"Valid ranges are: 0 <= spin < {self._band_kpoint_spin_index.shape[2]}."
                f", 0 <= kpoint < {self._band_kpoint_spin_index.shape[1]}, "
                f", {self._band_range_string()}."
            )

    def _band_range_string(self):
        range_ = self.valid_bands
        return f"{range_.start} <= band < {range_.stop}"

    @property
    def valid_bands(self):
        """
        Return the range of valid band indices.

        Returns
        -------
        range
            Range object representing the valid band indices.
        """
        return range(
            self._band_start, self._band_start + self._band_kpoint_spin_index.shape[0]
        )

    def __getitem__(self, spin_kpoint_band_tuple):
        """
        Access tensor data for specific spin, k-point, and band indices.

        Parameters
        ----------
        spin, kpoint, band : int
            Spin, k-point, and band indices.

        Returns
        -------
        array_like
            The tensor data at the specified indices.

        Raises
        ------
        IncorrectUsage
            If the tuple doesn't contain exactly three indices, if band index
            is outside valid range, or if indices are invalid.
        DataMismatch
            If the calculation for the specified indices was not performed.
        """
        if len(spin_kpoint_band_tuple) != 3:
            raise exception.IncorrectUsage(
                "Please provide exactly three indices for spin, kpoint and band."
            )
        spin, kpoint, band = spin_kpoint_band_tuple
        index_ = self._get_band_kpoint_spin_index(spin, kpoint, band)
        if index_ < 0:
            raise exception.DataMismatch(
                f"The calculation for {band=} {kpoint=} {spin=} was not performed."
            )
        return self._tensor[index_]
