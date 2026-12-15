# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

import math
import numbers
import re
import types
import typing
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from py4vasp import exception
from py4vasp._raw.data_wrapper import VaspData

# Semantic, fixed-size type aliases for model fields. The length is part of the type
# and is enforced at construction time (see ``_coerce_field`` / ``_DatabaseModel``).
# Use ``List[...]`` only where the number of elements is genuinely variable.
Vector = Tuple[float, float, float]
"""A 3-component real vector (lattice vector, k-point, dipole moment, RGB color)."""
IntVector = Tuple[int, int, int]
"""A 3-component integer vector (grid shape ``(nx, ny, nz)``)."""
Voigt = Tuple[float, float, float, float, float, float]
"""A compact symmetric tensor in Voigt order ``(xx, yy, zz, xy, yz, zx)``."""
VoigtMatrix = Tuple[Voigt, Voigt, Voigt, Voigt, Voigt, Voigt]
"""A 6x6 tensor in Voigt notation (e.g. the elastic modulus)."""

# Counter for intermediate database-schema migrations within one py4vasp release.
# 0 means "the released/default schema" -- the version is then just the bare py4vasp
# series, e.g. "0.11". Increment it whenever any model below changes between releases
# (a test enforces this, see tests/raw/test_schema_version.py); the version then reads
# "0.11+db.1", "0.11+db.2", ... Reset it back to 0 on every new py4vasp minor release.
__DB_SCHEMA__ = 6
# Fields that changed their meaning, keyed by the first value of the counter above from
# which the new meaning holds. The fingerprint cannot see a field change its meaning,
# e.g. its unit, so a bump without a changed field name or type is only accepted with a
# reason recorded here. A change of meaning that rode along with a bump for changed
# fields is recorded as well, because nothing else tells a consumer about it. Empty it
# together with resetting __DB_SCHEMA__ on a new py4vasp minor release.
__DB_SEMANTIC_CHANGES__ = {
    1: "RunInfoModel.phonon_num_modes counts the modes at the Gamma point of the "
    "supercell instead of the branches of the dispersion, which phonon_num_branches "
    "holds now",
}


def schema_version() -> str:
    """The version of the database model schema.

    The ``<major>.<minor>`` part is taken from the current py4vasp version. When the
    :data:`__DB_SCHEMA__` counter is 0 (the released default) the version is just that
    series, e.g. ``"0.11"``. A non-zero counter marks an intermediate migration between
    releases and is appended as ``"+db.<X>"``, e.g. ``"0.11+db.5"``.
    """
    return format_schema_version(__DB_SCHEMA__)


def format_schema_version(counter: int, tag: str = "db") -> str:
    """The version of a schema whose *counter* marks its changes since the release.

    The version is the ``<major>.<minor>`` series of py4vasp, followed by
    ``"+<tag>.<counter>"`` unless the counter is 0, e.g. ``"0.11"`` or ``"0.11+db.5"``.
    """
    from py4vasp import __version__

    major, minor = __version__.split(".")[:2]
    series = f"{major}.{minor}"
    if counter == 0:
        return series
    return f"{series}+{tag}.{counter}"


def parse_schema_version(version: str, tag: str = "db") -> Tuple[str, int]:
    """Split a schema version into ``("<major>.<minor>", counter)``.

    Accepts both the bare released form ``"0.11"`` (counter 0) and the intermediate
    form ``"0.11+db.5"`` (counter 5). Another schema marks its counter with another
    *tag*, e.g. ``"0.11+routine.5"``.
    """
    match = re.fullmatch(rf"(\d+\.\d+)(?:\+{re.escape(tag)}\.(\d+))?", version)
    if match is None:
        raise ValueError(f"'{version}' is not a valid schema version.")
    series, counter = match.groups()
    return series, int(counter) if counter is not None else 0


def _format_type(annotation) -> str:
    """Canonical, interpreter-independent string representation of a field type.

    The bare ``str(annotation)`` is not stable across Python versions (e.g. 3.14
    renders ``Optional[float]`` as ``float | None`` while 3.11 renders it as
    ``typing.Optional[float]``). Rebuilding the string from ``typing`` introspection
    keeps the committed snapshot identical on every supported interpreter.
    """
    if isinstance(annotation, str):
        return annotation
    if annotation is type(None):
        return "None"
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is None:
        return getattr(annotation, "__name__", str(annotation))
    if origin is typing.Union or origin is types.UnionType:
        non_none = [arg for arg in args if arg is not type(None)]
        inner = ", ".join(_format_type(arg) for arg in non_none)
        if len(non_none) < len(args):  # NoneType present -> Optional
            return (
                f"Optional[{inner}]"
                if len(non_none) == 1
                else f"Optional[Union[{inner}]]"
            )
        return f"Union[{inner}]"
    origin_name = getattr(origin, "__name__", str(origin))
    inner = ", ".join(_format_type(arg) for arg in args)
    return f"{origin_name}[{inner}]"


def schema_fingerprint() -> dict:
    """Canonical, JSON-serializable description of every database model.

    Returns ``{"schema_version": schema_version(), "models": {ClassName: [[field, type],
    ...]}}`` with classes and fields sorted by name. The models are discovered as the
    subclasses of :class:`_DatabaseModel` defined in this module, so no registration is
    needed (subclasses defined elsewhere, e.g. throwaway classes in tests, are ignored).
    Only the field name and type are recorded (not the field documentation), so
    documentation edits do not trigger a schema-version bump. ``"changes"`` carries
    :data:`__DB_SEMANTIC_CHANGES__`, the reasons for a bump that changed what a field
    means rather than its name or type. A committed snapshot of
    this fingerprint is checked by ``tests/raw/test_schema_version.py``.
    """
    models = [
        cls for cls in _DatabaseModel.__subclasses__() if cls.__module__ == __name__
    ]
    model_fingerprints: Dict[str, list] = {}
    for model in sorted(models, key=lambda cls: cls.__name__):
        model_fingerprints[model.__name__] = [
            [field_.name, _format_type(field_.type)]
            for field_ in sorted(fields(model), key=lambda field_: field_.name)
        ]
    changes = {str(counter): why for counter, why in __DB_SEMANTIC_CHANGES__.items()}
    return {
        "schema_version": schema_version(),
        "models": model_fingerprints,
        "changes": changes,
    }


def _strip_optional(annotation):
    """Return ``(inner, is_optional)`` splitting ``Optional[X]`` into ``(X, True)``."""
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        args = typing.get_args(annotation)
        non_none = [arg for arg in args if arg is not type(None)]
        is_optional = len(non_none) < len(args)
        if len(non_none) == 1:
            return non_none[0], is_optional
        return typing.Union[tuple(non_none)], is_optional
    return annotation, False


def _coerce_field(value, annotation, name):
    """Coerce ``value`` to native Python matching ``annotation`` and validate it.

    numpy scalars become ``float``/``int``/``bool``, ``np.ndarray`` becomes nested
    ``tuple``/``list``, so the stored model is JSON-serializable. Fixed-size ``Tuple``
    aliases enforce their length; ``List[...]`` allows a variable number of elements.
    ``Dict[...]`` checks its keys and values; ``Any`` takes a JSON scalar or a (nested)
    list of them, but no object and no NaN or Infinity, which a JSON column refuses. Raises :class:`exception.DataMismatch` (naming the field) on any mismatch.
    """
    inner, is_optional = _strip_optional(annotation)
    if isinstance(value, VaspData):
        value = None if value.is_none() else value._data
    if inner is typing.Any:
        return _coerce_json(value, name)
    if value is None:
        if is_optional:
            return None
        raise exception.DataMismatch(f"Field '{name}' must not be None.")
    origin = typing.get_origin(inner)
    if origin is tuple:
        return _coerce_sequence(value, typing.get_args(inner), name, fixed=True)
    if origin is list:
        return _coerce_sequence(value, typing.get_args(inner), name, fixed=False)
    if origin is dict:
        return _coerce_dict(value, typing.get_args(inner), name)
    if origin is None:
        return _coerce_scalar(value, inner, name)
    raise exception.DataMismatch(
        f"Field '{name}' has an unsupported type annotation '{annotation}'."
    )


def _coerce_sequence(value, args, name, *, fixed):
    if isinstance(value, np.ndarray):
        elements = list(value)
    elif isinstance(value, (list, tuple)):
        elements = list(value)
    else:
        raise exception.DataMismatch(
            f"Field '{name}' expected a sequence but got '{type(value).__name__}'."
        )
    if fixed:
        if len(elements) != len(args):
            raise exception.DataMismatch(
                f"Field '{name}' expected {len(args)} elements but got {len(elements)}."
            )
        return tuple(
            _coerce_field(element, args[index], f"{name}[{index}]")
            for index, element in enumerate(elements)
        )
    element_type = args[0]
    return [
        _coerce_field(element, element_type, f"{name}[{index}]")
        for index, element in enumerate(elements)
    ]


def _coerce_dict(value, args, name):
    key_type, value_type = args
    if not isinstance(value, dict):
        raise exception.DataMismatch(
            f"Field '{name}' expected a dict but got '{type(value).__name__}'."
        )
    return {
        _coerce_field(key, key_type, f"{name} key {key!r}"): _coerce_field(
            element, value_type, f"{name}[{key!r}]"
        )
        for key, element in value.items()
    }


def _coerce_json(value, name):
    """Coerce a value of a JSON column; the database refuses NaN and Infinity."""
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [
            _coerce_json(element, f"{name}[{index}]")
            for index, element in enumerate(value)
        ]
    if isinstance(value, float) and not math.isfinite(value):
        raise exception.DataMismatch(
            f"Field '{name}' must be finite to be stored as JSON but got {value}."
        )
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise exception.DataMismatch(
        f"Field '{name}' cannot be stored as JSON because it is a "
        f"'{type(value).__name__}'."
    )


def _coerce_scalar(value, target, name):
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise exception.DataMismatch(
                f"Field '{name}' expected a scalar '{target.__name__}' but got an "
                f"array of shape {value.shape}."
            )
        value = value.item()
    if target is bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        raise _wrong_scalar(name, target, value)
    # bool is a subtype of int/Real, so reject it explicitly for numeric/str targets
    if isinstance(value, (bool, np.bool_)):
        raise _wrong_scalar(name, target, value)
    if target is int:
        if isinstance(value, numbers.Integral):
            return int(value)
        raise _wrong_scalar(name, target, value)
    if target is float:
        if isinstance(value, numbers.Real):
            return float(value)
        raise _wrong_scalar(name, target, value)
    if target is str:
        if isinstance(value, bytes):  # VASP strings often arrive undecoded
            return value.decode()
        if isinstance(value, str):
            return str(value)
        raise _wrong_scalar(name, target, value)
    raise exception.DataMismatch(
        f"Field '{name}' has an unsupported scalar type '{target}'."
    )


def _wrong_scalar(name, target, value):
    return exception.DataMismatch(
        f"Field '{name}' expected '{target.__name__}' but got "
        f"'{type(value).__name__}'."
    )


@dataclass
class _DatabaseModel:
    """Base class for dataclasses that will be stored in the database.

    On construction every field is coerced to a native, JSON-serializable Python type
    and validated against its annotation (see :func:`_coerce_field`). This normalizes the
    numpy scalars and arrays that the producers emit and guarantees that a field actually
    holds the declared type and, for the fixed-size tuple aliases, the declared length.
    """

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            setattr(self, field.name, _coerce_field(value, field.type, field.name))


@dataclass
class CONTCARModel(_DatabaseModel):
    """Data class for storing CONTCAR data in the database."""

    system: Optional[str] = None
    """The description of the system as given in the CONTCAR file (first line)."""


@dataclass
class DispersionModel(_DatabaseModel):
    """Data class for storing dispersion data in the database."""

    eigenvalue_min: Optional[float] = None
    """The minimum eigenvalue across all bands and k-points. This can be used to quickly determine the energy range of the dispersion without having to load the full eigenvalue array."""
    eigenvalue_max: Optional[float] = None
    """The maximum eigenvalue across all bands and k-points. This can be used to quickly determine the energy range of the dispersion without having to load the full eigenvalue array."""
    eigenvalue_min_up: Optional[float] = None
    """The minimum eigenvalue for spin-up electrons across all bands and k-points."""
    eigenvalue_max_up: Optional[float] = None
    """The maximum eigenvalue for spin-up electrons across all bands and k-points."""
    eigenvalue_min_down: Optional[float] = None
    """The minimum eigenvalue for spin-down electrons across all bands and k-points."""
    eigenvalue_max_down: Optional[float] = None
    """The maximum eigenvalue for spin-down electrons across all bands and k-points."""


@dataclass
class StoichiometryModel(_DatabaseModel):
    """Data class for storing stoichiometry data in the database."""

    ion_types: Optional[List[str]] = None
    """The distinct types of ions in the system."""
    num_ion_types: Optional[List[int]] = None
    """The number of ions of each type in the system."""
    num_ion_types_primitive: Optional[List[int]] = None
    """The number of ions of each type in the primitive cell."""
    formula: Optional[str] = None
    """The chemical formula of the system, in the format {element}{count if count > 1 else ''}, e.g. A3B2CD4."""
    compound: Optional[str] = None
    """The name of the compound, in the format {element1}-{element2}-..., e.g. A-B-C."""


@dataclass
class BandModel(_DatabaseModel):
    """Data class for storing band structure data in the database."""

    num_considered_bands: Optional[int] = None
    """The total number of bands that were considered in the band structure calculation."""
    num_occupied_bands: Optional[int] = None
    """The total number of occupied bands across all k-points."""
    num_occupied_bands_up: Optional[int] = None
    """The number of occupied spin-up bands across all k-points."""
    num_occupied_bands_down: Optional[int] = None
    """The number of occupied spin-down bands across all k-points."""
    fermi_energy_raw: Optional[float] = None
    """The raw Fermi energy as read from the OUTCAR file."""
    fermi_energy: Optional[float] = None
    """The Fermi energy used for plotting the band structure, which may be different from the raw Fermi energy based on user input."""

    # dispersion data folded into the band model
    eigenvalue_min: Optional[float] = None
    """The minimum eigenvalue across all bands and k-points, in eV."""
    eigenvalue_max: Optional[float] = None
    """The maximum eigenvalue across all bands and k-points, in eV."""
    eigenvalue_min_up: Optional[float] = None
    """The minimum eigenvalue for spin-up electrons across all bands and k-points, in eV."""
    eigenvalue_max_up: Optional[float] = None
    """The maximum eigenvalue for spin-up electrons across all bands and k-points, in eV."""
    eigenvalue_min_down: Optional[float] = None
    """The minimum eigenvalue for spin-down electrons across all bands and k-points, in eV."""
    eigenvalue_max_down: Optional[float] = None
    """The maximum eigenvalue for spin-down electrons across all bands and k-points, in eV."""


@dataclass
class BandgapModel(_DatabaseModel):
    """Data class for storing band gap data in the database."""

    fundamental_bandgap_spin_independent: Optional[float] = None
    """The value of the fundamental band gap, in eV. This can be used to quickly determine if the system is metallic or insulating."""
    fundamental_bandgap_spin_up: Optional[float] = None
    """The value of the fundamental band gap for spin-up electrons, in eV."""
    fundamental_bandgap_spin_down: Optional[float] = None
    """The value of the fundamental band gap for spin-down electrons, in eV."""
    valence_band_maximum_spin_independent: Optional[float] = None
    """The energy of the valence band maximum, in eV."""
    valence_band_maximum_spin_up: Optional[float] = None
    """The energy of the valence band maximum for spin-up electrons, in eV."""
    valence_band_maximum_spin_down: Optional[float] = None
    """The energy of the valence band maximum for spin-down electrons, in eV."""
    conduction_band_minimum_spin_independent: Optional[float] = None
    """The energy of the conduction band minimum, in eV."""
    conduction_band_minimum_spin_up: Optional[float] = None
    """The energy of the conduction band minimum for spin-up electrons, in eV."""
    conduction_band_minimum_spin_down: Optional[float] = None
    """The energy of the conduction band minimum for spin-down electrons, in eV."""
    kpoint_vbm_spin_independent: Optional[Vector] = None
    """The k-point where the valence band maximum occurs, in fractional coordinates."""
    kpoint_vbm_spin_up: Optional[Vector] = None
    """The k-point where the valence band maximum for spin-up electrons occurs, in fractional coordinates."""
    kpoint_vbm_spin_down: Optional[Vector] = None
    """The k-point where the valence band maximum for spin-down electrons occurs, in fractional coordinates."""
    kpoint_cbm_spin_independent: Optional[Vector] = None
    """The k-point where the conduction band minimum occurs, in fractional coordinates."""
    kpoint_cbm_spin_up: Optional[Vector] = None
    """The k-point where the conduction band minimum for spin-up electrons occurs, in fractional coordinates."""
    kpoint_cbm_spin_down: Optional[Vector] = None
    """The k-point where the conduction band minimum for spin-down electrons occurs, in fractional coordinates."""

    direct_bandgap_spin_independent: Optional[float] = None
    """The value of the direct band gap, in eV. This can be used to quickly determine if the system has a direct or indirect band gap."""
    direct_bandgap_spin_up: Optional[float] = None
    """The value of the direct band gap for spin-up electrons, in eV."""
    direct_bandgap_spin_down: Optional[float] = None
    """The value of the direct band gap for spin-down electrons, in eV."""
    lower_band_direct_bandgap_spin_independent: Optional[float] = None
    """The energy of the highest occupied band at the k-point where the direct band gap occurs, in eV."""
    lower_band_direct_bandgap_spin_up: Optional[float] = None
    """The energy of the highest occupied spin-up band at the k-point where the direct band gap occurs, in eV."""
    lower_band_direct_bandgap_spin_down: Optional[float] = None
    """The energy of the highest occupied spin-down band at the k-point where the direct band gap occurs, in eV."""
    upper_band_direct_bandgap_spin_independent: Optional[float] = None
    """The energy of the lowest unoccupied band at the k-point where the direct band gap occurs, in eV."""
    upper_band_direct_bandgap_spin_up: Optional[float] = None
    """The energy of the lowest unoccupied spin-up band at the k-point where the direct band gap occurs, in eV."""
    upper_band_direct_bandgap_spin_down: Optional[float] = None
    """The energy of the lowest unoccupied spin-down band at the k-point where the direct band gap occurs, in eV."""
    kpoint_direct_bandgap_spin_independent: Optional[Vector] = None
    """The k-point where the direct band gap occurs, in fractional coordinates."""
    kpoint_direct_bandgap_spin_up: Optional[Vector] = None
    """The k-point where the direct band gap for spin-up electrons occurs, in fractional coordinates."""
    kpoint_direct_bandgap_spin_down: Optional[Vector] = None
    """The k-point where the direct band gap for spin-down electrons occurs, in fractional coordinates."""


@dataclass
class BornEffectiveChargeModel(_DatabaseModel):
    """Data class for storing Born effective charge data in the database."""

    eigenvalue_min: Optional[float] = None
    """The minimum eigenvalue of the Born effective charge tensors across all ions. This can be used to quickly determine the range of the Born effective charges without having to load the full array."""
    eigenvalue_min_index: Optional[int] = None
    """The index of the ion with the minimum eigenvalue of the Born effective charge tensor."""
    eigenvalue_max: Optional[float] = None
    """The maximum eigenvalue of the Born effective charge tensors across all ions. This can be used to quickly determine the range of the Born effective charges without having to load the full array."""
    eigenvalue_max_index: Optional[int] = None
    """The index of the ion with the maximum eigenvalue of the Born effective charge tensor."""


@dataclass
class CurrentDensityModel(_DatabaseModel):
    """Data class for storing current density data in the database.

    The current density is a vector field on a grid; the summaries below refer to its
    magnitude |j| aggregated over all grid points and perturbations."""

    grid_shape: Optional[IntVector] = None
    """The shape of the grid on which the current density is evaluated, in the order (nx, ny, nz)."""
    magnitude_min: Optional[float] = None
    """The minimum magnitude of the current density across all grid points and perturbations."""
    magnitude_max: Optional[float] = None
    """The maximum magnitude of the current density across all grid points and perturbations."""
    magnitude_mean: Optional[float] = None
    """The mean magnitude of the current density across all grid points and perturbations."""


@dataclass
class DielectricFunctionModel(_DatabaseModel):
    """Data class for storing dielectric function data in the database."""

    energy_min: Optional[float] = None
    """The minimum energy at which the dielectric function was evaluated, in eV."""
    energy_max: Optional[float] = None
    """The maximum energy at which the dielectric function was evaluated, in eV."""


@dataclass
class DielectricTensorModel(_DatabaseModel):
    """Data class for storing dielectric tensor data in the database."""

    method: Optional[str] = None
    """The method used to calculate the dielectric tensor."""

    total_3d_tensor: Optional[Voigt] = None
    """The full 3D dielectric tensor for the total response, including both ionic and electronic contributions. Because of symmetry, the tensor is shown in its compact form, in the order (xx, yy, zz, xy, yz, zx)."""
    total_3d_isotropic_dielectric_constant: Optional[float] = None
    """The isotropic dielectric constant for the total response, calculated as the average of the diagonal elements of the total 3D dielectric tensor."""
    total_2d_polarizability: Optional[float] = None
    """The 2D polarizability for the total response, calculated from the total 3D dielectric tensor and the cell geometry."""

    ionic_3d_tensor: Optional[Voigt] = None
    """The full 3D dielectric tensor for the ionic contribution. Because of symmetry, the tensor is shown in its compact form, in the order (xx, yy, zz, xy, yz, zx)."""
    ionic_3d_isotropic_dielectric_constant: Optional[float] = None
    """The isotropic dielectric constant for the ionic contribution, calculated as the average of the diagonal elements of the ionic 3D dielectric tensor."""
    ionic_2d_polarizability: Optional[float] = None
    """The 2D polarizability for the ionic contribution, calculated from the ionic 3D dielectric tensor and the cell geometry."""

    electronic_3d_tensor: Optional[Voigt] = None
    """The full 3D dielectric tensor for the electronic contribution. Because of symmetry, the tensor is shown in its compact form, in the order (xx, yy, zz, xy, yz, zx)."""
    electronic_3d_isotropic_dielectric_constant: Optional[float] = None
    """The isotropic dielectric constant for the electronic contribution, calculated as the average of the diagonal elements of the electronic 3D dielectric tensor."""
    electronic_2d_polarizability: Optional[float] = None
    """The 2D polarizability for the electronic contribution, calculated from the electronic 3D dielectric tensor and the cell geometry."""


@dataclass
class DosModel(_DatabaseModel):
    """Data class for storing density of states data in the database."""

    dos_at_fermi_total: Optional[float] = None
    """The total density of states at the Fermi energy, in states/eV."""
    dos_at_fermi_up: Optional[float] = None
    """The density of states at the Fermi energy for spin-up electrons, in states/eV."""
    dos_at_fermi_down: Optional[float] = None
    """The density of states at the Fermi energy for spin-down electrons, in states/eV."""

    dos_at_raw_fermi_total: Optional[float] = None
    """The total density of states at the raw Fermi energy as read from the OUTCAR file, in states/eV."""
    dos_at_raw_fermi_up: Optional[float] = None
    """The density of states at the raw Fermi energy as read from the OUTCAR file for spin-up electrons, in states/eV."""
    dos_at_raw_fermi_down: Optional[float] = None
    """The density of states at the raw Fermi energy as read from the OUTCAR file for spin-down electrons, in states/eV."""

    energy_min: Optional[float] = None
    """The minimum energy at which the density of states was evaluated, in eV."""
    energy_max: Optional[float] = None
    """The maximum energy at which the density of states was evaluated, in eV."""


@dataclass
class EffectiveCoulombModel(_DatabaseModel):
    """Data class for storing effective Coulomb interaction data in the database."""

    screened_U_uppercase: Optional[float] = None
    """The real part of the screened effective Coulomb interaction U, in eV."""
    screened_u_lowercase: Optional[float] = None
    """The real part of the screened effective Coulomb interaction u, in eV."""
    screened_J_uppercase: Optional[float] = None
    """The real part of the screened effective Coulomb interaction J, in eV."""

    bare_V_uppercase: Optional[float] = None
    """The real part of the bare effective Coulomb interaction V, in eV."""
    bare_v_lowercase: Optional[float] = None
    """The real part of the bare effective Coulomb interaction v, in eV."""
    bare_J_uppercase: Optional[float] = None
    """The real part of the bare effective Coulomb interaction J, in eV."""


@dataclass
class ElasticModulusModel(_DatabaseModel):
    """Data class for storing elastic modulus data in the database."""

    total_3d_tensor: Optional[VoigtMatrix] = None
    """The full 3D elastic modulus tensor, including both ionic and electronic contributions. Because of symmetry, the tensor is shown in its compact form, in the order (xx, yy, zz, xy, yz, zx), in GPa."""
    total_bulk_modulus: Optional[float] = None
    """The bulk modulus calculated from the total 3D elastic modulus tensor, in GPa."""
    total_shear_modulus: Optional[float] = None
    """The shear modulus calculated from the total 3D elastic modulus tensor, in GPa."""
    total_young_modulus: Optional[float] = None
    """The Young's modulus calculated from the total 3D elastic modulus tensor, in GPa."""
    total_poisson_ratio: Optional[float] = None
    """The Poisson's ratio calculated from the total 3D elastic modulus tensor."""
    total_pugh_ratio: Optional[float] = None
    """The Pugh ratio calculated from the total bulk and shear moduli."""
    total_vickers_hardness: Optional[float] = None
    """The Vickers hardness calculated from the total bulk and shear moduli, in GPa."""
    total_fracture_toughness: Optional[float] = None
    """The fracture toughness calculated from the total bulk and shear moduli, in MPa*m^0.5."""

    ionic_3d_tensor: Optional[VoigtMatrix] = None
    """The full 3D elastic modulus tensor for the ionic contribution. Because of symmetry, the tensor is shown in its compact form, in the order (xx, yy, zz, xy, yz, zx), in GPa."""
    ionic_bulk_modulus: Optional[float] = None
    """The bulk modulus calculated from the ionic contribution to the elastic modulus tensor, in GPa."""
    ionic_shear_modulus: Optional[float] = None
    """The shear modulus calculated from the ionic contribution to the elastic modulus tensor, in GPa."""
    ionic_young_modulus: Optional[float] = None
    """The Young's modulus calculated from the ionic contribution to the elastic modulus tensor, in GPa."""
    ionic_poisson_ratio: Optional[float] = None
    """The Poisson's ratio calculated from the ionic contribution to the elastic modulus tensor."""
    ionic_pugh_ratio: Optional[float] = None
    """The Pugh ratio calculated from the ionic contribution to the bulk and shear moduli."""
    ionic_vickers_hardness: Optional[float] = None
    """The Vickers hardness calculated from the ionic contribution to the bulk and shear moduli, in GPa."""
    ionic_fracture_toughness: Optional[float] = None
    """The fracture toughness calculated from the ionic contribution to the bulk and shear moduli, in MPa*m^0.5."""

    electronic_3d_tensor: Optional[VoigtMatrix] = None
    """The full 3D elastic modulus tensor for the electronic contribution. Because of symmetry, the tensor is shown in its compact form, in the order (xx, yy, zz, xy, yz, zx), in GPa."""
    electronic_bulk_modulus: Optional[float] = None
    """The bulk modulus calculated from the electronic contribution to the elastic modulus tensor, in GPa."""
    electronic_shear_modulus: Optional[float] = None
    """The shear modulus calculated from the electronic contribution to the elastic modulus tensor, in GPa."""
    electronic_young_modulus: Optional[float] = None
    """The Young's modulus calculated from the electronic contribution to the elastic modulus tensor, in GPa."""
    electronic_poisson_ratio: Optional[float] = None
    """The Poisson's ratio calculated from the electronic contribution to the elastic modulus tensor."""
    electronic_pugh_ratio: Optional[float] = None
    """The Pugh ratio calculated from the electronic contribution to the bulk and shear moduli."""
    electronic_vickers_hardness: Optional[float] = None
    """The Vickers hardness calculated from the electronic contribution to the bulk and shear moduli, in GPa."""
    electronic_fracture_toughness: Optional[float] = None
    """The fracture toughness calculated from the electronic contribution to the bulk and shear moduli, in MPa*m^0.5."""


@dataclass
class ElectronicMinimizationModel(_DatabaseModel):
    """Data class for storing electronic minimization data in the database."""

    num_electronic_steps: Optional[int] = None
    """The total number of electronic steps taken across all ionic steps."""
    num_max_electronic_steps_per_ionic_step: Optional[int] = None
    """The maximum number of electronic steps taken for any ionic step."""
    num_min_electronic_steps_per_ionic_step: Optional[int] = None
    """The minimum number of electronic steps taken for any ionic step."""
    elmin_status_final: Optional[str] = None
    """How the electronic minimization of the final ionic step ended, e.g., "converged"
    or "nelm_reached"; None if the run finished no ionic step or VASP did not write it."""
    elmin_statuses: Optional[List[str]] = None
    """Every distinct status of the electronic minimization, in the order of the ionic
    step in which it first occurred."""
    elmin_status_counts: Optional[List[int]] = None
    """How many ionic steps ended with each of the statuses."""


@dataclass
class EnergyAfqmcModel(_DatabaseModel):
    """Data class for storing AFQMC energy data in the database.

    AFQMC energies fluctuate around a value rather than converging to a minimum, so
    each energy term is summarized by its initial, average, and final value (a minimum
    is not meaningful). The sampling step is a monotonic counter, so only its initial
    and final values are stored."""

    step_initial: Optional[float] = None
    """The initial sampling step, for which energies are evaluated."""
    step_final: Optional[float] = None
    """The final sampling step, for which energies are evaluated."""

    one_electron_energy_initial: Optional[float] = None
    """The initial one-electron energy, in eV."""
    one_electron_energy_average: Optional[float] = None
    """The average one-electron energy across all sampling steps, in eV."""
    one_electron_energy_final: Optional[float] = None
    """The final one-electron energy, in eV."""

    hartree_energy_initial: Optional[float] = None
    """The initial Hartree energy, in eV."""
    hartree_energy_average: Optional[float] = None
    """The average Hartree energy across all sampling steps, in eV."""
    hartree_energy_final: Optional[float] = None
    """The final Hartree energy, in eV."""

    exchange_energy_initial: Optional[float] = None
    """The initial exchange energy, in eV."""
    exchange_energy_average: Optional[float] = None
    """The average exchange energy across all sampling steps, in eV."""
    exchange_energy_final: Optional[float] = None
    """The final exchange energy, in eV."""

    free_energy_initial: Optional[float] = None
    """The initial free energy, in eV."""
    free_energy_average: Optional[float] = None
    """The average free energy across all sampling steps, in eV."""
    free_energy_final: Optional[float] = None
    """The final free energy, in eV."""

    free_energy_cap_initial: Optional[float] = None
    """The initial capped free energy, in eV."""
    free_energy_cap_average: Optional[float] = None
    """The average capped free energy across all sampling steps, in eV."""
    free_energy_cap_final: Optional[float] = None
    """The final capped free energy, in eV."""

    weight_initial: Optional[float] = None
    """The initial ensemble weight."""
    weight_average: Optional[float] = None
    """The average ensemble weight across all sampling steps."""
    weight_final: Optional[float] = None
    """The final ensemble weight."""


@dataclass
class EnergyRelaxationModel(_DatabaseModel):
    """Data class for storing ionic-relaxation energy data in the database.

    A relaxation converges toward a minimum, so each energy term is summarized by its
    initial and final value together with the minimum reached and the step at which that
    minimum occurs."""

    free_energy_initial: Optional[float] = None
    """The initial free energy, in eV."""
    free_energy_min: Optional[float] = None
    """The minimum free energy during the relaxation, in eV."""
    free_energy_step_min: Optional[int] = None
    """The step at which the minimum free energy occurs."""
    free_energy_final: Optional[float] = None
    """The final free energy, in eV."""

    energy_without_entropy_initial: Optional[float] = None
    """The initial energy without entropy, in eV."""
    energy_without_entropy_min: Optional[float] = None
    """The minimum energy without entropy during the relaxation, in eV."""
    energy_without_entropy_step_min: Optional[int] = None
    """The step at which the minimum energy without entropy occurs."""
    energy_without_entropy_final: Optional[float] = None
    """The final energy without entropy, in eV."""

    energy_sigma_0_initial: Optional[float] = None
    """The initial energy at sigma->0, in eV."""
    energy_sigma_0_min: Optional[float] = None
    """The minimum energy at sigma->0 during the relaxation, in eV."""
    energy_sigma_0_step_min: Optional[int] = None
    """The step at which the minimum energy at sigma->0 occurs."""
    energy_sigma_0_final: Optional[float] = None
    """The final energy at sigma->0, in eV."""


@dataclass
class EnergyMDModel(_DatabaseModel):
    """Data class for storing molecular-dynamics energy data in the database.

    MD energies fluctuate around a value rather than converging to a minimum, so each
    energy term is summarized by its initial, average, and final value (a minimum is not
    meaningful for a trajectory that thermalizes)."""

    ion_electron_initial: Optional[float] = None
    """The initial ion-electron energy, in eV."""
    ion_electron_average: Optional[float] = None
    """The average ion-electron energy across all steps, in eV."""
    ion_electron_final: Optional[float] = None
    """The final ion-electron energy, in eV."""

    kinetic_energy_initial: Optional[float] = None
    """The initial kinetic energy, in eV."""
    kinetic_energy_average: Optional[float] = None
    """The average kinetic energy across all steps, in eV."""
    kinetic_energy_final: Optional[float] = None
    """The final kinetic energy, in eV."""

    kinetic_energy_lattice_initial: Optional[float] = None
    """The initial kinetic energy of the lattice, in eV."""
    kinetic_energy_lattice_average: Optional[float] = None
    """The average kinetic energy of the lattice across all steps, in eV."""
    kinetic_energy_lattice_final: Optional[float] = None
    """The final kinetic energy of the lattice, in eV."""

    temperature_initial: Optional[float] = None
    """The initial temperature, in K."""
    temperature_average: Optional[float] = None
    """The average temperature across all steps, in K."""
    temperature_final: Optional[float] = None
    """The final temperature, in K."""

    nose_potential_initial: Optional[float] = None
    """The initial Nose potential energy, in eV."""
    nose_potential_average: Optional[float] = None
    """The average Nose potential energy across all steps, in eV."""
    nose_potential_final: Optional[float] = None
    """The final Nose potential energy, in eV."""

    nose_kinetic_initial: Optional[float] = None
    """The initial Nose kinetic energy, in eV."""
    nose_kinetic_average: Optional[float] = None
    """The average Nose kinetic energy across all steps, in eV."""
    nose_kinetic_final: Optional[float] = None
    """The final Nose kinetic energy, in eV."""

    total_energy_initial: Optional[float] = None
    """The initial total energy, in eV."""
    total_energy_average: Optional[float] = None
    """The average total energy across all steps, in eV."""
    total_energy_final: Optional[float] = None
    """The final total energy, in eV."""


@dataclass
class ExcitonEigenvectorModel(_DatabaseModel):
    """Data class for storing exciton eigenvector data in the database."""

    num_kpoints: Optional[int] = None
    """The number of k-points included in the BSE calculation."""
    num_valence_bands: Optional[int] = None
    """The number of valence bands included in the BSE calculation."""
    num_conduction_bands: Optional[int] = None
    """The number of conduction bands included in the BSE calculation."""


@dataclass
class ForceModel(_DatabaseModel):
    """Data class for storing force data in the database."""

    final_force_min: Optional[float] = None
    """The minimum force across all atoms on the final step, in eV/Å."""
    final_force_median: Optional[float] = None
    """The median force across all atoms on the final step, in eV/Å."""
    final_force_mean: Optional[float] = None
    """The mean force across all atoms on the final step, in eV/Å."""
    final_force_max: Optional[float] = None
    """The maximum force across all atoms on the final step, in eV/Å."""
    final_index_force_max: Optional[int] = None
    """The index of the atom with the maximum force on the final step."""

    initial_force_min: Optional[float] = None
    """The minimum force across all atoms on the initial step, in eV/Å."""
    initial_force_max: Optional[float] = None
    """The maximum force across all atoms on the initial step, in eV/Å."""
    initial_index_force_max: Optional[int] = None
    """The index of the atom with the maximum force on the initial step."""


@dataclass
class KpointModel(_DatabaseModel):
    """Data class for storing k-point data in the database."""

    mode: Optional[str] = None
    """The mode of the k-point sampling, e.g. automatic, explicit, gamma, monkhorst etc."""
    line_length: Optional[float] = None
    """The number of points used to sample a single line in the Brillouin zone."""
    num_kpoints_total: Optional[int] = None
    """The number of k-points VASP computed the eigenvalues at; for the default k-point set it equals NKPTS of VASP. For an automatic grid, these are the k-points in the irreducible part of the Brillouin zone, so with symmetry there are fewer than the product of num_kpoints_grid. In line mode, it counts the k-points along all lines. The other k-point sets (kpoints_opt, kpoints_wan) count their own k-points, and the phonons count the q-points. Only a finite-difference run (IBRION = 5 or 6) stopped early, e.g., by STOPCAR, can differ from NKPTS: it holds the k-points of the last displaced structure, which has lower symmetry."""
    num_kpoints_grid: Optional[IntVector] = None
    """The number of k-points along each reciprocal lattice vector for grid sampling, in the order (kx, ky, kz)."""
    num_lines: Optional[int] = None
    """The number of lines in the Brillouin zone along which the band structure is sampled."""
    labels: Optional[List[str]] = None
    """The labels of the high-symmetry k-points corresponding to each line, in the order (line1_start, line1_end, line2_start, line2_end, ...)."""
    labels_unique: Optional[List[str]] = None
    """The unique labels of the high-symmetry k-points, in alphabetical order."""


@dataclass
class LocalMomentModel(_DatabaseModel):
    """Data class for storing local magnetic moment data in the database."""

    has_orbital_moments: Optional[bool] = None
    """Whether the calculation includes orbital magnetic moments."""
    final_spin_moment_total_min: Optional[float] = None
    """The minimum total spin magnetic moment across all atoms on the final step, in μB."""
    final_spin_moment_total_max: Optional[float] = None
    """The maximum total spin magnetic moment across all atoms on the final step, in μB."""


@dataclass
class NicsModel(_DatabaseModel):
    """Data class for storing NICS data in the database."""

    method: Optional[str] = None
    """The method used to calculate the NICS, e.g. grid, positions, etc."""


@dataclass
class OpticsModel(_DatabaseModel):
    """Data class for storing optical properties in the database.

    The optical properties are derived from the dielectric function. All spectra
    refer to the isotropic average and the color is computed from the reflectivity
    under the default D65 illuminant and the CIE 1931 2° observer."""

    energy_min: Optional[float] = None
    """The minimum photon energy at which the optical properties were evaluated, in eV."""
    energy_max: Optional[float] = None
    """The maximum photon energy at which the optical properties were evaluated, in eV."""

    reflectivity_min: Optional[float] = None
    """The minimum reflectivity across the evaluated energy range."""
    reflectivity_max: Optional[float] = None
    """The maximum reflectivity across the evaluated energy range."""
    absorption_min: Optional[float] = None
    """The minimum absorption across the evaluated energy range (absorption is normalized to its maximum)."""
    absorption_max: Optional[float] = None
    """The maximum absorption across the evaluated energy range (equals 1 because the absorption is max-normalized)."""
    transmission_min: Optional[float] = None
    """The minimum transmission across the evaluated energy range."""
    transmission_max: Optional[float] = None
    """The maximum transmission across the evaluated energy range."""

    color_rgb: Optional[Vector] = None
    """The perceived color of the material as fractional sRGB values in [0, 1]."""
    color_hex: Optional[str] = None
    """The perceived color of the material as an HTML/HEX color code, e.g. '#2fb5ab'."""


@dataclass
class PairCorrelationModel(_DatabaseModel):
    """Data class for storing pair correlation function data in the database."""

    distance_min: Optional[float] = None
    """The minimum distance at which the pair correlation function was evaluated, in Å."""
    distance_max: Optional[float] = None
    """The maximum distance at which the pair correlation function was evaluated, in Å."""
    first_peak_position: Optional[float] = None
    """The distance of the first peak of the total pair correlation function, in Å."""
    first_peak_height: Optional[float] = None
    """The height (value of the total pair correlation function) at the first peak."""


@dataclass
class PhononDosModel(_DatabaseModel):
    """Data class for storing phonon density of states data in the database."""

    energy_min: Optional[float] = None
    """The minimum energy at which the phonon density of states was evaluated, in eV."""
    energy_max: Optional[float] = None
    """The maximum energy at which the phonon density of states was evaluated, in eV."""


@dataclass
class PhononBandModel(_DatabaseModel):
    """Data class for storing phonon band structure data in the database.

    The dispersion (phonon frequencies) is folded into this model."""

    eigenvalue_min: Optional[float] = None
    """The minimum phonon energy across all modes and q-points, in eV."""
    eigenvalue_max: Optional[float] = None
    """The maximum phonon energy across all modes and q-points, in eV."""
    method: Optional[str] = None
    """How the force constants are computed, "finite differences" or "linear response"."""
    num_qpoints: Optional[int] = None
    """The number of q-points of the phonon dispersion. Until schema 6 it was RunInfoModel.phonon_num_qpoints."""
    num_branches: Optional[int] = None
    """The number of phonon frequencies per q-point of the dispersion, i.e., the modes of the primitive cell. Until schema 6 it was RunInfoModel.phonon_num_branches."""


@dataclass
class PhononModeModel(_DatabaseModel):
    """Data class for storing phonon mode data in the database."""

    frequencies_real_max: Optional[float] = None
    """The maximum real energy across all phonon modes and q-points, in eV."""
    frequencies_imag_max: Optional[float] = None
    """The maximum imaginary energy across all phonon modes and q-points, in eV."""
    method: Optional[str] = None
    """How the force constants are computed, "finite differences" or "linear response"."""
    num_modes: Optional[int] = None
    """The number of phonon modes at the Gamma point of the supercell. Until schema 6 it was RunInfoModel.phonon_num_modes. The modes of a phonon dispersion leave it empty, because they are defined on the primitive cell."""


@dataclass
class RamanModel(_DatabaseModel):
    """Data class for storing Raman data in the database."""

    number_modes: Optional[int] = None
    """The number of modes that vibrate and therefore scatter light."""
    frequency_max: Optional[float] = None
    """The energy of the highest of those modes, in eV."""
    photon_energy_max: Optional[float] = None
    """The highest photon energy at which the Raman tensor was evaluated, in eV."""
    strongest_frequency: Optional[float] = None
    """The energy of the mode with the strongest line in the static limit, in eV."""
    strongest_activity: Optional[float] = None
    """The powder activity of that mode, on the scale VASP writes the tensor in."""


@dataclass
class PiezoelectricTensorModel(_DatabaseModel):
    """Data class for storing piezoelectric tensor data in the database."""

    total_3d_tensor_x: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the total response in Voigt notation in order (xx, yy, zz, xy, yz, zx) along x direction, in C/m^2."""
    total_3d_tensor_y: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the total response in Voigt notation in order (xx, yy, zz, xy, yz, zx) along y direction, in C/m^2."""
    total_3d_tensor_z: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the total response in Voigt notation in order (xx, yy, zz, xy, yz, zx) along z direction."""
    total_3d_piezoelectric_stress_coefficient_x: Optional[float] = None
    """The piezoelectric stress coefficient for the total response along x direction, in C/m^2."""
    total_3d_piezoelectric_stress_coefficient_y: Optional[float] = None
    """The piezoelectric stress coefficient for the total response along y direction, in C/m^2."""
    total_3d_piezoelectric_stress_coefficient_z: Optional[float] = None
    """The piezoelectric stress coefficient for the total response along z direction, in C/m^2."""
    total_3d_mean_absolute: Optional[float] = None
    """The mean absolute value of the elements of the total 3D piezoelectric tensor, in C/m^2."""
    total_3d_rms: Optional[float] = None
    """The root mean square value of the elements of the total 3D piezoelectric tensor, in C/m^2."""
    total_3d_frobenius_norm: Optional[float] = None
    """The Frobenius norm of the total 3D piezoelectric tensor, in C/m^2."""
    total_2d_tensor_x: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the total response in Voigt notation in order (xx, yy, zz, xy, yz, zx) along x direction, in C/m."""
    total_2d_tensor_y: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the total response in Voigt notation in order (xx, yy, zz, xy, yz, zx) along y direction, in C/m."""
    total_2d_tensor_z: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the total response in Voigt notation in order (xx, yy, zz, xy, yz, zx) along z direction, in C/m."""

    ionic_3d_tensor_x: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the ionic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along x direction, in C/m^2."""
    ionic_3d_tensor_y: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the ionic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along y direction, in C/m^2."""
    ionic_3d_tensor_z: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the ionic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along z direction, in C/m^2."""
    ionic_3d_piezoelectric_stress_coefficient_x: Optional[float] = None
    """The piezoelectric stress coefficient for the ionic contribution along x direction, in C/m^2."""
    ionic_3d_piezoelectric_stress_coefficient_y: Optional[float] = None
    """The piezoelectric stress coefficient for the ionic contribution along y direction, in C/m^2."""
    ionic_3d_piezoelectric_stress_coefficient_z: Optional[float] = None
    """The piezoelectric stress coefficient for the ionic contribution along z direction, in C/m^2."""
    ionic_3d_mean_absolute: Optional[float] = None
    """The mean absolute value of the elements of the ionic contribution to the 3D piezoelectric tensor, in C/m^2."""
    ionic_3d_rms: Optional[float] = None
    """The root mean square value of the elements of the ionic contribution to the 3D piezoelectric tensor, in C/m^2."""
    ionic_3d_frobenius_norm: Optional[float] = None
    """The Frobenius norm of the ionic contribution to the 3D piezoelectric tensor, in C/m^2."""
    ionic_2d_tensor_x: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the ionic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along x direction, in C/m."""
    ionic_2d_tensor_y: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the ionic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along y direction, in C/m."""
    ionic_2d_tensor_z: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the ionic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along z direction, in C/m."""

    electronic_3d_tensor_x: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the electronic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along x direction, in C/m^2."""
    electronic_3d_tensor_y: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the electronic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along y direction, in C/m^2."""
    electronic_3d_tensor_z: Optional[Voigt] = None
    """The full 3D piezoelectric tensor for the electronic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along z direction, in C/m^2."""
    electronic_3d_piezoelectric_stress_coefficient_x: Optional[float] = None
    """The piezoelectric stress coefficient for the electronic contribution along x direction, in C/m^2."""
    electronic_3d_piezoelectric_stress_coefficient_y: Optional[float] = None
    """The piezoelectric stress coefficient for the electronic contribution along y direction, in C/m^2."""
    electronic_3d_piezoelectric_stress_coefficient_z: Optional[float] = None
    """The piezoelectric stress coefficient for the electronic contribution along z direction, in C/m^2."""
    electronic_3d_mean_absolute: Optional[float] = None
    """The mean absolute value of the elements of the electronic contribution to the 3D piezoelectric tensor, in C/m^2."""
    electronic_3d_rms: Optional[float] = None
    """The root mean square value of the elements of the electronic contribution to the 3D piezoelectric tensor, in C/m^2."""
    electronic_3d_frobenius_norm: Optional[float] = None
    """The Frobenius norm of the electronic contribution to the 3D piezoelectric tensor, in C/m^2."""
    electronic_2d_tensor_x: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the electronic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along x direction, in C/m."""
    electronic_2d_tensor_y: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the electronic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along y direction, in C/m."""
    electronic_2d_tensor_z: Optional[Voigt] = None
    """The full 2D piezoelectric tensor for the electronic contribution in Voigt notation in order (xx, yy, zz, xy, yz, zx) along z direction, in C/m."""


@dataclass
class PolarizationModel(_DatabaseModel):
    """Data class for storing polarization data in the database."""

    total_dipole_norm: Optional[float] = None
    """The norm of the total dipole moment vector, including both ionic and electronic contributions."""
    total_dipole_moment: Optional[Vector] = None
    """The total dipole moment vector, including both ionic and electronic contributions."""
    ionic_dipole_norm: Optional[float] = None
    """The norm of the ionic dipole moment vector."""
    ionic_dipole_moment: Optional[Vector] = None
    """The ionic dipole moment vector."""
    electronic_dipole_norm: Optional[float] = None
    """The norm of the electronic dipole moment vector."""
    electronic_dipole_moment: Optional[Vector] = None
    """The electronic dipole moment vector."""


@dataclass
class PotentialModel(_DatabaseModel):
    """Data class for storing potential data in the database."""

    has_total_potential: bool = False
    """Whether the total local potential data is available."""
    has_xc_potential: bool = False
    """Whether the exchange-correlation potential data is available."""
    has_hartree_potential: bool = False
    """Whether the Hartree potential data is available."""
    has_ionic_potential: bool = False
    """Whether the ionic potential data is available."""

    total_potential_mean: Optional[float] = None
    """The mean value of the total local potential, including all considered contributions, in eV."""
    total_potential_mean_up: Optional[float] = None
    """The mean value of the total local potential for spin-up electrons, including all considered contributions, in eV."""
    total_potential_mean_down: Optional[float] = None
    """The mean value of the total local potential for spin-down electrons, including all considered contributions, in eV."""
    total_potential_mean_magnetization: Optional[float] = None
    """The mean value of the total local potential magnetization, calculated as the mean of the norm of the magnetization potential vector, in eV."""


@dataclass
class ProjectorModel(_DatabaseModel):
    """Data class for storing projector data in the database."""

    orbital_types: Optional[List[str]] = None
    """The types of orbitals used for the projectors, e.g. s, p, d, f."""


@dataclass
class RunInfoModel(_DatabaseModel):
    """Data class for storing general run information in the database."""

    vasp_version: Optional[str] = None
    """The version of VASP used for the calculation."""

    grid_coarse_shape: Optional[IntVector] = None
    """The shape of the coarse grid used for the calculation, in the order (nx, ny, nz)."""
    grid_fine_shape: Optional[IntVector] = None
    """The shape of the fine grid used for the calculation, in the order (nx, ny, nz)."""
    exit_status: Optional[str] = None
    """How VASP finished: "success", "error", "killed", or "dry-run"."""
    fermi_energy: Optional[float] = None
    """The Fermi energy for the calculation according to the OUTCAR, in eV."""

    system_tag: Optional[str] = None
    """The system tag from the INCAR file, if set, which may provide additional information about the system or calculation."""

    num_ionic_steps: Optional[int] = None
    """The number of ionic steps taken during the calculation."""

    has_selective_dynamics: Optional[bool] = None
    """Whether the calculation used selective dynamics."""

    phonon_method: Optional[str] = None
    """How the force constants were computed, "finite differences" or "linear response"."""
    phonon_num_modes: Optional[int] = None
    """The number of phonon modes at the Gamma point of the supercell."""
    phonon_num_qpoints: Optional[int] = None
    """The number of q-points of the phonon dispersion."""
    phonon_num_branches: Optional[int] = None
    """The number of phonon frequencies per q-point of the dispersion."""

    # core settings; a field that is exactly an INCAR tag is spelled like it
    SIGMA: Optional[float] = None
    """The width of the smearing (SIGMA), in eV."""
    ISPIN: Optional[int] = None
    """1 for a nonpolarized and 2 for a spin-polarized calculation (ISPIN)."""
    LNONCOLLINEAR: Optional[bool] = None
    """Whether the calculation is noncollinear (LNONCOLLINEAR)."""
    LSORBIT: Optional[bool] = None
    """Whether spin-orbit coupling is included (LSORBIT)."""
    ISTART: Optional[int] = None
    """Whether VASP started from the WAVECAR file (ISTART)."""
    ICHARG: Optional[int] = None
    """How VASP constructed the initial charge density (ICHARG)."""
    NELM: Optional[int] = None
    """The maximum number of electronic steps per ionic step (NELM)."""
    LREAL: Optional[str] = None
    """How the projection operators are evaluated (LREAL), spelled as VASP writes it: "Auto" or "On" for optimized real-space projectors, "T" for real space, "F" for reciprocal space."""
    LMAXMIX: Optional[int] = None
    """The maximum angular momentum passed to the mixer (LMAXMIX)."""
    POTIM: Optional[float] = None
    """The time step of molecular dynamics in fs or scaling of the ionic step (POTIM)."""
    TEBEG: Optional[float] = None
    """The temperature at the start of molecular dynamics (TEBEG), in K."""
    TEEND: Optional[float] = None
    """The temperature at the end of molecular dynamics (TEEND), in K."""
    MDALGO: Optional[int] = None
    """The algorithm used for molecular dynamics (MDALGO)."""
    ISYM: Optional[int] = None
    """How VASP uses the symmetry of the system (ISYM)."""
    LKPOINTS_OPT: Optional[bool] = None
    """Whether VASP evaluated the KPOINTS_OPT k-point set (LKPOINTS_OPT)."""
    LORBIT: Optional[int] = None
    """Which projections onto local orbitals VASP computed (LORBIT)."""
    IBRION: Optional[int] = None
    """How VASP updates the ions (IBRION), e.g., -1 for no update, 0 for molecular dynamics, 1-3 for relaxations, 5-8 for finite differences."""
    ISIF: Optional[int] = None
    """Which degrees of freedom VASP relaxes and whether it computes the stress tensor (ISIF)."""
    NSW: Optional[int] = None
    """The maximum number of ionic steps (NSW)."""
    EDIFFG: Optional[float] = None
    """The stopping criterion of the ionic relaxation (EDIFFG), in eV for the energy (positive) or in eV/Å for the forces (negative)."""
    PSTRESS: Optional[float] = None
    """The external pressure (PSTRESS), in kB like the INCAR tag; note that the stress fields of the database are in GPa (1 GPa = 10 kB)."""
    ENCUT: Optional[float] = None
    """The cutoff energy of the plane-wave basis (ENCUT), in eV."""
    EDIFF: Optional[float] = None
    """The stopping criterion of the electronic self-consistency (EDIFF), in eV."""
    NBANDS: Optional[int] = None
    """The number of bands (NBANDS)."""
    NELECT: Optional[float] = None
    """The number of electrons (NELECT)."""
    ISMEAR: Optional[int] = None
    """The method used to smear the occupations (ISMEAR), e.g., 0 Gaussian, -1 Fermi-Dirac, -5 tetrahedron method."""
    AEXX: Optional[float] = None
    """The fraction of exact exchange (AEXX)."""
    HFSCREEN: Optional[float] = None
    """The range-separation parameter of screened hybrid functionals (HFSCREEN), in 1/Å."""
    LUSE_VDW: Optional[bool] = None
    """Whether VASP uses a nonlocal van der Waals density functional such as vdW-DF (LUSE_VDW); IVDW selects the other van der Waals corrections."""
    IVDW: Optional[int] = None
    """Which van der Waals correction VASP applies (IVDW); 0 means none."""
    NUPDOWN: Optional[float] = None
    """The difference between the number of up and down electrons (NUPDOWN); -1 if VASP does not fix it."""
    IDIPOL: Optional[int] = None
    """The direction of the dipole correction (IDIPOL); 0 if VASP does not apply one."""
    IMAGES: Optional[int] = None
    """The number of images, e.g., of a nudged elastic band calculation."""
    peak_memory: Optional[float] = None
    """The peak memory used by the run, in kB."""
    NCORE: Optional[int] = None
    """The number of cores working on an individual orbital (NCORE)."""
    KPAR: Optional[int] = None
    """The number of k-point groups treated in parallel (KPAR)."""
    mpi_ranks: Optional[int] = None
    """The number of MPI ranks the run used."""
    LASPH: Optional[bool] = None
    """Whether VASP includes the nonspherical contributions of the gradient corrections inside the PAW spheres (LASPH)."""
    LHFCALC: Optional[bool] = None
    """Whether VASP computes exact exchange (LHFCALC), e.g., for hybrid functionals."""
    LDIPOL: Optional[bool] = None
    """Whether VASP corrects the potential and the forces for the dipole of the cell (LDIPOL)."""
    LEPSILON: Optional[bool] = None
    """Whether VASP computes the static dielectric tensor with density-functional perturbation theory (LEPSILON)."""
    PREC: Optional[str] = None
    """The precision of the calculation (PREC) as VASP writes it, e.g., "normal" or "accurate"."""
    ALGO: Optional[str] = None
    """The algorithm of the electronic minimization (ALGO) as VASP writes it, e.g., "Normal" or "All"."""
    XC: Optional[str] = None
    """The exchange-correlation functional (XC), e.g., "pbe", "hse06", or "scan"; "mixture" if it combines several components."""
    EFERMI: Optional[str] = None
    """The EFERMI tag as set in the INCAR file: "LEGACY", "MIDGAP", or the Fermi energy in eV the user fixed, as text, e.g., "5.5"."""
    LDAU: Optional[bool] = None
    """Whether LDA+U is active (LDAU)."""
    wall_time: Optional[float] = None
    """The elapsed (wall-clock) time of the run, in s."""
    cpu_time: Optional[float] = None
    """The total CPU time used by the run, in s."""
    omp_threads: Optional[int] = None
    """The number of OpenMP threads per MPI rank."""
    nodes: Optional[int] = None
    """The number of nodes the run used."""
    gpus: Optional[int] = None
    """The number of GPUs the run used; 0 for CPU builds."""
    build_variant: Optional[str] = None
    """The variant of the VASP executable: "gam", "std", or "ncl"."""
    build_gpu: Optional[bool] = None
    """Whether VASP was built with GPU support."""
    build_openmp: Optional[bool] = None
    """Whether VASP was built with OpenMP."""

    error_messages: Optional[List[str]] = None
    """The text of every distinct message of severity "error" or "bug" VASP reported."""
    error_message_counts: Optional[List[int]] = None
    """How often VASP reported each of the error messages."""

    extensions: Optional[Dict[str, Dict[str, Any]]] = None
    """Every setting and metadata entry VASP wrote, as plain JSON grouped by section: {section: {KEY: value}}, e.g., extensions["ldau"]["LDAUU"]. The sections of /metadata carry the prefix "metadata/". Arrays are lists. The values must be finite: run_info's read() already turns NaN and Infinity into null, while the model refuses them. The extensions contain the core settings, too, but only the core fields can be filtered."""

    incar: Optional[Dict[str, Any]] = None
    """Every tag the user wrote in the INCAR file, as plain JSON: {TAG: value}, with the tags of a group nested in a dictionary of the group, e.g., incar["ENCUT"]. The values have the type VASP read them as; a tag VASP did not read keeps the string the user wrote. Tags the user did not set are missing, see the extensions for the values VASP used."""


@dataclass
class StressModel(_DatabaseModel):
    """Data class for storing stress data in the database."""

    initial_stress_mean: Optional[float] = None
    """The mean trace of the stress tensor across all atoms on the initial step, in GPa."""
    final_stress_mean: Optional[float] = None
    """The mean trace of the stress tensor across all atoms on the final step, in GPa."""
    final_stress_tensor: Optional[Voigt] = None
    """The full 3D stress tensor on the final step, in GPa, in the order (xx, yy, zz, xy, yz, zx)."""


@dataclass
class StructureModel(_DatabaseModel):
    """Data class for storing a single structure geometry in the database.

    Each instance describes one geometry. The database entry for a calculation stores
    a ``final`` structure and, when it differs, a separate ``initial`` structure rather
    than packing both into one model, so the fields carry no ``initial_``/``final_``
    prefix."""

    num_ions: Optional[int] = None
    """The number of ions in the structure."""
    dimensionality: Optional[int] = None
    """The dimensionality of the structure, as determined by the presence of vacuum along different lattice vectors.

    - 3 = bulk structure with no vacuum along any lattice vector
    - 2 = slab structure with vacuum along one lattice vector
    - 1 = multi-atom molecule or wire structure with vacuum along two lattice vectors
    - 0 = single-atom structure with vacuum along all three lattice vectors"""

    cell_volume: Optional[float] = None
    """The volume of the unit cell, in Å^3."""
    cell_area_2d: Optional[float] = None
    """The area of the unit cell in 2D materials, calculated as the product of the two lattice vectors that are not along the vacuum direction, in Å^2."""
    cell_area_2d_span: Optional[str] = None
    """The two lattice vectors that are used to calculate the area of the unit cell in 2D materials, in the format '12', '13', or '23'."""
    lattice_vector_1: Optional[Vector] = None
    """The first lattice vector, in Å."""
    lattice_vector_2: Optional[Vector] = None
    """The second lattice vector, in Å."""
    lattice_vector_3: Optional[Vector] = None
    """The third lattice vector, in Å."""
    lattice_vector_1_length: Optional[float] = None
    """The length of the first lattice vector, in Å."""
    lattice_vector_2_length: Optional[float] = None
    """The length of the second lattice vector, in Å."""
    lattice_vector_3_length: Optional[float] = None
    """The length of the third lattice vector, in Å."""
    angle_alpha: Optional[float] = None
    """The angle between the second and third lattice vectors, in degrees."""
    angle_beta: Optional[float] = None
    """The angle between the first and third lattice vectors, in degrees."""
    angle_gamma: Optional[float] = None
    """The angle between the first and second lattice vectors, in degrees."""

    # stoichiometry data folded into the structure model
    ion_types: Optional[List[str]] = None
    """The distinct types of ions in the system."""
    num_ion_types: Optional[List[int]] = None
    """The number of ions of each type in the system."""
    num_ion_types_primitive: Optional[List[int]] = None
    """The number of ions of each type in the primitive cell."""
    formula: Optional[str] = None
    """The chemical formula of the system, in the format {element}{count if count > 1 else ''}, e.g. A3B2CD4."""
    compound: Optional[str] = None
    """The name of the compound, in the format {element1}-{element2}-..., e.g. A-B-C."""
    prototype: Optional[str] = None
    """The AFLOW prototype label, combining the reduced stoichiometry, Pearson symbol, space group number, and Wyckoff sequence, e.g. ABC3_cP5_221_a_b_c. Useful to group calculations by structure type."""


@dataclass
class VelocityModel(_DatabaseModel):
    """Data class for storing velocity data in the database."""

    final_velocity_min: Optional[float] = None
    """The minimum velocity across all atoms on the final step, in Å/fs."""
    final_velocity_max: Optional[float] = None
    """The maximum velocity across all atoms on the final step, in Å/fs."""
    final_velocity_median: Optional[float] = None
    """The median velocity across all atoms on the final step, in Å/fs."""
    final_velocity_mean: Optional[float] = None
    """The mean velocity across all atoms on the final step, in Å/fs."""
    final_velocity_std: Optional[float] = None
    """The standard deviation of the velocity across all atoms on the final step, in Å/fs."""
    final_index_velocity_max: Optional[int] = None
    """The index of the atom with the maximum velocity on the final step."""

    initial_velocity_min: Optional[float] = None
    """The minimum velocity across all atoms on the initial step, in Å/fs."""
    initial_velocity_max: Optional[float] = None
    """The maximum velocity across all atoms on the initial step, in Å/fs."""
    initial_index_velocity_max: Optional[int] = None
    """The index of the atom with the maximum velocity on the initial step."""


@dataclass
class SymmetryModel(_DatabaseModel):
    """Data class for storing symmetry data in the database."""

    space_group: Optional[int] = None
    """The international space-group number (1-230) deduced from the symmetry operations. Useful to find calculations of a given crystal symmetry."""
    space_group_symbol: Optional[str] = None
    """The Hermann-Mauguin (international short) symbol of the space group, e.g. Fm-3m."""
    crystal_system: Optional[str] = None
    """The crystal system deduced from the space group, e.g. cubic or orthorhombic."""
    point_group_schoenflies: Optional[str] = None
    """The point group of the crystal in Schoenflies notation, e.g. Td."""
    bravais_lattice: Optional[str] = None
    """The two-letter Bravais-lattice symbol (crystal family + centering), e.g. cF, oS, hP. One of 14 options."""
    pearson_symbol: Optional[str] = None
    """The Pearson symbol combining the Bravais lattice with the number of atoms in the conventional cell, e.g. cF8."""
    has_inversion_symmetry: Optional[bool] = None
    """Whether the crystal has inversion symmetry. Useful to filter centrosymmetric calculations."""
    number_of_operations: Optional[int] = None
    """The number of symmetry operations of the crystal."""
    number_of_primitive_cells: Optional[int] = None
    """The number of primitive cells contained in the computational cell."""
    is_symmorphic: Optional[bool] = None
    """Whether the space group is symmorphic, i.e. none of its operations carries a fractional translation."""


@dataclass
class WorkfunctionModel(_DatabaseModel):
    """Data class for storing work function data in the database."""

    direction: Optional[int] = None
    """The direction along which the work function is calculated, in the order (x, y, z) corresponding to (1, 2, 3)."""
    workfunction_value: Optional[float] = None
    """The value of the work function along the specified direction, in eV."""
