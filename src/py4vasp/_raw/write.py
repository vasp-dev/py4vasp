# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses

import numpy as np

from py4vasp._raw.definition import DEFAULT_SOURCE, schema
from py4vasp._raw.mapping import Mapping
from py4vasp._raw.schema import Fallback, Length, Link
from py4vasp._util import check, convert


def write(h5f, raw_data, *, selection=None):
    quantity = convert.quantity_name(raw_data.__class__.__name__)
    source = schema.sources[quantity][selection or DEFAULT_SOURCE]
    valid_indices = None
    if isinstance(raw_data, Mapping):
        valid_indices = raw_data.valid_indices
    for field in dataclasses.fields(source.data):
        target = getattr(source.data, field.name)
        data = getattr(raw_data, field.name)
        _write_dataset(h5f, target, data, valid_indices)


def _write_dataset(h5f, target, data, valid_indices=None):
    if check.is_none(data):
        return
    if check.is_none(target):
        # The chosen source defines no path for this field (e.g. the "ion"
        # dielectric-function source has no q_point), so there is nothing to write.
        # Skip it instead of passing the unset VaspData(None) target to h5py as a key.
        return
    if isinstance(target, Link):
        write(h5f, data, selection=target.source)
    elif isinstance(target, Fallback):
        # write where current VASP versions write, unless any location holds the data
        if not any(dataset in h5f for dataset in target.datasets):
            h5f[target.datasets[0]] = _encode_strings(data)
    elif isinstance(target, Length) or target in h5f:
        return
    elif valid_indices is not None and "{" in target:
        # Handle template paths for Mapping types with multiple indices; the data is
        # either a list or an array with one item per index
        for index, item in zip(valid_indices, data, strict=True):
            if check.is_none(item):
                continue  # field absent for this index (e.g. CRTA nbands_sum/delta)
            expanded_target = target.format(index)
            if expanded_target in h5f:
                continue  # another quantity or source shares this dataset
            h5f[expanded_target] = _encode_strings(item)
    else:
        h5f[target] = _encode_strings(data)


def _encode_strings(data):
    """Encode unicode string arrays as byte strings for HDF5.

    h5py cannot serialize numpy unicode arrays (dtype kind "U"); VASP stores strings
    as fixed-length byte strings. Non-string data is returned unchanged.
    """
    dtype = getattr(data, "dtype", None)
    if dtype is not None and dtype.kind == "U":
        return np.asarray(data).astype("S")
    return data
