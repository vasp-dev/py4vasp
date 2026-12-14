# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
from py4vasp import raw

_CONTENT = """\
SYSTEM = Sr2TiO4 calculation
PREC = Accurate
ENCUT = 520
EDIFF = 1E-6
IBRION = 2 ; NSW = 40
ISMEAR = 0 ; SIGMA = 0.05  # Gaussian smearing
LORBIT = 11
LDAU = F
"""

# the tags as VASP reads them from the content above
_TAGS = {
    "SYSTEM": "Sr2TiO4 calculation",
    "PREC": "Accurate",
    "ENCUT": 520.0,
    "EDIFF": 1e-6,
    "IBRION": 2,
    "NSW": 40,
    "ISMEAR": 0,
    "SIGMA": 0.05,
    "LORBIT": 11,
    "LDAU": False,
}


def Sr2TiO4():
    return raw.INCAR(content=_CONTENT, tags=dict(_TAGS))


def write_to_h5(h5f):
    """Write the INCAR the way VASP does: the content as a string and every tag VASP
    read with its type. raw.write cannot handle the data factory of the INCAR, so the
    datasets are written directly with h5py. VASP stores logicals as integers and
    marks them with the attribute dtype."""
    h5f["original/incar/content"] = _CONTENT.encode()
    for key, value in _TAGS.items():
        path = f"input/incar/{key}"
        if path in h5f:  # other quantities write some of the tags, e.g., SYSTEM
            continue
        if isinstance(value, bool):
            h5f[path] = int(value)
            h5f[path].attrs["dtype"] = "bool"
        else:
            h5f[path] = value.encode() if isinstance(value, str) else value
