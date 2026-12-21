# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import dataclasses
from unittest.mock import patch

import pytest

from py4vasp import raw
from py4vasp._raw.definition import schema
from py4vasp._raw.schema import Fallback, Length


def test_all_quantities_have_default():
    for quantity, source in schema.sources.items():
        if quantity == "current_density":
            # currently no default current density is implemented
            assert "default" not in source
        else:
            assert "default" in source


def test_schema_is_valid():
    schema.verify()


@pytest.mark.parametrize("quantity", schema.sources)
def test_datasets_are_relative_to_the_calculation(quantity):
    # HDF5 resolves an absolute path from the root of the file, so a calculation stored
    # in a group would read the data of something else or none at all
    absolute_paths = [
        (source, path)
        for source, specification in schema.sources[quantity].items()
        for path in _dataset_paths(specification.data)
        if path.startswith("/")
    ]
    assert absolute_paths == []


def _dataset_paths(data):
    if data is None:
        return
    for field in dataclasses.fields(data):
        value = getattr(data, field.name)
        if isinstance(value, Fallback):
            yield from value.datasets
        elif isinstance(value, Length):
            yield value.dataset
        elif isinstance(value, str):
            yield value


def test_data_factories_with_a_file_read_text_files():
    # raw.access refuses an HDF5 file for these sources, because it replaces the text
    # file they read if the user passes one explicitly
    for quantity, sources in schema.sources.items():
        for name, source in sources.items():
            if source.data_factory is not None and source.file is not None:
                assert not source.file.endswith(".h5"), (quantity, name)


def test_structure_links_symmetry():
    from py4vasp._raw.schema import Link

    for name in ("default", "final"):
        symmetry = schema.sources["structure"][name].data.symmetry
        assert isinstance(symmetry, Link)
        assert symmetry.quantity == "symmetry"


def test_structure_has_phonon_source():
    # A dispersion run writes no other structure to the file, so the primitive cell of
    # the phonon calculation is a source of the structure in its own right.
    from py4vasp._raw.schema import Link

    source = schema.sources["structure"]["phonon"].data
    assert source.cell == Link("cell", "phonon")
    assert source.stoichiometry == Link("stoichiometry", "phonon")
    assert source.positions == "results/phonons/primitive/position_ions"


def test_phonon_mode_has_dispersion_source():
    # A dispersion reports the same quantity as a linear response calculation, only
    # resolved along a path instead of at the zone centre.
    from py4vasp._raw.schema import Link

    source = schema.sources["phonon_mode"]["dispersion"].data
    assert source.structure == Link("structure", "phonon")
    assert source.frequencies == "results/phonons/frequencies"
    assert source.eigenvectors == "results/phonons/eigenvectors"
    assert source.qpoints == Link("kpoint", "phonon")


def test_qp_sources_read_linearized_and_zeros():
    # GW runs write the linearized solution of the QP equation and, for low-scaling
    # GW, its zeros to two subgroups that share the k points; "qp" is the linearized one
    group = "intermediate/quasiparticle"
    for name, subgroup in (("qp", "linearized"), ("qp_zeros", "zeros")):
        dispersion = schema.sources["dispersion"][name].data
        assert dispersion.eigenvalues == f"{group}/{subgroup}/eigenvalues"
        assert schema.sources["dos"][name].data.dos == f"{group}/{subgroup}/dos"
        bandgap = schema.sources["bandgap"][name].data
        assert bandgap.values == f"{group}/{subgroup}/band/gap_from_weight"
    for quantity in ("band", "dos", "bandgap"):
        assert schema.sources[quantity]["qp_linearized"].alias_for == "qp"
    kpoint = schema.sources["kpoint"]["qp"].data
    assert kpoint.coordinates == f"{group}/kpoint_coords"


def test_get_schema(complex_schema):
    mock_schema, _ = complex_schema
    with patch("py4vasp._raw.definition.schema", mock_schema):
        assert raw.get_schema() == str(mock_schema)


def test_get_selections(complex_schema):
    mock_schema, _ = complex_schema
    with patch("py4vasp._raw.definition.schema", mock_schema):
        for quantity in mock_schema.sources.keys():
            assert raw.selections(quantity) == mock_schema.selections(quantity)
