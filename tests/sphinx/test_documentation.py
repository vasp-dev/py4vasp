# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Build the documentation of py4vasp itself and check the pages the user gets."""
import pathlib
import re
import shutil

import pytest

application = pytest.importorskip("sphinx.application")

from py4vasp import _calculation

DOCS = pathlib.Path(__file__).parents[2] / "docs"


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    "All generated pages with the part of the URL that identifies them on the website."
    # Sphinx generates additional source files so we work on a copy
    tmp_path = tmp_path_factory.mktemp("documentation")
    ignore = shutil.ignore_patterns("_build", "hidden", "paper", *generated_files())
    shutil.copytree(DOCS, tmp_path / "docs", ignore=ignore)
    app = application.Sphinx(
        srcdir=tmp_path / "docs",
        confdir=tmp_path / "docs",
        outdir=tmp_path / "_build",
        doctreedir=tmp_path / "_doctree",
        buildername="hugo",
        status=None,
        warning=None,
        freshenv=True,
    )
    app.build(force_all=True)
    root = tmp_path / "_build" / "hugo"
    return {
        url_of_page(file.relative_to(root)): file.read_text(encoding="utf-8")
        for file in root.rglob("*.md")
        if file.relative_to(root).parts[0] != "hidden"  # not part of the website
    }


def generated_files():
    "A previous build in the checkout may have left these files."
    names = quantity_names()
    return [f"{name}.rst" for name in names if name != "electron_phonon_bandgap"]


def quantity_names():
    groups = _calculation.GROUPS.items()
    members = [f"{group}_{member}" for group, members in groups for member in members]
    return [*_calculation.QUANTITIES, *members]


def url_of_page(path):
    "Hugo uses lowercase URLs and the folder for the _index file."
    path = path.parent if path.stem == "_index" else path.with_suffix("")
    return path.as_posix().lower()


def test_every_quantity_has_a_page(pages):
    missing = {f"calculation/{name}" for name in quantity_names()} - pages.keys()
    assert not missing


@pytest.mark.parametrize("url", ["calculation", "calculation/calculation"])
def test_every_quantity_is_listed(pages, url):
    _, list_of_quantities = pages[url].split("## Available quantities")
    listed = re.findall(r"^\[`(.*?)`\]", list_of_quantities, re.MULTILINE)
    groups = _calculation.GROUPS.items()
    members = [f"{group}.{member}" for group, members in groups for member in members]
    assert set(listed) >= {*_calculation.QUANTITIES, *members}


def test_every_page_has_a_weight(pages):
    assert not [url for url, page in pages.items() if "HUGO_WEIGHT" in page]
