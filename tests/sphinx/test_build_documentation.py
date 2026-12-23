# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
"""Build the documentation of py4vasp itself and check the pages the user gets."""

import collections
import html.parser
import os
import pathlib
import posixpath
import re
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("sphinx")

import py4vasp
from py4vasp import _calculation

DOCS = pathlib.Path(__file__).parents[2] / "docs"
CODE_BLOCK = re.compile(r"^( *)~~~.*?^\1~~~", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"\[[^\[\]]*\]\(([^()\s]*)\)")
SHORTCODE = re.compile(r"{{< (\w+) (.*?) >}}")
HEADING = re.compile(r"^#+ (.*)$", re.MULTILINE)


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    "Build the documentation and return the folder with the pages and the warnings."
    # Sphinx generates additional source files so we work on a copy
    tmp_path = tmp_path_factory.mktemp("documentation")
    ignore = shutil.ignore_patterns("_build", "hidden", "paper", *generated_files())
    shutil.copytree(DOCS, tmp_path / "docs", ignore=ignore)
    # older versions wrote a second page for every quantity into this folder
    (tmp_path / "docs" / "hidden").mkdir()
    (tmp_path / "docs" / "hidden" / "old.rst").write_text(":orphan:\n\nold\n===\n")
    # A separate process avoids warnings because other tests set up sphinx before
    warnings = tmp_path / "warnings.txt"
    options = ["--builder", "hugo", "--no-color", "--warning-file", warnings]
    command = [sys.executable, "-m", "sphinx", *options, "docs", "_build"]
    run(command, cwd=tmp_path, env={**os.environ, "PYTHONPATH": source_code()})
    return tmp_path / "_build" / "hugo", warnings.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def pages(build):
    "All generated pages with the part of the URL that identifies them on the website."
    root, _ = build
    return {
        url_of_page(file.relative_to(root)): file.read_text(encoding="utf-8")
        for file in root.rglob("*.md")
    }


def run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, **kwargs)
    output = (result.stdout + result.stderr).decode(errors="replace")
    assert result.returncode == 0, output


def source_code():
    "Make sure that the documentation describes the same py4vasp that the tests import."
    paths = [str(pathlib.Path(py4vasp.__file__).parents[1])]
    if "PYTHONPATH" in os.environ:
        paths.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(paths)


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


def test_build_without_warnings(build):
    _, warnings = build
    lines = warnings.splitlines()
    # sphinx 8.2 expects None even though the documentation describes a dictionary
    assert not [
        line for line in lines if "`napoleon_type_aliases' has type" not in line
    ]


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


def test_every_quantity_has_only_one_page(pages):
    names = collections.Counter(url.rpartition("/")[2] for url in pages)
    assert not [name for name in quantity_names() if names[name] != 1]
    assert not [url for url in pages if url.startswith("hidden")]


def test_no_page_documents_a_handler(pages):
    # the handlers are internal; the user works with the class of the same name
    documented = {
        (url, name)
        for url, page in pages.items()
        for _, attributes in SHORTCODE.findall(CODE_BLOCK.sub("", page))
        for name in re.findall(r'(?:name|class)="(\w*Handler)"', attributes)
    }
    assert not documented


@pytest.mark.parametrize("markup", ["py4vasp._", "’’k"])
def test_no_page_shows_internal_paths_or_wiki_markup(pages, markup):
    # the pages about the architecture explain the internals to developers
    lines = [
        (url, line)
        for url, page in pages.items()
        if not url.startswith("architecture")
        for line in visible_text(page).splitlines()
        if markup in line
    ]
    assert not lines


@pytest.mark.parametrize(
    "url, link",
    [
        ("structure", "[`calculation.neighbor_list`](../neighbor_list#"),
        ("raman", "[`calculation.phonon.mode`](../phonon_mode#"),
        (
            "force_constant",
            "[`calculation.phonon.mode.frequencies()`](../phonon_mode#PhononMode-frequencies)",
        ),
    ],
)
def test_name_of_quantity_links_to_its_page(pages, url, link):
    assert link in pages[f"calculation/{url}"]


def test_no_signature_shows_the_metadata_of_a_type(pages):
    assert not [url for url, page in pages.items() if "Annotated[" in page]


def visible_text(page):
    "The text without examples, attributes of shortcodes, and targets of links."
    without_shortcodes = SHORTCODE.sub("", CODE_BLOCK.sub("", page))
    return re.sub(r"\]\([^()\s]*\)", "]", without_shortcodes)


def test_every_page_has_a_weight(pages):
    assert not [url for url, page in pages.items() if "HUGO_WEIGHT" in page]


def test_every_example_is_in_a_code_block(pages):
    outside = {
        url: re.findall("^.*>>>.*$", CODE_BLOCK.sub("", page), re.MULTILINE)
        for url, page in pages.items()
    }
    assert not {url: lines for url, lines in outside.items() if lines}


def test_every_internal_link_has_a_target(pages):
    anchors = {url: set(find_anchors(page)) for url, page in pages.items()}
    broken = collections.defaultdict(set)
    number_links = 0
    for url, page in pages.items():
        for link in LINK.findall(CODE_BLOCK.sub("", page)):
            if link.startswith("http"):
                continue
            number_links += 1
            path, _, anchor = link.partition("#")
            target = posixpath.normpath(posixpath.join(url, path))
            exists = target in pages and (not anchor or anchor in anchors[target])
            if not link or not exists:
                broken[url].add(link)
    assert number_links > 1000
    assert not broken, dict(broken)


def find_anchors(page):
    "The IDs that the website assigns to the elements of the page."
    page = CODE_BLOCK.sub("", page)
    for kind, text in SHORTCODE.findall(page):
        arguments = dict(re.findall(r'(\w+)="(.*?)"', text))
        if kind in ("class", "data"):
            yield f"{arguments['module']}-{arguments['name']}"
        elif kind in ("method", "property", "attribute"):
            yield f"{arguments['class']}-{arguments['name']}"
        elif kind in ("function", "exception", "anchor"):
            yield arguments["name"]
    for heading in HEADING.findall(page):
        if "](" in heading:
            continue  # the ID depends on the version of Hugo
        yield re.sub(r"[^\w -]", "", heading).strip().lower().replace(" ", "-")


class HTMLPage(html.parser.HTMLParser):
    "Collect the parts of a rendered page that the tests inspect."

    def __init__(self, text):
        super().__init__()
        self.ids, self.links, self.link_texts = set(), [], []
        self.text = ""
        self.prose = ""  # without the code
        self._code = self._link = False
        self.feed(text)

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        self.ids.add(attributes.get("id"))
        if "href" in attributes:
            self.links.append(attributes["href"])
        self._code = self._code or tag == "code"
        if tag == "a" and "href" in attributes:
            self._link = True
            self.link_texts.append("")

    def handle_endtag(self, tag):
        self._code = self._code and tag != "code"
        self._link = self._link and tag != "a"

    def handle_data(self, data):
        self.text += data
        if not self._code:
            self.prose += data
        if self._link:
            self.link_texts[-1] += data


@pytest.fixture(scope="module")
def preview(build, tmp_path_factory):
    "All pages of the preview that Hugo renders with the name of the HTML file."
    if not (hugo := shutil.which("hugo")):
        pytest.skip("Hugo is not installed.")
    source, _ = build
    root = tmp_path_factory.mktemp("preview")
    folders = ["--contentDir", source, "--destination", root]
    command = [hugo, "--source", DOCS / "preview", "--noBuildLock", *folders]
    run(command)
    assert (root / "style.css").exists()
    return {
        file.relative_to(root).as_posix(): HTMLPage(file.read_text(encoding="utf-8"))
        for file in root.rglob("*.html")
    }


def test_preview_renders_every_page(pages, preview):
    # Hugo creates a page for a folder even without an _index file
    expected = {posixpath.normpath(f"{url}/index.html") for url in pages}
    assert expected <= preview.keys() <= expected | {"architecture/index.html"}


def test_preview_replaces_every_shortcode(preview):
    leftover = ("{{<", "{{%", "HAHAHUGOSHORTCODE")
    for file, page in preview.items():
        assert not [marker for marker in leftover if marker in page.text], file


def test_preview_converts_all_markdown(preview):
    markdown = re.compile(r"\]\(|`|\*\*\w[^*\n]*\*\*|^#+ ", re.MULTILINE)
    for file, page in preview.items():
        assert not markdown.findall(page.prose), file


def test_every_link_of_the_preview_has_a_text(preview):
    for file, page in preview.items():
        assert all(text.strip() for text in page.link_texts), file


def test_preview_assigns_the_anchors_of_the_website(pages, preview):
    for url, page in pages.items():
        file = posixpath.normpath(f"{url}/index.html")
        assert set(find_anchors(page)) <= preview[file].ids, file


def test_every_link_of_the_preview_has_a_target(preview):
    broken = collections.defaultdict(set)
    for file, page in preview.items():
        for link in page.links:
            if link.startswith("http"):
                continue
            path, _, anchor = link.partition("#")
            folder = posixpath.dirname(file)
            target = posixpath.normpath(posixpath.join(folder, path)) if path else file
            if target == "style.css":
                continue
            if target not in preview or (anchor and anchor not in preview[target].ids):
                broken[file].add(link)
    assert not broken, dict(broken)
