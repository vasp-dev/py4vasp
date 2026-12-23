# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import logging
from datetime import datetime

import pytest

application = pytest.importorskip("sphinx.application")

from docutils import nodes
from docutils.utils import new_document

from py4vasp._sphinx.translator import HugoTranslator


@pytest.fixture(scope="module")
def sphinx_app(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("sphinx")
    srcdir = "tests/sphinx/core"
    confdir = "tests/sphinx/core"
    outdir = tmp_path / "_build"
    doctreedir = tmp_path / "_doctree"
    app = application.Sphinx(
        srcdir=srcdir,
        confdir=confdir,
        outdir=outdir,
        doctreedir=doctreedir,
        buildername="hugo",
        status=None,
        warning=None,
        freshenv=True,
    )
    app.build(force_all=True)
    return app


def test_register_hugo_builder(sphinx_app):
    assert "hugo" in sphinx_app.registry.builders


def read_file_content(outdir, source_file):
    output_file = outdir / "hugo" / source_file
    assert output_file.exists()
    content = output_file.read_text(encoding="utf-8")
    assert content.startswith("+++")
    return content


def test_index_page(sphinx_app):
    """Test that the index page is created correctly."""
    content = read_file_content(sphinx_app.outdir, "index.md")
    assert 'title = "Main page"' in content
    assert (
        "This is the main page of the documentation. It serves as an index for the content available in this project."
        in content
    )


def test_convert_comment(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "comments.md")
    assert "This is visible content and should appear in the output." in content
    assert "This is a comment and should not appear in the output." not in content


def test_convert_paragraphs(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "paragraph.md")
    # markdown needs double line break for new paragraph
    assert "aliqua.\n\nUt" in content


def test_convert_headings(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "headings.md")
    lines = content.splitlines()
    # find all headers
    headers = []
    # headers.append(lines.index("# Chapter"))
    for section in range(1, 3):
        section_header = f"## Section {section}"
        headers.append(lines.index(section_header))
        for subsection in range(1, 3):
            subsection_header = f"### Subsection {section}.{subsection}"
            headers.append(lines.index(subsection_header))
            for subsubsection in range(1, 3):
                subsubsection_header = (
                    f"#### Subsubsection {section}.{subsection}.{subsubsection}"
                )
                headers.append(lines.index(subsubsection_header))
                for paragraph in range(1, 3):
                    paragraph_header = f"##### Paragraph {section}.{subsection}.{subsubsection}.{paragraph}"
                    headers.append(lines.index(paragraph_header))
    # check that headers are in order
    assert sorted(headers) == headers
    assert "###### Header not in table of contents\n" in content


def test_convert_inline_markup(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "inline_markup.md")
    current_date = datetime.now().strftime("%Y-%m-%d")
    expected_content = (
        """\
+++
title = "Inline markup example"
weight = HUGO_WEIGHT_PLACEHOLDER
"""
        + f"""date = \"{current_date}\""""
        + """
+++

{{< sphinx >}}

{{< docstring >}}
*this text is emphasized*, **this text is strong**, `this text is code`

{{< /docstring >}}

{{< /sphinx >}}
"""
    )
    assert expected_content in content


def test_convert_lists(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "list.md")
    unordered_list = """\
*   this is

*   a list

    *   with a nested list

    *   and some subitems

*   and here the parent list continues

    with multiple paragraphs"""
    assert unordered_list in content
    ordered_list = """\
1.  This is a numbered list.

1.  It has two items too.

1.  This is a numbered list.

1.  It has two items, the second
    item uses two lines."""
    assert ordered_list in content
    # Note we added a comment after the colon in the definition list so that Hugo renders it
    # correctly. Technically only the space is needed, but then opening the file manually
    # in a text editor may trim the trailing space.
    definition_list = """\
term (up to a line of text)
: <!---->
    Definition of the term, which must be indented

    and can even consist of multiple paragraphs

next term
: <!---->
    Description."""
    assert definition_list in content


def test_convert_reference(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "reference.md")
    ## CAREFUL: internal references are first shown as pending_xref nodes,
    ## then converted to inline nodes with class "xref std std-ref"
    ## therefore, the processing by the translator must be done in visit/depart_inline
    print(content)

    # External links
    assert "This is a link to the [VASP website](https://www.vasp.at)." in content
    assert "This is a different [external link](https://www.example.com)." in content

    # Internal reference (Markdown link to anchor)
    assert "[internal-label](#internal-label)" in content
    # Internal anchor
    assert '{{< anchor name="internal-label" >}}' in content
    # Target section text
    assert "This is the internal target section." in content


def test_convert_compound(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "compound.md")
    expected_content = """\
{{< compound >}}

This is inside a compound block.

Another paragraph inside compound.


{{< /compound >}}
"""
    assert expected_content in content


def test_convert_custom_role(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "custom_role.md")
    assert "[LORBIT](https://vasp.at/wiki/index.php/LORBIT)" in content


def test_code_block(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "code_block.md")
    default_code_block = """\
~~~
This is a generic code block.

It can contain any text, including special characters like $ and %.
~~~"""
    assert default_code_block in content
    bash_code_block = """\
~~~bash
echo "Hello, World!"
~~~"""
    assert bash_code_block in content
    python_code_block = """\
~~~python
print("Hello, World!")
~~~"""
    assert python_code_block in content
    doctest_code_block = """\
~~~python
>>> print("Hello, World!")
Hello, World!
~~~"""
    assert doctest_code_block in content


def test_convert_admonition(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "admonition.md")
    note_admonition = """\
{{< admonition type="info" >}}
This is a note admonition.
{{< /admonition >}}"""
    assert note_admonition in content
    warning_admonition = """\
{{< admonition type="warning" >}}
This is a warning admonition.
{{< /admonition >}}"""
    assert warning_admonition in content
    caution_admonition = """\
{{< admonition type="danger" >}}
This is a caution admonition.
{{< /admonition >}}"""
    assert caution_admonition in content
    tip_admonition = """\
{{< admonition type="success" >}}
This is a tip admonition.
{{< /admonition >}}"""
    assert tip_admonition in content
    important_admonition = """\
{{< admonition type="primary" >}}
This is an important admonition.
{{< /admonition >}}"""
    assert important_admonition in content


def test_convert_footnote(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "footnote.md")
    first_reference = "documentation.[^1]"
    assert first_reference in content
    second_reference = "reference.[^2]"
    assert second_reference in content
    third_reference = "footnote.[^3]"
    assert third_reference in content
    first_paragraph = """\
This is a test for footnotes in Sphinx documentation.[^1]
This is a second footnote reference.[^2]
"""
    assert first_paragraph in content
    assert content.count("footnotes in Sphinx") == 1
    first_footnote = """\
[^1]:
    This is the first footnote.
    It can contain multiple lines of text and even
    some formatting like *bold* or **italic**."""
    assert first_footnote in content
    second_footnote = """\
[^2]:
    This is the second footnote.

    The second footnote has multiple paragraphs and a code block:

    ~~~python
    print("This is a code block in a footnote.")
    ~~~"""
    assert second_footnote in content
    third_footnote = """\
[^3]:
    This is the third footnote with a definition list.

    term
    : <!---->
        Definition of the term in the third footnote.

    next term
    : <!---->
        Description of the next term in the third footnote."""
    assert third_footnote in content


def test_complex_list(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "complex_list.md")
    list_with_codeblock = """\
title
: <!---->
    ~~~python
    print("This is a code block in a definition list.")
    ~~~

    text after the code block"""
    assert list_with_codeblock in content
    list_with_nested_list = """\
*   first term
    : <!---->
        definition

    second term
    : <!---->
        definition with a list

        *   item 1

        *   item 2

*   second list item

    term in paragraph
    : <!---->
        first paragraph

        second paragraph"""
    assert list_with_nested_list in content


def test_convert_table(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "table.md")
    table_with_header = r"""
**Caption with *emphasis***

| first | second |
| --- | --- |
| `code` | text that continues on the next line |
| `int \| None` | first paragraph second paragraph |

Text between the tables.
"""
    assert table_with_header in content


def test_convert_table_without_header(sphinx_app):
    # Markdown has no tables without header so the header is left empty
    content = read_file_content(sphinx_app.outdir, "table.md")
    table_without_header = """
|  |  |
| --- | --- |
| left | right |
| one | two |
"""
    assert table_without_header in content


def test_convert_table_with_cell_spanning_columns(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "table.md")
    table_with_span = """
| --- | --- |
| spans two columns |  |
| a | b |
"""
    assert table_with_span in content


def test_convert_table_in_list(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "table.md")
    table_in_list = """
    | a | b |
    | --- | --- |
    | c | d |
"""
    assert table_in_list in content
    assert "\nText after the tables.\n" in content


def test_convert_seealso(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "seealso.md")
    seealso = """
Text before the block.


## See also

term
: <!---->
    Description of the related term.
"""
    assert seealso in content
    assert "\nText after the block.\n" in content


def test_convert_classifier(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "classifier.md")
    definitions = """
config (dict)
: <!---->
    Description of the config.

plain
: <!---->
    Description without classifier.
"""
    assert definitions in content


def test_unknown_node_warns(caplog):
    # sphinx prevents the propagation of its messages to the root logger
    logger = logging.getLogger("sphinx.py4vasp._sphinx.translator")
    logger.addHandler(caplog.handler)
    document = new_document("source_file")
    document += nodes.sidebar("", nodes.paragraph(text="content"))
    translator = HugoTranslator(document)
    try:
        document.walkabout(translator)
    finally:
        logger.removeHandler(caplog.handler)
    assert "sidebar" in caplog.text
    assert "content" in str(translator)


@pytest.mark.parametrize(
    "annotation, expected",
    [
        ("int or None", "`int | None`"),
        ("[Class](url)", "[Class](url)"),
        ("[Class](url) or None", "[Class](url) | `None`"),
        ("int or [Class](url)", "`int` | [Class](url)"),
    ],
)
def test_link_in_type_of_parameter(annotation, expected):
    translator = HugoTranslator(new_document("source_file"))
    actual = translator._get_formatted_param("name", annotation, "None")
    assert actual == f"*name*: {expected} = None"


def test_convert_table_as_first_element_of_list(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "table.md")
    table = """
*   | e | f |
    | --- | --- |
    | g | h |
"""
    assert table in content


def test_convert_nested_table(sphinx_app):
    content = read_file_content(sphinx_app.outdir, "nested_table.md")
    assert "Text before the table." in content
    assert "| outer |" in content
    assert "inner" in content
    assert "\nText after the table.\n" in content
