# Copyright © VASP Software GmbH,
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0)
import inspect
import os
import sys
import types
import typing
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive
from docutils.statemachine import ViewList
from jinja2 import Template
from sphinx.util import logging
from sphinx.util.typing import stringify_annotation

from py4vasp import _calculation, exception
from py4vasp._sphinx.builder import HugoBuilder
from py4vasp._util import convert

logger = logging.getLogger(__name__)


class JinjaDirective(Directive):
    has_content = True

    def run(self):
        template_string = "\n".join(self.content)
        template = Template(template_string)
        rendered_content = template.render(calculation=_calculation)
        filename = self.state.document.current_source
        view_list = ViewList(rendered_content.split("\n"), filename)
        node = nodes.Element()
        self.state.nested_parse(view_list, 0, node)
        return node.children


# Register the custom role for INCAR tags
def tag_role(name, rawtext, text, lineno, inliner, options={}, content=[]):
    url = f"https://vasp.at/wiki/index.php/{text}"
    node = nodes.reference(rawtext, text, refuri=url, **options)
    return [node], []


def generate_quantity_docs(app):
    if app.config.py4vasp_testing:
        return
    included_folder = app.srcdir / "calculation"
    included_folder.mkdir(exist_ok=True, parents=True)
    for quantity in _calculation.QUANTITIES:
        if not should_write(app, included_folder, quantity):
            continue
        write_docstring(included_folder, quantity)
    for group, members in _calculation.GROUPS.items():
        for member in members:
            quantity = f"{group}_{member}"
            if not should_write(app, included_folder, quantity):
                continue
            write_docstring(included_folder, quantity, title=f"{group}.{member}")


def should_write(app, folder, quantity):
    if quantity.startswith("_"):
        return False
    if quantity == "electron_phonon_bandgap":
        # Handled manually to adjust the order of classes
        return False
    outfile = folder / f"{quantity}.rst"
    if outfile.exists():
        infile = app.srcdir / f"../src/py4vasp/_calculation/{quantity}.py"
        infile_mtime = os.path.getmtime(infile)
        outfile_mtime = os.path.getmtime(outfile)
        if outfile_mtime >= infile_mtime:
            return False
    return True


def write_docstring(folder, quantity, title=None):
    if title is None:
        title = quantity
    outfile = folder / f"{quantity}.rst"
    with open(outfile, "w", encoding="utf-8") as file:
        file.write(f"{title}\n")
        file.write("=" * len(title) + "\n\n")
        file.write(f".. automodule:: py4vasp._calculation.{quantity}\n")
        file.write("   :members:\n")
        file.write("   :inherited-members:\n")


def on_build_finished(app, exception):
    """Hook called when Sphinx build is finished.

    If the build was successful and used the Hugo builder, assign weights
    to the generated markdown files.
    """
    # Only run if build was successful
    if exception is not None:
        return

    # Only run for Hugo builder
    if app.builder.name != "hugo":
        return

    # Import here to avoid circular dependency
    from py4vasp._sphinx.assign_hugo_weights import assign_weights

    # Get the Hugo output directory
    hugo_dir = Path(app.outdir) / "hugo"

    if hugo_dir.exists():
        print("\nAssigning Hugo weights to markdown files...")
        assign_weights(hugo_dir)


def show_plain_types(app, what, name, obj, options, signature, return_annotation):
    """Leave the metadata of ``Annotated`` parameters out of the signature.

    The metadata describes a parameter for tools. Sphinx writes the strings in it
    without quotes, so the signature no longer parses and is split at every comma.
    """
    if not signature:
        return None
    short = app.config.autodoc_typehints_format == "short"
    mode = "smart" if short else "fully-qualified"  # as Sphinx writes the signature
    plain_signature = signature
    for hint, plain_hint in _resolve_annotations(obj):
        annotated = stringify_annotation(hint, mode)
        plain = stringify_annotation(plain_hint, mode)
        plain_signature = plain_signature.replace(annotated, plain)
    if plain_signature == signature:
        return None  # leave the signature to other extensions
    return plain_signature, return_annotation


def _resolve_annotations(obj):
    """Generate every annotation of the object with and without its metadata.

    They are resolved one by one to skip only the ones that Python cannot resolve, e.g.,
    because they name an optional package that is not installed.
    """
    namespace = getattr(inspect.unwrap(obj), "__globals__", None)
    if namespace is None:
        namespace = vars(sys.modules.get(getattr(obj, "__module__", None), typing))
    for name, annotation in getattr(obj, "__annotations__", {}).items():
        holder = types.SimpleNamespace(__annotations__={name: annotation})
        try:
            hint = typing.get_type_hints(holder, namespace, include_extras=True)
            plain_hint = typing.get_type_hints(holder, namespace)
        except (NameError, TypeError, exception.ModuleNotInstalled):
            continue
        yield hint[name], plain_hint[name]


def skip_handlers(app, what, name, obj, skip, options):
    """Leave the handlers that implement a quantity out of its page.

    They have no leading underscore, but only the class that dispatches to them is part
    of the user interface.
    """
    if not inspect.isclass(obj) or not obj.__name__.endswith("Handler"):
        return None  # leave the decision to other extensions
    return True if obj.__module__.startswith("py4vasp._calculation") else None


def resolve_quantity(app, env, node, contnode):
    """Link the name a user types, e.g. calculation.phonon.band, to its documentation.

    The docstrings use these names because help() shows them as they are and nobody can
    type the path to the class that implements the quantity.
    """
    target = node.get("reftarget", "")
    if node.get("refdomain") != "py" or not target.startswith("calculation."):
        return None
    path = _path_to_implementation(target)
    arguments = node["refdoc"], app.builder, "obj", path, node, contnode
    reference = env.get_domain("py").resolve_xref(env, *arguments)
    if reference is None:
        message = "%s is not a quantity or one of its methods"
        logger.warning(message, target, location=node)
    return reference


def _path_to_implementation(target):
    _, *names = target.split(".")
    if names[0] in _calculation.GROUPS:
        names = ["_".join(names[:2]), *names[2:]]
    quantity, *members = names
    class_name = convert.to_camelcase(quantity)
    return ".".join(["py4vasp._calculation", quantity, class_name, *members])


def setup(app):
    app.add_builder(HugoBuilder)
    app.add_config_value("py4vasp_testing", False, "env")
    app.add_directive("jinja", JinjaDirective)
    app.add_role("tag", tag_role)
    app.connect("builder-inited", generate_quantity_docs)
    app.setup_extension("sphinx.ext.autodoc")
    app.connect("autodoc-process-signature", show_plain_types)
    app.connect("autodoc-skip-member", skip_handlers)
    app.connect("missing-reference", resolve_quantity)
    app.connect("build-finished", on_build_finished)
