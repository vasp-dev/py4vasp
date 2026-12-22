# Loose ends in the generated documentation

Found by a review and by a simulated user who read only the generated pages:

- `plot/view`: the examples of `GridQuantity` and `Isosurface` follow the nested
  attributes and end up outside of any `docstring` shortcode, so the website shows the
  raw Markdown.
- A footnote reference repeats the text in front of it
  (`HugoTranslator.visit_footnote_reference` adds `self.content` to itself).
- "See also" shows `py4vasp._calculation.structure.Structure` where the user needs
  `calculation.structure`.
- The docstrings of `Band` and `Dos` contain the wiki markup `'''k'''-point`.
- The nodes `math_block` and `line_block` are not supported; the build warns about them.
- The permalinks (¶) of classes outside of `calculation` are dead: `class.html` in the
  repository of the website writes `#Batch` but the id is `-Batch`.
- The build emits about 100 warnings, mostly for duplicate descriptions because of the
  `hidden` pages and for pages missing in a toctree.
- Tables convert every cell to a single line, so lists, code blocks, or admonitions
  inside of a cell are garbled.
- Links with `:ref:` or `:doc:` to another page point to the Markdown file instead of
  the page. No page uses them yet.
- A type like `list[int | Class]` with a link to the class is split inside the bracket.
