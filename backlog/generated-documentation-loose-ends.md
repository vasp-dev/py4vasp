# Loose ends in the generated documentation

Found by a review and by a simulated user who read only the generated pages:

- The nodes `math_block` and `line_block` are not supported; the build warns about them.
- The permalinks (¶) of classes outside of `calculation` are dead: `class.html` in the
  repository of the website writes `#Batch` but the id is `-Batch`.
- Tables convert every cell to a single line, so lists, code blocks, or admonitions
  inside of a cell are garbled.
- Links with `:ref:` or `:doc:` to another page point to the Markdown file instead of
  the page. No page uses them yet.
- A type like `list[int | Class]` with a link to the class is split inside the bracket.
