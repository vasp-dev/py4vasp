# Loose ends in the generated documentation

Found by a review and by a simulated user who read only the generated pages:

- The nodes `math_block` and `line_block` are not supported; the build warns about them.
- The permalinks (¶) of classes outside of `calculation` are dead: `class.html` in the
  repository of the website writes `#Batch` but the id is `-Batch`.
- Tables convert every cell to a single line, so lists, code blocks, or admonitions
  inside of a cell are garbled.
- Links with `:ref:` or `:doc:` to another page point to the Markdown file instead of
  the page. No page uses them yet.
- The signature omits the `*` in front of keyword-only parameters, so following the page
  of `phonon.mode.degenerate_groups` raises a `TypeError`. It also shows the name of a
  private constant as default (`_DEGENERACY_TOLERANCE`), and `Mapping[str | float]` in
  the methods of `force_constant` instead of `Mapping[str, float]`.
- Some parameters show their default several times (`selection: str | None = None = None`
  in `density` and `current_density`), and the quotes of default values are converted to
  typographic ones.
- The attribute `STANDARD_ATOMIC_WEIGHTS` is mentioned in many places but not a link.
- A type like `list[int | Class]` with a link to the class is split inside the bracket.
