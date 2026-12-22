# The color scheme "stm" is not monochrome

The docstring of `Contour.color_scheme` says that "monochrome" or "stm" select a single
color gradient suitable for STM images. Only "monochrome" is in
`Contour._get_colormap_themes`; "stm" falls back to the "default" blue-white-red scale,
both in plotly and in matplotlib. Either add "stm" as an alias of "monochrome" or remove
it from the docstring.
