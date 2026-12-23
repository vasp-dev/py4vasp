# Several py4vasp graphs in the panels of one matplotlib figure

The standard band structure next to its density of states cannot be drawn: `+` refuses
graphs with different y labels and `to_matplotlib` always creates its own figure. An
optional `axes` argument (draw into the given matplotlib axes) would let users arrange
py4vasp graphs in their own subplots; the legend would then belong to those axes.
