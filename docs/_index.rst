py4vasp
=======

*py4vasp* is a Python interface to extract data from VASP calculations. It is
intended mainly to get a quick look at the data and provide the functionality to
export it into common formats that can be used by other more sophisticated
postprocessing tools. The second domain of application is for people that want to
write Python scripts based on the data calculated by VASP. This tool interfaces
directly with the new HDF5 file format and thereby avoids parsing issues
associated with the XML or OUTCAR files.

For these two groups of users, we provide a different level of access. The
simple routines used in the tutorials will read the data from the file directly
and then generate the requested plot. For script developers, we provide interfaces
to convert the data to Python dictionaries for further processing. If I/O access
limits the performance, you can lazily load the data only when needed.

Installation
------------
.. _PyPI: https://pypi.org/project/py4vasp

While this is not required to be able to run *py4vasp*, you may want to consider
creating a separate :ref:`environment <environment>` for installation to avoid
interference with other installed packages. *py4vasp* requires Python 3.11 or newer.
You can then install *py4vasp* from PyPI_ using the pip package installer

.. code-block:: bash

  pip install py4vasp

This will automatically download *py4vasp* and its required dependencies.

pip installs the latest final release and skips pre-releases such as a beta. To try
a pre-release, ask for it explicitly, either for the newest one or for a particular
version

.. code-block:: bash

  pip install --pre py4vasp
  pip install py4vasp==1.0.0b2

The same applies to *py4vasp-core*.

To check which version is installed, run ``py4vasp --version`` or, if you installed only
the core package, print ``py4vasp.__version__`` in Python.

This installs two distributions: *py4vasp-core*, which contains the code, and
*py4vasp*, which contains nothing but the list of dependencies that makes the
installation complete. To remove *py4vasp* again, uninstall both

.. code-block:: bash

  pip uninstall py4vasp py4vasp-core

For a minimalistic setup where you use py4vasp as a library, you can install the
core package on its own

.. code-block:: bash

  pip install py4vasp-core

The core package contains the same source code as the main package and does not
impact the usage. However, it does not install any of the dependencies of *py4vasp*
except for *numpy* and *h5py*. Hence, this core package is most suitable for
script developers that do not need all the visualization features of *py4vasp*.

You are not limited to those two options. *py4vasp* activates a feature as soon as
the package it relies on can be imported, so you can install the core package and
add just the dependencies you need afterwards -- either by hand or by asking for the
matching extra

.. code-block:: bash

  pip install py4vasp-core[plot]

.. list-table:: Extras of *py4vasp-core*
   :header-rows: 1

   * - extra
     - installs
     - enables
   * - ``plot``
     - pandas, plotly, kaleido, matplotlib
     - ``plot``, ``to_plotly``, ``to_matplotlib``, ``to_image``, ``to_frame``, ``to_csv``
   * - ``structure``
     - ase, seekpath, spglib
     - ``to_ase``, ``to_POSCAR``, ``generate_kpath``, ``generate_kmesh``, symmetry
       and space-group analysis
   * - ``view``
     - nglview, ase
     - visualizing structures, densities, and arrows in a notebook
   * - ``interactive``
     - ipython
     - condensed error messages and rich output in a notebook
   * - ``numeric``
     - scipy
     - neighbor lists, interpolation, and the optics color pipeline
   * - ``cli``
     - click
     - the ``python -m py4vasp`` command line interface
   * - ``mdtraj``
     - mdtraj
     - ``to_mdtraj``
   * - ``all``
     - everything above except ``mdtraj``
     - the same features as *py4vasp* itself

Note that a plain ``pip install py4vasp-core`` does not provide the ``py4vasp``
command; use ``python -m py4vasp`` after installing the ``cli`` extra, or install
the full *py4vasp* distribution.

Alternatively, you can obtain the code from GitHub and install it. This will give you
the most recent version with all bugfixes. However, some features may only work once
the next VASP version is released.

.. code-block:: bash

  git clone https://github.com/vasp-dev/py4vasp.git
  cd py4vasp
  pip install .[all]

The repository root holds *py4vasp-core*, so ``pip install .`` on its own gives you the
minimal installation; the ``[all]`` extra adds the remaining dependencies and is
equivalent to installing *py4vasp*. The ``py4vasp`` command is declared by the *py4vasp*
distribution, which is not what you build here, so use ``python -m py4vasp`` instead.

If these commands succeed, you should be able to use *py4vasp*. You can make a quick
test of your installation running the following command

.. code-block:: bash

  python -c "import py4vasp; print(py4vasp.__version__)"

This should print the version of *py4vasp* that you installed.

If you bundle *py4vasp* into a standalone executable with PyInstaller, add the modules
of the quantities to the hidden imports of your spec file. *py4vasp* imports them only
when you first access a quantity, so PyInstaller cannot find them on its own.

.. code-block:: python

  from PyInstaller.utils.hooks import collect_submodules

  hiddenimports = collect_submodules("py4vasp._calculation")

.. important::
  *py4vasp* extracts all information from the HDF5 output so you need to make
  sure to compile VASP adding ``-DVASP_HDF5`` to the ``CPP_OPTIONS`` in the
  *makefile.include*. You will also need to add the HDF5 library to the include
  (``INCS``) and linking (``LLIBS``) instructions. *py4vasp* also requires a
  VASP version > 6.2 and because py4vasp is developed alongside VASP, we
  recommend that you use versions of these two codes released about at the same
  time for maximum compatibility.

Quick start
-----------

.. _Jupyter: https://jupyter.org/

.. rubric:: Trying py4vasp without a VASP calculation

If you do not have a VASP calculation at hand, *py4vasp* generates example data for you,
so that everything below has something to run on

>>> from py4vasp import demo
>>> calculation = demo.calculation()
>>> print("The files are in", calculation.path())

This writes a small, deterministic calculation into a new temporary directory and returns
a calculation that reads it. Like a VASP run, the directory contains the HDF5 files
*vaspout.h5* and *vaspwave.h5*, but none of the text files such as INCAR or POSCAR. The
numbers are made up to be consistent with each other, not the result of a real VASP
calculation. In particular, most densities and potentials are random numbers. The default data describes an insulator relaxing onto its equilibrium
structure. Pass a selection for a different kind of material --
``"collinear"`` and ``"noncollinear"`` for a magnet, ``"metal"`` for a system with
states at the Fermi energy, ``"surface"`` for a slab, ``"spin_texture"``, or
``"perovskite"``

>>> metal = demo.calculation(selection="metal")

The temporary directory is removed once neither the calculation nor any quantity taken
from it, e.g. ``calculation.dos``, is in use anymore. If you want to keep the files,
pass a directory that does not exist yet

>>> calculation = demo.calculation("example")

A selection is then written into a subdirectory named after it, so
``demo.calculation("example", "metal")`` is reopened with
``Calculation.from_path("example/metal")``.

To see which quantities a calculation actually contains, ask it

>>> calculation.selections(only_available=True)

The examples in the documentation of the individual quantities build their data with
``demo.calculation()``, so each of them can be copied and run as it stands. The exception
are the electron-phonon quantities, which the example data does not contain; run these
examples in the directory of your own calculation.

The user interface of *py4vasp* is optimized for usage inside a Jupyter_ environment
(Jupyter notebook or Jupyter lab), though it can be used in regular Python scripts
as well. To give you an illustrative example of what *py4vasp* can do, we assume
that you created a Jupyter notebook inside the directory of your VASP calculation.
In the VASP calculation, you computed the density of states (DOS) with orbital
projections (:tag:`LORBIT` = 11). You may now want to read the data from your
VASP calculation to post-process it further with a script. This can be achieved with

>>> import py4vasp
>>> dos = py4vasp.calculation.dos.read()

Under the hood, this will access the *vaspout.h5* file, because *py4vasp* knows where
the output is stored after you ran VASP. It will read the relevant tags from
the file and store them all in a Python dictionary. If you want to access particular
orbital projections, let's say the *p* orbitals, you can pass a ``selection = "p"`` as
an argument to the routine. More generally, you can check how to use a function with

>>> help(py4vasp.calculation.dos.read)

The most common use case for the DOS data may be to prepare a plot to get some
insight into the system of interest. Because of this, we provide an easy wrapper
for this particular functionality

>>> py4vasp.calculation.dos.plot()

This will return an interactive figure that you can use to investigate the DOS.
The *plot* command takes the same arguments as the read command. Note that this
requires a browser to work; if you execute this from within a interactive
environment, it may open a browser for you or you can enforce it by appending
`.show()`

>>> py4vasp.calculation.dos.plot().show()

The interface for the other quantities is very similar. Every quantity provides
a *read* function to get the raw data into Python and where it makes sense a
*plot* function visualizes the data. However, note that in particular, all data
visualized inside the structure require a Jupyter notebook to work.
All other plots can be saved as images with `to_image`, converted to csv files with
`to_csv`, or to pandas dataframes with `to_frame` for further refinement. The same
methods exist on the graph that *plot* returns, so a figure that combines several
calculations with ``+`` is saved in the same way. For two calculations ``coarse``
and ``dense`` created with ``Calculation.from_path`` (see below)

>>> graph = coarse.dos.plot().label("coarse") + dense.dos.plot().label("dense")
>>> graph.to_image("comparison.png")

`to_image` draws the image with plotly, whose image export needs a web browser such
as Chrome. On a machine without one, e.g. a compute node of a cluster, `to_image`
warns once and draws this and every later image of the Python session with matplotlib
instead. The image looks like the plotly one, but not exactly. Pass
``backend="matplotlib"`` to skip trying plotly, e.g. in a job script, or
``backend="plotly"`` to get an error instead of the fallback

>>> graph.to_image("comparison.png", backend="matplotlib")

If neither plotly nor matplotlib can draw the image, the error lists what to install.
To refine the figure before saving it, draw the graph with matplotlib and use the
usual matplotlib methods

>>> figure = graph.to_matplotlib()
>>> figure.axes[0].set_xlim(-5, 5)
>>> figure.savefig("comparison.png")

Save the figure with its own `savefig` method; ``plt.savefig`` does not know about it
and writes an empty image. `to_matplotlib` exists for every quantity that has a *plot*
function, e.g. ``calc.dos.to_matplotlib()``. It also converts the graphs of contour and
quiver plots. The first axes of such a figure is the plot, the following ones are the
colorbars. Settings of the contour itself, e.g. its color limits, belong to the series
of the graph and are set before converting it

>>> graph = calc.density.to_contour(c=0.5)
>>> graph.series[0].color_limits = (-10, 10)
>>> graph.to_matplotlib().savefig("density.png")

`to_frame` and `to_csv` export the data behind such a plot with one row for every grid
point: its position in the plane and the value there, or the two components of the
arrow for a quiver plot. These are methods of the graph, i.e., of what `to_contour` and
`to_quiver` return

>>> graph.to_csv("density.csv")

If your calculation is not in the root directory, you can create your own
instance

>>> from py4vasp import Calculation
>>> calc = Calculation.from_path("/path/to/your/VASP/calculation")

If you have many calculations, e.g. to converge the energy cutoff, you can collect their
output in a single HDF5 file and access each of them with :class:`py4vasp.Batch`

>>> from py4vasp import Batch
>>> batch = Batch.from_file("/path/to/your/collected/calculations.h5")
>>> calc = batch["name_of_calculation"]
>>> energies = batch.energy.read(skip_unavailable=True)  # of all finished calculations

If the calculations are in separate directories, use
``Batch.from_many_paths(scan="/path/to/encut_*")`` instead.

The attributes of the calculation correspond to different physical quantities that
you could have calculated with VASP. If you have an interactive session you can type
``calc.`` and then hit :kbd:`Tab` to get a list of all possible quantities. However
only the ones that you computed with VASP will give you any meaningful
result.

That list is alphabetical, which only helps once you know what a quantity is called.
If you instead arrived with a question -- how far apart are these atoms, how do I
average a tensor over its directions, how do I put several calculations in one figure,
how do I watch a phonon mode move -- the *Common tasks* section of :data:`py4vasp.calculation`
answers each one with the call that does it.

Not everything you may want is a quantity VASP wrote down. If you have a set of peaks --
phonon modes and their infrared or Raman activity, optical transitions and their
strength, eigenvalues and their weight -- and you want the spectrum an experiment would
measure, :py:mod:`py4vasp.broadening` gives every peak a width and adds them up.

.. _tutorials: https://www.vasp.at/tutorials/latest

If you want to experience more features of *py4vasp*, we highly recommend taking
a look at the tutorials_ for VASP. Many of them use *py4vasp* to plot or analyze
the data produced by VASP, so this may give you an excellent starting point to learn
how you can apply *py4vasp* in your research.

.. rubric:: Optional dependencies

You can install mdtraj if you want to analyze molecular dynamics trajectories
beyond the pair correlation function. We recommend using conda for the installation
which we found to be more robust than pip. It is the one dependency that a complete
``pip install py4vasp`` does not pull in.

If *py4vasp* tells you that a feature relies on a package you do not have, installing
that package is all that is needed -- there is nothing to reconfigure and no need to
reinstall *py4vasp*.

.. rubric:: Getting help

If you found a bug, please open an issue at
`github.com/vasp-dev/py4vasp/issues <https://github.com/vasp-dev/py4vasp/issues>`_
describing what you did, what you expected, and what happened instead -- a minimal
example that reproduces the problem is the most helpful thing you can include. For
general usage questions, use the "Using VASP" category of the
`VASP forum <https://www.vasp.at/forum/>`_; for anything specific to the Python
interface itself, a GitHub issue works too.

.. toctree::
   :hidden:
   :glob:

   calculation/*
   plot/*
   broadening/_index
   exception/_index
   architecture/*

.. currentmodule:: py4vasp

.. autosummary::
  :nosignatures:

   calculation
   Calculation
   Batch
   plot
   broadening
   exception


----------------------------------------------------------------------------------------

.. _environment:

Virtual environment
-------------------

To create a separate *py4vasp* from the rest of your packages you
can create an environment with venv_ or conda_. The advantage of the former is
that it comes with your Python installation, the latter requires the installation
of Miniconda or Anaconda. Nevertheless, it may be a good idea to go with *conda*
in particular on Windows and macOS, because it can help install dependencies
of *py4vasp*. Below you find the instructions on how to create the environment
depending on your environment managing tool and your operating system.

venv (Linux / MacOS)
  .. code-block:: bash

    python3 -m venv py4vasp-env
    source py4vasp-env/bin/activate

venv (Windows)
  .. code-block:: bash

    python3 -m venv py4vasp-env
    py4vasp-env\Scripts\activate.bat

conda (Linux / MacOS / Windows)
  .. code-block:: bash

    conda create --name py4vasp-env python
    conda activate py4vasp-env

.. note::
  You will need to run the activation part of the command again if you open a
  new shell.

.. _venv: https://docs.python.org/3/tutorial/venv.html
.. _conda: https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html

