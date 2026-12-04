Installation
============

OSD Masker requires Python 3.10–3.14. The usage example has been tested on Linux.
A GPU is optional but strongly recommended.

Installing OSD Masker
------------------------

.. tab-set::

   .. tab-item:: pip

      Install OSD Masker from `PyPI <https://pypi.org/project/osd-masker/>`_:

      .. warning::

         The recommended way to install OSD Masker via ``pip`` is to use a virtual environment. To learn
         more, see `creating virtual environments in the Python Packaging User Guide
         <https://packaging.python.org/en/latest/tutorials/installing-packages/#creating-virtual-environments>`_.

      .. code-block:: bash

         $ pip install osd-masker

   .. tab-item:: From source

      .. _from-source:

      Install from source with `Poetry`_ when you are contributing to OSD Masker, need to
      build the documentation locally, or want to run the test suite.

      .. warning::
        Poetry installation is only recommended for advanced OSD Masker users. For most users, pip installation is
        sufficient.

      The following assumes `Poetry`_ is already installed. Otherwise, please refer to Poetry
      `installation`_ and `usage`_ before proceeding.

      .. note::
        OSD Masker requires Poetry 2.2 or higher.

      .. rubric:: About Poetry

      `Poetry`_ acts as a comprehensive tool for dependency management, virtual environment handling,
      and package building. It streamlines development by automating tasks like dependency resolution,
      ensuring consistent environments across different machines, and simplifying the packaging and
      publishing of Python projects. `Poetry`_ also allows developers to install multi-dependency groups
      like OSD Masker's docs, tests, and linting tools.

      **Be sure to note the following warning from Poetry's own documentation**:

      .. warning::
        Poetry should always be installed in a dedicated virtual environment to isolate it from the rest of your system.
        It should in no case be installed in the environment of the project that is to be managed by Poetry. This ensures
        that Poetry's own dependencies will not be accidentally upgraded or uninstalled. In addition, the isolated virtual
        environment in which poetry is installed should not be activated for running poetry commands.

      If unfamiliar with Poetry, take a moment to familiarize yourself using the above links, to ensure the smoothest
      introduction possible.

      .. rubric:: Clone and Install

      .. code-block:: bash

          $ cd /where/things/should/go/
          $ git clone https://github.com/Kitware/osd-masker.git ./
          $ poetry install

      .. rubric:: Installing Developer Dependencies

      The following installs both core and development dependencies as
      specified in the :file:`pyproject.toml` file, with versions specified
      (including for transitive dependencies) in the :file:`poetry.lock` file:

      .. code-block:: bash

          $ poetry sync --with linting,tests,docs

      .. note::
        Developers should also ensure their environment has Git LFS installed
        before their first commit. See the `Git LFS documentation <https://git-lfs.com/>`_
        for more details.

      .. rubric:: Building the Documentation

      The documentation for OSD Masker is maintained as a collection of
      `reStructuredText`_ documents in the :file:`docs/` folder of the project.
      The :program:`Sphinx` documentation tool can process this documentation
      into a variety of formats, the most common of which is HTML.

      Within the :file:`docs/` directory is a Unix :file:`Makefile` (for Windows
      systems, a :file:`make.bat` file with similar capabilities exists).
      This :file:`Makefile` takes care of the work required to run :program:`Sphinx`
      to convert the raw documentation to an attractive output format.
      For example, calling the command below will generate
      HTML format documentation rooted at :file:`docs/_build/html/index.html`.

      .. code-block:: bash

          $ cd docs
          $ poetry run make html

      Calling the command ``make help`` here will show the other documentation
      formats that may be available (although be aware that some of them require
      additional dependencies such as :program:`TeX` or :program:`LaTeX`).

See :doc:`usage` for an example.

.. _Poetry: https://python-poetry.org
.. _installation: https://python-poetry.org/docs/#installation
.. _usage: https://python-poetry.org/docs/basic-usage/
.. _reStructuredText: https://docutils.sourceforge.io/rst.html
