corrcal
=======
.. image:: https://github.com/r-pascua/ corrcal/workflows/Tests/badge.svg
    :target: https://github.com/r-pascua/ corrcal
.. image:: https://badge.fury.io/py/corrcal.svg
    :target: https://badge.fury.io/py/corrcal
.. image:: https://codecov.io/gh/r-pascua corrcal/branch/main/graph/badge.svg
    :target: https://codecov.io/gh/r-pascua/ corrcal
.. image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
    :target: https://github.com/astral-sh/ruff


The ``corrcal`` package provides low-level interfaces necessary for implementing
**Corr**\ elation **Cal**\ ibration. CorrCal is a *covariance* optimization scheme
for radio interferometric arrays that simulatneously leverages the strengths of
sky-based and redundant calibration while being fairly insensitive to errors in
the model visibility-visibility covariance. Although CorrCal relies on optimally
matching the model covariance to the data covariance, it scales linearly with the
number of baselines used for calibration due to the sparsity of the model covariance.

The routines provided in this package are described in detail in 
`Pascua, Sievers, & Liu (2026) <https://arxiv.org/abs/2602.06109>`__, which also
details several validation tests carried out to assess the performance of CorrCal.

Installation
------------

The recommended way of installing ``corrcal`` is with ``uv`` via

.. code-block:: bash

    uv add corrcal

Alternatively, you may use the pip-style interface,

.. code-block:: bash
    
    uv pip install corrcal

``corrcal`` also provides some functions for building the model covariance,
which require extra dependencies that may be installed alongside ``corrcal``

.. code-block:: bash

    uv add corrcal --extra modeling

For Developers
^^^^^^^^^^^^^^

When contributing to the development of ``corrcal``, please consider using
``uv`` and setting up your environment via

.. code-block:: bash

    git clone https://github.com/r-pascua/corrcal.git
    cd corrcal
    uv sync --all-extras

Read the Docs
-------------

https://corrcal.readthedocs.io/en/latest/
