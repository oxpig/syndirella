=========================================
Scoring poses: SuCOS, and GNINA's CNN_VS
=========================================

When you run ``--sampling surrogate-al`` or ``--sampling ts``, every placed pose
is given a score, and that score is what the sampler optimises.

Syndirella picks the scoring function for you:

==================================  ==========================================
GNINA is **not** installed          ``fragments_sucos_joint`` (normalised SuCOS
                                    against the joint hit molecule)
GNINA **is** installed              ``fragments_sucos_joint x CNN_VS`` -- the
                                    objective used in the preprint
==================================  ==========================================

You do not have to configure anything. Syndirella looks for GNINA at startup and
writes the choice to the log. SuCOS is pure RDKit and always available, so a run
without GNINA still works; it simply optimises the fragment-overlap half of the
published objective, and **its scores are not comparable to the published
numbers**.

Do I need GNINA?
================

Only if you want the preprint's score function. SuCOS alone is a reasonable
objective and needs no extra install.

GNINA is a separate install because it is a large binary that wants a GPU. It is
**not** a ``pip`` dependency of Syndirella and there is no ``syndirella[gnina]``
extra.

Requirements
============

GNINA is distributed for **Linux on x86_64 with an NVIDIA GPU** (CUDA 12.0 or
newer). There is no macOS build and no arm64/Apple Silicon build, so on an Apple
Silicon Mac you cannot run it natively -- use a Linux machine or a cluster.

Installing GNINA
================

Pick whichever suits your machine. Upstream recommends the prebuilt binary.

**1. Prebuilt binary (simplest)**

.. code-block:: bash

   wget https://github.com/gnina/gnina/releases/latest/download/gnina.cuda12.8.static -O gnina
   chmod +x gnina
   ./gnina --version

**2. Docker**

.. code-block:: bash

   docker pull gnina/gnina:latest     # linux/amd64 only, and a large image

**3. Singularity / Apptainer (what the preprint used, on an HPC cluster)**

.. code-block:: bash

   singularity build gnina.sif docker://gnina/gnina:latest
   singularity exec --nv gnina.sif gnina --version

With Singularity, run Syndirella *inside* the container, or point
``GNINA_PATH`` at a small wrapper script that calls ``singularity exec``.

**4. From source** -- see https://github.com/gnina/gnina. Requires ``nvcc`` and
CUDA >= 12.0, and is only documented for Ubuntu 22.04 and WSL2.

Telling Syndirella where it is
==============================

Either put it on your ``PATH``:

.. code-block:: bash

   export PATH="/path/to/gnina/dir:$PATH"

or name the executable directly:

.. code-block:: bash

   export GNINA_PATH=/path/to/gnina

An explicit ``GNINA_PATH`` wins over ``PATH``.

Checking it worked
==================

Run your pipeline as usual and read the first few lines of the log.

With GNINA found:

.. code-block:: text

   INFO  SucosCnnVsEvaluator will rescore poses with GNINA at /path/to/gnina
         (--cnn fast), scoring SuCOS x CNN_VS -- the preprint's objective.

Without it, you get a warning block instead, naming the objective actually being
optimised. If you expected GNINA and see that warning, your ``PATH`` or
``GNINA_PATH`` is not reaching Syndirella's process.

To check the binary alone, without running a pipeline:

.. code-block:: bash

   python -c "from syndirella.sampling_methods import gnina; print(gnina.find_gnina())"

How the score is computed
=========================

Poses are rescored one batch at a time, in a single GNINA call per batch, with
the same flags used for the preprint:

.. code-block:: text

   gnina -r <template.pdb> -l <batch.sdf> -o <rescored.sdf> \
         --score_only --cnn fast --cnn_scoring rescore --seed 42

GNINA writes ``CNN_VS = CNNaffinity x CNNscore`` into the output SDF, and
Syndirella multiplies it by that pose's SuCOS. Poses GNINA cannot score are
recorded as ``NaN`` rather than zero, so a failed rescore is never mistaken for a
bad pose.

.. note::

   Installing GNINA changes the **scale** of the objective, not just its
   accuracy. SuCOS alone lies in ``[0, 1]``; ``CNNaffinity`` is in pK units, so
   ``CNN_VS`` is unbounded above -- in the preprint's own data it runs from
   0.006 to 4.5, with 13% of poses above 1. Scores from a run with GNINA are
   therefore not on the same scale as scores from a run without it, and the two
   should not be pooled or compared.
