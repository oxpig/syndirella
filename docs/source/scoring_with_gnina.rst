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

**GNINA 1.3 or newer.** Syndirella asks for ``--cnn fast``, a knowledge-distilled
model introduced in GNINA 1.3 for high-throughput screening. Older builds do not
have it: GNINA 1.1 answers ``Usage error: Invalid model name: fast`` and writes
an empty output file. Syndirella raises on that rather than returning no scores,
because otherwise every pose would score ``NaN`` and the run would still exit 0.
If you are stuck on an older build, pass a model it does have --
``crossdock_default2018`` is present in every 1.x release -- but note that the
preprint's numbers used ``fast``.

GNINA is distributed for **Linux on x86_64**. There is no macOS build and no
arm64/Apple Silicon build.

An NVIDIA GPU is strongly recommended but is **not required to score**: GNINA
takes a ``--no_gpu`` flag and warns ``No GPU detected. CNN scoring will be slow``
before carrying on. Scoring a few poses on CPU is therefore possible on any
x86_64 Linux machine, which is enough to check your installation works. It is far
too slow for a screen.

On an Apple Silicon Mac you cannot run GNINA natively. An emulated ``linux/amd64``
container works for a smoke test -- Colima with Apple's virtualisation framework
and Rosetta (``colima start --vm-type vz --vz-rosetta``) runs the official image
and produces correct ``CNN_VS`` values -- but it is far slower than native and is
not a way to score a real screen.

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

Use ``latest`` or an explicit ``v1.3.x`` tag. Do **not** use ``v1.1``, ``v1.0``
or ``1.0.3``: those predate the ``fast`` model and will fail as described above.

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

What has been tested
====================

So the claims above can be taken at face value, here is exactly what was
verified and what was not.

Verified, against the real GNINA binary (``gnina v1.1``, ``master:33846ee``,
in an emulated ``linux/amd64`` container on an Apple Silicon Mac):

* GNINA runs and scores real Fragmenstein-placed poses with ``--score_only``.
* The output SDF carries ``CNN_VS``, and it is the product of the other two
  fields: ``0.6342216730 x 6.0373134613 = 3.8289949894``.
* Syndirella's own wrapper finds the binary through ``GNINA_PATH``, runs it,
  and maps every score back to the right pose -- 4 of 4 real poses scored, with
  values identical to those GNINA printed when run by hand.
* ``--cnn fast`` is rejected by GNINA 1.1, and Syndirella raises rather than
  silently returning no scores.
* CPU-only scoring works: ``--no_gpu`` warns and proceeds.

Not verified:

* The GPU path, and anything about speed on real hardware.
* The prebuilt ``gnina.cuda12.8.static`` binary (the URL returns HTTP 200 and
  ``--version`` is a real flag, but it was never executed).
* GNINA 1.3 specifically. The version requirement above is derived from the 1.3
  release notes and paper, and from 1.1 rejecting the flag -- not from a
  successful 1.3 run.
* The Singularity route. The preprint's own job scripts point at a local
  ``gnina_singularity.sif`` whose version was never recorded, so the exact
  build behind the published numbers is not known. It must have been 1.3 or
  newer, since those runs used ``--cnn fast``.
