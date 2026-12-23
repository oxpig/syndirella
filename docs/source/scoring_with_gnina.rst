=========================================
Scoring poses: SuCOS, and GNINA's CNN_VS
=========================================

When you run ``--sampling surrogate-al`` or ``--sampling ts``, every placed pose
is given a score, and that score is what the sampler optimizes.

Syndirella picks the scoring function for you:

==================================  ==========================================
GNINA is **not** installed          ``fragments_sucos_joint`` (normalized SuCOS
                                    against the joint hit molecule)
GNINA **is** installed              ``fragments_sucos_joint x CNN_VS`` -- the
                                    objective used in the manuscript
==================================  ==========================================

You do not have to configure anything. Syndirella looks for GNINA at startup and
writes the choice to the log. SuCOS is pure RDKit and always available, so a run
without GNINA still works; it simply optimizes the fragment-overlap half of the
published objective, and **its scores are not comparable to the published
numbers**.

Do I need GNINA?
================

Only if you want the manuscript's score function. SuCOS alone is a reasonable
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
manuscript's numbers used ``fast``.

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

Use ``latest`` or an explicit ``v1.3.x`` tag.

**3. Singularity / Apptainer (what the manuscript used, on an HPC cluster)**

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

Checking it worked
==================

Run your pipeline as usual and read the first few lines of the log.

With GNINA found:

.. code-block:: text

   INFO  SucosCnnVsEvaluator will rescore poses with GNINA at /path/to/gnina
         (--cnn fast), scoring SuCOS x CNN_VS -- the manuscript's objective.

Without it, you get a warning block instead, naming the objective actually being
optimized. If you expected GNINA and see that warning, your ``PATH`` or
``GNINA_PATH`` is not reaching Syndirella's process.

To check the binary alone, without running a pipeline:

.. code-block:: bash

   python -c "from syndirella.sampling_methods import gnina; print(gnina.find_gnina())"

How the score is computed
=========================

Poses are rescored one batch at a time, in a single GNINA call per batch.

.. code-block:: text

   gnina -r <template.pdb> -l <batch.sdf> -o <rescored.sdf> \
         --score_only --cnn fast --cnn_scoring rescore --seed 42

GNINA writes ``CNN_VS = CNNaffinity x CNNscore`` into the output SDF, and
Syndirella multiplies it by that pose's SuCOS. Poses GNINA cannot score are
recorded as ``NaN`` rather than zero, so a failed rescore is never mistaken for a
bad pose.
