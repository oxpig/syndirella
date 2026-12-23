================
Syndirella-2 🪄
================

Syndirella-2 uses active learning to sample reactant space to find top-scoring products. Rather than keeping
elaborations within an atom-count window of the scaffold (like in the original version of Syndirella) it places a warmup
set and uses Thompson sampling to learn and repeatedly sample which reactants give well-scoring products.

Manuscript: ``[manuscript URL]``. Data and analysis code: `10.5281/zenodo.25537497 <https://doi.org/10.5281/zenodo.25537497>`_. This page
describes ``syndirella==6.0.0`` (tag ``v6.0.0``).

Running it
==========

.. code-block:: bash

    syndirella run --input input.csv --output out/ --templates templates/ \
      --hits_path fragments.sdf --sampling surrogate-al --budget 0.05

This is the same command as the basic usage in the :doc:`User Guide <user_guide_w_aizynth>` plus two flags.

**Flags:**

    ``--sampling {surrogate-al,ts}``:
        ``surrogate-al`` uses a surrogate model to predict scores of reactants for Thompson sampling, and is the
        manuscript's recommendation. ``ts`` does not use a surrogate model.

    ``--budget``:
        How many products to score **after warmup**. A value of 1 or less is read as a fraction of the reactive
        product space, after unreactive reagents are dropped (``0.05`` = 5%); anything larger is an absolute count
        (``5000`` = 5000 products).

    ``--warmup_rounds``:
        Rounds of warmup before sampling begins (default 3). Each round costs about ``max(n_r1, n_r2)`` placements.

**Output:**
    Written under the scaffold's own directory, ``[output_dir]/[scaffold_inchikey]/``, so several scaffolds in one run
    do not collide. With ``--sampling surrogate-al``, in ``surrogate_al/`` there:

    - ``surrogate_al_results.csv``: one row per scored product, with its score and the ``phase`` it came from
      (``warmup`` or acquisition).
    - ``surrogate_al_config.json``: the config the run generated for itself, which doubles as a record of it.
    - ``reactant_lists.json``: the queried reactants, needed if you later want to run from a config file.

    With ``--sampling ts``, ``ts_results.csv`` is written to that scaffold directory directly, with an ``is_warmup``
    column in place of ``phase``.

.. attention::

    * **Warmup is charged on top of** ``--budget``, **not taken out of it**, which follows the
      `reference Thompson sampling implementation <https://github.com/PatWalters/TS>`_. On a lopsided reactant space
      warmup can cost more than the budget itself. Every run logs the expected total before it starts, and warns if
      warmup is the larger half. Lower ``--warmup_rounds`` to 1 for a quick check.
    * ``--budget`` counts products **actually scored**. A reactant pair that forms no product under the reaction SMARTS,
      or fails to place, does not spend budget. A run may therefore attempt more pairs than the budget, and gives up
      after a fixed multiple of it.
    * This functionality is only provided for single step routes. ``--atom_diff_min`` and ``--atom_diff_max`` are
      **ignored** when ``--sampling`` is used, because a sampler explores the whole reactant space.

Example inputs are in `examples/run_syndirella_example/ <https://github.com/oxpig/syndirella/tree/main/examples/run_syndirella_example>`_ and work unchanged
with the two flags above -- see :doc:`Running an example <running_an_example>`. Config presets for everything else
are in `examples/sampling/ <https://github.com/oxpig/syndirella/tree/main/examples/sampling>`_.

Methods in the comparison
=========================

``run-surrogate-al``, ``independent`` mode
    The recommended method, and what ``--sampling surrogate-al`` runs. A feed-forward network with mean-variance
    estimation predicts a score per reactant pair; Thompson sampling over its posterior picks the next batch.
    Preset example: `surrogate_al.json <https://github.com/oxpig/syndirella/blob/main/examples/sampling/surrogate_al.json>`_.

``run-surrogate-al``, ``across_series`` or ``multitask`` mode
    The sharing methods — two series trained jointly, pooling reactants by side. Not reachable from the CLI, because it
    needs two series in one run, which the per-scaffold pipeline cannot express. Preset example: `paired_surrogate_al.json
    <https://github.com/oxpig/syndirella/blob/main/examples/sampling/paired_surrogate_al.json>`_.

``run-tabular-ts``
    Thompson sampling with Normal-Normal conjugate updates, after `Klarich et al. <https://doi.org/10.1021/acs.jcim.3c01790>`_. Replays a precomputed scored table and
    performs no placement, so it cannot run on a new target.
    Preset example: `tabular_ts.json <https://github.com/oxpig/syndirella/blob/main/examples/sampling/tabular_ts.json>`_.

``run-size-baseline``
    Syndirella-1 behavior. Sort reactants by heavy-atom count and take the top-left corner of the product matrix.
    Lookup-only, as above.

``report-full-enum-order``
    Reports which placement chunk holds which reactant tile, for the full enumeration used as ground truth.

.. attention::

    ``run-tabular-ts``, ``run-size-baseline`` and the sharing modes score products by looking them up in a precomputed
    table. They reproduce the manuscript; they cannot elaborate a new series. Only ``--sampling`` and
    ``run-surrogate-al`` with ``PlacementEvaluator`` place products as they go.

Scoring
=======

The manuscript's objective is ``fragments_sucos_joint x CNN_VS``: normalized SuCOS against the joint hit molecule, times
GNINA's CNN_VS. GNINA is a separate install; without it Syndirella optimizes SuCOS alone, which works but is **not
comparable to the published numbers**. See :doc:`Scoring with GNINA <scoring_with_gnina>`.
