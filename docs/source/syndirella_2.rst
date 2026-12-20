=============
Syndirella-2
=============

Syndirella-2 samples reactant space instead of enumerating and placing all of it. Rather than keeping elaborations within
an atom-count window of the scaffold, it places a warmup set, learns which reactants give well-scoring poses, and spends
the remaining budget on those.

Preprint: ``[preprint URL]``. Data and analysis code: ``[Zenodo concept DOI]``. The results below were produced with
``syndirella==6.0.0`` (tag ``v6.0.0``).

Headline result
===============

Over 24 elaboration series (111 canonical reactant pairs) against EV-A71 2A protease, recovery of each series' top-500
products at a 5% budget:

=====================================  ==============
Independent surrogate active learning  **59.5%**
Tabular Thompson sampling              52.9%
Syndirella-1 size threshold            3.2%
=====================================  ==============

The full enumeration took 8.9 days of placement; sampling reached 59.5% recovery in 19.5 hours.

Sharing information between two series (pooled or multi-task) was a **null result**: 103 of the 111 pairs were
indistinguishable from training each series independently. Independent training is therefore the recommendation.

Running it
==========

For a new target, one command and no config file — see
the :doc:`User Guide <user_guide_w_aizynth>`, "Usage Option: Sample Reactant Space Instead of Enumerating It":

.. code-block:: bash

    syndirella run --input input.csv --output out/ --templates templates/ \
      --hits_path fragments.sdf --sampling surrogate-al --budget 0.05

Config presets for everything else are in ``examples/sampling/``, with a README naming every field.

Methods in the comparison
=========================

``run-surrogate-al``, ``independent`` mode
    The recommended method, and what ``--sampling surrogate-al`` runs. A feed-forward network with mean-variance
    estimation predicts a score per reactant pair; Thompson sampling over its posterior picks the next batch.
    Preset: ``examples/sampling/surrogate_al.json``.

``run-surrogate-al``, ``across_series`` or ``multitask`` mode
    The sharing methods — two series trained jointly, pooling reactants by side. This is the null result above, and the
    reason the recommendation is independent training. Not reachable from the CLI: it needs two series in one run, which
    the per-scaffold pipeline cannot express. Preset: ``examples/sampling/paired_surrogate_al.json``.

``run-tabular-ts``
    Thompson sampling with Normal-Normal conjugate updates, after Klarich et al. Replays a precomputed scored table and
    performs no placement, so it cannot run on a new target. This produced the 52.9% above.
    Preset: ``examples/sampling/tabular_ts.json``.

``run-size-baseline``
    Syndirella-1 behaviour: sort reactants by heavy-atom count and take the top-left corner of the product matrix.
    The 3.2% arm. Lookup-only, as above.

``report-full-enum-order``
    Reports which placement chunk holds which reactant tile, for the full enumeration used as ground truth.

.. attention::

    ``run-tabular-ts``, ``run-size-baseline`` and the sharing modes score products by looking them up in a precomputed
    table. They reproduce the preprint; they cannot elaborate a new series. Only ``--sampling`` and
    ``run-surrogate-al`` with ``PlacementEvaluator`` place products as they go.

Budget
======

``--budget`` is the number of products scored **after** warmup. Warmup is charged on top of it, not deducted from it,
which follows the reference Thompson sampling implementation. Each warmup round costs about ``max(n_r1, n_r2)``
placements, so on a lopsided reactant space warmup can cost more than the budget; every run logs the expected total
before it starts.

Scoring
=======

The preprint's objective is ``fragments_sucos_joint x CNN_VS``: normalised SuCOS against the joint hit molecule, times
GNINA's CNN_VS. GNINA is a separate install; without it Syndirella optimises SuCOS alone, which works but is **not
comparable to the published numbers**. See :doc:`Scoring with GNINA <scoring_with_gnina>`.

Scaffolds and structures
========================

The 24 series and their inspiration fragments are listed on the
:doc:`Preprint scaffolds <preprint_scaffolds>` page. Structures are in Fragalysis under target ``A71EV2A``.

A note on config key names
==========================

The surrogate's cooling parameters are spelled ``rws_gamma_0``, ``rws_gamma_min`` and ``rws_gamma_decay``. The prefix is
historical — it comes from a roulette-wheel sampler that has since been removed — but the archived configs use these
names, so they were kept. They are not dead keys and should not be renamed.
