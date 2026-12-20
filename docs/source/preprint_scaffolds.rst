Scaffolds explored in the preprint
==================================

The Syndirella-2 preprint reports results over **24 elaboration series** against
the Enterovirus A71 2A protease (EV-A71 2A). Each series is one scaffold with a
single-step synthetic route; the method elaborates the two reactants of that
route and scores the resulting products.

This page lists all 24, so the scaffolds and the structures behind them can be
found without the underlying data. The full table, with the per-series analogue
and product counts and the full fragment observation names, is in
``data/preprint_scaffolds.csv`` in this repository.

What is here and what is not
----------------------------

The scaffolds, their reactions, their inspiration fragments and their per-series
counts are small enough to publish here. The elaborated reactant libraries and
the scored product tables are not: they run to millions of rows per series
(14,739,558 products scored across the 24), so they live in the Zenodo deposit.

The synthetic routes are **not** included, and nor are the reactant SMILES. For
14 of the 24 series the route was found by retrosynthesis rather than specified,
and the reactants were not recorded in a form that survives; they were
recoverable for 17 of 24 at best. Publishing a column that is blank for the rest
would leave a reader unable to tell "this series has no reactant" from "nobody
wrote it down", so the reaction name is given and the reactants are not.

Structures
----------

Every series was placed against fragment structures from the crystallographic
fragment screen of EV-A71 2A, downloaded from Fragalysis:

  https://fragalysis.diamond.ac.uk/viewer/react/preview/target/A71EV2A

That target is listed as **A71EV2A** ("EV-A71 2A protease"). Downloading it
gives the aligned fragment structures and the apo templates. The
``fragment_1`` and ``fragment_2`` columns below name the crystals by their
Fragalysis short code; ``data/preprint_scaffolds.csv`` additionally carries the
full observation names, which include the canonical-site alignment suffix.

All 24 series used the same apo template, ``A0310a_apo-desolv``.

Thirteen crystal structures appear across the 24 series: x0310, x0365, x0515,
x0528, x0556, x0566, x0719, x0732, x0884, x0926, x1346, x1775 and x1776.

.. note::

   Fifteen series were placed against two inspiration fragments and nine
   against one. The per-series input CSVs from the original runs have a
   ``hit1`` column holding the scaffold's own placed pose rather than a
   fragment, so that column is not the fragment list; the fragments given here
   come from the run manifest.

The series
----------

Series are identified by the InChI key of their scaffold, which is what the
results files and the Zenodo deposit use as ``series_id``. Every SMILES below
was checked to regenerate its own key.

.. list-table::
   :header-rows: 1
   :widths: 22 38 16 12 12

   * - Series (InChI key)
     - Scaffold SMILES
     - Reaction
     - Fragments
     - Products scored
   * - ``AJVIKZPIPBHAKY-UHFFFAOYSA-N``
     - ``CCOC(=O)c1cc(NC(=O)CC#N)n(C)n1``
     - Amidation
     - x0556, x0310
     - 951,241
   * - ``AKBIFIUVGFTRED-UHFFFAOYSA-N``
     - ``CSc1cccc(CNc2ccc(N3CCNC(=O)C3)cn2)c1``
     - Reductive amination
     - x0365, x0528
     - 942,249
   * - ``AOLHRJZGGWAHNY-UHFFFAOYSA-N``
     - ``Cc1ccc(CNc2ccc(N3CCNC(=O)C3)cn2)cc1C``
     - Reductive amination
     - x0365, x0528
     - 986,867
   * - ``DTXWADQFBJPDFQ-UHFFFAOYSA-N``
     - ``CC(=O)NC1=CC(CC(=O)N[C@@H](CNC(=O)CCl)C2=CC=CN=C2)=CN=N1``
     - Amidation
     - x1346
     - 44,191
   * - ``FLWASAJBVPBCFC-UHFFFAOYSA-N``
     - ``CC(C)(C)C(=O)Nc1ccc(C(=O)NC2(C(F)F)CCC2)cn1``
     - Amidation
     - x0556, x0310
     - 819,732
   * - ``FNVXGPBMKFGEAW-UHFFFAOYSA-N``
     - ``CN1C=C([C@H](O)C(=O)NC2=CC=CC(NC(=O)CC#N)=C2)C=N1``
     - Amidation
     - x0732, x0310
     - 386,283
   * - ``HEFIARXTVOECPK-UHFFFAOYSA-N``
     - ``CC(=O)NC1=CN=C(NC(C)=O)C(CC(=O)N[C@@H](CNC(=O)CN)C2=CC=C3C=CC=CC3=C2)=C1``
     - Amidation
     - x1346
     - 29,510
   * - ``HOWRLYKLFLMWBY-UHFFFAOYSA-N``
     - ``O=C1NCCC1C(=O)N1CCCC(NCc2ccccc2)C1``
     - Amidation
     - x0365, x0528
     - 967,275
   * - ``JRHHJNMASOIRDS-UHFFFAOYSA-N``
     - ``[H]C(=O)C1=C([H])C([H])=C(OC([H])([H])C([H])([H])[H])C([H])=C1[H]``
     - Williamson ether synthesis
     - x1775
     - 849,428
   * - ``KKHICEOOLIHEJQ-UHFFFAOYSA-N``
     - ``[H]C1=C([H])C(F)=C([H])C(C([H])([H])N([H])C2=C([H])C([H])=C(N3C(=O)N([H])C([H])([H])C3([H])[H])C([H])=C2[H])=C1[H]``
     - Buchwald-Hartwig amination
     - x0365, x0528
     - 988,972
   * - ``LOFPJTBPHYUPTQ-UHFFFAOYSA-N``
     - ``[H]C1=NC(N([H])C([H])([H])C2=C([H])C([H])=C([H])C(F)=C2[H])=C([H])C([H])=C1N1C(=O)C([H])([H])C([H])([H])C1([H])[H]``
     - Reductive amination
     - x0365, x0528
     - 835,837
   * - ``MEWGRUZWHVKYDS-UHFFFAOYSA-N``
     - ``CCC1CC(NC(=O)c2ccc(NC(=O)C(C)(C)C)nc2)C1``
     - Amidation
     - x0556, x0310
     - 985,616
   * - ``NKHJVGNWKQVXFO-UHFFFAOYSA-N``
     - ``[H]C1=NC([H])=C(F)C(C(=O)OC([H])([H])[C@]2([H])C(=O)N([H])C([H])([H])C([H])([H])C2([H])[H])=C1[H]``
     - Steglich esterification
     - x0515, x0528
     - 785,145
   * - ``QCDPODCBNROZRQ-UHFFFAOYSA-N``
     - ``CC1(NC(=O)NC2=CC=CC=C2CS(N)(=O)=O)CCC1``
     - Formation of urea from two amines
     - x0884, x0719
     - 987,270
   * - ``SIFNOWIDTARFBR-UHFFFAOYSA-N``
     - ``CC(=O)NC1=CC(CC(=O)N[C@@H](CNC(=O)CCl)C2=CC=C3C=CC=CC3=C2)=CN=N1``
     - Amidation
     - x1346
     - 64,582
   * - ``SKLUWKYNZNXSLX-UHFFFAOYSA-N``
     - ``[H]C(=O)C1=C([H])C([H])=C(N([H])C(=O)C([H])([H])[H])C([H])=C1[H]``
     - Amidation
     - x1776
     - 473,114
   * - ``UMHURAQUKMFEOS-UHFFFAOYSA-N``
     - ``[H]C1=NC([H])=C(OC([H])([H])[H])C([H])=C1C([H])([H])C([H])([H])C(=O)N([H])[C@@]1([H])C(=O)N([H])C([H])([H])C1([H])[H]``
     - Amidation
     - x0515, x0528
     - 989,581
   * - ``VINVRWFILPAKSR-UHFFFAOYSA-N``
     - ``COCC(=O)N1CCC[C@H](C(N)=O)C1``
     - Amidation
     - x0926
     - 221,668
   * - ``VKQJXGLAYUFNNG-UHFFFAOYSA-N``
     - ``[H]C1=C([H])C2=C(S1)N([H])C(C(=O)N([H])[C@]1([H])C([H])([H])[C@]([H])(C(F)(F)F)C1([H])[H])=C2[H]``
     - Amidation
     - x0556, x0566
     - 111,126
   * - ``WECHHDJTILFYQT-UHFFFAOYSA-N``
     - ``[H]C1=C([H])C(N([H])C(=O)C([H])([H])[H])=C([H])C([H])=C1C(=O)C([H])([H])[H]``
     - Amidation
     - x1776
     - 123,825
   * - ``XPPBWHFHQYXQOT-UHFFFAOYSA-N``
     - ``Cc1ccc(C(=O)Nc2ccc(N3CCNC(=O)C3)nc2)cc1C``
     - Buchwald-Hartwig amidation with amide-like nucleophile
     - x0365, x0528
     - 685,315
   * - ``XTQDUNSPBPDCKJ-UHFFFAOYSA-N``
     - ``NCC1=CC=C(C(=O)NC2=CNC3=CC=CC=C32)C=C1``
     - Amidation
     - x0365, x0566
     - 994,629
   * - ``XZJXCESWBMDSBO-UHFFFAOYSA-N``
     - ``[H]C1=C([H])C(C(=O)C([H])([H])C([H])([H])[H])=C([H])C([H])=C1OC([H])([H])C([H])([H])[H]``
     - Williamson ether synthesis
     - x1775
     - 186,717
   * - ``YJFNFQHMQJCPRG-UHFFFAOYSA-N``
     - ``[H]C1=C([H])C(C(=O)C([H])([H])[H])=C([H])C([H])=C1OC([H])([H])C([H])([H])[H]``
     - Williamson ether synthesis
     - x1775
     - 329,385

Why 24
------

The preprint compares several sampling methods. 31 scaffold pairs were
enumerated, 30 of those produced scored products, and 25 passed the size
filter; 24 are the series where **every** compared method completed, so they are
the set every reported comparison is drawn over. The remaining series are
excluded because at least one method has no result for them, not because
anything was wrong with the chemistry.
