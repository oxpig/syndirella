"""The published scaffold table must stay true to itself.

data/preprint_scaffolds.csv is the one place a reader can find what the
preprint was run over. It is assembled from run manifests that are not in this
repository, so nothing else can catch it drifting.
"""

import csv
import os
import unittest

from rdkit import RDLogger

import syndirella.utils.fairy as fairy

RDLogger.DisableLog('rdApp.*')

CSV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'data', 'preprint_scaffolds.csv',
)


class TestPreprintScaffolds(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(CSV_PATH) as fh:
            cls.rows = list(csv.DictReader(fh))

    def test_there_are_twenty_four(self):
        """The preprint reports over the 24 series where every method finished."""
        self.assertEqual(len(self.rows), 24)

    def test_every_series_id_is_its_scaffold_inchi_key(self):
        """The series_id is how results files and Zenodo name a series.

        If a SMILES and its key ever disagree, a reader joining this table to
        the deposit gets silently wrong rows, so check rather than trust.
        """
        for row in self.rows:
            with self.subTest(series=row['series_id']):
                self.assertEqual(
                    fairy.generate_inchi_ID(row['scaffold_smiles'], isomeric=False),
                    row['series_id'],
                )

    def test_series_ids_are_unique(self):
        ids = [r['series_id'] for r in self.rows]
        self.assertEqual(len(set(ids)), len(ids))

    def test_every_row_names_a_reaction(self):
        for row in self.rows:
            with self.subTest(series=row['series_id']):
                self.assertTrue(row['reaction'])

    def test_every_scaffold_smiles_parses(self):
        from rdkit import Chem
        for row in self.rows:
            with self.subTest(series=row['series_id']):
                self.assertIsNotNone(Chem.MolFromSmiles(row['scaffold_smiles']))

    def test_reactant_columns_are_absent_rather_than_half_filled(self):
        """The routes are not published, and a blank would mean two things.

        Reactant SMILES were recoverable for only 17 of the 24 series: 10 from
        the per-series input CSVs and 17 from the run manifest, overlapping. A
        reader could not tell "this series has no reactant" from "nobody wrote
        it down", so the columns are left out and the docs say the routes are
        not included.
        """
        self.assertNotIn('r1_smiles', self.rows[0])
        self.assertNotIn('r2_smiles', self.rows[0])

    def test_every_series_has_at_least_one_inspiration_fragment(self):
        """Nine series have one and fifteen have two; none has none."""
        for row in self.rows:
            with self.subTest(series=row['series_id']):
                n = int(row['n_inspiration_fragments'])
                self.assertIn(n, (1, 2))
                self.assertTrue(row['fragment_1'])
                self.assertEqual(bool(row['fragment_2']), n == 2)

    def test_the_fragment_count_matches_the_named_fragments(self):
        counts = [int(r['n_inspiration_fragments']) for r in self.rows]
        self.assertEqual(counts.count(2), 15)
        self.assertEqual(counts.count(1), 9)

    def test_no_private_path_leaked_into_the_table(self):
        """It is built from a private repo; none of it may travel."""
        with open(CSV_PATH) as fh:
            text = fh.read()
        for secret in ('syndirella-private', 'xchem-fragalysis', 'kfieseler',
                       '/opt/', 'experiments/'):
            self.assertNotIn(secret, text)

    def test_product_counts_are_positive_integers(self):
        for row in self.rows:
            with self.subTest(series=row['series_id']):
                self.assertGreater(int(row['n_products_scored']), 0)
                self.assertGreater(int(row['n_products_enumerated']), 0)

    def test_scored_never_exceeds_enumerated(self):
        """A series cannot score more products than it enumerated."""
        for row in self.rows:
            with self.subTest(series=row['series_id']):
                self.assertLessEqual(int(row['n_products_scored']),
                                     int(row['n_products_enumerated']))


if __name__ == '__main__':
    unittest.main()
