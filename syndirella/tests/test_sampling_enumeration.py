#!/usr/bin/env python3
"""
A real-chemistry check that the sampling path can enumerate a product.

Everything else about the sampling methods is tested with stubs. This one runs
the genuine article: the SMIRKS from the shipped reaction library, through
create_minimal_library and SlipperSynthesizer, and asserts that the example's
own two reactants rebuild the example's own scaffold.

It is here because of a bug it would have caught. get_reaction_smarts_from_library
used to return a compiled ChemicalReaction rather than SMIRKS text, which
create_minimal_library cannot pass back through ReactionFromSmarts -- so no
product could ever be enumerated during sampling on a fresh target, and nothing
in the suite noticed.
"""
import tempfile
import unittest

from rdkit import Chem


class TestEnumerationWithRealChemistry(unittest.TestCase):
    # the first row of examples/run_syndirella_example/syndirella_input_example_manual.csv
    REACTION = "Amide_Schotten-Baumann_with_amine"
    R1 = "N#CCC(=O)Cl"
    R2 = "CCOC(=O)c1cc(N)n(C)n1"
    SCAFFOLD = "CCOC(=O)c1cc(NC(=O)CC#N)n(C)n1"

    def test_smirks_text_enumerates_the_scaffold(self):
        from syndirella.route.SMARTSHandler import SMARTSHandler
        from syndirella.sampling_methods.ts.minimal_library import create_minimal_library
        from syndirella.slipper.slipper_synthesizer.SlipperSynthesizer import (
            SlipperSynthesizer,
        )

        handler = SMARTSHandler()
        self.assertIn(self.REACTION, handler.reaction_smirks_str)
        smirks = handler.reaction_smirks_str[self.REACTION]

        with tempfile.TemporaryDirectory() as tmp:
            library = create_minimal_library(
                reagent_lists=[[self.R1], [self.R2]],
                reaction_smarts=smirks,
                scaffold_smiles=self.SCAFFOLD,
                output_dir=tmp,
                route_uuid="uuid",
                atom_diff_min=0,
                atom_diff_max=10,
                reaction_name=self.REACTION,
                base_reactant_mols={
                    1: Chem.MolFromSmiles(self.R1),
                    2: Chem.MolFromSmiles(self.R2),
                },
            )
            products = SlipperSynthesizer(
                library=library, output_dir=tmp, skip_filtering=True
            ).get_products()

        self.assertIsNotNone(products)
        self.assertGreater(len(products), 0, "the reaction enumerated no products")

        target = Chem.CanonSmiles(self.SCAFFOLD)
        got = {
            Chem.CanonSmiles(s)
            for s in products["smiles"].dropna().astype(str)
            if Chem.MolFromSmiles(s)
        }
        self.assertIn(target, got, "the scaffold was not rebuilt from its own reactants")

    def test_the_kernel_enumerates_through_the_shared_helper(self):
        """The same thing via placement.enumerate_products_for_pairs."""
        from syndirella.route.SMARTSHandler import SMARTSHandler
        from syndirella.sampling_methods import placement

        smirks = SMARTSHandler().reaction_smirks_str[self.REACTION]
        with tempfile.TemporaryDirectory() as tmp:
            df = placement.enumerate_products_for_pairs(
                [(self.R1, self.R2)],
                reaction_smarts=smirks,
                scaffold=self.SCAFFOLD,
                output_dir=tmp,
                route_uuid="uuid",
                atom_diff_min=0,
                atom_diff_max=10,
                reaction_name=self.REACTION,
                base_reactant_mols={
                    1: Chem.MolFromSmiles(self.R1),
                    2: Chem.MolFromSmiles(self.R2),
                },
                tag="test",
            )

        self.assertIsNotNone(df, "the kernel enumerated nothing")
        self.assertIn("_pair_idx", df.columns)
        target = Chem.CanonSmiles(self.SCAFFOLD)
        got = {
            Chem.CanonSmiles(s)
            for s in df["smiles"].dropna().astype(str)
            if Chem.MolFromSmiles(s)
        }
        self.assertIn(target, got)


if __name__ == "__main__":
    unittest.main()
