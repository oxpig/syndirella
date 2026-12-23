#!/usr/bin/env python3
"""
error.py

Possible errors when using syndirella.
"""
from rdkit import Chem


class ChemicalErrorBase(Exception):
    def __init__(self,
                 message: str,
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.message = message
        self.inchi = inchi
        self.smiles = smiles
        self.mol = mol
        super().__init__(self.message)


class MolError(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str | None = None,
                 message: str = "Could not create a Chem.Mol object.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class SMARTSError(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str | None = None,
                 message: str = "An error occurred with SMARTS handling.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class NoReactants(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str | None = None,
                 message: str = "No reactants found for the reaction.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class NoSynthesisRoute(ChemicalErrorBase):
    def __init__(self,
                 message: str = "No synthesis route could be found.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class ReactionError(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str,
                 message: str = "An error occurred during the reaction.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class ProductFormationError(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str,
                 message: str = "Failed to form the scaffold.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class ScaffoldPlacementError(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str | None = None,
                 message: str = "Scaffold could not be successfully placed.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class PlacementError(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str,
                 message: str = "Placement could not be successfully performed.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class NoScaffold(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str,
                 message: str = "No scaffold could be found.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class NoStructuredOutput(ChemicalErrorBase):
    def __init__(self,
                 route_uuid: str,
                 message: str = "The structured output pickle file could not be successfully created.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class APIQueryError(ChemicalErrorBase):
    def __init__(self,
                 message: str = "The API query did not successfully return critical information.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None,
                 route_uuid: str | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class HippoNotInstalledError(ChemicalErrorBase):
    """Raised when HIPPO (hippo-db) is requested but not installed."""

    def __init__(self,
                 message: str = "HIPPO (hippo-db) is not installed. To use HIPPO database search, install it with: pip install syndirella[hippo]. You may also need chemicalite (see HIPPO documentation).",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None):
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class APIRetryLimitExceeded(ChemicalErrorBase):
    def __init__(self,
                 message: str = "The API query retry limit has been exceeded.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None,
                 route_uuid: str | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class SingleReactantElabError(ChemicalErrorBase):
    def __init__(self,
                 message: str = "There was an error with producing a series with only a single reactant elaborated.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None,
                 route_uuid: str | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class AiZynthFinderError(ChemicalErrorBase):
    def __init__(self,
                 message: str = "AiZynthFinder could not be successfully run.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None,
                 route_uuid: str | None = None):
        self.route_uuid = route_uuid
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class USPTOTemplateValidationError(ChemicalErrorBase):
    def __init__(self,
                 message: str = "USPTO template validation failed.",
                 inchi: str | None = None,
                 smiles: str | None = None,
                 mol: Chem.Mol | None = None,
                 route_uuid: str | None = None,
                 num_routes_found: int = 0,
                 num_routes_with_valid_templates: int = 0):
        self.route_uuid = route_uuid
        self.num_routes_found = num_routes_found
        self.num_routes_with_valid_templates = num_routes_with_valid_templates
        super().__init__(message=message, inchi=inchi, smiles=smiles, mol=mol)


class SamplingProducedNothingError(Exception):
    """A sampling run finished without scoring a single product.

    Raised only when --sampling was given explicitly, because then the user
    asked for sampling and an empty result is a failed run, not an empty one.

    This exists because every layer beneath the sampling loop reports a
    per-item failure as a warning and carries on: an unreadable pose, a
    mismatched evaluator signature or a missing column produces an empty
    results frame rather than an exception. Without a check at the top, the
    pipeline logs "Pipeline complete." over an empty CSV. One such run placed
    2,642 products over fourteen hours, scored none of them because the
    evaluator wanted reagent SMILES that the pose scorer never passes, and
    exited 0.
    """

    def __init__(self,
                 method: str,
                 n_rows: int = 0,
                 output_dir: str | None = None):
        self.method = method
        self.n_rows = n_rows
        self.output_dir = output_dir
        detail = (
            f"{n_rows} result row(s) were written but none carried a finite score"
            if n_rows else "no result rows were written at all"
        )
        message = (
            f"Reactant-space sampling ('{method}') scored 0 products: {detail}. "
            f"The run placed poses but nothing could be evaluated, so there is no "
            f"sampling result -- continuing would report success over an empty file. "
            f"Look in the log above for repeated per-pose warnings (evaluator errors, "
            f"unreadable poses, missing columns); those are logged individually and "
            f"never stop a run on their own."
        )
        if output_dir:
            message += f" Output directory: {output_dir}"
        self.message = message
        super().__init__(message)
