"""
SuCOS scoring: pharmacophore feature-map overlap plus shape overlap.

This is the fragment-overlap half of the objective the Syndirella-2 manuscript
optimises. The paper's score is

    sucos_x_cnnvs = fragments_sucos_joint * CNN_VS

where `fragments_sucos_joint` is SuCOS against a single composite reference mol
built from all of a series' hits, and `CNN_VS` comes from GNINA. SuCOS needs
nothing but RDKit, so it is always available; GNINA is an optional install and
lives in `gnina.py`.

The implementation is the **normalised** SuCOS that Marc Moesser proposed, not
the original:

    original:   Copyright <2019> <University of Oxford>, MIT licence
                https://github.com/susanhleung/SuCOS
    normalised: https://github.com/MarcMoesser/SuCOS
                (calc_SuCOS_normalized.py)
                https://www.blopig.com/blog/2021/11/using-normalized-sucos-scores/

The difference is the feature-map scoring mode. The original used
`FeatMapScoreMode.All`, which is not normalised and can return a feature score
above 1, and clipped the result to [0, 1] to paper over it. The normalised
version uses `FeatMapScoreMode.Best`, for which the min(n_ref, n_probe)
denominator genuinely bounds the score in [0, 1], and drops the clips as
unnecessary. Everything else -- the denominator, ShapeProtrudeDist with
allowReordering=False, and the 0.5/0.5 combination -- is the same in both.

Using `All` here would silently inflate scores relative to the published ones:
on 300 poses from this package's own example it raised the maximum feature
score from 0.414 to 0.549. `get_feature_map_score` still takes a score_mode so
the original behaviour can be reproduced deliberately, but nothing in
Syndirella passes anything but Best.

This is a port of the script used to build the paper's lookup tables and agrees
with it exactly, so scores from a fresh run are on the same scale as the
published ones.
"""

from __future__ import annotations

import logging
import os
from functools import reduce
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import AllChem, rdShapeHelpers, rdmolops
from rdkit.Chem.FeatMaps import FeatMaps

logger = logging.getLogger(__name__)

# Built once: feature factory construction is not cheap and is thread-unsafe to
# repeat per molecule.
_FDEF = AllChem.BuildFeatureFactory(
    os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
)

_FM_PARAMS = {k: FeatMaps.FeatMapParams() for k in _FDEF.GetFeatureFamilies()}

#: The pharmacophore families SuCOS scores on. Anything else the feature
#: factory finds (for example 'ZnBinder' aside, rings) is discarded.
PHARMACOPHORE_FEATURES = (
    "Donor",
    "Acceptor",
    "NegIonizable",
    "PosIonizable",
    "ZnBinder",
    "Aromatic",
    "Hydrophobe",
    "LumpedHydrophobe",
)


def get_mol_feats(mol: Chem.Mol) -> list:
    """Pharmacophore features of `mol`, filtered to the families SuCOS uses."""
    return [
        f for f in _FDEF.GetFeaturesForMol(mol)
        if f.GetFamily() in PHARMACOPHORE_FEATURES
    ]


def get_feature_map_score(
    ref: Chem.Mol,
    probe: Chem.Mol,
    score_mode: FeatMaps.FeatMapScoreMode = FeatMaps.FeatMapScoreMode.Best,
    _ref_feats: Optional[list] = None,
) -> float:
    """
    Pharmacophore feature-map overlap of `probe` against `ref`, in [0, 1].

    `FeatMapScoreMode.Best` with the min(n_ref, n_probe) denominator is Moesser's
    normalisation: together they bound the result in [0, 1] with no clipping.
    The original SuCOS used `FeatMapScoreMode.All`, which does not normalise and
    can exceed 1; it is reachable by passing score_mode, but is not what the
    paper's scores were computed with.

    Pass `_ref_feats` to reuse the reference's features across many probes -- the
    reference is the same mol for every product in a run, and recomputing its
    features dominates otherwise.
    """
    ref_feats = _ref_feats if _ref_feats is not None else get_mol_feats(ref)
    probe_feats = get_mol_feats(probe)

    if not ref_feats or not probe_feats:
        return 0.0

    ref_map = FeatMaps.FeatMap(
        feats=ref_feats, weights=[1] * len(ref_feats), params=_FM_PARAMS
    )
    ref_map.scoreMode = score_mode
    return ref_map.ScoreFeats(probe_feats) / min(len(ref_feats), len(probe_feats))


def get_sucos_score(
    ref: Chem.Mol,
    probe: Chem.Mol,
    score_mode: FeatMaps.FeatMapScoreMode = FeatMaps.FeatMapScoreMode.Best,
    _ref_feats: Optional[list] = None,
) -> Tuple[float, float, float]:
    """
    SuCOS of `probe` against `ref`, with its two components.

    Returns (sucos, fm_score, shape_score), all in [0, 1], where
    shape_score = 1 - ShapeProtrudeDist and sucos is their equal-weighted mean.
    `allowReordering=False` keeps the protrusion asymmetric in the reference's
    favour, which is the direction that penalises a product growing outside the
    fragments' envelope.

    Moesser's version drops the original's clip on protrude_dist. The clip is
    kept here only as a guard: RDKit returns a protrusion in [0, 1] already, and
    on 300 real poses it never changed a value, so scores match the normalised
    reference exactly.
    """
    fm_score = get_feature_map_score(ref, probe, score_mode, _ref_feats=_ref_feats)

    protrude_dist = rdShapeHelpers.ShapeProtrudeDist(ref, probe, allowReordering=False)
    protrude_dist = float(np.clip(protrude_dist, 0.0, 1.0))
    shape_score = 1.0 - protrude_dist

    return float(0.5 * fm_score + 0.5 * shape_score), float(fm_score), float(shape_score)


def build_joint_mol(mols: Sequence[Chem.Mol]) -> Optional[Chem.Mol]:
    """
    Combine hits into one composite reference, for the paper's 'joint' SuCOS.

    Scoring against the union of the fragments rewards a product that spans
    them, where scoring against each hit separately and averaging rewards one
    that sits on top of any single hit. The paper used the joint form.
    """
    mols = [m for m in mols if m is not None]
    if not mols:
        return None
    if len(mols) == 1:
        return mols[0]

    try:
        joint = reduce(Chem.CombineMols, mols)
        joint.SetProp("_Name", "Composite_Mol")
        try:
            joint.UpdatePropertyCache(strict=False)
            rdmolops.SanitizeMol(joint, sanitizeOps=rdmolops.SanitizeFlags.SANITIZE_ALL)
        except Exception as exc:
            logger.debug("Sanitisation of the composite reference failed (%s); using it unsanitised.", exc)
        return joint
    except Exception as exc:
        logger.warning("Could not build a composite reference mol: %s", exc)
        return None


def load_hits(
    hits_path: str, hits_names: Optional[Sequence[str]] = None
) -> List[Chem.Mol]:
    """
    Read hit molecules from an SDF, optionally keeping only the named ones.

    Hydrogens are kept: SuCOS's shape term is computed on the molecule as
    placed, and stripping them would change the envelope.
    """
    if not hits_path or not os.path.exists(hits_path):
        raise FileNotFoundError(f"Hits SDF not found: {hits_path}")

    wanted = {str(n).strip() for n in hits_names} if hits_names else None
    found: Dict[str, Chem.Mol] = {}
    others: List[Chem.Mol] = []

    RDLogger.DisableLog("rdApp.warning")
    try:
        for mol in Chem.SDMolSupplier(hits_path, sanitize=True, removeHs=False):
            if mol is None:
                continue
            name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
            if wanted is None:
                others.append(mol)
            elif name in wanted and name not in found:
                found[name] = mol
    finally:
        RDLogger.EnableLog("rdApp.warning")

    if wanted is None:
        if not others:
            raise ValueError(f"No readable molecules in {hits_path}")
        return others

    missing = wanted - set(found)
    if missing:
        raise ValueError(
            f"{len(missing)} hit name(s) not found in {hits_path}: "
            + ", ".join(sorted(missing))
        )
    # Preserve the caller's ordering, so the composite is built reproducibly.
    return [found[str(n).strip()] for n in hits_names]


def load_pose(pose_path) -> Optional[Chem.Mol]:
    """Read a placed pose from a .mol/.sdf path, or pass a Mol straight through."""
    if pose_path is None:
        return None
    if isinstance(pose_path, Chem.Mol):
        return pose_path

    path = str(pose_path)
    if not os.path.exists(path):
        return None

    RDLogger.DisableLog("rdApp.warning")
    try:
        if path.endswith(".sdf"):
            for mol in Chem.SDMolSupplier(path, sanitize=True, removeHs=False):
                if mol is not None:
                    return mol
            return None
        return Chem.MolFromMolFile(path, sanitize=True, removeHs=False)
    finally:
        RDLogger.EnableLog("rdApp.warning")
