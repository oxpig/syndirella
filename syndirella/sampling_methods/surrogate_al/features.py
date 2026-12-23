import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
import functools

@functools.lru_cache(maxsize=16)
def _get_morgan_generator(radius: int, n_bits: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


@functools.lru_cache(maxsize=16)
def _get_atom_pair_generator(min_distance: int, max_distance: int, n_bits: int):
    return rdFingerprintGenerator.GetAtomPairGenerator(
        minDistance=min_distance,
        maxDistance=max_distance,
        fpSize=n_bits,
    )

def featurize_smiles_morgan(smiles: str, radius: int = 3, n_bits: int = 2048) -> np.ndarray:
    """
    Featurize a SMILES string into a Morgan fingerprint bit vector using rdFingerprintGenerator.
    Raises ValueError if featurization fails.
    """
    if not isinstance(smiles, str):
        raise ValueError(f"Invalid SMILES type: {type(smiles)} - {smiles}")
        
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES for featurization: {smiles}")
    
    mfpgen = _get_morgan_generator(radius, n_bits)
    return mfpgen.GetFingerprintAsNumPy(mol)


def featurize_smiles_morgan_onehot_series(
    smiles: str,
    series_id: str,
    series_ids: list,
    radius: int = 3,
    n_bits: int = 2048,
) -> np.ndarray:
    """
    Featurize a SMILES string into a Morgan fingerprint concatenated with a
    one-hot vector encoding which series it belongs to.

    `series_ids` is sorted alphabetically internally to produce a stable,
    deterministic ordering for the one-hot encoding.
    Raises ValueError if featurization fails or series_id is not in series_ids.
    """
    fp = featurize_smiles_morgan(smiles, radius=radius, n_bits=n_bits)

    sorted_ids = sorted(series_ids)
    if series_id not in sorted_ids:
        raise ValueError(f"series_id {series_id!r} not found in series_ids: {sorted_ids}")

    ohe = np.zeros(len(sorted_ids), dtype=np.float32)
    ohe[sorted_ids.index(series_id)] = 1.0

    return np.concatenate([fp, ohe])


def featurize_smiles_maccs(smiles: str) -> np.ndarray:
    """
    Featurize a SMILES string into a 167-bit MACCS keys fingerprint.
    Raises ValueError if the SMILES cannot be parsed or featurization fails.
    """
    if not isinstance(smiles, str):
        raise ValueError(f"Invalid SMILES type: {type(smiles)} - {smiles}")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES for MACCS featurization: {smiles}")

    fp = MACCSkeys.GenMACCSKeys(mol)
    if fp is None:
        raise ValueError(f"MACCS featurization returned None for SMILES: {smiles}")
    return np.array(fp, dtype=np.float32)


# def featurize_smiles_atom_pair(
#     smiles: str,
#     n_bits: int = 2048,
#     min_distance: int = 1,
#     max_distance: int = 3,
# ) -> np.ndarray:
#     """
#     Featurize a SMILES string into a hashed Atom-Pair fingerprint bit vector.

#     This is configured for SALSA RF ablation matching:
#     - fixed length 2048 bits
#     - minimum atom-pair distance 1
#     - maximum atom-pair distance 3

#     Raises ValueError if featurization fails.
#     """
#     if not isinstance(smiles, str):
#         raise ValueError(f"Invalid SMILES type: {type(smiles)} - {smiles}")

#     mol = Chem.MolFromSmiles(smiles)
#     if mol is None:
#         raise ValueError(f"Could not parse SMILES for atom-pair featurization: {smiles}")

#     try:
#         apgen = _get_atom_pair_generator(min_distance, max_distance, n_bits)
#         fp = apgen.GetFingerprintAsNumPy(mol)
#     except Exception as exc:
#         raise ValueError(
#             f"Could not generate atom-pair fingerprint for SMILES: {smiles} ({exc})"
#         ) from exc

#     if fp is None or len(fp) != n_bits:
#         raise ValueError(
#             f"Atom-pair featurization produced invalid fingerprint for {smiles}: "
#             f"expected length {n_bits}, got {None if fp is None else len(fp)}"
#         )

#     return fp
