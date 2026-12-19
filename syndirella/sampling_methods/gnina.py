"""
Optional GNINA rescoring, for the CNN_VS half of the paper's score.

GNINA is **not** a dependency of Syndirella and is not installed with it. It is
a separate binary (and realistically wants a GPU), so everything here degrades
to "unavailable" rather than failing at import. Callers that need it should ask
`find_gnina()` first and say so plainly when it returns None.

    https://github.com/gnina/gnina

The paper rescored placed poses with

    gnina -r <receptor.pdb> -l <ligands.sdf> -o <out.sdf> \
          --score_only --cnn fast --cnn_scoring rescore --seed <n> --cpu <n>

and read the `CNN_VS` property off each output molecule. `--score_only` means
no minimisation: the pose Fragmenstein produced is scored as placed, which is
what makes it a rescoring of the placement rather than a separate docking.

**GNINA 1.3 or newer is required.** `--cnn fast` is a knowledge-distilled model
introduced in 1.3 for high-throughput screening; GNINA 1.1 and 1.0 answer
"Invalid model name: fast" and write an empty output file. Verified against
gnina v1.1 (master:33846ee), which lists only the default2017/default2018/dense
families. `score_cnn_vs` raises on that error rather than returning no scores,
because otherwise an entire screen scores NaN and still exits 0.

`CNN_VS` itself is `CNNscore * CNNaffinity`, confirmed against real output:
0.6342216730 * 6.0373134613 = 3.8289949894.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence

from rdkit import Chem, RDLogger

logger = logging.getLogger(__name__)

#: Environment variable checked for the GNINA executable, before PATH.
GNINA_PATH_ENV = "GNINA_PATH"

#: What to tell someone who asked for CNN_VS without having GNINA.
INSTALL_MESSAGE = (
    "GNINA was not found, so the CNN_VS term of the paper's score cannot be "
    "computed.\n"
    "GNINA is a separate install -- it is deliberately not a dependency of "
    "Syndirella, because it is a large binary that wants a GPU.\n"
    "  * Get it from https://github.com/gnina/gnina (a prebuilt binary or the "
    "Docker/Singularity image both work).\n"
    "  * Then either put `gnina` on your PATH, or set GNINA_PATH=/path/to/gnina, "
    "or pass gnina_path in the evaluator arguments.\n"
    "Without it, use SucosEvaluator, which needs nothing but RDKit and scores "
    "the fragment-overlap half of the paper's objective."
)


def find_gnina(gnina_path: Optional[str] = None) -> Optional[str]:
    """
    Locate the GNINA executable, or return None if it is not installed.

    Checked in order: the explicit argument, $GNINA_PATH, then PATH.
    """
    for candidate in (gnina_path, os.environ.get(GNINA_PATH_ENV)):
        if candidate:
            expanded = os.path.expanduser(str(candidate))
            if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
                return expanded
            logger.warning("GNINA was given as %s but is not an executable file.", candidate)

    found = shutil.which("gnina")
    return found


def gnina_is_available(gnina_path: Optional[str] = None) -> bool:
    """True when a usable GNINA executable can be found."""
    return find_gnina(gnina_path) is not None


def score_cnn_vs(
    pose_paths: Sequence[str],
    receptor_path: str,
    *,
    gnina_path: Optional[str] = None,
    cnn: str = "fast",
    cnn_scoring: str = "rescore",
    seed: int = 42,
    cpu_cores: int = 1,
    no_gpu: bool = False,
    timeout: Optional[int] = None,
) -> Dict[str, float]:
    """
    Rescore placed poses with GNINA, returning {pose_path: CNN_VS}.

    Poses are concatenated into one SDF and scored in a single GNINA call,
    because the model load dominates the per-pose cost. Poses GNINA drops or
    cannot score are simply absent from the result, so the caller can tell them
    apart from a genuine zero.
    """
    executable = find_gnina(gnina_path)
    if executable is None:
        raise FileNotFoundError(INSTALL_MESSAGE)
    if not os.path.exists(receptor_path):
        raise FileNotFoundError(f"Receptor not found for GNINA rescoring: {receptor_path}")

    paths = [p for p in pose_paths if p]
    if not paths:
        return {}

    scores: Dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="syndirella_gnina_") as tmpdir:
        ligands_sdf = os.path.join(tmpdir, "ligands.sdf")
        output_sdf = os.path.join(tmpdir, "rescored.sdf")

        # Tag each pose with an index, so output molecules map back to inputs
        # even if GNINA reorders or drops some.
        index_to_path: Dict[str, str] = {}
        RDLogger.DisableLog("rdApp.warning")
        try:
            writer = Chem.SDWriter(ligands_sdf)
            try:
                for i, path in enumerate(paths):
                    mol = _read_pose(path)
                    if mol is None:
                        logger.debug("Could not read pose for GNINA: %s", path)
                        continue
                    tag = f"syndirella_{i}"
                    mol.SetProp("_Name", tag)
                    index_to_path[tag] = path
                    writer.write(mol)
            finally:
                writer.close()
        finally:
            RDLogger.EnableLog("rdApp.warning")

        if not index_to_path:
            logger.warning("None of the %d poses could be read for GNINA rescoring.", len(paths))
            return {}

        command = [
            executable,
            "-r", str(receptor_path),
            "-l", ligands_sdf,
            "-o", output_sdf,
            "--seed", str(seed),
            "--cpu", str(max(1, int(cpu_cores))),
            "--cnn_scoring", cnn_scoring,
        ]
        if cnn:
            command += ["--cnn", str(cnn)]
        if no_gpu:
            command.append("--no_gpu")
        command.append("--score_only")

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, int(cpu_cores)))

        logger.info("Rescoring %d poses with GNINA (--cnn %s).", len(index_to_path), cnn)
        try:
            proc = subprocess.run(
                command, env=env, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            logger.warning("GNINA timed out after %ss; no CNN_VS scores for this batch.", timeout)
            return {}

        if proc.returncode != 0:
            combined = ((proc.stderr or "") + (proc.stdout or "")).strip()
            # A usage error is a misconfiguration: it will fail identically for
            # every batch of every run, so absorbing it means a whole screen
            # scores NaN while exiting 0. The one that actually bites is
            # `--cnn fast` against GNINA < 1.3, which has no model of that name
            # -- GNINA answers "Invalid model name: fast" and writes an empty
            # SDF. Raise instead, naming the version requirement.
            if "Invalid model name" in combined or "Usage error" in combined:
                raise RuntimeError(
                    f"GNINA rejected the command as invalid, so no pose can ever be "
                    f"scored: {combined[:300]}\n"
                    f"The default model '--cnn fast' is a knowledge-distilled model "
                    f"added in GNINA 1.3; earlier versions (1.1, 1.0) do not have it "
                    f"and will fail exactly like this. Install GNINA 1.3 or newer, or "
                    f"pass a model your build has, e.g. cnn='crossdock_default2018'."
                )
            logger.warning(
                "GNINA exited %d; no CNN_VS scores for this batch. stderr: %s",
                proc.returncode, (proc.stderr or "").strip()[:500],
            )
            return {}

        if not os.path.exists(output_sdf):
            logger.warning("GNINA wrote no output file; no CNN_VS scores for this batch.")
            return {}

        RDLogger.DisableLog("rdApp.warning")
        try:
            for mol in Chem.SDMolSupplier(output_sdf, sanitize=False, removeHs=False):
                if mol is None:
                    continue
                tag = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
                path = index_to_path.get(tag)
                if path is None or not mol.HasProp("CNN_VS"):
                    continue
                try:
                    scores[path] = float(mol.GetProp("CNN_VS"))
                except (TypeError, ValueError):
                    continue
        finally:
            RDLogger.EnableLog("rdApp.warning")

    missing = len(index_to_path) - len(scores)
    if missing:
        logger.warning("GNINA returned no CNN_VS for %d of %d poses.", missing, len(index_to_path))
    return scores


def _read_pose(path: str) -> Optional[Chem.Mol]:
    """Read a pose file, keeping hydrogens and coordinates as placed."""
    if isinstance(path, Chem.Mol):
        return path
    if not os.path.exists(str(path)):
        return None
    if str(path).endswith(".sdf"):
        for mol in Chem.SDMolSupplier(str(path), sanitize=True, removeHs=False):
            if mol is not None:
                return mol
        return None
    return Chem.MolFromMolFile(str(path), sanitize=True, removeHs=False)
