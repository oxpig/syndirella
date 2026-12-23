<div align="center">
  <img src="logos/Full.png" alt="Syndirella Logo" width="400"/>
</div>

Syndirella (Synthesis Directed Elaborations) is a tool for generating and scoring synthetically practical elaborations of molecules designed from fragment screens. Starting from the retrosynthetic analysis of fragment merged molecules, superstructures of the original reactants are found by catalog search and filtered by selectivity issues. The elaborated final products are defined by reaction SMIRKS patterns and energy minimized in the protein with restraints to experimental data.

**Publication:** [https://pubs.rsc.org/sc/article/doi/10.1039/d6sc02032a/1368296/Syndirella-synthesis-directed-fragment-elaboration](https://pubs.rsc.org/sc/article/doi/10.1039/d6sc02032a/1368296/Syndirella-synthesis-directed-fragment-elaboration)

**Companion paper w/ experimental validation:** [https://pubs.rsc.org/sc/article/doi/10.1039/d6sc02031c/1355884/A-resource-efficient-structure-based-workflow-for](https://pubs.rsc.org/sc/article/doi/10.1039/d6sc02031c/1355884/A-resource-efficient-structure-based-workflow-for)

## Syndirella-2

Syndirella-2 uses active learning to sample reactant space to find top-scoring products. Rather than keeping elaborations within an atom-count window of the scaffold (like in the original version of Syndirella) it places a warmup set and uses Thompson sampling to learn and repeatedly sample which reactants give well-scoring poses.

**Manuscript:** `[manuscript URL]`

**Data and analysis code:** [10.5281/zenodo.25537497](https://doi.org/10.5281/zenodo.25537497)

Add two flags to the [Basic Usage](#basic-usage) command:

- `--sampling {surrogate-al, ts}` - `surrogate-al` uses a surrogate model to predict reactant scores for Thompson sampling and is the manuscript's recommendation. `ts` does not use a surrogate model.
- `--budget 0.05` - how many products to score after warmup, either a fraction of the reactive product space (`0.05` = 5%, the default) or an absolute count (`5000`). Warmup placements are charged on top of this, not taken out of it.

```bash
syndirella run --input /absolute/path/to/input.csv --output /absolute/path/to/output_directory --templates /absolute/path/to/templates/ --hits_path /absolute/path/to/fragments.sdf --sampling surrogate-al --budget 0.05
```

Single-step routes only. See the [Syndirella-2 documentation](https://syndirella.readthedocs.io/en/latest/syndirella_2.html) for the other methods in the comparison and for config-file control.

## Documentation

**[Full Documentation](https://syndirella.readthedocs.io/)** - Complete user guide, API reference, and examples

[![Documentation Status](https://readthedocs.org/projects/syndirella/badge/?version=latest)](https://syndirella.readthedocs.io/en/latest/?badge=latest)

## Quick Start

### Installation

```bash
conda create -n syndirella python=3.10
conda activate syndirella
pip install syndirella
pip install aizynthfinder
python -c 'import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()'  # run once, for Fragmenstein
```

**Note:** PyRosetta is required by Fragmenstein to operate. Syndirella does not use PyRosetta by default to score compounds. PyRosetta is available for academic and non-commercial use (see [PyRosetta License](https://github.com/RosettaCommons/rosetta/blob/main/LICENSE.PyRosetta.md)).

### Troubleshooting:

**cgrtools fails to install:**
```bash
pip install "cython<3.2"
conda install -c conda-forge c-compiler cxx-compiler
pip install --no-build-isolation cgrtools
```

### Install with [HIPPO](https://github.com/mwinokan/HIPPO) (optional)

```bash
pip install aizynthfinder --no-deps # HIPPO requires `rdkit>=2024.9.6`; AiZynthFinder declares `rdkit<2024`. Install in this order so pip does not pull AiZynthFinder’s RDKit
pip install syndirella[hippo]
conda install -c conda-forge chemicalite
```
See the [HIPPO documentation](https://hippo-docs.winokan.com) for full setup and version compatibility.

### Basic Usage

1. **Setup AiZynthFinder** (required for retrosynthesis):

   ⚠️ WARNING: This step downloads about 780MB of model files the first time.

   Files will be downloaded to: `[syndirella_package_path]/aizynth/` — inside site-packages for a `pip install`, so `pip uninstall syndirella` leaves them behind. If you skip this step, the first retrosynthesis run downloads them itself.

   ```bash
   syndirella setup-aizynth
   ```

2. **Run the pipeline**:
   ```bash
   syndirella run --input /absolute/path/to/input.csv --output /absolute/path/to/output_directory --templates /absolute/path/to/templates/ --hits_path /absolute/path/to/fragments.sdf
   ```
   
   **Note**: All paths must be absolute paths.

### Example Input

Create a CSV file with your fragment data. Hit names must match the exact names in your SDF file:

```csv
smiles,hit1,hit2,hit3,template,compound_set
O=C(NC1CC(C(F)(F)F)C1)c1cc2ccsc2[nH]1,A71EV2A-x0556_A_147_1_A71EV2A-x0526+A+147+1,A71EV2A-x0566_A_147_1_A71EV2A-x0526+A+147+1,,Ax0310a_apo-desolv,my_compound_set
CC(=O)Nc1cc(CC(=O)NCC(NC(=O)CCl)c2cccnc2)c(NC(C)=O)nn1,A71EV2A-x1346_A_250_1_A71EV2A-x0526+A+147+1,,,Ax1346a_apo-desolv,my_compound_set
```

**For complete examples and templates, see the [run_syndirella_example](examples/run_syndirella_example/) directory.**

### Output Files

The main output file to read is the **`structured_output.pkl.gz`** file, which contains:
- Complete synthesis routes with reaction details
- Placement information with energy values
- Structural quality metrics
- Product information and success flags

This file contains all the information needed to analyze and reproduce the elaborations.

## Requirements

- Python 3.10
- RDKit
- AiZynthFinder
- Fragmenstein
- Additional dependencies (see [pyproject.toml](pyproject.toml))

## Learn More

- **[Examples](examples/)** - Jupyter notebooks and sample data
- **[User Guide](https://syndirella.readthedocs.io/en/latest/user_guide_w_aizynth.html)** - Detailed usage instructions
- **[Reaction Constants](https://syndirella.readthedocs.io/en/latest/configuration.html)** - Advanced reaction settings and options

## License

This project is licensed under the MIT License.
