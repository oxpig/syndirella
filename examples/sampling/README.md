# Sampling config presets

Most users do not need these. To sample a new series, use the CLI:

```bash
syndirella run --input input.csv --output out/ --templates templates/ \
  --hits_path fragments.sdf --sampling surrogate-al --budget 0.05
```

That queries reactants, writes its own config into
`out/<scaffold>/<route>/surrogate_al/surrogate_al_config.json`, and runs.
The presets here are for the two things the CLI cannot express.

| File | Command | What it is for |
|---|---|---|
| `surrogate_al.json` | `syndirella run-surrogate-al --config` | One series, `independent` mode — the same method `--sampling surrogate-al` runs, exposed for editing. |
| `paired_surrogate_al.json` | `syndirella run-surrogate-al --config` | Two series trained jointly (`across_series`), as in the manuscript. Not reachable from the CLI. |
| `tabular_ts.json` | `syndirella run-tabular-ts --ts_config` | Tabular Thompson sampling over a precomputed scored table. Reproduction only. |

## Getting `reactant_list_json`

Every preset needs a reactant list, which only a pipeline run can produce. Run
each series once through the CLI with a small budget, then point the preset at
the `reactant_lists.json` written beside the generated config:

```bash
syndirella run --input series_a.csv --output out/series_a/ --templates templates/ \
  --hits_path fragments.sdf --sampling surrogate-al --budget 50 --warmup_rounds 1
```

For a paired run, do this once per series, then copy each series' `scaffold`,
`reaction_name`, `reaction_smarts` and `reactant_lists.json` path into the
matching block of `paired_surrogate_al.json`.

## Fields

**Required by every surrogate AL config:** `sampling_method` (always
`surrogate_al`), `surrogate_model`, `training_mode`, `num_warmup_trials`,
`series`.

| Field | Meaning |
|---|---|
| `surrogate_model` | `ffnn_mve` (the manuscript's) or `rf`. |
| `training_mode` | `independent` (one model per series), `across_series` (pooled, needs `across_series_groups`), `multitask`. |
| `across_series_groups` | Which reactant sides share a model, as `series_id:r1`. |
| `warmup_matrix_rounds` | Rounds of matrix warmup. Costs about `rounds x max(n_r1, n_r2)` placements per series. This is what sets warmup size. |
| `num_warmup_trials` | Validated but **not acted on**. Required for backwards compatibility with the archived configs; change `warmup_matrix_rounds` instead. |
| `series_sampling[id].target_samples` | Products to score after warmup, per series — the budget. |
| `max_products_to_evaluate` | Hard cap on *all* evaluations, warmup included. Must exceed warmup plus the budget, or the surrogate never trains. |
| `n_batches` | Acquisition batches. Leaving this at 1 places products one at a time. |
| `evaluator_class_name` | `PlacementEvaluator` places and scores products as it goes (new targets). `DatabaseLookupEvaluator` reads a precomputed table (reproduction). |
| `evaluator_arg.series_overrides` | Per-series scaffold, reaction and template. **Required** for a paired `PlacementEvaluator` run — without it every series is scored against the first series' chemistry. |
| `evaluator_arg.aggregate` | How several products from one reactant pair collapse to one score. `max`, since the score is higher-is-better. |
| `rws_gamma_*` | Cooling parameters. The name is historical; see the Syndirella-2 docs page. |

Paths are relative to where you run the command. Absolute paths are safer.
