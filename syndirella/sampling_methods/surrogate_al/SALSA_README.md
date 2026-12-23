# SALSA Pipeline

> Developer notes. For how to *run* surrogate active learning, see the
> [Syndirella-2 docs page](https://syndirella.readthedocs.io/en/latest/syndirella_2.html)
> and `examples/sampling/`.

Minimal SALSA-style surrogate-guided search for one or more 2-reagent series using a precomputed evaluator.

## Modes

* `independent`: each series trains its own `r1` and `r2` surrogate
* `across_series`: specified `r1` and/or `r2` sides from multiple series are pooled into shared surrogate groups

## Core loop

1. Load reagent pools
2. Build full `r1 x r2` candidate products for each series
3. Matrix warmup (shuffle both reagent columns, cycle the shorter to the longer, zip)
4. Evaluate products through `evaluators.py`
5. Assign each product score back to both reagents
6. Train one surrogate per side-group (`rf` or `ffnn_mve`)
7. Predict reagent mean/variance as available
8. Acquire unseen products with surrogate-specific strategy
10. Repeat until budget is reached

## Supported model

Top-level selector is required:

* `surrogate_model: "rf"`
* `surrogate_model: "ffnn_mve"`

`rf` behavior is unchanged:

* `RandomForestRegressor`
* `n_estimators=100`
* `max_depth=8`
* epsilon-greedy reactant selection

`ffnn_mve` behavior:

* fixed-feature feed-forward network with two heads (mean and variance)
* Gaussian NLL training loss
* variance parameterization `softplus(raw_var) + 1e-6`
* acquisition samples one score per reagent from `Normal(mu, sqrt(var))`
* selected product score is sampled `pred_r1 + pred_r2`

## Required config

Top level:

* `sampling_method: "surrogate_al"`
* `surrogate_model`
* `training_mode`
* `series`
* `num_warmup_trials`
* `max_products_to_evaluate`
* `evaluator_class_name`
* `evaluator_arg`
* `output`
* `results_filename`
* `seed`

Optional for `surrogate_model == "ffnn_mve"`:

* `ffnn_mve.hidden_dim` (default 256)
* `ffnn_mve.num_hidden_layers` (default 2)
* `ffnn_mve.dropout` (default 0.0)
* `ffnn_mve.batch_size` (default 64)
* `ffnn_mve.max_epochs` (default 50)
* `ffnn_mve.learning_rate` (default 1e-3)
* `ffnn_mve.weight_decay` (default 0.0)
* `ffnn_mve.patience` (default 10)
* `ffnn_mve.validation_fraction` (default 0.2)
* `ffnn_mve.device` (default `cpu`)

Per series:

* `series_id`
* `reaction_name`
* `reagent_file_list`
* `reaction_smarts`

## across_series config

If `training_mode == "across_series"`, require:

* `across_series_groups`

Example:
{
"r1_group_1": ["manual_2:r1", "manual_3:r1"],
"r2_group_1": ["manual_2:r2", "manual_3:r2"]
}

## Outputs

1. Results CSV

   * one row per evaluated product
   * includes step, round, phase, training_mode, surrogate_model, product_id, series_id
   * includes r1, r2, score, pred_r1, pred_r2, pred_product_score
   * includes mu_r1, var_r1, mu_r2, var_r2 and side-group labels

2. Summary file

   * seed, mode, n_series, n_total_products, n_evaluated, n_warmup, best_score, best_product_id

3. Log file

## Rules

* Reuse as much ts_rws code as possible
* Use `evaluators.py` for evaluator logic
* No silent fallbacks
* Fail loudly on malformed config, missing columns, empty pools, unsupported modes, or invalid grouping
* Only support 2-reagent reactions
* RF and FFNN_MVE acquisition paths remain explicitly separated
