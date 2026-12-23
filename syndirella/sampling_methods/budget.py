"""Turning a --budget into a post-warmup evaluation count.

`--budget` accepts either a fraction of the reactive product space, after
unreactive reagents are dropped (0 < budget <= 1), or an absolute number of
products (budget > 1). Both mean the same thing, namely how many products to
score *after* warmup. Warmup is charged on top of it, never taken out of it,
which follows the reference TS implementation -- upstream keeps
`num_warmup_trials` and `num_ts_iterations` as independent knobs and never
deducts one from the other.

A value of exactly 1 is the whole space, not one product. That edge is the price
of letting one flag carry both meanings; it is documented in --help and stated
in the log line every run prints.
"""

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_BUDGET_FRACTION = 0.05


def resolve_budget(budget: Optional[float], n_total: int) -> int:
    """How many products to score after warmup.

    Args:
        budget: a fraction in (0, 1], an absolute count > 1, or None for the
            default fraction.
        n_total: size of the reactive product space, after unreactive
            reagents are dropped.

    Returns:
        A post-warmup evaluation count, at least 1 and never more than n_total.
    """
    if n_total <= 0:
        raise ValueError(f"Cannot size a budget against an empty product space (n_total={n_total}).")

    if budget is None:
        budget = DEFAULT_BUDGET_FRACTION

    budget = float(budget)
    if budget <= 0:
        raise ValueError(f"--budget must be positive, got {budget}.")

    if budget <= 1:
        count = max(1, int(round(budget * n_total)))
    else:
        if abs(budget - round(budget)) > 1e-9:
            raise ValueError(
                f"--budget above 1 is an absolute number of products and must be a whole "
                f"number, got {budget}. For a fraction of the space, pass a value in (0, 1]."
            )
        count = int(round(budget))

    if count > n_total:
        logger.warning(
            "--budget asks for %d products but the space holds only %d; scoring all of them.",
            count, n_total,
        )
        count = n_total
    return count


def budget_from_config(cfg: Dict[str, Any], n_total: int) -> int:
    """resolve_budget for a config dict, honouring an explicit absolute cap.

    `max_products_to_evaluate` is a different quantity -- a hard cap on *all*
    evaluations, warmup included -- and is not read here.
    """
    return resolve_budget(cfg.get("budget"), n_total)


def describe_cost(budget_count: int, warmup_estimate: int, n_total: int, warmup_detail: str) -> str:
    """One line saying what a run will actually place.

    Reporting the budget alone understates the cost, because warmup is paid on
    top of it. Every sampling run prints this before it starts.
    """
    total = budget_count + warmup_estimate
    return (
        f"Budget {budget_count} evaluations ({100.0 * budget_count / n_total:.2f}% of the space) "
        f"for acquisition, plus about {warmup_estimate} for warmup ({warmup_detail}): "
        f"roughly {total} placements in total, {100.0 * total / n_total:.2f}% of the space. "
        f"--budget is the post-warmup count; warmup is charged on top of it, not taken out of it."
    )
