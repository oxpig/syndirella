"""The warmup rule shared by surrogate AL and placement-backed Thompson sampling.

Matrix warmup: shuffle both reagent columns, cycle the shorter one up to the
length of the longer, and zip. One round therefore costs about
``max(n_r1, n_r2)`` evaluations and touches every reagent on the wide side at
least once, and every reagent on the narrow side at least ceil(n_wide/n_narrow)
times. Total warmup is ``rounds * max(n_r1, n_r2)``.

TS used to warm up differently: ``num_warmup`` trials for every reagent in every
component, which costs ``num_warmup * (n_r1 + n_r2)``. On a lopsided space the
two rules diverge badly -- on the 35 x 2278 validation target, 5 x (35 + 2278) =
11,565 against 3 x 2278 = 6,834, so TS paid 2.9x its own acquisition budget
before a single acquisition. Both samplers now use the rule below, so a budget
means the same thing whichever one you ask for.

This does not touch tabular TS (`run-tabular-ts`, via tabular_ts_sampler), which
reproduces the manuscript's numbers and keeps its own warmup.
"""

import logging
import math
import random as _random
from typing import List, Sequence, Tuple

logger = logging.getLogger(__name__)

DEFAULT_WARMUP_MATRIX_ROUNDS = 3


def matrix_warmup_round(r1_list: Sequence[str],
                        r2_list: Sequence[str],
                        rng=_random) -> List[Tuple[str, str]]:
    """One round of matrix warmup: the pairs to evaluate, in order.

    Args:
        r1_list: reagents at position 1.
        r2_list: reagents at position 2.
        rng: something with .shuffle; defaults to the stdlib random module, so a
            caller that has seeded it stays reproducible.

    Returns:
        About max(len(r1_list), len(r2_list)) (r1, r2) pairs. Empty if either
        side is empty, since there is nothing to pair.
    """
    r1 = list(r1_list)
    r2 = list(r2_list)
    if not r1 or not r2:
        return []

    n = max(len(r1), len(r2))
    rng.shuffle(r1)
    rng.shuffle(r2)
    r1_col = (r1 * math.ceil(n / len(r1)))[:n]
    r2_col = (r2 * math.ceil(n / len(r2)))[:n]
    return list(zip(r1_col, r2_col))


def estimate_warmup_cost(reagent_lists: Sequence[Sequence[str]], rounds: int) -> int:
    """What matrix warmup will cost, before paying for it.

    Counts rounds * widest side. The real figure comes out slightly lower
    because pairs already evaluated are skipped.
    """
    widest = max((len(side) for side in reagent_lists), default=0)
    return int(rounds) * widest


def warmup_cost_detail(reagent_lists: Sequence[Sequence[str]], rounds: int) -> str:
    """The parenthetical for the cost line, naming where the number came from."""
    widest = max((len(side) for side in reagent_lists), default=0)
    plural = "round" if int(rounds) == 1 else "rounds"
    return f"{rounds} {plural} x {widest} reagents on the widest side"
