"""Exact-arithmetic census of the S2Ctrl abstract (arXiv:2612.45130).

Only numbers stated in the abstract are used as inputs:
- 1.71M trainable parameters, both foundation models frozen
- 10,000 paired episodes on LIBERO and LIBERO-Pro
- pi_0.5 average success +3.31 percentage points across four
  generalization perturbations
- +7.15 percentage points average under position and task perturbations
- in-distribution performance "comparable" (no number)
- CTSA ablation reduces harmful interventions by 90.4%
- transfers across VLMs/VLAs without retraining (no count stated)

Everything else is derived bounds or explicitly-labelled toy models.
Standard library only; this does not reproduce the original system.
"""

from fractions import Fraction
import math

TRAINABLE_PARAMS = Fraction(171, 100) * 10**6      # 1.71M
PAIRED_EPISODES = 10_000
GAIN_ALL_PP = Fraction(331, 100)                   # +3.31 pp, 4 perturbations
GAIN_POS_TASK_PP = Fraction(715, 100)              # +7.15 pp, position+task
HARMFUL_REDUCTION = Fraction(904, 1000)            # 90.4%
N_PERTURBATIONS = 4
N_POS_TASK = 2


def other_perturbations_gain_equal_weight() -> Fraction:
    """Mean gain of the two non-position/task perturbations if the four
    perturbations are equally weighted in the reported average.

    (4*3.31 - 2*7.15)/2 = -0.53 pp: the headline average is carried by
    position/task while the other two are, on average, negative.
    """
    total = N_PERTURBATIONS * GAIN_ALL_PP
    known = N_POS_TASK * GAIN_POS_TASK_PP
    return (total - known) / (N_PERTURBATIONS - N_POS_TASK)


def other_perturbations_gain(weight_pos_task: Fraction) -> Fraction:
    """Mean gain of the other perturbations when position+task episodes
    make up `weight_pos_task` of the averaged pool.

    overall = w*7.15 + (1-w)*x  =>  x = (3.31 - 7.15w)/(1-w).
    """
    w = weight_pos_task
    if not 0 <= w < 1:
        raise ValueError("weight must be in [0, 1)")
    return (GAIN_ALL_PP - GAIN_POS_TASK_PP * w) / (1 - w)


def weight_threshold_nonnegative_others() -> Fraction:
    """Largest position+task weight for which the other perturbations
    can still average >= 0: w <= 3.31/7.15 = 331/715 ~ 46.29%.

    Equal weighting (w = 1/2) exceeds this, hence the -0.53 pp above.
    """
    return GAIN_ALL_PP / GAIN_POS_TASK_PP


def rounding_interval_other_gain() -> tuple[Fraction, Fraction]:
    """Range of the equal-weight other-perturbation mean compatible
    with two-decimal rounding of 3.31 and 7.15: [-0.545, -0.515) pp.
    The negative sign is not a rounding artefact.
    """
    lo = 2 * Fraction(3305, 1000) - Fraction(7155, 1000)
    hi = 2 * Fraction(3315, 1000) - Fraction(7145, 1000)
    return lo, hi


def net_successes(gain_pp: Fraction, episodes: int) -> Fraction:
    """Net extra successes implied by a gain over `episodes` episodes."""
    return gain_pp * episodes / 100


def is_integer_count(gain_pp: Fraction, episodes: int) -> bool:
    return net_successes(gain_pp, episodes).denominator == 1


def mcnemar_z(net: int, discordant: int) -> float:
    """Toy McNemar z for paired episodes: net/sqrt(discordant)."""
    if discordant <= 0:
        raise ValueError("discordant must be positive")
    return net / math.sqrt(discordant)


def min_mcnemar_z(net: int, episodes: int) -> float:
    """Worst case: every episode discordant. For net=331 over 10,000
    paired episodes z >= 3.31 regardless of the discordant split, so
    *if* the +3.31 pp denominator is all 10,000 episodes the gain is
    significant under any pairing. The abstract does not state the
    perturbation denominator, which is exactly the gap."""
    return mcnemar_z(net, episodes)


def harmful_remaining_fraction() -> Fraction:
    """1 - 90.4% = 12/125 = 9.6% of harmful interventions remain,
    i.e. 125/12 ~ 10.42x fewer."""
    return 1 - HARMFUL_REDUCTION


def harmful_saved_pp(base_rate_pct: Fraction) -> Fraction:
    """Absolute harmful interventions saved, in percentage points of
    all interventions, given an unstated base rate. A 90.4% relative
    cut on a 1% base rate saves 0.904 pp; on 10% it saves 9.04 pp.
    The abstract gives no base rate, so the absolute benefit is
    unidentified."""
    return base_rate_pct * HARMFUL_REDUCTION


def min_exact_harmful_count() -> int:
    """Smallest pre-CTSA harmful count for which a 90.4% reduction is
    an exact integer count: remaining fraction 12/125 needs the
    denominator 125. Smaller counts only match via rounding."""
    return harmful_remaining_fraction().denominator


def baseline_ceiling_pp(gain_pp: Fraction) -> Fraction:
    """Highest baseline success compatible with the gain (<= 100%)."""
    return 100 - gain_pp


def error_reduction_fraction(baseline_pct: Fraction, gain_pp: Fraction) -> Fraction:
    """Share of baseline failures removed by the gain. +3.31 pp cuts
    6.62% of failures from a 50% baseline but 33.1% from 90%; the
    abstract states no baseline, so the relative effect is free."""
    if not 0 <= baseline_pct < 100:
        raise ValueError("baseline must be in [0, 100)")
    return gain_pp / (100 - baseline_pct)


def in_distribution_breakeven_pp(perturbed_share: Fraction) -> Fraction:
    """In-distribution regression (pp) that exactly cancels the
    perturbation gain when perturbed episodes are `perturbed_share`
    of deployment: delta = -3.31 f/(1-f). At f=0.1 a mere -0.368 pp
    hidden in "comparable" wipes out the headline gain."""
    f = perturbed_share
    if not 0 < f < 1:
        raise ValueError("share must be in (0, 1)")
    return -GAIN_ALL_PP * f / (1 - f)


def params_per_net_success() -> Fraction:
    """Toy efficiency: 1.71M trainable params / 331 net successes
    (if the gain spans all 10,000 episodes) ~ 5,166 params each."""
    net = net_successes(GAIN_ALL_PP, PAIRED_EPISODES)
    return TRAINABLE_PARAMS / net


def trainable_memory_bytes(bytes_per_param: int) -> Fraction:
    """Weights-only memory of the trainable module: 6.84 MB in FP32,
    3.42 MB in BF16. Frozen VLM/VLA sizes are not stated, so the
    trainable share of the whole system is unidentified."""
    return TRAINABLE_PARAMS * bytes_per_param


def gain_ratio_pos_task_vs_all() -> Fraction:
    """7.15/3.31 = 715/331 ~ 2.16x: the two named perturbations gain
    more than twice the four-perturbation average."""
    return GAIN_POS_TASK_PP / GAIN_ALL_PP
