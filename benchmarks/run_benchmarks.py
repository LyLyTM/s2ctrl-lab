"""Print the seven census tables for the S2Ctrl abstract."""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2ctrl_lab.core import (  # noqa: E402
    GAIN_ALL_PP,
    GAIN_POS_TASK_PP,
    error_reduction_fraction,
    harmful_saved_pp,
    in_distribution_breakeven_pp,
    min_mcnemar_z,
    net_successes,
    other_perturbations_gain,
    rounding_interval_other_gain,
    weight_threshold_nonnegative_others,
)


def table1() -> None:
    print("== 1. Other two perturbations vs position+task weight ==")
    for pct in (10, 25, 40, 46, 50, 60, 75):
        w = Fraction(pct, 100)
        print(f"  w={pct:>3}%  other mean = {float(other_perturbations_gain(w)):+.3f} pp")
    print(f"  threshold w* = {weight_threshold_nonnegative_others()} "
          f"= {float(weight_threshold_nonnegative_others()) * 100:.2f}%")
    lo, hi = rounding_interval_other_gain()
    print(f"  equal-weight rounding interval: [{float(lo):.3f}, {float(hi):.3f}) pp")


def table2() -> None:
    print("== 2. Net successes by assumed denominator ==")
    for n in (1_000, 2_000, 2_500, 5_000, 10_000):
        print(f"  n={n:>6}  all-4 net={float(net_successes(GAIN_ALL_PP, n)):>8.2f}"
              f"  pos+task net={float(net_successes(GAIN_POS_TASK_PP, n)):>8.2f}")


def table3() -> None:
    print("== 3. Worst-case McNemar z (all episodes discordant) ==")
    for n, net in ((10_000, 331), (5_000, 166), (2_500, 83), (1_000, 33)):
        print(f"  n={n:>6} net={net:>4}  z_min={min_mcnemar_z(net, n):.2f}")


def table4() -> None:
    print("== 4. Harmful interventions saved by base rate ==")
    for base in (Fraction(1, 2), 1, 2, 5, 10, 25):
        print(f"  base={float(base):>5.1f}%  saved={float(harmful_saved_pp(base)):.3f} pp"
              f"  remaining={float(base) * 0.096:.3f}%")


def table5() -> None:
    print("== 5. Failure-share removed by baseline ==")
    for base in (30, 50, 70, 80, 90):
        a = error_reduction_fraction(Fraction(base), GAIN_ALL_PP)
        b = error_reduction_fraction(Fraction(base), GAIN_POS_TASK_PP)
        print(f"  baseline={base}%  +3.31pp cuts {float(a) * 100:5.2f}% of failures"
              f"  +7.15pp cuts {float(b) * 100:5.2f}%")


def table6() -> None:
    print("== 6. In-distribution regression that cancels the gain ==")
    for pct in (5, 10, 25, 50, 75, 90):
        f = Fraction(pct, 100)
        print(f"  perturbed share={pct:>3}%  breakeven delta="
              f"{float(in_distribution_breakeven_pp(f)):+.3f} pp")


def table7() -> None:
    print("== 7. Trainable module scale ==")
    print("  1.71M params: FP32 weights 6.84 MB, BF16 3.42 MB")
    print("  toy: 1,710,000 / 331 net successes = 5,166 params per net success")
    print("  frozen VLM/VLA sizes unstated -> trainable share unidentified")


if __name__ == "__main__":
    for fn in (table1, table2, table3, table4, table5, table6, table7):
        fn()
