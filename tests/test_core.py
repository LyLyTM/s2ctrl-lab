import math
from fractions import Fraction

from s2ctrl_lab.core import (
    GAIN_ALL_PP,
    GAIN_POS_TASK_PP,
    baseline_ceiling_pp,
    error_reduction_fraction,
    gain_ratio_pos_task_vs_all,
    harmful_remaining_fraction,
    harmful_saved_pp,
    in_distribution_breakeven_pp,
    is_integer_count,
    min_exact_harmful_count,
    min_mcnemar_z,
    net_successes,
    other_perturbations_gain,
    other_perturbations_gain_equal_weight,
    params_per_net_success,
    rounding_interval_other_gain,
    trainable_memory_bytes,
    weight_threshold_nonnegative_others,
)


def test_other_perturbations_negative_equal_weight():
    assert other_perturbations_gain_equal_weight() == Fraction(-53, 100)


def test_other_gain_weighted_formula():
    assert other_perturbations_gain(Fraction(1, 2)) == Fraction(-53, 100)
    assert other_perturbations_gain(Fraction(0)) == GAIN_ALL_PP
    assert other_perturbations_gain(Fraction(1, 4)) == Fraction(203, 100)


def test_weight_threshold():
    w = weight_threshold_nonnegative_others()
    assert w == Fraction(331, 715)
    assert abs(float(w) - 0.4629) < 1e-3
    assert other_perturbations_gain(w) == 0


def test_rounding_interval_stays_negative():
    lo, hi = rounding_interval_other_gain()
    assert lo == Fraction(-545, 1000)
    assert hi == Fraction(-515, 1000)
    assert hi < 0


def test_net_successes_full_denominator():
    assert net_successes(GAIN_ALL_PP, 10_000) == 331
    assert is_integer_count(GAIN_ALL_PP, 10_000)


def test_pos_task_half_denominator_not_integer():
    # +7.15% of 5,000 = 357.5: the position+task pool is not exactly
    # half of 10,000, or the figure is a rounded average of averages.
    assert net_successes(GAIN_POS_TASK_PP, 5_000) == Fraction(715, 2)
    assert not is_integer_count(GAIN_POS_TASK_PP, 5_000)
    assert is_integer_count(GAIN_POS_TASK_PP, 2_000)


def test_mcnemar_worst_case():
    assert math.isclose(min_mcnemar_z(331, 10_000), 3.31)
    # significance at z=1.96 needs discordant < ~28,520 > 10,000
    assert (331 / 1.96) ** 2 > 10_000


def test_harmful_remaining():
    assert harmful_remaining_fraction() == Fraction(12, 125)
    assert min_exact_harmful_count() == 125


def test_harmful_saved_depends_on_base_rate():
    assert harmful_saved_pp(Fraction(1)) == Fraction(904, 1000)
    assert harmful_saved_pp(Fraction(10)) == Fraction(904, 100)


def test_baseline_ceilings():
    assert baseline_ceiling_pp(GAIN_ALL_PP) == Fraction(9669, 100)
    assert baseline_ceiling_pp(GAIN_POS_TASK_PP) == Fraction(9285, 100)


def test_error_reduction_baseline_dependence():
    assert error_reduction_fraction(Fraction(50), GAIN_ALL_PP) == Fraction(331, 5000)
    assert error_reduction_fraction(Fraction(90), GAIN_ALL_PP) == Fraction(331, 1000)
    assert error_reduction_fraction(Fraction(80), GAIN_POS_TASK_PP) == Fraction(143, 400)


def test_in_distribution_breakeven():
    assert in_distribution_breakeven_pp(Fraction(1, 2)) == -GAIN_ALL_PP
    assert in_distribution_breakeven_pp(Fraction(1, 10)) == Fraction(-331, 900)
    assert abs(float(in_distribution_breakeven_pp(Fraction(1, 10))) + 0.368) < 1e-3


def test_params_per_net_success():
    assert params_per_net_success() == Fraction(1_710_000, 331)
    assert 5166 < float(params_per_net_success()) < 5167


def test_trainable_memory():
    assert trainable_memory_bytes(4) == 6_840_000
    assert trainable_memory_bytes(2) == 3_420_000


def test_gain_ratio():
    assert gain_ratio_pos_task_vs_all() == Fraction(715, 331)
    assert float(gain_ratio_pos_task_vs_all()) > 2


def test_invalid_inputs():
    for fn in (lambda: other_perturbations_gain(Fraction(1)),
               lambda: in_distribution_breakeven_pp(Fraction(0)),
               lambda: error_reduction_fraction(Fraction(100), GAIN_ALL_PP)):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    assert math.isclose(float(GAIN_POS_TASK_PP), 7.15)
