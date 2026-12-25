import numpy as np
import pandas as pd
import pytest

from qcommerce.decision.compare import bootstrap_interval, d11_verdict, weekly_differences
from qcommerce.decision.newsvendor import COST_RATIOS

FOLDS = [f"2024-0{m}-01" for m in range(1, 7)]  # six weeks


def paired(factor=0.9, n_series=40, noise=0.0, seed=0):
    """Paired costs where the challenger costs `factor` x the baseline.

    factor: a number, or a function (view, cost_ratio, fold) -> number.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for view in ("in_stock", "all_days"):
        for ratio in COST_RATIOS:
            for fold in FOLDS:
                f = factor(view, ratio, fold) if callable(factor) else factor
                base = rng.gamma(2.0, size=n_series) + 0.1
                chal = base * f * (1 + noise * rng.normal(size=n_series))
                for s in range(n_series):
                    rows.append(
                        {
                            "view": view,
                            "cost_ratio": ratio,
                            "fold": fold,
                            "store_id": s,
                            "product_id": 1,
                            "n_days": 7,
                            "cost_challenger": chal[s],
                            "cost_baseline": base[s],
                        }
                    )
    return pd.DataFrame(rows)


def check(verdict, condition_prefix):
    rows = verdict[verdict["condition"].str.startswith(condition_prefix)]
    return rows["passed"].tolist()


def test_weekly_and_pooled_differences():
    diffs = weekly_differences(paired(factor=0.9))
    assert set(diffs["fold"]) == {*FOLDS, "all"}
    np.testing.assert_allclose(diffs["difference"], -0.1)


def test_bootstrap_is_reproducible_and_brackets_the_effect():
    costs = paired(factor=0.9, noise=0.2)
    one = costs[(costs.view == "in_stock") & (costs.cost_ratio == 3.0)]
    assert bootstrap_interval(one, n_boot=200, seed=1) == bootstrap_interval(
        one, n_boot=200, seed=1
    )
    lo, hi = bootstrap_interval(one, n_boot=200, seed=1)
    assert lo < -0.1 < hi < 0


def test_clear_win_passes_every_condition():
    verdict = d11_verdict(paired(factor=0.9), n_boot=200)
    assert verdict.iloc[-1]["passed"] is True
    assert check(verdict, "6.") == [None]  # the test week is checked later


def test_too_small_a_margin_fails_condition_1():
    verdict = d11_verdict(paired(factor=0.98), n_boot=200)
    assert check(verdict, "1.") == [False, False]
    assert verdict.iloc[-1]["passed"] is False


def test_winning_too_few_weeks_fails_condition_2():
    # Much cheaper in 3 weeks, slightly dearer in the other 3: pooled win, weekly loss.
    def factor(view, ratio, fold):
        return 0.8 if fold in FOLDS[:3] else 1.01

    verdict = d11_verdict(paired(factor=factor), n_boot=200)
    assert check(verdict, "1.") == [True, True]
    assert check(verdict, "2.") == [False, False]
    assert check(verdict, "3.") == [False]


def test_win_in_one_view_only_fails_condition_3():
    def factor(view, ratio, fold):
        return 0.9 if view == "in_stock" else 1.0

    verdict = d11_verdict(paired(factor=factor), n_boot=200)
    assert check(verdict, "3.") == [False]
    assert verdict.iloc[-1]["passed"] is False


def test_noisy_difference_fails_condition_4():
    verdict = d11_verdict(paired(factor=0.96, noise=1.5, n_series=30, seed=3), n_boot=300)
    assert False in check(verdict, "4.")


def test_worse_at_another_cost_ratio_fails_condition_5():
    def factor(view, ratio, fold):
        return 1.05 if ratio < 1 else 0.9

    verdict = d11_verdict(paired(factor=factor), n_boot=200)
    assert check(verdict, "5. not worse at 1:3") == [False, False]
    assert check(verdict, "5. not worse at 1:1") == [True, True]
    assert verdict.iloc[-1]["passed"] is False


def test_segment_margin_is_stricter():
    costs = paired(factor=0.96)
    assert check(d11_verdict(costs, n_boot=100), "1.") == [True, True]
    assert check(d11_verdict(costs, margin=0.05, n_boot=100), "1.") == [False, False]


def test_verdict_value_is_the_difference():
    verdict = d11_verdict(paired(factor=0.9), n_boot=100)
    first = verdict[verdict["condition"].str.startswith("1.")]
    assert first["result"].tolist() == pytest.approx([-0.1, -0.1])
