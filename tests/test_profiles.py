import numpy as np
import pandas as pd
import pytest

from qcommerce.latent_demand.profiles import (
    HOURS,
    bias,
    fill_hidden_hours,
    first_available,
    hourly_profile,
    lookup_rows,
    mask_last_hours,
    shrink_profile,
    tv_distance,
    usual_level,
    wape,
)


def day(hour_sales: dict[int, float]) -> list[float]:
    """A 24-hour sales array with the given sales by clock hour."""
    s = [0.0] * 24
    for h, v in hour_sales.items():
        s[h] = v
    return s


SALES = np.array(
    [
        day({6: 1.0, 7: 3.0}),  # group a
        day({6: 3.0, 7: 1.0}),  # group a
        day({}),  # group a, zero-sales clean day
        day({5: 9.0, 22: 9.0, 10: 2.0}),  # group b: night sales outside 06:00-22:00
        day({8: 5.0}),  # group b, not clean
        day({}),  # group c: only a zero-sales day
    ]
)
CLEAN = np.array([True, True, True, True, False, True])
KEYS = pd.DataFrame({"g": ["a", "a", "a", "b", "b", "c"]})


def test_profile_is_ratio_of_sums_over_selling_hours():
    prof = hourly_profile(SALES, CLEAN, KEYS)
    assert list(prof.shares.columns) == HOURS == list(range(6, 22))
    a = prof.shares.loc["a"]
    assert a[6] == pytest.approx(0.5) and a[7] == pytest.approx(0.5)
    # Night hours (5 and 22) are not selling hours, so group b is all in hour 10.
    assert prof.shares.loc["b", 10] == pytest.approx(1.0)
    assert prof.shares.loc[["a", "b"]].sum(axis=1).tolist() == pytest.approx([1.0, 1.0])


def test_profile_counts_clean_days_only():
    prof = hourly_profile(SALES, CLEAN, KEYS)
    assert prof.n_days.to_dict() == {"a": 3, "b": 1, "c": 1}
    assert prof.total["b"] == pytest.approx(2.0)


def test_zero_sales_days_do_not_create_nan():
    prof = hourly_profile(SALES, CLEAN, KEYS)
    assert prof.shares.loc["a"].notna().all()
    assert prof.shares.loc["c"].isna().all()  # no clean sales at all: no profile


def test_global_profile_and_multi_key_index():
    overall = hourly_profile(SALES, CLEAN)
    assert overall.shares.index.tolist() == ["all"]
    assert overall.shares.loc["all"].sum() == pytest.approx(1.0)
    keys = pd.DataFrame({"store": [1, 1, 1, 2, 2, 2], "cat": [7, 7, 8, 7, 7, 7]})
    prof = hourly_profile(SALES, CLEAN, keys)
    assert prof.shares.index.names == ["store", "cat"]


def test_tv_distance():
    p = np.array([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    q = np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    assert tv_distance(p, q).tolist() == pytest.approx([0.0, 1.0])


def test_shrink_limits_and_missing_own_profile():
    own = pd.DataFrame([[1.0, 0.0], [np.nan, np.nan]], index=["x", "y"])
    prior = pd.DataFrame([[0.0, 1.0], [0.5, 0.5]], index=["x", "y"])
    n = pd.Series({"x": 10, "y": 0})
    assert shrink_profile(own, n, prior, 0).loc["x"].tolist() == [1.0, 0.0]
    assert shrink_profile(own, n, prior, 1e9).loc["x"].tolist() == pytest.approx([0, 1], abs=1e-6)
    assert shrink_profile(own, n, prior, 10).loc["x"].tolist() == pytest.approx([0.5, 0.5])
    assert shrink_profile(own, n, prior, 0).loc["y"].tolist() == [0.5, 0.5]


def test_mask_last_hours():
    m = mask_last_hours(np.array([0, 3, 16]))
    assert m.shape == (3, 16)
    assert m.sum(axis=1).tolist() == [0, 3, 16]
    assert m[1, 13:].all() and not m[1, :13].any()
    with pytest.raises(ValueError):
        mask_last_hours(np.array([17]))


def test_fill_hidden_hours_scales_to_the_days_level():
    shares = np.full((1, 16), 1 / 16)
    observed = np.full((1, 16), 2.0)  # 2 per hour, so the level is 32 a day
    hidden = mask_last_hours(np.array([4]))
    fill = fill_hidden_hours(observed, hidden, shares)
    assert fill[0, -4:].tolist() == pytest.approx([2.0] * 4)
    assert fill[0, :-4].tolist() == [0.0] * 12


def test_fill_uses_prior_when_almost_nothing_is_visible():
    shares = np.zeros((2, 16))
    shares[:, -1] = 0.99  # nearly all sales in the last hour
    shares[:, 0] = 0.01
    observed = np.zeros((2, 16))
    observed[:, 0] = 1.0
    hidden = mask_last_hours(np.array([15, 16]))
    no_prior = fill_hidden_hours(observed, hidden, shares)
    assert np.isnan(no_prior[:, -1]).all()  # visible share 0.01 and 0: unreliable
    fill = fill_hidden_hours(observed, hidden, shares, prior_level=np.array([5.0, 8.0]))
    assert fill[:, -1].tolist() == pytest.approx([5.0 * 0.99, 8.0 * 0.99])
    assert np.isfinite(fill).all()


def test_fill_blends_day_and_prior_level():
    shares = np.full((1, 16), 1 / 16)
    observed = np.full((1, 16), 2.0)  # day level 32
    hidden = mask_last_hours(np.array([8]))  # visible share 0.5
    prior = np.array([16.0])

    def level(strength):
        fill = fill_hidden_hours(observed, hidden, shares, prior_level=prior, strength=strength)
        return fill.sum() / 0.5  # hidden share is 0.5

    assert level(0) == pytest.approx(32.0)  # the day speaks for itself
    assert level(1e9) == pytest.approx(16.0)  # the series' usual level
    # Gamma-Poisson posterior mean: (visible sales + strength) / (s + strength / mu).
    assert level(8.0) == pytest.approx((16.0 + 8.0) / (0.5 + 8.0 / 16.0))


def test_missing_prior_does_not_leak_into_pure_day_scaling():
    shares = np.full((1, 16), 1 / 16)
    observed = np.full((1, 16), 2.0)
    hidden = mask_last_hours(np.array([4]))
    fill = fill_hidden_hours(observed, hidden, shares, prior_level=np.array([np.nan]), strength=0)
    assert fill[0, -4:].tolist() == pytest.approx([2.0] * 4)


def test_wape_and_bias():
    actual = np.array([2.0, 2.0])
    assert wape(actual, np.array([1.0, 3.0])) == pytest.approx(0.5)
    assert bias(actual, np.array([1.0, 3.0])) == pytest.approx(0.0)
    assert bias(actual, np.array([3.0, 3.0])) == pytest.approx(0.5)


def test_usual_level_is_mean_clean_day_selling_sales():
    level = usual_level(SALES, CLEAN, KEYS)
    # a: (4 + 4 + 0) / 3 days; b: only the clean day, night sales excluded; c: zero.
    assert level.to_dict() == pytest.approx({"a": 8 / 3, "b": 2.0, "c": 0.0})


def test_lookup_rows_and_fallback_chain():
    prof = hourly_profile(SALES, CLEAN, KEYS)
    rows = lookup_rows(prof.shares, pd.DataFrame({"g": ["b", "c", "z"]}))
    assert rows.shape == (3, 16)
    assert rows[0, 10 - 6] == pytest.approx(1.0)
    assert np.isnan(rows[1:]).all()  # c has no profile, z is unknown
    overall = np.repeat(hourly_profile(SALES, CLEAN).shares.to_numpy(), 3, axis=0)
    filled = first_available(rows, overall)
    assert np.allclose(filled[0], rows[0]) and np.allclose(filled[1:], overall[1:])
    levels = first_available(np.array([1.0, np.nan]), np.array([5.0, 6.0]))
    assert levels.tolist() == [1.0, 6.0]
