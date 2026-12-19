from fplai.research.metrics import (
    differential_score,
    goals_involvement_score,
    points_per_million,
)


def test_points_per_million_uses_fpl_tenths_price():
    assert points_per_million(8.0, 100) == 0.8


def test_points_per_million_rejects_missing_or_zero_price():
    assert points_per_million(8.0, 0) is None
    assert points_per_million(None, 100) is None


def test_differential_score_rewards_low_ownership_without_exceeding_bounds():
    assert differential_score(10, 20) == 8
    assert differential_score(10, 150) == 0
    assert differential_score(10, -5) == 10
    assert differential_score(10, None) is None


def test_goals_involvement_prefers_underlying_metrics():
    score, basis = goals_involvement_score(0.4, 0.3, 9, 8)
    assert score == 0.7
    assert basis == "underlying_xg_xa"


def test_goals_involvement_labels_model_fallback():
    score, basis = goals_involvement_score(None, None, 3, 2)
    assert score == 5
    assert basis == "model_expected_attacking_points"


def test_goals_involvement_does_not_make_up_missing_metrics():
    assert goals_involvement_score(None, None) == (None, "unavailable")
