"""Small, deterministic metrics for player research.

Prices in the FPL data pipeline are expressed in tenths of a million.
Missing inputs stay missing; the helpers never invent statistics.
"""

from __future__ import annotations

from math import isfinite
from typing import Any


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def points_per_million(expected_points: Any, price_tenths: Any) -> float | None:
    """Return expected points per £1.0m; FPL price 100 means £10.0m."""
    xp = _number(expected_points)
    price = _number(price_tenths)
    if xp is None or price is None or price <= 0:
        return None
    return xp / (price / 10.0)


def differential_score(expected_points: Any, ownership_percent: Any) -> float | None:
    """Expected points weighted by the share of managers who do not own the player."""
    xp = _number(expected_points)
    ownership = _number(ownership_percent)
    if xp is None or ownership is None:
        return None
    ownership = min(100.0, max(0.0, ownership))
    return xp * (1.0 - ownership / 100.0)


def goals_involvement_score(
    xg: Any,
    xa: Any,
    projected_goal_points: Any = None,
    projected_assist_points: Any = None,
) -> tuple[float | None, str]:
    """Prefer underlying xG+xA; explicitly fall back to model return points."""
    goal_threat = _number(xg)
    assist_threat = _number(xa)
    if goal_threat is not None or assist_threat is not None:
        return (goal_threat or 0.0) + (assist_threat or 0.0), "underlying_xg_xa"
    goal_points = _number(projected_goal_points)
    assist_points = _number(projected_assist_points)
    if goal_points is not None or assist_points is not None:
        return (goal_points or 0.0) + (assist_points or 0.0), "model_expected_attacking_points"
    return None, "unavailable"
