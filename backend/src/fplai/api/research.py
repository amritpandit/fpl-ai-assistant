"""Research Studio endpoints.

These endpoints reuse the existing, season-versioned model artefacts. Optional
football-data fields are returned only when present in those artefacts.
"""

from __future__ import annotations

import json
from math import isfinite
from itertools import combinations
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query

from fplai import config
from fplai.api.cache import cache
from fplai.research.metrics import (
    differential_score,
    goals_involvement_score,
    points_per_million,
)

router = APIRouter(prefix="/api/research", tags=["research"])

_POSITION = Literal["GKP", "DEF", "MID", "FWD"]
_ALLOWED_SORTS = {
    "xp",
    "xp_per_million",
    "q0",
    "xgi",
    "price",
    "differential_score",
}
_ADVANCED_FIELDS = (
    "xg",
    "xa",
    "xgi",
    "npxg",
    "shots",
    "shots_in_box",
    "shots_on_target",
    "big_chances",
    "key_passes",
    "assists",
    "minutes",
    "starts",
    "ict_index",
    "threat",
    "creativity",
    "influence",
    "selected_by_percent",
    "news",
    "status",
    "chance_of_playing_this_round",
    "chance_of_playing_next_round",
)


def _load(name: str, *, required: bool = True):
    path = config.PROCESSED_DIR / name
    try:
        return cache.load_parquet(path)
    except FileNotFoundError as exc:
        if required:
            raise HTTPException(
                status_code=404,
                detail=f"{name} is not available; run the FPL data refresh and prediction pipeline.",
            ) from exc
        return None


def _records(frame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _season_rows(frame, season: int | None):
    if "season" not in frame.columns or season is None:
        return frame
    return frame[frame["season"] == season].copy()


def _add_optional_metadata(rows, season: int, gw: int):
    players = _load("players.parquet", required=False)
    if players is not None and "player_code" in players.columns:
        meta = _season_rows(players, season)
        wanted = [
            "web_name",
            "position",
            "team_code",
            "selected_by_percent",
            "ownership",
            "news",
            "status",
            "chance_of_playing_this_round",
            "chance_of_playing_next_round",
            "news_added",
            "expected_return_date",
            "xg",
            "xa",
            "xgi",
            "npxg",
            "shots",
            "shots_in_box",
            "shots_on_target",
            "big_chances",
            "key_passes",
            "minutes",
            "starts",
            "ict_index",
            "threat",
            "creativity",
            "influence",
        ]
        additions = [c for c in wanted if c in meta.columns and c not in rows.columns]
        if additions:
            meta = meta[["player_code", *additions]].drop_duplicates(
                "player_code", keep="last"
            )
            rows = rows.merge(meta, on="player_code", how="left")

    roster = _load("live_roster.parquet", required=False)
    if roster is not None and "player_code" in roster.columns:
        live = _season_rows(roster, season)
        wanted = [
            "news",
            "status",
            "chance_of_playing_this_round",
            "chance_of_playing_next_round",
            "news_added",
            "expected_return_date",
            "penalties_order",
            "direct_freekicks_order",
            "corners_and_indirect_freekicks_order",
        ]
        additions = [c for c in wanted if c in live.columns and c not in rows.columns]
        if additions:
            live = live[["player_code", *additions]].drop_duplicates(
                "player_code", keep="last"
            )
            rows = rows.merge(live, on="player_code", how="left")

    if "price" not in rows.columns:
        for candidate in ("now_cost", "value", "current_price"):
            if candidate in rows.columns:
                rows["price"] = rows[candidate]
                break

    if "ownership" not in rows.columns and "selected_by_percent" in rows.columns:
        rows["ownership"] = rows["selected_by_percent"]

    aliases = {
        "xg": ("expected_goals", "expected_goals_per_90"),
        "xa": ("expected_assists", "expected_assists_per_90"),
        "xgi": ("expected_goal_involvements",),
        "npxg": ("non_penalty_expected_goals",),
        "shots_in_box": ("shots_inside_box",),
        "big_chances": ("big_chances_created", "big_chances_missed"),
    }
    for target, candidates in aliases.items():
        if target not in rows.columns:
            source = next((c for c in candidates if c in rows.columns), None)
            if source is not None:
                rows[target] = rows[source]

    if "team_name" not in rows.columns and "team_code" in rows.columns:
        teams = _load("teams.parquet", required=False)
        if teams is not None and {"team_code", "name"}.issubset(teams.columns):
            teams = _season_rows(teams, season)
            names = teams.drop_duplicates("team_code", keep="last").set_index("team_code")["name"]
            rows["team_name"] = rows["team_code"].map(names)
            if "short_name" in teams.columns:
                shorts = teams.drop_duplicates("team_code", keep="last").set_index("team_code")["short_name"]
                rows["team_short"] = rows["team_code"].map(shorts)

    return rows


def _stats_frame(season: int | None, gw: int | None):
    frame = _load("predictions_gw.parquet")
    if season is None:
        season = int(frame["season"].max())
    current = frame[frame["season"] == season].copy()
    if current.empty:
        raise HTTPException(status_code=404, detail=f"No player projections for season {season}.")
    available_gws = sorted(int(value) for value in current["gw"].dropna().unique())
    if gw is None:
        gw = available_gws[0]
    rows = current[current["gw"] == gw].copy()
    if rows.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No projections for season {season}, GW{gw}. Available: {available_gws}.",
        )
    rows = _add_optional_metadata(rows, season, gw)

    if "xp_per_million" not in rows.columns:
        rows["xp_per_million"] = rows.apply(
            lambda row: points_per_million(row.get("xp"), row.get("price")), axis=1
        )
    if "differential_score" not in rows.columns:
        rows["differential_score"] = rows.apply(
            lambda row: differential_score(row.get("xp"), row.get("ownership")), axis=1
        )
    if "xgi" not in rows.columns and ("xg" in rows.columns or "xa" in rows.columns):
        xg = rows["xg"].fillna(0) if "xg" in rows.columns else 0
        xa = rows["xa"].fillna(0) if "xa" in rows.columns else 0
        rows["xgi"] = xg + xa

    return rows, season, gw, available_gws


@router.get("/metric-catalog")
def metric_catalog() -> dict[str, Any]:
    """Report which research metrics are genuinely available in processed artefacts."""
    sources: dict[str, list[str]] = {}
    for name in ("players.parquet", "player_gw.parquet", "live_roster.parquet", "predictions_gw.parquet"):
        frame = _load(name, required=False)
        sources[name] = list(frame.columns) if frame is not None else []
    all_columns = set().union(*(set(columns) for columns in sources.values()))
    return {
        "sources": sources,
        "available_research_metrics": [field for field in _ADVANCED_FIELDS if field in all_columns],
        "missing_research_metrics": [field for field in _ADVANCED_FIELDS if field not in all_columns],
        "note": "Only fields present in the configured data sources are reported as available.",
    }


@router.get("/stats")
def player_stats(
    season: int | None = Query(default=None, ge=2016, le=2035),
    gw: int | None = Query(default=None, ge=1, le=38),
    position: _POSITION | None = None,
    team_code: int | None = Query(default=None, ge=1),
    search: str | None = Query(default=None, max_length=80),
    min_xp: float | None = Query(default=None, ge=0),
    sort: str = "xp",
    order: Literal["asc", "desc"] = "desc",
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Filterable projection and research table for a single gameweek."""
    rows, season, gw, available_gws = _stats_frame(season, gw)
    if position:
        rows = rows[rows["position"] == position]
    if team_code is not None:
        rows = rows[rows["team_code"] == team_code]
    if search:
        if "web_name" in rows.columns:
            mask = rows["web_name"].astype(str).str.contains(search, case=False, na=False)
            rows = rows[mask]
        else:
            rows = rows.iloc[0:0]
    if min_xp is not None:
        rows = rows[rows["xp"] >= min_xp]

    sort_field = sort if sort in _ALLOWED_SORTS and sort in rows.columns else "xp"
    rows = rows.sort_values(
        [sort_field, "player_code"],
        ascending=[order == "asc", True],
        na_position="last",
        kind="stable",
    )
    total = len(rows)
    page = rows.iloc[offset : offset + limit].copy()
    fields = [field for field in _ADVANCED_FIELDS if field in page.columns]
    return {
        "season": season,
        "gw": gw,
        "available_gameweeks": available_gws,
        "total": total,
        "limit": limit,
        "offset": offset,
        "sort": sort_field,
        "order": order,
        "available_metrics": fields,
        "players": _records(page),
        "note": "Missing xG, xA, ownership or availability fields are not imputed.",
    }


@router.get("/goals-imminent")
def goals_imminent(
    season: int | None = Query(default=None, ge=2016, le=2035),
    gw: int | None = Query(default=None, ge=1, le=38),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Rank attacking players using underlying xG+xA where available."""
    rows, season, gw, _ = _stats_frame(season, gw)
    scores: list[dict[str, Any]] = []
    for record in _records(rows):
        score, basis = goals_involvement_score(
            record.get("xg"),
            record.get("xa"),
            record.get("xp_goals"),
            record.get("xp_assists"),
        )
        if score is None:
            continue
        record["goals_imminent_score"] = score
        record["score_basis"] = basis
        scores.append(record)
    scores.sort(key=lambda item: item["goals_imminent_score"], reverse=True)
    return {
        "season": season,
        "gw": gw,
        "basis": "underlying_xg_xa when available; otherwise model expected attacking points",
        "total": len(scores),
        "players": scores[:limit],
    }


@router.get("/team-news")
def team_news(
    season: int | None = Query(default=None, ge=2016, le=2035),
    gw: int | None = Query(default=None, ge=1, le=38),
) -> dict[str, Any]:
    """Return only sourced news/status fields present in the current player artefacts."""
    rows, season, gw, _ = _stats_frame(season, gw)
    news_fields = [
        field
        for field in (
            "news",
            "status",
            "chance_of_playing_this_round",
            "chance_of_playing_next_round",
            "news_added",
            "expected_return_date",
        )
        if field in rows.columns
    ]
    if not news_fields:
        return {
            "season": season,
            "gw": gw,
            "available": False,
            "players": [],
            "note": "The configured roster snapshot does not contain team-news fields.",
        }
    mask = rows["player_code"].isna()
    if "news" in rows.columns:
        mask = mask | rows["news"].fillna("").astype(str).str.strip().ne("")
    if "status" in rows.columns:
        mask = mask | rows["status"].fillna("a").astype(str).ne("a")
    for field in ("chance_of_playing_this_round", "chance_of_playing_next_round"):
        if field in rows.columns:
            mask = mask | (rows[field].fillna(100) < 100)
    columns = [
        field
        for field in (
            "player_code",
            "web_name",
            "team_short",
            "team_name",
            "position",
            "price",
            *news_fields,
        )
        if field in rows.columns
    ]
    return {
        "season": season,
        "gw": gw,
        "available": True,
        "fields": news_fields,
        "players": _records(rows.loc[mask, columns].sort_values("web_name", kind="stable")),
    }


@router.get("/rotation-pairs")
def rotation_pairs(
    season: int | None = Query(default=None, ge=2016, le=2035),
    horizon: int = Query(default=6, ge=1, le=10),
    limit: int = Query(default=15, ge=1, le=50),
) -> dict[str, Any]:
    """Rank two-club goalkeeper/defence rotations by modelled clean-sheet chances.

    For each gameweek the pair selects whichever club has the higher expected
    clean-sheet count. This is a club-pair research aid, not a player-level XI solve.
    """
    fixtures = _load("team_fixtures.parquet")
    if season is None:
        season = int(fixtures["season"].max())
    fixtures = fixtures[fixtures["season"] == season].copy()
    required = {"gw", "home_team_code", "away_team_code", "p_cs_home", "p_cs_away"}
    if not required.issubset(fixtures.columns):
        raise HTTPException(
            status_code=422,
            detail="team_fixtures.parquet lacks the clean-sheet probability fields required for rotation analysis.",
        )

    predictions = _load("predictions_gw.parquet", required=False)
    if predictions is not None and "season" in predictions.columns:
        upcoming = predictions.loc[predictions["season"] == season, "gw"]
        start_gw = int(upcoming.min()) if not upcoming.empty else None
    else:
        start_gw = None
    if start_gw is not None:
        fixtures = fixtures[fixtures["gw"] >= start_gw]
    gameweeks = sorted(int(value) for value in fixtures["gw"].dropna().unique())[:horizon]
    fixtures = fixtures[fixtures["gw"].isin(gameweeks)]

    team_week: dict[int, dict[int, float]] = {}
    for row in fixtures.itertuples(index=False):
        gw_value = int(row.gw)
        home = int(row.home_team_code)
        away = int(row.away_team_code)
        home_probability = getattr(row, "p_cs_home", None)
        away_probability = getattr(row, "p_cs_away", None)
        try:
            home_value = float(home_probability)
        except (TypeError, ValueError):
            home_value = float("nan")
        try:
            away_value = float(away_probability)
        except (TypeError, ValueError):
            away_value = float("nan")
        if isfinite(home_value) and home_value >= 0:
            team_week.setdefault(home, {}).setdefault(gw_value, 0.0)
            team_week[home][gw_value] += home_value
        if isfinite(away_value) and away_value >= 0:
            team_week.setdefault(away, {}).setdefault(gw_value, 0.0)
            team_week[away][gw_value] += away_value

    teams = _load("teams.parquet", required=False)
    team_names: dict[int, str] = {}
    if teams is not None and {"team_code", "name"}.issubset(teams.columns):
        teams = _season_rows(teams, season)
        team_names = {
            int(row.team_code): str(row.name)
            for row in teams.drop_duplicates("team_code", keep="last").itertuples(index=False)
        }

    ranked: list[dict[str, Any]] = []
    team_codes = sorted(team_week)
    for first, second in combinations(team_codes, 2):
        weekly = []
        total = 0.0
        for gw_value in gameweeks:
            first_cs = team_week[first].get(gw_value, 0.0)
            second_cs = team_week[second].get(gw_value, 0.0)
            selected = first if first_cs >= second_cs else second
            selected_value = max(first_cs, second_cs)
            total += selected_value
            weekly.append(
                {
                    "gw": gw_value,
                    "selected_team_code": selected,
                    "selected_team": team_names.get(selected, str(selected)),
                    "expected_clean_sheets": round(selected_value, 4),
                }
            )
        ranked.append(
            {
                "team_codes": [first, second],
                "teams": [team_names.get(first, str(first)), team_names.get(second, str(second))],
                "expected_clean_sheets": round(total, 4),
                "average_per_gameweek": round(total / len(gameweeks), 4) if gameweeks else 0.0,
                "weekly_rotation": weekly,
            }
        )
    ranked.sort(key=lambda item: item["expected_clean_sheets"], reverse=True)
    return {
        "season": season,
        "gameweeks": gameweeks,
        "horizon": horizon,
        "pairs": ranked[:limit],
        "method": "For each gameweek, select the club with the higher sum of modelled clean-sheet probabilities.",
    }
