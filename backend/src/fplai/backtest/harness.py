"""Walk-forward policy backtester: replay a season GW by GW (MODEL_DESIGN_INPUTS §7).

For each backtested GW ``t`` the harness (a) obtains xP predictions for GWs ``t..t+H-1``
from model artifacts, (b) solves the weekly plan with the stage-3 MILP
(:func:`fplai.optimizer.milp.solve_plan`) against the rolled-forward squad state, (c)
applies REALIZED points from ``player_gw`` to the chosen XI/captain/bench with the real
autosub + vice-captain rules (FPL_KNOWLEDGE §1.5/§1.4), subtracts hits, and (d) rolls all
state forward: squad, bank with sell-price arithmetic (:func:`fplai.rules.sell_price`) on
realized price movements (``player_gw.value``), the FT bank
(:func:`fplai.rules.next_free_transfers`), and the chip inventory.

Prediction modes (the §7.1 walk-forward requirement, labelled on the result)
---------------------------------------------------------------------------
* **coarse-pretrained** (``retrain_every=None``, the default): ONE artifact set (from
  ``BacktestParams.models_dir``, default ``config.MODELS_DIR``) is reused for every GW.
  Features per target GW still only use matches strictly before that GW (enforced by
  ``features/windows.py``), but the artifacts must have been trained strictly before the
  backtested window for the season points to be honest — the harness reads the artifact
  ``manifest.json`` and emits a loud ``leakage_warnings`` entry when the train window
  overlaps the backtest (the §7.2 trap 5 "own-model feedback" check).
* **retrain-every-N** (``retrain_every=N``): artifacts are retrained with
  ``pipeline.run_train(before_season=season, before_gw=block_start)`` at every N-GW block
  boundary (cached under ``<models_dir>/backtest/``; SLOW — ~70 s per retrain). All
  predictions consumed by decisions inside a block come from that block's artifacts, so
  every decision at GW ``t`` uses artifacts trained strictly before ``t``.

Remaining leakage caveats (documented, and repeated in ``BacktestResult.leakage_warnings``)
-------------------------------------------------------------------------------------------
* **Historical schedule/roster reconstruction**: each decision snapshot masks all
  current-season results and availability observations from that GW onward, then builds
  future player-fixture shells from each player's last observed pre-decision appearance.
  The final historical fixture schedule is used because dated schedule revisions are not
  archived, and new signings/debutants without a prior match row can be absent from the
  reconstructed pool. These are data-coverage limits, not model look-ahead in match
  outcomes; they are repeated in BacktestResult.leakage_warnings.
* **Closing odds**: the odds blend uses closing odds that can post-date a GW deadline
  (STATUS.md caveat 4), so ``BacktestParams.use_odds`` defaults to ``False`` here.

Chip policy (light forced sweep, per the stage-4 brief)
-------------------------------------------------------
Every weekly base solve runs with ``no_chips=True`` (small model, fast). A chip is only
*evaluated* when a cheap heuristic trigger fires, and then via at most
``max_chip_solves_per_gw`` (default 2) extra forced-chip-now solves compared against the
base objective; the chip is played when the delta exceeds ``chip_play_margin``. Triggers:

* **BB**: base plan's bench xP this GW >= ``bb_bench_ev_threshold``, or a DGW this GW
  (any ``n_fixtures >= 2`` row), or the instance is within ``chip_expiry_within`` GWs of
  its window end.
* **TC**: top xP this GW >= ``tc_captain_xp_threshold``, or DGW this GW, or near expiry.
* **WC**: base plan takes >= ``wc_hit_points_trigger`` hit points this GW, or near expiry.
* **FH**: >= ``fh_blank_squad_threshold`` owned players without an xP row this GW (blank
  GW proxy), or near expiry.

This deliberately trades a little chip-timing optimality for a ~2-solves-per-GW budget
(the full ``optimizer.chips.chip_ev_curves`` sweep is the accurate-but-slow alternative).
Because base solves ban chips, the solver never *plans ahead* for a chip week — a further
documented approximation of the light version.

Baselines (run in the same replay loop) and reference constants (§7.3 metric 3)
-------------------------------------------------------------------------------
* ``last5``: last-5-average realized points as xP (the §6 "Last-5 baseline"), same solver,
  same chip policy (DGW triggers disabled — the frame has no fixture counts).
* ``set_and_forget``: initial None-state solve, then no transfers/chips ever; the XI and
  bench stay fixed and only the captain re-picks each GW (highest model xP in the XI);
  real autosubs still apply.
* Reference constants :data:`AVERAGE_MANAGER_POINTS` / :data:`TOP_10K_POINTS` (sources in
  their comments) are attached to every result for context.

Performance: per-GW no-chips solves with tight settings (default 15 s limit, 1% gap,
default §3.5 pool pruning, horizon 5) — a 38-GW season replay (model + both baselines)
lands in roughly the 10-20 minute bracket on a laptop. Use ``gws=range(a, b)`` subsets
for anything iterative. Everything is deterministic for fixed seeds/params.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from fplai import rules
from fplai.optimizer.autosubs import FORMATION_MIN
from fplai.optimizer.milp import (
    INITIAL_BUDGET,
    InfeasiblePlanError,
    PlanResult,
    SolveParams,
    solve_plan,
)
from fplai.optimizer.state import OwnedPlayer, SquadState, all_chip_ids, chip_instance_for

logger = logging.getLogger(__name__)

__all__ = [
    "AVERAGE_MANAGER_POINTS",
    "TOP_10K_POINTS",
    "BacktestParams",
    "BacktestResult",
    "GwLedger",
    "PolicyLedger",
    "ScoredGw",
    "apply_autosubs",
    "compute_decision_quality_metrics",
    "compute_xp_metrics",
    "last5_xp_frame",
    "replay",
    "run",
    "run_backtest",
    "score_gw",
]

# --------------------------------------------------------------------------------------
# Reference constants (§7.3 metric 3 — decision quality anchors)
# --------------------------------------------------------------------------------------

#: MODEL_DESIGN_INPUTS §7.3: "average human ≈ 2,200-2,300 pts" per season. Midpoint.
AVERAGE_MANAGER_POINTS: int = 2250

#: MODEL_DESIGN_INPUTS §7.3: "top-10k ≈ 2,550-2,700 (varies by season)". Midpoint.
TOP_10K_POINTS: int = 2625

#: MODEL_DESIGN_INPUTS §7.3: hindsight optimum ≈ 4,984 — AlpsCode's perfect-foresight
#: solve of 2019-20 (alpscode.com hindsight-optimization post). Unreachable variance.
HINDSIGHT_OPTIMUM_POINTS_2019: int = 4984

_CHIP_KINDS: tuple[str, ...] = ("wc", "fh", "bb", "tc")
_OUTFIELD_ORDER: tuple[str, ...] = ("DEF", "MID", "FWD")  # team-sheet order tie-break
_LAST_GW: int = 38

#: Return categories for xP-accuracy metrics (§6/§7.3): name -> (lo, hi) realized points.
RETURN_CATEGORIES: dict[str, tuple[int, int]] = {
    "zeros": (0, 0),
    "blanks": (1, 2),
    "tickers": (3, 4),
    "haulers": (5, 10**9),
}


# 2025-26 matched-row predicted-xP bands. Diagnostic calibration pilot for the
# 2026-27 holdout only; never fed into the optimizer or live prediction bundle.
_XP_CALIBRATION_SOURCE_SEASON = 2025
_XP_CALIBRATION_X: tuple[float, ...] = (
    0.1589, 1.4897, 2.8734, 4.6817, 6.8074, 9.1612,
)
_XP_CALIBRATION_Y: tuple[float, ...] = (
    0.1777, 1.6346, 2.9752, 4.1451, 5.2849, 6.4000,
)
_XP_CALIBRATION_SOURCE_N: tuple[int, ...] = (17753, 3451, 6303, 1296, 172, 40)


def _apply_xp_calibration(values: Sequence[float] | pd.Series) -> Any:
    """Apply frozen 2025-26 piecewise-linear xP mapping (diagnostic only)."""
    import numpy as np

    raw = np.asarray(values, dtype="float64")
    knots_x = np.asarray(_XP_CALIBRATION_X, dtype="float64")
    knots_y = np.asarray(_XP_CALIBRATION_Y, dtype="float64")
    calibrated = np.interp(raw, knots_x, knots_y)
    left_slope = (knots_y[1] - knots_y[0]) / (knots_x[1] - knots_x[0])
    right_slope = (knots_y[-1] - knots_y[-2]) / (knots_x[-1] - knots_x[-2])
    left = raw < knots_x[0]
    right = raw > knots_x[-1]
    calibrated[left] = knots_y[0] + (raw[left] - knots_x[0]) * left_slope
    calibrated[right] = knots_y[-1] + (raw[right] - knots_x[-1]) * right_slope
    return np.maximum(calibrated, 0.0)


def _xp_calibration_pilot(matched: pd.DataFrame) -> dict[str, Any]:
    """Compare raw vs frozen 2025 calibration on a later matched-row holdout."""
    import numpy as np
    from scipy.stats import spearmanr

    predicted = matched["xp"].to_numpy(dtype="float64")
    actual = matched["total_points"].to_numpy(dtype="float64")
    calibrated = _apply_xp_calibration(predicted)

    def metrics(values: Any) -> dict[str, float | None]:
        error = values - actual
        correlation = None
        if len(values) >= 3 and np.unique(values).size > 1 and np.unique(actual).size > 1:
            rho = spearmanr(values, actual).statistic
            correlation = round(float(rho), 4) if np.isfinite(rho) else None
        return {
            "mae": round(float(np.mean(np.abs(error))), 4) if len(error) else None,
            "rmse": round(float(np.sqrt(np.mean(error**2))), 4) if len(error) else None,
            "mean_bias": round(float(np.mean(error)), 4) if len(error) else None,
            "spearman": correlation,
        }

    raw_metrics = metrics(predicted)
    calibrated_metrics = metrics(calibrated)
    raw_mae, calibrated_mae = raw_metrics["mae"], calibrated_metrics["mae"]
    raw_rmse, calibrated_rmse = raw_metrics["rmse"], calibrated_metrics["rmse"]
    return {
        "source_season": _XP_CALIBRATION_SOURCE_SEASON,
        "method": "piecewise-linear interpolation of matched-row predicted-xP band means",
        "applied_to_strategy": False,
        "matched_rows": int(len(matched)),
        "raw": raw_metrics,
        "calibrated": calibrated_metrics,
        "mae_improvement": round(float(raw_mae - calibrated_mae), 4)
        if raw_mae is not None and calibrated_mae is not None else None,
        "rmse_improvement": round(float(raw_rmse - calibrated_rmse), 4)
        if raw_rmse is not None and calibrated_rmse is not None else None,
        "calibration_knots": [
            {"mean_predicted_xp": x, "mean_realized_points": y, "source_rows": n}
            for x, y, n in zip(_XP_CALIBRATION_X, _XP_CALIBRATION_Y,
                               _XP_CALIBRATION_SOURCE_N, strict=True)
        ],
        "note": (
            "Diagnostic only: fitted from 2025-26 matched player-GW bands and evaluated "
            "on a later season. Corrected xP values are not used by the optimizer, "
            "strategy replay, or live predictions."
        ),
    }


# --------------------------------------------------------------------------------------
# Parameters and result models
# --------------------------------------------------------------------------------------


class BacktestParams(BaseModel):
    """Policy + engineering knobs of the walk-forward backtest (module docstring)."""

    model_config = ConfigDict(frozen=True)

    horizon: int = Field(default=5, ge=1, le=15, description="Planning horizon per solve")
    time_limit_s: float = Field(default=15.0, gt=0.0, description="Per-solve MILP limit")
    mip_rel_gap: float = Field(default=0.01, ge=0.0, description="Per-solve MIP gap")
    seed: int = Field(default=0, ge=0)
    use_odds: bool = Field(
        default=False,
        description="Blend closing odds into team predictions (leaky pre-2026; see docstring)",
    )
    models_dir: Path | None = Field(
        default=None, description="Artifact root (default config.MODELS_DIR)"
    )
    solver_overrides: dict[str, Any] = Field(
        default_factory=dict, description="Extra SolveParams fields layered on the defaults"
    )
    # chip policy (light forced sweep)
    evaluate_chips: bool = True
    max_chip_solves_per_gw: int = Field(default=2, ge=0)
    chip_play_margin: float = Field(default=1.5, ge=0.0)
    bb_bench_ev_threshold: float = 10.0
    tc_captain_xp_threshold: float = 8.0
    wc_hit_points_trigger: int = 8
    fh_blank_squad_threshold: int = 4
    chip_expiry_within: int = Field(default=3, ge=0)
    # baselines
    run_baselines: bool = True
    last5_window: int = Field(default=5, ge=1)


class GwLedger(BaseModel):
    """One gameweek of a replayed policy. Player fields are ``player_code`` values."""

    gw: int
    points: int = Field(description="Net banked points (gross - hit_points)")
    gross_points: int = Field(description="XI + captain (+chip) points before hits")
    bench_points: int = Field(description="Realized points left on the bench (0 on BB)")
    hit_points: int
    n_transfers: int
    transfers_in: list[int] = []
    transfers_out: list[int] = []
    chip: str | None = None
    bank: int = Field(description="After this GW's transfers, £0.1m units")
    squad_value: int = Field(description="Owned squad at current prices, £0.1m units")
    team_value: int = Field(description="bank + owned squad at SELL prices, £0.1m units")
    free_transfers: int | None = Field(
        description="FTs going into this GW; None = unlimited (initial build)"
    )
    captain: int | None = None
    vice: int | None = None
    effective_captain: int | None = Field(
        default=None, description="Who the multiplier landed on (None = neither played)"
    )
    captain_points: int = Field(default=0, description="Effective captain pts x multiplier")
    captain_success: bool = Field(
        default=False, description="Effective captain was the (joint-)top scorer of the XI"
    )
    autosubs: list[tuple[int, int]] = Field(
        default_factory=list, description="(starter out, bench in) pairs applied at lockdown"
    )
    lineup: list[int] = Field(
        default_factory=list,
        description="Players whose points counted: final XI after autosubs (all 15 on BB)",
    )
    squad: list[int] = Field(
        default_factory=list, description="Owned (permanent) squad after transfers"
    )
    expected_points: float = Field(default=0.0, description="Solver xP for this GW")
    solve_seconds: float = 0.0


class PolicyLedger(BaseModel):
    """A replayed policy: per-GW ledger rows plus season totals."""

    name: str
    description: str = ""
    rows: list[GwLedger] = []
    total_points: int = 0
    total_gross_points: int = 0
    total_hit_points: int = 0
    total_transfers: int = 0
    chips_played: list[str] = []


class BacktestResult(BaseModel):
    """Season replay output: policies, references, xP-accuracy metrics, provenance."""

    season: int
    gws: list[int]
    mode: str = Field(description='"coarse-pretrained" | "retrain-every-N" | "injected"')
    params: dict[str, Any] = {}
    policies: dict[str, PolicyLedger] = {}
    references: dict[str, int] = {}
    metrics: dict[str, Any] = {}
    leakage_warnings: list[str] = []
    artifact_train_window: dict[str, Any] | None = None

    def totals(self) -> dict[str, int]:
        """Season points per policy."""
        return {name: ledger.total_points for name, ledger in self.policies.items()}

    def to_frame(self) -> pd.DataFrame:
        """Scalar ledger columns as one tidy frame (one row per policy per GW)."""
        records: list[dict[str, Any]] = []
        for name, ledger in self.policies.items():
            for row in ledger.rows:
                records.append(
                    {
                        "season": self.season,
                        "policy": name,
                        "gw": row.gw,
                        "points": row.points,
                        "gross_points": row.gross_points,
                        "bench_points": row.bench_points,
                        "hit_points": row.hit_points,
                        "n_transfers": row.n_transfers,
                        "chip": row.chip,
                        "bank": row.bank,
                        "squad_value": row.squad_value,
                        "team_value": row.team_value,
                        "free_transfers": row.free_transfers,
                        "captain": row.captain,
                        "captain_points": row.captain_points,
                        "captain_success": row.captain_success,
                        "n_autosubs": len(row.autosubs),
                        "expected_points": row.expected_points,
                        "solve_seconds": row.solve_seconds,
                    }
                )
        return pd.DataFrame.from_records(records)

    def save(self, out_dir: Path) -> dict[str, Path]:
        """Write ``result.json`` (full detail) + ``ledger.parquet`` (tidy frame)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {"result": out / "result.json", "ledger": out / "ledger.parquet"}
        paths["result"].write_text(self.model_dump_json(indent=1))
        self.to_frame().to_parquet(paths["ledger"], index=False)
        return paths


# --------------------------------------------------------------------------------------
# Realized-data access (points, minutes, deadline prices)
# --------------------------------------------------------------------------------------

_REALIZED_COLUMNS = ("gw", "player_code", "minutes", "total_points", "value", "position",
                     "team_code")


class _Realized:
    """Per-GW realized outcomes and deadline-time prices for one season's ``player_gw``."""

    def __init__(self, season_pg: pd.DataFrame, season: int) -> None:
        missing = set(_REALIZED_COLUMNS) - set(season_pg.columns)
        if missing:
            raise ValueError(f"player_gw is missing columns: {sorted(missing)}")
        self.season = season
        self._df = season_pg.sort_values(["gw", "player_code"], kind="stable").reset_index(
            drop=True
        )
        self._ctx_cache: dict[int, dict[int, tuple[int, str, int]]] = {}
        self._pts_cache: dict[int, dict[int, int]] = {}
        self._min_cache: dict[int, dict[int, int]] = {}

    def context_at(self, t: int) -> dict[int, tuple[int, str, int]]:
        """``player_code -> (value, position, team_code)`` from the latest row with gw <= t.

        ``player_gw.value`` is the price snapshot for that GW (known at its deadline), so
        using the row AT ``t`` for decisions at ``t`` is deadline-safe (§7.2 trap 1).
        """
        if t not in self._ctx_cache:
            sub = self._df[self._df["gw"] <= t].groupby("player_code", sort=False).tail(1)
            self._ctx_cache[t] = {
                int(r.player_code): (int(r.value), str(r.position), int(r.team_code))
                for r in sub.itertuples()
            }
        return self._ctx_cache[t]

    def value_at(self, code: int, t: int) -> int | None:
        """Last known price of ``code`` at GW ``t`` (0.1m units), or None if never seen."""
        entry = self.context_at(t).get(code)
        return entry[0] if entry is not None else None

    def gw_points(self, t: int) -> dict[int, int]:
        """Realized FPL points per player for GW ``t`` (players absent -> not in the map)."""
        if t not in self._pts_cache:
            sub = self._df[self._df["gw"] == t]
            self._pts_cache[t] = {
                int(p): int(v) for p, v in zip(sub["player_code"], sub["total_points"])
            }
        return self._pts_cache[t]

    def gw_minutes(self, t: int) -> dict[int, int]:
        """Realized minutes per player for GW ``t``."""
        if t not in self._min_cache:
            sub = self._df[self._df["gw"] == t]
            self._min_cache[t] = {
                int(p): int(v) for p, v in zip(sub["player_code"], sub["minutes"])
            }
        return self._min_cache[t]


def _prices_frame(
    realized: _Realized,
    t: int,
    universe: set[int],
    fallback: pd.DataFrame | None,
    owned_meta: Mapping[int, tuple[int, str, int]],
) -> pd.DataFrame:
    """Solver prices frame at GW ``t``: ``player_code, price, position, team_code``.

    Prices come from the latest ``player_gw.value`` at or before ``t``; players without a
    realized row yet fall back to the predictions frame's price/position/team columns
    (when present), then to ``owned_meta`` (price/position/club captured when a squad
    member was bought) so owned players can always be valued.
    """
    ctx = realized.context_at(t)
    rows: list[dict[str, int | str]] = []
    missing: list[int] = []
    for code in sorted(universe):
        entry = ctx.get(code)
        if entry is not None:
            value, pos, club = entry
            rows.append({"player_code": code, "price": value, "position": pos,
                         "team_code": club})
        else:
            missing.append(code)
    fb_cols = {"player_code", "price", "position", "team_code"}
    if missing and fallback is not None and fb_cols <= set(fallback.columns):
        fb = fallback[fallback["player_code"].isin(missing)].dropna(subset=["price"])
        fb = fb.sort_values("gw").groupby("player_code", sort=False).head(1)
        for r in fb.itertuples():
            rows.append(
                {"player_code": int(r.player_code), "price": int(r.price),
                 "position": str(r.position), "team_code": int(r.team_code)}
            )
            missing.remove(int(r.player_code))
    for code in list(missing):
        if code in owned_meta:
            price, pos, club = owned_meta[code]
            rows.append({"player_code": code, "price": price, "position": pos,
                         "team_code": club})
            missing.remove(code)
    if missing:
        logger.warning("GW%d: %d unpriceable players dropped from the pool", t, len(missing))
    return pd.DataFrame(rows, columns=["player_code", "price", "position", "team_code"])


# --------------------------------------------------------------------------------------
# Realized scoring: autosubs (FPL_KNOWLEDGE §1.5), captaincy (§1.4), chips
# --------------------------------------------------------------------------------------


def apply_autosubs(
    lineup: Sequence[int],
    bench_order: Sequence[int],
    positions: Mapping[int, str],
    minutes: Mapping[int, int],
) -> tuple[list[int], list[tuple[int, int]]]:
    """Deterministic lockdown autosubs per FPL_KNOWLEDGE §1.5.

    * A starter with 0 minutes in the GW is replaced by the highest-priority bench player
      whose entry keeps the formation legal (GKP exactly 1, DEF >= 3, MID >= 2, FWD >= 1).
    * The starting GK is only ever replaced by the bench GK (and vice versa).
    * Players who played but scored <= 0 points are NOT substituted.
    * Position-order tie-break (DEF -> MID -> FWD, then lineup order) mirrors
      ``optimizer.autosubs`` — team-sheet order at position granularity.

    Returns ``(final_xi, [(starter_out, bench_in), ...])``. ``bench_order`` is slot order
    (reserve GK first); an empty bench (BB week) returns the lineup unchanged.
    """
    xi = list(lineup)
    subs: list[tuple[int, int]] = []
    if not bench_order:
        return xi, subs

    bench_gks = [c for c in bench_order if positions[c] == "GKP"]
    outfield_bench = [c for c in bench_order if positions[c] != "GKP"]

    start_gk = next((c for c in xi if positions[c] == "GKP"), None)
    if start_gk is not None and minutes.get(start_gk, 0) == 0 and bench_gks:
        bench_gk = bench_gks[0]
        if minutes.get(bench_gk, 0) > 0:
            xi[xi.index(start_gk)] = bench_gk
            subs.append((start_gk, bench_gk))

    for bench_player in outfield_bench:
        if minutes.get(bench_player, 0) == 0:
            continue
        counts = Counter(positions[c] for c in xi)
        b_pos = positions[bench_player]
        replaced = False
        for pos in _OUTFIELD_ORDER:
            if replaced:
                break
            new_counts = dict(counts)
            new_counts[pos] = new_counts.get(pos, 0) - 1
            new_counts[b_pos] = new_counts.get(b_pos, 0) + 1
            if any(new_counts.get(p, 0) < FORMATION_MIN[p] for p in _OUTFIELD_ORDER):
                continue
            for starter in [c for c in lineup if c in xi and positions[c] == pos]:
                if minutes.get(starter, 0) != 0:
                    continue
                xi[xi.index(starter)] = bench_player
                subs.append((starter, bench_player))
                replaced = True
                break
    return xi, subs


@dataclass(frozen=True, slots=True)
class ScoredGw:
    """Realized outcome of one GW's picks after autosubs/captaincy/chip effects."""

    gross_points: int
    bench_points: int
    final_lineup: list[int]
    autosubs: list[tuple[int, int]]
    effective_captain: int | None
    captain_points: int
    captain_success: bool


def score_gw(
    *,
    squad: Sequence[int],
    lineup: Sequence[int],
    bench_order: Sequence[int],
    captain: int,
    vice: int | None,
    chip: str | None,
    points: Mapping[int, int],
    minutes: Mapping[int, int],
    positions: Mapping[int, str],
) -> ScoredGw:
    """Score one GW's picks with realized points under the real FPL rules.

    ``chip`` is a chip instance id (``"bb1"``) or None. Bench Boost counts all 15 of
    ``squad`` (no autosubs); Triple Captain applies x3 (falling to the vice on the
    captain's non-appearance, like the regular x2 — FPL_KNOWLEDGE §1.4). Players missing
    from ``points``/``minutes`` (no fixture / postponed) count as 0-minute non-appearers.
    """
    kind = (chip or "")[:2]
    if kind == "bb":
        counted: list[int] = list(dict.fromkeys(squad))
        final_xi, subs = counted, []  # all 15 count on BB weeks (matches milp's 15-man lineup)
    else:
        final_xi, subs = apply_autosubs(lineup, bench_order, positions, minutes)
        counted = final_xi

    base = sum(points.get(c, 0) for c in counted)
    multiplier = 3 if kind == "tc" else 2
    if minutes.get(captain, 0) > 0:
        effective = captain
    elif vice is not None and minutes.get(vice, 0) > 0:
        effective = vice
    else:
        effective = None
    extra = points.get(effective, 0) * (multiplier - 1) if effective is not None else 0

    bench_points = (
        0 if kind == "bb" else sum(points.get(b, 0) for b in bench_order if b not in final_xi)
    )
    top_xi = max((points.get(c, 0) for c in final_xi), default=0)
    return ScoredGw(
        gross_points=base + extra,
        bench_points=bench_points,
        final_lineup=final_xi,
        autosubs=subs,
        effective_captain=effective,
        captain_points=(points.get(effective, 0) * multiplier) if effective is not None else 0,
        captain_success=effective is not None and points.get(effective, 0) >= top_xi,
    )


def _apply_transfers(
    squad: Sequence[OwnedPlayer],
    bank: int,
    transfers_in: Sequence[int],
    transfers_out: Sequence[int],
    value_of: Callable[[int], int | None],
) -> tuple[list[OwnedPlayer], int]:
    """Apply permanent transfers: sells credit the §1.8 sell price, buys debit full price."""
    new_squad = list(squad)
    for code in transfers_out:
        owned = next((p for p in new_squad if p.player_code == code), None)
        if owned is None:
            raise RuntimeError(f"solver sold player {code} who is not owned")
        new_squad.remove(owned)
        now = value_of(code)
        bank += rules.sell_price(owned.purchase_price, now if now is not None
                                 else owned.current_price)
    for code in transfers_in:
        price = value_of(code)
        if price is None:
            raise RuntimeError(f"transfer-in {code} has no known price")
        bank -= price
        new_squad.append(
            OwnedPlayer(player_code=code, purchase_price=price, current_price=price)
        )
    if bank < 0:
        raise RuntimeError(f"bank went negative ({bank}) applying transfers — price mismatch")
    return new_squad, bank


# --------------------------------------------------------------------------------------
# Solver-parameter and chip-decision helpers
# --------------------------------------------------------------------------------------


def _solver_params(params: BacktestParams, **updates: Any) -> SolveParams:
    """Tight per-GW SolveParams (§3.5 engineering defaults for the replay loop)."""
    base: dict[str, Any] = {
        "time_limit_s": params.time_limit_s,
        "mip_rel_gap": params.mip_rel_gap,
        "seed": params.seed,
        "no_chips": True,
    }
    base.update(params.solver_overrides)
    base.update(updates)
    return SolveParams(**base)


def _chip_windows_by_id(season: int) -> dict[str, rules.ChipWindow]:
    return {f"{w.name.lower()}{w.set}": w for w in rules.chip_windows(season)}


def _chip_candidates(
    *,
    t: int,
    season: int,
    window: pd.DataFrame,
    base_plan: PlanResult,
    owned_codes: Sequence[int],
    chips: Sequence[str],
    params: BacktestParams,
) -> list[str]:
    """Chip kinds whose trigger fires at GW ``t``, best-first (module docstring heuristics)."""
    xp_t = window[window["gw"] == t]
    xp_of = {int(p): float(x) for p, x in zip(xp_t["player_code"], xp_t["xp"])}
    gw0 = base_plan.gws[0]
    bench_ev = sum(xp_of.get(b, 0.0) for b in gw0.bench_order)
    top_xp = float(xp_t["xp"].max()) if len(xp_t) else 0.0
    dgw_now = "n_fixtures" in xp_t.columns and bool((xp_t["n_fixtures"] >= 2).any())
    n_blank = sum(1 for c in owned_codes if c not in xp_of)
    windows_by_id = _chip_windows_by_id(season)

    scored: list[tuple[float, str]] = []
    for kind in _CHIP_KINDS:
        instance = chip_instance_for(season, kind, t, chips)
        if instance is None:
            continue
        gws_left = windows_by_id[instance].last_gw - t
        near_expiry = gws_left <= params.chip_expiry_within
        fired, magnitude = False, 0.0
        if kind == "bb":
            fired = bench_ev >= params.bb_bench_ev_threshold or dgw_now
            magnitude = bench_ev
        elif kind == "tc":
            fired = top_xp >= params.tc_captain_xp_threshold or dgw_now
            magnitude = top_xp
        elif kind == "wc":
            fired = gw0.hit_points >= params.wc_hit_points_trigger
            magnitude = float(gw0.hit_points)
        elif kind == "fh":
            fired = n_blank >= params.fh_blank_squad_threshold
            magnitude = 2.0 * n_blank
        if fired or near_expiry:
            scored.append((magnitude + (5.0 if near_expiry else 0.0), kind))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [kind for _, kind in scored[: params.max_chip_solves_per_gw]]


def _decide_chips(
    *,
    t: int,
    season: int,
    window: pd.DataFrame,
    prices: pd.DataFrame,
    state: SquadState | None,
    chips: Sequence[str],
    base_plan: PlanResult,
    horizon: int,
    params: BacktestParams,
    solve_fn: Callable[..., PlanResult],
) -> tuple[PlanResult, int]:
    """Light forced sweep: chip-now solves for fired triggers vs the no-chip base plan.

    Returns ``(chosen_plan, n_extra_solves)``. The chip plays only when its forced-now
    objective beats the base by more than ``chip_play_margin``.
    """
    owned = [p.player_code for p in state.squad] if state is not None else []
    kinds = _chip_candidates(
        t=t, season=season, window=window, base_plan=base_plan, owned_codes=owned,
        chips=chips, params=params,
    )
    best_plan, best_delta, n_solves = base_plan, 0.0, 0
    for kind in kinds:
        instance = chip_instance_for(season, kind, t, chips)
        if instance is None:  # pragma: no cover — _chip_candidates already filtered
            continue
        banned = {k for k in _CHIP_KINDS if k != kind}
        banned |= {c for c in chips if c[:2] == kind and c != instance}
        forced = _solver_params(
            params,
            no_chips=False,
            forced_chips={t: kind},
            banned_chips=frozenset(banned),
        )
        try:
            plan = solve_fn(window, prices, state, horizon=horizon, params=forced)
        except (InfeasiblePlanError, ValueError, RuntimeError) as exc:
            logger.warning("GW%d forced-%s solve failed: %s", t, kind, exc)
            continue
        n_solves += 1
        delta = plan.objective - base_plan.objective
        logger.info("GW%d chip %s forced-now delta: %+.2f", t, kind, delta)
        if delta > params.chip_play_margin and delta > best_delta:
            best_plan, best_delta = plan, delta
    return best_plan, n_solves


# --------------------------------------------------------------------------------------
# Policy replays
# --------------------------------------------------------------------------------------


def _refresh_prices(squad: Sequence[OwnedPlayer], realized: _Realized, t: int) -> list[OwnedPlayer]:
    """Mark owned players to their GW-``t`` market prices (realized price movements)."""
    refreshed: list[OwnedPlayer] = []
    for p in squad:
        now = realized.value_at(p.player_code, t)
        refreshed.append(
            OwnedPlayer(
                player_code=p.player_code,
                purchase_price=p.purchase_price,
                current_price=now if now is not None else p.current_price,
            )
        )
    return refreshed


def _roll_free_transfers(ft: int | None, used: int, season: int, wc_or_fh: bool, t: int) -> int:
    """FT bank going into GW ``t+1`` (rules.next_free_transfers + the 2025 AFCON top-up)."""
    flags = rules.SEASON_FLAGS[season]
    nxt = 1 if ft is None else rules.next_free_transfers(ft, used, season, wc_or_fh)
    if flags.amnesty == "topped_to_5_at_GW16" and t + 1 == 16:
        nxt = flags.max_free_transfers  # 2025-26 AFCON one-off top-up (mirrors state.py)
    return nxt


def _sell_value(squad: Sequence[OwnedPlayer]) -> int:
    return sum(p.sell_price() for p in squad)


def _replay_solver_policy(
    *,
    name: str,
    description: str,
    season: int,
    gws: Sequence[int],
    window_of: Callable[[int], pd.DataFrame],
    realized: _Realized,
    params: BacktestParams,
    solve_fn: Callable[..., PlanResult] = solve_plan,
    fallback_prices: pd.DataFrame | None = None,
    fallback_price_provider: Callable[[int], pd.DataFrame] | None = None,
) -> PolicyLedger:
    """Replay one solver-driven policy over ``gws``, rolling all state forward."""
    squad: list[OwnedPlayer] = []
    owned_meta: dict[int, tuple[int, str, int]] = {}
    bank = 0
    ft: int | None = None
    chips = all_chip_ids(season)
    rows: list[GwLedger] = []

    for t in gws:
        if squad:
            squad = _refresh_prices(squad, realized, t)
            state: SquadState | None = SquadState(
                season=season,
                current_gw=t,
                squad=squad,
                bank=bank,
                free_transfers=ft if ft is not None else 1,
                chips_available=list(chips),
            )
        else:
            state = None

        window = window_of(t)
        horizon = params.horizon
        if len(window):
            horizon = max(1, min(params.horizon, int(window["gw"].max()) - t + 1))
        universe = {int(c) for c in window["player_code"]} | {p.player_code for p in squad}
        fallback = (
            fallback_price_provider(t)
            if fallback_price_provider is not None
            else fallback_prices
        )
        prices = _prices_frame(realized, t, universe, fallback, owned_meta)

        started = time.perf_counter()
        plan = solve_fn(window, prices, state, horizon=horizon, params=_solver_params(params))
        if params.evaluate_chips and params.max_chip_solves_per_gw > 0:
            plan, _extra = _decide_chips(
                t=t, season=season, window=window, prices=prices, state=state,
                chips=chips, base_plan=plan, horizon=horizon, params=params,
                solve_fn=solve_fn,
            )
        solve_seconds = time.perf_counter() - started

        gw0 = plan.gws[0]
        if gw0.gw != t:
            raise RuntimeError(f"solver returned first GW {gw0.gw}, expected {t}")
        chip_id = gw0.chip
        kind = (chip_id or "")[:2]
        price_map = {int(r.player_code): int(r.price) for r in prices.itertuples()}
        pos_map = {int(r.player_code): str(r.position) for r in prices.itertuples()}
        club_map = {int(r.player_code): int(r.team_code) for r in prices.itertuples()}

        if state is None:  # initial squad: None-state build, unlimited free transfers
            squad = [
                OwnedPlayer(
                    player_code=c, purchase_price=price_map[c], current_price=price_map[c]
                )
                for c in gw0.squad
            ]
            bank = INITIAL_BUDGET - sum(price_map[c] for c in gw0.squad)
            if bank < 0:
                raise RuntimeError(f"initial squad cost exceeds budget (bank={bank})")
            transfers_in: list[int] = []
            transfers_out: list[int] = []
        else:
            transfers_in = list(gw0.transfers_in)
            transfers_out = list(gw0.transfers_out)
            if kind != "fh" and (transfers_in or transfers_out):
                def _value_of(code: int, gw: int = t) -> int | None:
                    value = realized.value_at(code, gw)
                    return value if value is not None else price_map.get(code)

                squad, bank = _apply_transfers(
                    squad, bank, transfers_in, transfers_out, _value_of
                )
        for p in squad:  # remember how to price owned players if they leave the data
            owned_meta[p.player_code] = (
                p.current_price,
                pos_map.get(p.player_code, owned_meta.get(p.player_code, (0, "MID", 0))[1]),
                club_map.get(p.player_code, owned_meta.get(p.player_code, (0, "MID", 0))[2]),
            )

        scored = score_gw(
            squad=gw0.squad,
            lineup=gw0.lineup,
            bench_order=gw0.bench_order,
            captain=gw0.captain,
            vice=gw0.vice,
            chip=chip_id,
            points=realized.gw_points(t),
            minutes=realized.gw_minutes(t),
            positions=pos_map,
        )
        hit_points = int(gw0.hit_points)
        rows.append(
            GwLedger(
                gw=t,
                points=scored.gross_points - hit_points,
                gross_points=scored.gross_points,
                bench_points=scored.bench_points,
                hit_points=hit_points,
                n_transfers=len(transfers_in),
                transfers_in=transfers_in,
                transfers_out=transfers_out,
                chip=chip_id,
                bank=bank,
                squad_value=sum(p.current_price for p in squad),
                team_value=bank + _sell_value(squad),
                free_transfers=ft,
                captain=gw0.captain,
                vice=gw0.vice,
                effective_captain=scored.effective_captain,
                captain_points=scored.captain_points,
                captain_success=scored.captain_success,
                autosubs=scored.autosubs,
                lineup=scored.final_lineup,
                squad=[p.player_code for p in squad],
                expected_points=float(gw0.expected_points),
                solve_seconds=round(solve_seconds, 3),
            )
        )

        if chip_id is not None:
            if chip_id in chips:
                chips.remove(chip_id)
            else:  # pragma: no cover — solver only plays chips from the state inventory
                logger.warning("played chip %s was not in the inventory", chip_id)
        ft = _roll_free_transfers(ft, len(transfers_in), season, kind in ("wc", "fh"), t)

    return _finish_ledger(name, description, rows)


def _replay_set_and_forget(
    *,
    season: int,
    gws: Sequence[int],
    window_of: Callable[[int], pd.DataFrame],
    realized: _Realized,
    params: BacktestParams,
    solve_fn: Callable[..., PlanResult] = solve_plan,
    fallback_prices: pd.DataFrame | None = None,
    fallback_price_provider: Callable[[int], pd.DataFrame] | None = None,
) -> PolicyLedger:
    """Set-and-forget baseline: initial solve, never transfer, autocaptain highest xP.

    The squad, XI and bench order stay fixed from the initial None-state solve; only the
    captain/vice re-pick each GW (highest model xP within the fixed XI, ties broken on
    player_code). Real autosubs still apply, so 0-minute starters are covered by the
    fixed bench. No chips, no hits.
    """
    t0 = gws[0]
    window = window_of(t0)
    horizon = params.horizon
    if len(window):
        horizon = max(1, min(params.horizon, int(window["gw"].max()) - t0 + 1))
    universe = {int(c) for c in window["player_code"]}
    fallback = (
        fallback_price_provider(t0)
        if fallback_price_provider is not None
        else fallback_prices
    )
    prices = _prices_frame(realized, t0, universe, fallback, {})
    plan = solve_fn(window, prices, None, horizon=horizon, params=_solver_params(params))
    gw0 = plan.gws[0]
    if gw0.gw != t0:
        raise RuntimeError(f"solver returned first GW {gw0.gw}, expected {t0}")

    price_map = {int(r.player_code): int(r.price) for r in prices.itertuples()}
    pos_map = {int(r.player_code): str(r.position) for r in prices.itertuples()}
    squad = [
        OwnedPlayer(player_code=c, purchase_price=price_map[c], current_price=price_map[c])
        for c in gw0.squad
    ]
    bank = INITIAL_BUDGET - sum(price_map[c] for c in gw0.squad)
    lineup, bench_order = list(gw0.lineup), list(gw0.bench_order)

    ft: int | None = None
    rows: list[GwLedger] = []
    for t in gws:
        squad = _refresh_prices(squad, realized, t)
        gw_window = window_of(t)
        xp_t = gw_window[gw_window["gw"] == t]
        xp_of = {int(p): float(x) for p, x in zip(xp_t["player_code"], xp_t["xp"])}
        ranked = sorted(lineup, key=lambda c: (-xp_of.get(c, 0.0), c))
        captain, vice = ranked[0], ranked[1]
        scored = score_gw(
            squad=[p.player_code for p in squad],
            lineup=lineup,
            bench_order=bench_order,
            captain=captain,
            vice=vice,
            chip=None,
            points=realized.gw_points(t),
            minutes=realized.gw_minutes(t),
            positions=pos_map,
        )
        rows.append(
            GwLedger(
                gw=t,
                points=scored.gross_points,
                gross_points=scored.gross_points,
                bench_points=scored.bench_points,
                hit_points=0,
                n_transfers=0,
                chip=None,
                bank=bank,
                squad_value=sum(p.current_price for p in squad),
                team_value=bank + _sell_value(squad),
                free_transfers=ft,
                captain=captain,
                vice=vice,
                effective_captain=scored.effective_captain,
                captain_points=scored.captain_points,
                captain_success=scored.captain_success,
                autosubs=scored.autosubs,
                lineup=scored.final_lineup,
                squad=[p.player_code for p in squad],
                expected_points=sum(xp_of.get(c, 0.0) for c in lineup)
                + xp_of.get(captain, 0.0),
                solve_seconds=0.0,
            )
        )
        ft = _roll_free_transfers(ft, 0, season, False, t)

    return _finish_ledger(
        "set_and_forget",
        "Initial None-state solve; no transfers or chips; autocaptain = highest model xP "
        "in the fixed XI; real autosubs applied.",
        rows,
    )


def _finish_ledger(name: str, description: str, rows: list[GwLedger]) -> PolicyLedger:
    return PolicyLedger(
        name=name,
        description=description,
        rows=rows,
        total_points=sum(r.points for r in rows),
        total_gross_points=sum(r.gross_points for r in rows),
        total_hit_points=sum(r.hit_points for r in rows),
        total_transfers=sum(r.n_transfers for r in rows),
        chips_played=[r.chip for r in rows if r.chip is not None],
    )


# --------------------------------------------------------------------------------------
# Baseline xP: last-5 average (§6 "Last-5 baseline")
# --------------------------------------------------------------------------------------


def last5_xp_frame(
    player_gw: pd.DataFrame,
    season: int,
    gws: Sequence[int],
    *,
    window: int = 5,
) -> pd.DataFrame:
    """Last-``window``-average baseline xP frame for the requested GWs of ``season``.

    ``xp`` for (player, GW) = mean realized FPL points over the player's previous
    up-to-``window`` player-GW rows STRICTLY before that GW (crossing season boundaries
    when ``player_gw`` spans seasons — no same-GW leak); ``q0`` = share of those rows
    with 0 minutes (1.0 with no history, matching "never seen playing"). Rows are
    emitted for every player with a ``player_gw`` row at each requested GW.
    """
    cols = ["season", "gw", "player_code", "total_points", "minutes"]
    pg = (
        player_gw[cols]
        .sort_values(["player_code", "season", "gw"], kind="stable")
        .reset_index(drop=True)
    )
    codes = pg["player_code"]
    rolled_pts = (
        pg.groupby("player_code", sort=False)["total_points"]
        .rolling(window, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    zero_min = (pg["minutes"] == 0).astype(float)
    rolled_q0 = (
        zero_min.groupby(codes, sort=False)
        .rolling(window, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    pg["xp"] = rolled_pts.groupby(codes, sort=False).shift(1)
    pg["q0"] = rolled_q0.groupby(codes, sort=False).shift(1)
    mask = (pg["season"] == season) & pg["gw"].isin(set(int(g) for g in gws))
    out = pg.loc[mask, ["season", "gw", "player_code"]].copy()
    out["xp"] = pg.loc[mask, "xp"].fillna(0.0).astype(float)
    out["q0"] = pg.loc[mask, "q0"].fillna(1.0).astype(float)
    return out.reset_index(drop=True)


def _last5_asof_window(
    player_gw: pd.DataFrame,
    season: int,
    decision_gw: int,
    model_window: pd.DataFrame,
    *,
    window: int = 5,
) -> pd.DataFrame:
    """Freeze last-5 xP at a decision deadline on the model's as-of player pool.

    The same per-player average and blank rate are repeated across every GW in the
    optimizer horizon. Neither outcomes from the decision GW nor later GWs can enter
    the baseline; the model window contributes only the point-in-time player pool,
    fixture availability and metadata.
    """
    out = model_window.copy()
    if out.empty:
        out["xp"] = pd.Series(dtype=float)
        out["q0"] = pd.Series(dtype=float)
        return out

    history = player_gw[
        (player_gw["season"] < season)
        | ((player_gw["season"] == season) & (player_gw["gw"] < decision_gw))
    ].copy()
    if history.empty:
        out["xp"] = 0.0
        out["q0"] = 1.0
        return out

    recent = (
        history.sort_values(["player_code", "season", "gw"], kind="stable")
        .groupby("player_code", sort=False)
        .tail(window)
    )
    recent = recent.assign(zero_min=(recent["minutes"] == 0).astype(float))
    stats = recent.groupby("player_code", sort=False).agg(
        xp=("total_points", "mean"),
        q0=("zero_min", "mean"),
    )
    out["xp"] = out["player_code"].map(stats["xp"]).fillna(0.0).astype(float)
    out["q0"] = out["player_code"].map(stats["q0"]).fillna(1.0).astype(float)
    return out


# --------------------------------------------------------------------------------------
# xP-accuracy metrics (§7.3 metric 2)
# --------------------------------------------------------------------------------------


def compute_xp_metrics(
    predictions: pd.DataFrame, season_pg: pd.DataFrame, gws: Sequence[int]
) -> dict[str, Any]:
    """Accuracy, ranking quality and realized-row coverage for one evaluation window.

    Error buckets are based on realized points (Zeros 0, Blanks 1-2, Tickers 3-4,
    Haulers >=5). Prediction coverage is reported separately so an incomplete player
    universe cannot silently make the RMSE/MAE look better. Position × return-category
    metrics expose the intersections hidden by either marginal view.
    """
    from scipy.stats import spearmanr

    keys = ["season", "gw", "player_code"]
    wanted = set(int(g) for g in gws)
    missing_pred_cols = set(keys + ["xp"]) - set(predictions.columns)
    missing_actual_cols = set(keys + ["total_points"]) - set(season_pg.columns)
    if missing_pred_cols:
        raise ValueError(f"predictions missing columns: {sorted(missing_pred_cols)}")
    if missing_actual_cols:
        raise ValueError(f"player_gw missing columns: {sorted(missing_actual_cols)}")

    seasons = sorted(int(s) for s in season_pg["season"].dropna().unique())
    if len(seasons) != 1:
        raise ValueError(f"season_pg must contain exactly one season, got {seasons}")
    season = seasons[0]
    pred_cols = keys + ["xp"] + (["position"] if "position" in predictions.columns else [])
    pred = predictions.loc[
        (predictions["season"] == season) & predictions["gw"].isin(wanted), pred_cols
    ].copy()
    actual = season_pg.loc[
        season_pg["gw"].isin(wanted), keys + ["total_points"]
    ].copy()

    if pred.duplicated(keys).any():
        sample = pred.loc[pred.duplicated(keys, keep=False), keys].head(5).to_dict("records")
        raise ValueError(f"duplicate prediction rows for (season, gw, player_code): {sample}")
    if actual.duplicated(keys).any():
        sample = actual.loc[actual.duplicated(keys, keep=False), keys].head(5).to_dict("records")
        raise ValueError(f"duplicate player_gw rows for (season, gw, player_code): {sample}")

    merged = pred.merge(actual, on=keys, how="left", validate="one_to_one")
    # Calibration bands use only matched realized rows. Predictions without an
    # actual player-GW row remain visible in coverage, not silently scored as zero.
    matched_for_calibration = merged.loc[merged["total_points"].notna()].copy()
    merged["total_points"] = merged["total_points"].fillna(0.0)
    err = merged["xp"].astype(float) - merged["total_points"].astype(float)

    def _stats(mask: pd.Series) -> dict[str, float | int | None]:
        sub = err[mask]
        if not len(sub):
            return {"rmse": None, "mae": None, "n": 0}
        return {
            "rmse": round(float((sub**2).mean() ** 0.5), 4),
            "mae": round(float(sub.abs().mean()), 4),
            "n": int(len(sub)),
        }

    pts = merged["total_points"]
    category_masks = {
        name: (pts >= lo) & (pts <= hi)
        for name, (lo, hi) in RETURN_CATEGORIES.items()
    }
    by_category = {
        name: _stats(mask) for name, mask in category_masks.items()
    }
    by_position: dict[str, dict[str, float | int | None]] = {}
    by_position_category: dict[str, dict[str, dict[str, float | int | None]]] = {}
    if "position" in merged.columns:
        positions = sorted(str(p) for p in merged["position"].dropna().unique())
        by_position = {
            pos: _stats(merged["position"].astype(str) == pos) for pos in positions
        }
        by_position_category = {
            pos: {
                name: _stats((merged["position"].astype(str) == pos) & category_masks[name])
                for name in RETURN_CATEGORIES
            }
            for pos in positions
        }

    xp_band_specs = (
        ("<1", float("-inf"), 1.0),
        ("1–2", 1.0, 2.0),
        ("2–4", 2.0, 4.0),
        ("4–6", 4.0, 6.0),
        ("6–8", 6.0, 8.0),
        ("8+", 8.0, float("inf")),
    )
    by_predicted_xp_band: dict[str, dict[str, float | int | None]] = {}
    matched_xp = matched_for_calibration["xp"].astype(float)
    matched_points = matched_for_calibration["total_points"].astype(float)
    matched_error = matched_xp - matched_points
    for label, lower, upper in xp_band_specs:
        mask = (matched_xp >= lower) & (matched_xp < upper)
        band_error = matched_error[mask]
        band_xp = matched_xp[mask]
        band_points = matched_points[mask]
        by_predicted_xp_band[label] = {
            "n": int(len(band_error)),
            "mean_predicted_xp": round(float(band_xp.mean()), 4) if len(band_xp) else None,
            "mean_realized_points": round(float(band_points.mean()), 4) if len(band_points) else None,
            "bias": round(float(band_error.mean()), 4) if len(band_error) else None,
            "mae": round(float(band_error.abs().mean()), 4) if len(band_error) else None,
            "rmse": round(float((band_error**2).mean() ** 0.5), 4) if len(band_error) else None,
        }

    rho_by_gw: dict[str, float | None] = {}
    for gw in sorted(wanted):
        group = merged.loc[merged["gw"] == gw]
        rho: float | None = None
        if (
            len(group) >= 3
            and group["xp"].nunique() > 1
            and group["total_points"].nunique() > 1
        ):
            value = spearmanr(group["xp"], group["total_points"]).statistic
            if pd.notna(value):
                rho = round(float(value), 4)
        rho_by_gw[str(gw)] = rho
    rhos = [rho for rho in rho_by_gw.values() if rho is not None]

    # Coverage is measured against realized player-GW rows. Predicted players with
    # no realized row remain in the scoring join as 0-point outcomes; missing
    # predictions for realized rows are visible, not silently excluded from the
    # accuracy denominator without disclosure.
    actual_keys = actual[keys]
    matched = actual_keys.merge(pred[keys], on=keys, how="inner", validate="one_to_one")
    missing_actual = actual_keys.merge(
        pred[keys], on=keys, how="left", indicator=True, validate="one_to_one"
    )
    missing_actual = missing_actual[missing_actual["_merge"] == "left_only"]
    extra_predictions = pred[keys].merge(
        actual_keys, on=keys, how="left", indicator=True, validate="one_to_one"
    )
    extra_predictions = extra_predictions[extra_predictions["_merge"] == "left_only"]

    coverage_by_gw: dict[str, dict[str, float | int | None]] = {}
    for gw in sorted(wanted):
        actual_count = int((actual["gw"] == gw).sum())
        prediction_count = int((pred["gw"] == gw).sum())
        matched_count = int((matched["gw"] == gw).sum())
        coverage_by_gw[str(gw)] = {
            "realized_rows": actual_count,
            "prediction_rows": prediction_count,
            "matched_rows": matched_count,
            "missing_predictions": actual_count - matched_count,
            "coverage_pct": round(100.0 * matched_count / actual_count, 2)
            if actual_count
            else None,
        }
    actual_count = len(actual)
    matched_count = len(matched)

    return {
        "overall": _stats(pd.Series(True, index=err.index)),
        "by_category": by_category,
        "by_position": by_position,
        "by_position_category": by_position_category,
        "by_predicted_xp_band": by_predicted_xp_band,
        "xp_calibration_pilot": (
            _xp_calibration_pilot(matched_for_calibration)
            if season == 2026 and len(matched_for_calibration)
            else None
        ),
        "spearman_within_gw": round(sum(rhos) / len(rhos), 4) if rhos else None,
        "spearman_by_gw": rho_by_gw,
        "spearman_gws_evaluated": len(rhos),
        "mean_xp": round(float(merged["xp"].mean()), 4) if len(merged) else None,
        "mean_points": round(float(pts.mean()), 4) if len(merged) else None,
        "coverage": {
            "realized_player_gw_rows": actual_count,
            "matched_realized_rows": matched_count,
            "missing_predictions": actual_count - matched_count,
            "predictions_without_realized_row": len(extra_predictions),
            "realized_row_coverage_pct": round(100.0 * matched_count / actual_count, 2)
            if actual_count
            else None,
            "by_gw": coverage_by_gw,
        },
    }


def compute_decision_quality_metrics(
    policies: Mapping[str, PolicyLedger],
    gws: Sequence[int],
    *,
    season: int | None = None,
) -> dict[str, Any]:
    """Paired policy outcomes, baseline uplift and FPL decision-quality diagnostics.

    Full-season human/team reference points are explicitly withheld for partial windows.
    Gameweek wins are descriptive paired outcomes, not independent statistical trials;
    the report deliberately avoids claiming significance from a short or correlated
    sequence of GWs.
    """
    window_gws = [int(gw) for gw in gws]
    wanted = set(window_gws)
    full_season = window_gws == list(range(1, _LAST_GW + 1))
    policy_rows: dict[str, dict[int, GwLedger]] = {}
    policy_summary: dict[str, dict[str, Any]] = {}

    for name, ledger in policies.items():
        rows = [row for row in ledger.rows if row.gw in wanted]
        row_map = {int(row.gw): row for row in rows}
        if len(row_map) != len(rows):
            raise ValueError(f"policy {name!r} contains duplicate GW ledger rows")
        policy_rows[name] = row_map
        n_gws = len(rows)
        captain_rows = [row for row in rows if row.effective_captain is not None]
        captain_successes = sum(bool(row.captain_success) for row in captain_rows)
        chips: dict[str, int] = {}
        for row in rows:
            if row.chip:
                chips[row.chip] = chips.get(row.chip, 0) + 1
        policy_summary[name] = {
            "gameweeks": n_gws,
            "total_points": sum(row.points for row in rows),
            "total_gross_points": sum(row.gross_points for row in rows),
            "points_per_gw": round(sum(row.points for row in rows) / n_gws, 3)
            if n_gws
            else None,
            "total_hit_points": sum(row.hit_points for row in rows),
            "hits_per_gw": round(sum(row.hit_points for row in rows) / n_gws, 3)
            if n_gws
            else None,
            "total_transfers": sum(row.n_transfers for row in rows),
            "transfers_per_gw": round(sum(row.n_transfers for row in rows) / n_gws, 3)
            if n_gws
            else None,
            "total_bench_points_left": sum(row.bench_points for row in rows),
            "captain_successes": captain_successes,
            "captain_attempts": len(captain_rows),
            "captain_success_pct": round(100.0 * captain_successes / len(captain_rows), 2)
            if captain_rows
            else None,
            "chips_played": chips,
            "mean_expected_points": round(
                sum(row.expected_points for row in rows) / n_gws, 3
            )
            if n_gws
            else None,
            "mean_solve_seconds": round(
                sum(row.solve_seconds for row in rows) / n_gws, 3
            )
            if n_gws
            else None,
        }

    comparisons: dict[str, dict[str, Any]] = {}
    model_rows = policy_rows.get("model", {})
    for baseline_name in ("last5", "set_and_forget"):
        baseline_rows = policy_rows.get(baseline_name)
        if baseline_rows is None:
            continue
        shared_gws = sorted(set(model_rows) & set(baseline_rows) & wanted)
        deltas = [
            model_rows[gw].points - baseline_rows[gw].points for gw in shared_gws
        ]
        gross_deltas = [
            model_rows[gw].gross_points - baseline_rows[gw].gross_points
            for gw in shared_gws
        ]
        wins = sum(delta > 0 for delta in deltas)
        ties = sum(delta == 0 for delta in deltas)
        losses = sum(delta < 0 for delta in deltas)
        decisive = wins + losses
        comparisons[f"model_vs_{baseline_name}"] = {
            "baseline": baseline_name,
            "shared_gameweeks": len(shared_gws),
            "missing_model_gameweeks": len(wanted - set(model_rows)),
            "missing_baseline_gameweeks": len(wanted - set(baseline_rows)),
            "points_delta": sum(deltas),
            "gross_points_delta": sum(gross_deltas),
            "mean_points_delta_per_gw": round(sum(deltas) / len(deltas), 3)
            if deltas
            else None,
            "median_points_delta_per_gw": round(float(pd.Series(deltas).median()), 3)
            if deltas
            else None,
            "gws_won": wins,
            "gws_tied": ties,
            "gws_lost": losses,
            "win_rate_pct": round(100.0 * wins / len(deltas), 2) if deltas else None,
            "decisive_win_rate_pct": round(100.0 * wins / decisive, 2)
            if decisive
            else None,
        }

    has_reference_season = season is None or season == 2025
    references_eligible = (
        full_season and len(model_rows) == _LAST_GW and has_reference_season
    )
    reference_comparison: dict[str, Any] = {
        "eligible": references_eligible,
        "average_manager_points": AVERAGE_MANAGER_POINTS if references_eligible else None,
        "top_10k_points": TOP_10K_POINTS if references_eligible else None,
        "note": (
            "Approximate 2025-26 full-season reference anchors; not official season-specific rankings."
            if references_eligible
            else (
                f"No season-specific human/team reference anchors are configured for {season}."
                if full_season and len(model_rows) == _LAST_GW and season is not None
                else "Not comparable: human/team anchors are full-season estimates and this "
                "result does not contain all 38 gameweeks."
            )
        ),
    }
    return {
        "window": {
            "gameweeks": len(window_gws),
            "from_gw": window_gws[0] if window_gws else None,
            "through_gw": window_gws[-1] if window_gws else None,
            "is_full_38_gw_season": full_season,
        },
        "policies": policy_summary,
        "comparisons": comparisons,
        "full_season_references": reference_comparison,
        "interpretation_note": (
            "Gameweek win rates are descriptive paired outcomes; gameweeks are "
            "not independent trials. Short-window results are noisy and should not "
            "be annualized."
        ),
    }


# --------------------------------------------------------------------------------------
# The replay orchestrator (frame-injection seam — what the tests drive)
# --------------------------------------------------------------------------------------


def _normalize_gws(gws: Iterable[int] | None, available: Sequence[int]) -> list[int]:
    """Validate/resolve the backtested GW list: contiguous, ascending, data-backed."""
    if gws is None:
        chosen = [int(g) for g in available]
    else:
        chosen = [int(g) for g in gws]
        unknown = sorted(set(chosen) - set(available))
        if unknown:
            raise ValueError(f"no player_gw rows for GWs {unknown}")
    if not chosen:
        raise ValueError("empty GW list")
    if any(b - a != 1 for a, b in zip(chosen, chosen[1:])):
        raise ValueError(f"gws must be contiguous ascending, got {chosen}")
    return chosen


def replay(
    *,
    season: int,
    gws: Iterable[int] | None,
    predictions: pd.DataFrame,
    player_gw: pd.DataFrame,
    params: BacktestParams | None = None,
    solve_fn: Callable[..., PlanResult] = solve_plan,
    mode: str = "injected",
    leakage_warnings: Sequence[str] | None = None,
    artifact_train_window: dict[str, Any] | None = None,
    window_provider: Callable[[int], pd.DataFrame] | None = None,
    fallback_price_provider: Callable[[int], pd.DataFrame] | None = None,
) -> BacktestResult:
    """Replay a season slice from already-materialized frames (the testable core).

    Args:
        season: Season start year.
        gws: Contiguous GWs to replay (None = every GW with ``player_gw`` rows).
        predictions: Model xP frame (``season, gw, player_code, xp[, q0, n_fixtures,
            position, price, team_code]``) covering the backtested GWs (+ horizon tail
            ideally). Also the source for metrics and set-and-forget captaincy.
        player_gw: Realized per-GW rows. May span multiple seasons — earlier seasons feed
            the last-5 baseline's early-GW history.
        params: :class:`BacktestParams` (None = defaults).
        solve_fn: MILP entry point (test seam; default the real solver).
        mode: Label recorded on the result (``run_backtest`` sets the real modes).
        leakage_warnings / artifact_train_window: Provenance recorded on the result.
        window_provider: Optional override returning the xP window for a decision GW.
        fallback_price_provider: Optional point-in-time price/roster frame for each decision.
            This keeps future-only players priced from the same as-of snapshot as xP.

    Returns:
        A :class:`BacktestResult` with the model policy, the baselines (when enabled),
        reference constants and xP-accuracy metrics.
    """
    params = params if params is not None else BacktestParams()
    season_pg = player_gw[player_gw["season"] == season]
    if season_pg.empty:
        raise ValueError(f"player_gw has no rows for season {season}")
    available = sorted(int(g) for g in season_pg["gw"].unique())
    gws_list = _normalize_gws(gws, available)
    realized = _Realized(season_pg, season)

    def _slice_window(frame: pd.DataFrame) -> Callable[[int], pd.DataFrame]:
        def window(t: int) -> pd.DataFrame:
            mask = (
                (frame["season"] == season)
                & (frame["gw"] >= t)
                & (frame["gw"] <= min(t + params.horizon - 1, _LAST_GW))
            )
            return frame.loc[mask]

        return window

    model_window = window_provider if window_provider is not None else _slice_window(predictions)

    policies: dict[str, PolicyLedger] = {}
    policies["model"] = _replay_solver_policy(
        name="model",
        description="Weekly re-solve on model xP with the light chip sweep.",
        season=season,
        gws=gws_list,
        window_of=model_window,
        realized=realized,
        params=params,
        solve_fn=solve_fn,
        fallback_prices=predictions,
        fallback_price_provider=fallback_price_provider,
    )
    if params.run_baselines:
        def _last5_window(t: int) -> pd.DataFrame:
            return _last5_asof_window(
                player_gw,
                season,
                t,
                model_window(t),
                window=params.last5_window,
            )

        policies["last5"] = _replay_solver_policy(
            name="last5",
            description=(
                "Decision-time last-5 average as xP, frozen across the planning "
                "horizon on the same as-of player pool; same solver and chip policy."
            ),
            season=season,
            gws=gws_list,
            window_of=_last5_window,
            realized=realized,
            params=params,
            solve_fn=solve_fn,
            fallback_prices=predictions,
            fallback_price_provider=_last5_window,
        )
        policies["set_and_forget"] = _replay_set_and_forget(
            season=season,
            gws=gws_list,
            window_of=model_window,
            realized=realized,
            params=params,
            solve_fn=solve_fn,
            fallback_prices=predictions,
            fallback_price_provider=fallback_price_provider,
        )

    return BacktestResult(
        season=season,
        gws=gws_list,
        mode=mode,
        params=params.model_dump(mode="json"),
        policies=policies,
        references={
            "average_manager": AVERAGE_MANAGER_POINTS,
            "top_10k": TOP_10K_POINTS,
        },
        metrics={
            **compute_xp_metrics(predictions, season_pg, gws_list),
            "decision_quality": compute_decision_quality_metrics(
                policies, gws_list, season=season
            ),
        },
        leakage_warnings=list(leakage_warnings or []),
        artifact_train_window=artifact_train_window,
    )


# --------------------------------------------------------------------------------------
# Real-data entry points (predictions from artifacts; pipeline.py wires the CLI)
# --------------------------------------------------------------------------------------


def _artifact_overlap_warnings(
    train_window: dict[str, Any] | None, season: int, first_gw: int
) -> list[str]:
    """§7.2 trap 5 check: warn when the artifacts saw the evaluation window in training."""
    if not train_window:
        return [
            "no artifact manifest train_window found — cannot verify the artifacts were "
            "trained strictly before the backtest window (§7.2 own-model feedback trap)"
        ]
    before_season = train_window.get("before_season")
    before_gw = train_window.get("before_gw")
    seasons = train_window.get("seasons") or []
    if before_season is not None:
        clean = before_season < season or (
            before_season == season and (before_gw is None or before_gw <= first_gw)
        )
    else:
        clean = bool(seasons) and max(seasons) < season
    if clean:
        return []
    return [
        f"LEAKY ARTIFACTS: manifest train_window {train_window} overlaps the backtest "
        f"({season} GW{first_gw}+). Season points are optimistic — retrain with "
        f"`fplai train --before-season {season} --before-gw {first_gw}` (§7.2 trap 5)."
    ]


_DECISION_ASOF_NOTE = (
    "point-in-time reconstruction limits: historical player pools are rebuilt from each "
    "player's last observed appearance before the decision, so signings/debutants not "
    "present in prior match rows can be absent; fixture kickoff times use the final "
    "historical schedule because dated schedule revisions are not archived"
)


def _augment_live_season_schedule(
    tables: dict[str, pd.DataFrame],
    season: int,
    live_ctx: Any | None,
) -> dict[str, pd.DataFrame]:
    """Use the latest FPL snapshot schedule when replaying its live season.

    Historical builds do not contain the in-progress season's fixture schedule.
    The snapshot contributes only the current season's fixtures/team metadata;
    player outcomes still come from the historical/ingested tables and are
    masked by the point-in-time replay below.
    """
    if live_ctx is None or int(live_ctx.season) != int(season):
        return tables

    from fplai.data import live

    return live.augment_tables(tables, live_ctx)


def _asof_prediction_tables(
    tables: dict[str, pd.DataFrame],
    *,
    season: int,
    decision_gw: int,
    through_gw: int,
) -> dict[str, pd.DataFrame]:
    """Build an outcome-masked table snapshot as known before decision_gw.

    Played rows are retained only through the previous GW. Future player-fixture shells
    are synthesized from each player's latest prior appearance, with all outcomes NaN.
    Fixture results and future availability snapshots are masked as well. The fixture
    schedule itself remains available because it is pre-deadline planning information.
    """
    from fplai.pipeline import _future_player_match

    pm_all = tables["player_match"]
    pm_past = pm_all[
        (pm_all["season"] < season)
        | ((pm_all["season"] == season) & (pm_all["gw"] < decision_gw))
    ].copy()

    fx_all = tables["fixtures"]
    fx_asof = fx_all[fx_all["season"] <= season].copy()
    target_fx = fx_asof[
        (fx_asof["season"] == season)
        & (fx_asof["gw"] >= decision_gw)
        & (fx_asof["gw"] <= through_gw)
        & (~fx_asof["void"].astype(bool))
    ].copy()
    if target_fx.empty:
        raise ValueError(
            f"no scheduled fixtures available for season {season} "
            f"GWs {decision_gw}-{through_gw}"
        )

    future_shells = _future_player_match(pm_past, target_fx)
    pm_asof = pd.concat([pm_past, future_shells], ignore_index=True)

    # Full-season result columns otherwise expose future team goals to the team-form
    # feature builder. Only results strictly before this decision remain observable.
    future_fixture_mask = (fx_asof["season"] == season) & (fx_asof["gw"] >= decision_gw)
    for column in ("home_goals", "away_goals"):
        if column in fx_asof.columns:
            fx_asof.loc[future_fixture_mask, column] = float("nan")

    out = dict(tables)
    out["player_match"] = pm_asof
    out["fixtures"] = fx_asof
    if "teams" in out:
        out["teams"] = out["teams"][out["teams"]["season"] <= season].copy()

    availability = out.get("availability")
    if availability is not None and len(availability):
        out["availability"] = availability[
            (availability["season"] < season)
            | (
                (availability["season"] == season)
                & (availability["gw"] <= decision_gw)
            )
        ].copy()
    return out


def _predict_gws(
    tables: dict[str, pd.DataFrame],
    models_dir: Path,
    season: int,
    pred_gws: Sequence[int],
    use_odds: bool,
    features: pd.DataFrame | None = None,
    models: tuple[Any, Any, Any, Any] | None = None,
) -> pd.DataFrame:
    """Per-GW xP predictions for historical GWs from saved artifacts.

    NOTE for the integrator: reuses ``pipeline._load_artifacts`` / ``_predict_frames``
    (the private seams behind ``fplai predict --season --gw``) to avoid re-implementing
    the prediction assembly; promote them to public pipeline API if preferred.
    """
    from fplai.features.windows import build_feature_frame
    from fplai.pipeline import _load_artifacts, _predict_frames

    feats = features if features is not None else build_feature_frame(tables, target="match")
    rows = feats[(feats["season"] == season) & feats["gw"].isin(set(pred_gws))]
    if rows.empty:
        raise ValueError(f"no feature rows for season {season} GWs {list(pred_gws)}")
    if models is None:
        _manifest, minutes_model, team_model, rates_model, calibration = _load_artifacts(
            models_dir
        )
        models = (minutes_model, team_model, rates_model, calibration)
    _pred, gw_pred, _team_fx = _predict_frames(
        rows,
        tables["fixtures"],
        tables,
        models,
        use_odds,
    )
    return gw_pred


def run_backtest(
    season: int,
    *,
    gws: Iterable[int] | None = None,
    policy_params: BacktestParams | None = None,
    retrain_every: int | None = None,
) -> BacktestResult:
    """Walk-forward replay with predictions rebuilt from each decision's information set.

    Model artifacts are either reused from a pre-window manifest (coarse mode) or
    retrained at each N-GW block boundary. Within every decision GW, however, the
    feature snapshot is rebuilt after masking all same-season outcomes from that GW
    onward, so the full planning horizon sees one consistent pre-deadline information set.
    """
    from fplai import config
    from fplai.features.windows import build_feature_frame
    from fplai.pipeline import _live_context, _load_artifacts, load_processed_tables, run_train

    if season not in rules.SEASONS:
        raise ValueError(f"season {season} outside supported range {rules.SEASONS}")
    params = policy_params if policy_params is not None else BacktestParams()
    tables = load_processed_tables()
    tables = _augment_live_season_schedule(tables, season, _live_context())
    player_gw = tables["player_gw"]
    season_pg = player_gw[player_gw["season"] == season]
    if season_pg.empty:
        raise ValueError(f"no player_gw rows for season {season} — run fplai build first")
    available = sorted(int(g) for g in season_pg["gw"].unique())
    gws_list = _normalize_gws(gws, available)
    first, last = gws_list[0], gws_list[-1]
    models_dir = Path(params.models_dir) if params.models_dir is not None else config.MODELS_DIR

    warnings: list[str] = [_DECISION_ASOF_NOTE]
    if params.use_odds:
        warnings.append(
            "closing-odds blend enabled: odds for matches later in a GW post-date its "
            "deadline (STATUS.md caveat 4)"
        )

    # Build the artifact schedule. The same frozen model is reused within each N-GW
    # block, while its feature inputs are reconstructed separately before every GW.
    blocks: list[tuple[int, int, Path]] = []
    train_window: dict[str, Any] | None = None
    if retrain_every is None:
        manifest_path = models_dir / "manifest.json"
        train_window = (
            json.loads(manifest_path.read_text()).get("train_window")
            if manifest_path.exists()
            else None
        )
        warnings += _artifact_overlap_warnings(train_window, season, first)
        blocks.append((first, last, models_dir))
        mode = "coarse-pretrained"
    else:
        if retrain_every < 1:
            raise ValueError(f"retrain_every must be >= 1, got {retrain_every}")
        mode = f"retrain-every-{int(retrain_every)}"
        train_window = {"retrain_every": retrain_every, "before_season": season}
        for block_start in range(first, last + 1, retrain_every):
            block_end = min(block_start + retrain_every - 1, last)
            block_dir = models_dir / "backtest" / f"{season}-before-gw{block_start:02d}"
            if not (block_dir / "manifest.json").exists():
                logger.info("retraining artifacts before %d GW%d ...", season, block_start)
                run_train(
                    before_season=season, before_gw=block_start, models_dir=block_dir
                )
            blocks.append((block_start, block_end, block_dir))

    loaded_models: dict[Path, tuple[Any, Any, Any, Any]] = {}
    decision_windows: dict[int, pd.DataFrame] = {}
    scored_rows: list[pd.DataFrame] = []

    for decision_gw in gws_list:
        block = next((b for b in blocks if b[0] <= decision_gw <= b[1]), None)
        if block is None:
            raise RuntimeError(f"no trained artifact block covers GW{decision_gw}")
        block_dir = block[2]
        if block_dir not in loaded_models:
            _manifest, minutes_model, team_model, rates_model, calibration = _load_artifacts(
                block_dir
            )
            loaded_models[block_dir] = (
                minutes_model, team_model, rates_model, calibration
            )

        through_gw = min(decision_gw + params.horizon - 1, _LAST_GW)
        asof_tables = _asof_prediction_tables(
            tables,
            season=season,
            decision_gw=decision_gw,
            through_gw=through_gw,
        )
        asof_features = build_feature_frame(asof_tables, target="match")
        prediction = _predict_gws(
            asof_tables,
            block_dir,
            season,
            list(range(decision_gw, through_gw + 1)),
            params.use_odds,
            features=asof_features,
            models=loaded_models[block_dir],
        )
        window = prediction[
            (prediction["season"] == season)
            & (prediction["gw"] >= decision_gw)
            & (prediction["gw"] <= through_gw)
        ].copy()
        current_gw = window[window["gw"] == decision_gw].copy()
        if current_gw.empty:
            raise ValueError(
                f"no as-of prediction rows for season {season} GW{decision_gw}; "
                "check historical roster/fixture coverage"
            )
        decision_windows[decision_gw] = window
        scored_rows.append(current_gw)

    predictions = pd.concat(scored_rows, ignore_index=True)

    def _window_for_decision(t: int) -> pd.DataFrame:
        return decision_windows[t]

    return replay(
        season=season,
        gws=gws_list,
        predictions=predictions,
        player_gw=player_gw,
        params=params,
        mode=mode,
        leakage_warnings=warnings,
        artifact_train_window=train_window,
        window_provider=_window_for_decision,
        fallback_price_provider=_window_for_decision,
    )


def run(
    season: int,
    *,
    gws: Iterable[int] | None = None,
    retrain_every: int | None = None,
    policy_params: BacktestParams | None = None,
    out_dir: Path | None = None,
    save: bool = True,
) -> BacktestResult:
    """CLI-ready entry point: run the backtest, print a summary, save the artifacts.

    ``pipeline.py`` wires ``fplai backtest`` to this function. Results are saved under
    ``<out_dir or DATA_DIR/backtests>/<season>-gw<first>-<last>/`` (``result.json`` +
    ``ledger.parquet``).
    """
    from rich.console import Console

    from fplai import config

    console = Console()
    result = run_backtest(
        season, gws=gws, policy_params=policy_params, retrain_every=retrain_every
    )
    first, last = result.gws[0], result.gws[-1]
    console.print(
        f"[bold]backtest[/bold]: {rules.season_label(season)} GW{first}-{last} "
        f"mode={result.mode}"
    )
    for name, ledger in result.policies.items():
        chips = ",".join(ledger.chips_played) or "none"
        console.print(
            f"  {name}: [bold]{ledger.total_points}[/bold] pts "
            f"(gross {ledger.total_gross_points}, hits -{ledger.total_hit_points}, "
            f"transfers {ledger.total_transfers}, chips {chips})"
        )
    quality = result.metrics.get("decision_quality", {})
    window_quality = quality.get("window", {})
    console.print(
        f"  decision window: {window_quality.get('gameweeks', len(result.gws))} GWs; "
        f"model average {quality.get('policies', {}).get('model', {}).get('points_per_gw')} "
        "net pts/GW"
    )
    for comparison_name, comparison in quality.get("comparisons", {}).items():
        console.print(
            f"  {comparison_name}: {comparison.get('points_delta', 0):+d} pts; "
            f"{comparison.get('gws_won', 0)}W-{comparison.get('gws_tied', 0)}T-"
            f"{comparison.get('gws_lost', 0)}L; "
            f"{comparison.get('mean_points_delta_per_gw')} pts/GW average"
        )
    references = quality.get("full_season_references", {})
    if references.get("eligible"):
        console.print(
            f"  references (approximate full 38-GW anchors, §7.3): average manager ≈ "
            f"{references['average_manager_points']}, top-10k ≈ {references['top_10k_points']}"
        )
    else:
        console.print(
            "  references: withheld — average-manager/top-10k anchors are full-season "
            "estimates and are not comparable to this partial window"
        )
    overall = result.metrics.get("overall", {})
    console.print(
        f"  xP accuracy: RMSE {overall.get('rmse')} MAE {overall.get('mae')} "
        f"(n={overall.get('n')}), within-GW Spearman "
        f"{result.metrics.get('spearman_within_gw')}"
    )
    for warning in result.leakage_warnings:
        console.print(f"  [yellow]caveat: {warning}[/yellow]")
    if save:
        target = (
            Path(out_dir)
            if out_dir is not None
            else config.DATA_DIR / "backtests" / f"{season}-gw{first:02d}-{last:02d}"
        )
        paths = result.save(target)
        console.print(f"  saved: {paths['result']} + {paths['ledger']}")
    return result
