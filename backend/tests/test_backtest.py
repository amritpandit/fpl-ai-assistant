"""Tests for the walk-forward backtest harness (fplai.backtest).

Offline tests replay a synthetic 3-GW mini-season (22 players, planted realized
points/minutes/prices) through the REAL MILP solver and assert the state-rolling
arithmetic (bank/FT/hits/sell prices), the §1.5 autosub rules on planted 0-minute
starters, ledger totals, chip-trigger behaviour and the result round-trip. One
``@pytest.mark.live`` test replays real GWs 30-32 of 2025-26 with the on-disk
artifacts (slow; excluded by default).
"""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from fplai import rules
from fplai.backtest import (
    BacktestParams,
    BacktestResult,
    apply_autosubs,
    compute_decision_quality_metrics,
    compute_xp_metrics,
    last5_xp_frame,
    replay,
    run_backtest,
    score_gw,
)
from fplai.backtest.harness import (
    _apply_transfers,
    _augment_live_season_schedule,
    _asof_prediction_tables,
    _apply_xp_calibration,
    _last5_asof_window,
    _normalize_gws,
)
from fplai.optimizer.state import OwnedPlayer

SEASON = 2025

# --------------------------------------------------------------------------------------
# Synthetic universe: 22 players, prices planted, one price riser (code 911)
# --------------------------------------------------------------------------------------

#: (player_code, position, team_code) — quotas satisfiable, club limit trivially met.
PLAYERS: list[tuple[int, str, int]] = [
    (901, "GKP", 1), (902, "GKP", 2), (903, "GKP", 3),
    (911, "DEF", 4), (912, "DEF", 5), (913, "DEF", 6), (914, "DEF", 7),
    (915, "DEF", 8), (916, "DEF", 9), (917, "DEF", 10),
    (921, "MID", 11), (922, "MID", 12), (923, "MID", 13), (924, "MID", 14),
    (925, "MID", 15), (926, "MID", 16), (927, "MID", 17),
    (931, "FWD", 18), (932, "FWD", 19), (933, "FWD", 20), (934, "FWD", 1),
    (935, "FWD", 2),
]
CODES = [c for c, _, _ in PLAYERS]
POSITIONS = {c: p for c, p, _ in PLAYERS}

#: Planted per-GW prices: everyone 50, except 911 rises 50 -> 54 -> 56.
PRICE_PLAN: dict[int, dict[int, int]] = {
    1: {c: 50 for c in CODES},
    2: {c: 50 for c in CODES} | {911: 54},
    3: {c: 50 for c in CODES} | {911: 56},
}

#: Planted realized minutes: everyone 90, except 921 (dominant xP -> always starts)
#: sits out GW2 entirely — the autosub test target.
MINUTES_PLAN: dict[int, dict[int, int]] = {
    1: {c: 90 for c in CODES},
    2: {c: 90 for c in CODES} | {921: 0},
    3: {c: 90 for c in CODES},
}

#: Planted realized points: base 2, stars 921/931 return more (except 921's GW2 blank).
POINTS_PLAN: dict[int, dict[int, int]] = {
    1: {c: 2 for c in CODES} | {921: 12, 931: 8},
    2: {c: 2 for c in CODES} | {921: 0, 931: 6},
    3: {c: 2 for c in CODES} | {921: 9, 931: 7},
}


def make_player_gw(
    gws: list[int],
    *,
    points: dict[int, dict[int, int]] | None = None,
    minutes: dict[int, dict[int, int]] | None = None,
    prices: dict[int, dict[int, int]] | None = None,
) -> pd.DataFrame:
    """Synthetic player_gw rows (season fixed) from the planted per-GW dicts."""
    points = points if points is not None else POINTS_PLAN
    minutes = minutes if minutes is not None else MINUTES_PLAN
    prices = prices if prices is not None else PRICE_PLAN
    rows = [
        {
            "season": SEASON,
            "gw": gw,
            "player_code": code,
            "position": pos,
            "team_code": team,
            "minutes": minutes[gw][code],
            "total_points": points[gw][code],
            "value": prices[gw][code],
            "n_fixtures": 1,
        }
        for gw in gws
        for code, pos, team in PLAYERS
    ]
    return pd.DataFrame(rows)


def make_predictions(xp_by_gw: dict[int, dict[int, float]], q0: float = 0.05) -> pd.DataFrame:
    """Synthetic model-xP frame: season, gw, player_code, xp, q0, n_fixtures."""
    rows = [
        {"season": SEASON, "gw": gw, "player_code": code, "xp": xp, "q0": q0,
         "n_fixtures": 1}
        for gw, per_player in xp_by_gw.items()
        for code, xp in per_player.items()
    ]
    return pd.DataFrame(rows)


def default_xp() -> pd.DataFrame:
    """xP for GWs 1-3: flat 2.0, with 921 (12.0) and 931 (6.0) dominant every GW."""
    per_gw = {c: 2.0 for c in CODES} | {921: 12.0, 931: 6.0}
    return make_predictions({1: dict(per_gw), 2: dict(per_gw), 3: dict(per_gw)})


FAST = BacktestParams(
    horizon=3,
    time_limit_s=10.0,
    mip_rel_gap=0.01,
    evaluate_chips=False,
    run_baselines=True,
)


@pytest.fixture(scope="module")
def mini_result() -> BacktestResult:
    """The 3-GW mini-replay through the real MILP (shared across assertions)."""
    return replay(
        season=SEASON,
        gws=[1, 2, 3],
        predictions=default_xp(),
        player_gw=make_player_gw([1, 2, 3]),
        params=FAST,
    )


# --------------------------------------------------------------------------------------
# Autosubs (FPL_KNOWLEDGE §1.5)
# --------------------------------------------------------------------------------------


class TestAutosubs:
    LINEUP = [901, 911, 912, 913, 914, 921, 922, 923, 924, 931, 932]  # 4-4-2
    BENCH = [902, 915, 925, 933]  # GK, DEF, MID, FWD

    @staticmethod
    def minutes(zeros: set[int]) -> dict[int, int]:
        return {c: 0 if c in zeros else 90 for c in CODES}

    def test_zero_min_starter_replaced_by_first_playing_bench(self) -> None:
        xi, subs = apply_autosubs(
            self.LINEUP, self.BENCH, POSITIONS, self.minutes({921})
        )
        assert subs == [(921, 915)]  # first outfield bench slot covers the absent MID
        assert 921 not in xi and 915 in xi

    def test_gk_replaced_only_by_bench_gk(self) -> None:
        xi, subs = apply_autosubs(self.LINEUP, self.BENCH, POSITIONS, self.minutes({901}))
        assert subs == [(901, 902)]
        assert 901 not in xi and 902 in xi
        # bench GK absent too -> nobody covers the GK slot
        xi2, subs2 = apply_autosubs(
            self.LINEUP, self.BENCH, POSITIONS, self.minutes({901, 902})
        )
        assert subs2 == [] and 901 in xi2

    def test_formation_guard_blocks_illegal_entry(self) -> None:
        # 3-5-2 lineup; the absent starter is a DEF -> a bench FWD may not replace him
        lineup = [901, 911, 912, 913, 921, 922, 923, 924, 925, 931, 932]
        bench = [902, 933, 915, 926]  # outfield priority: FWD, DEF, MID
        xi, subs = apply_autosubs(lineup, bench, POSITIONS, self.minutes({911}))
        # FWD 933 would make DEF count 2 < 3 (illegal) — the bench DEF steps in instead
        assert subs == [(911, 915)]
        assert 933 not in xi

    def test_played_starter_never_replaced(self) -> None:
        minutes = self.minutes(set())  # everyone played (even a 1-pointer stays)
        xi, subs = apply_autosubs(self.LINEUP, self.BENCH, POSITIONS, minutes)
        assert subs == [] and xi == list(self.LINEUP)

    def test_bench_boost_empty_bench_no_subs(self) -> None:
        xi, subs = apply_autosubs(self.LINEUP, [], POSITIONS, self.minutes({921}))
        assert subs == [] and xi == list(self.LINEUP)


class TestScoreGw:
    SQUAD = TestAutosubs.LINEUP + TestAutosubs.BENCH

    def test_captain_doubles_and_vice_fallback(self) -> None:
        points = {c: 2 for c in CODES} | {921: 10, 931: 6}
        minutes = {c: 90 for c in CODES}
        scored = score_gw(
            squad=self.SQUAD, lineup=TestAutosubs.LINEUP, bench_order=TestAutosubs.BENCH,
            captain=921, vice=931, chip=None, points=points, minutes=minutes,
            positions=POSITIONS,
        )
        assert scored.gross_points == (9 * 2 + 10 + 6) + 10  # XI sum + captain extra
        assert scored.effective_captain == 921
        assert scored.captain_points == 20 and scored.captain_success
        # captain blanks -> vice doubled instead; captain autosubbed out
        minutes2 = minutes | {921: 0}
        scored2 = score_gw(
            squad=self.SQUAD, lineup=TestAutosubs.LINEUP, bench_order=TestAutosubs.BENCH,
            captain=921, vice=931, chip=None, points=points | {921: 0},
            minutes=minutes2, positions=POSITIONS,
        )
        assert scored2.effective_captain == 931
        assert scored2.autosubs == [(921, 915)]
        assert scored2.gross_points == (9 * 2 + 6 + 2) + 6  # subbed XI + vice extra

    def test_triple_captain_and_bench_boost(self) -> None:
        points = {c: 2 for c in CODES} | {921: 10}
        minutes = {c: 90 for c in CODES}
        tc = score_gw(
            squad=self.SQUAD, lineup=TestAutosubs.LINEUP, bench_order=TestAutosubs.BENCH,
            captain=921, vice=931, chip="tc1", points=points, minutes=minutes,
            positions=POSITIONS,
        )
        assert tc.gross_points == (10 * 2 + 10) + 20  # XI + 2x extra
        assert tc.captain_points == 30
        bb = score_gw(
            squad=self.SQUAD, lineup=TestAutosubs.LINEUP, bench_order=[],
            captain=921, vice=931, chip="bb1", points=points, minutes=minutes,
            positions=POSITIONS,
        )
        assert bb.gross_points == (14 * 2 + 10) + 10  # all 15 + captain extra
        assert bb.bench_points == 0


# --------------------------------------------------------------------------------------
# Transfer / sell-price arithmetic (FPL_KNOWLEDGE §1.8)
# --------------------------------------------------------------------------------------


def test_apply_transfers_sell_price_and_bank() -> None:
    squad = [
        OwnedPlayer(player_code=911, purchase_price=50, current_price=56),
        OwnedPlayer(player_code=912, purchase_price=50, current_price=46),
    ]
    values = {911: 56, 912: 46, 921: 60}
    new_squad, bank = _apply_transfers(squad, 10, [921], [911, 912], values.get)
    # 911: bought 50 now 56 -> sell 53 (50% fee); 912: full fall borne -> 46
    assert bank == 10 + rules.sell_price(50, 56) + 46 - 60 == 10 + 53 + 46 - 60
    codes = [p.player_code for p in new_squad]
    assert codes == [921] and new_squad[0].purchase_price == 60


def test_apply_transfers_rejects_unknown_sale() -> None:
    with pytest.raises(RuntimeError, match="not owned"):
        _apply_transfers([], 0, [], [999], lambda _c: 50)


# --------------------------------------------------------------------------------------
# Last-5 baseline frame
# --------------------------------------------------------------------------------------


def test_last5_frame_mean_and_no_same_gw_leak() -> None:
    pg = make_player_gw([1, 2, 3])
    frame = last5_xp_frame(pg, SEASON, [1, 2, 3])
    row = frame.set_index(["gw", "player_code"])
    # GW1: no history -> xp 0, q0 1
    assert row.loc[(1, 921), "xp"] == 0.0 and row.loc[(1, 921), "q0"] == 1.0
    # GW2: exactly GW1's points (12 for 921) — GW2's own 0 not leaked
    assert row.loc[(2, 921), "xp"] == 12.0
    assert row.loc[(2, 921), "q0"] == 0.0
    # GW3: mean of GW1+GW2 (12 + 0) / 2; q0 = one blank of two
    assert row.loc[(3, 921), "xp"] == 6.0
    assert row.loc[(3, 921), "q0"] == 0.5


def test_last5_asof_window_freezes_average_and_player_pool_at_decision() -> None:
    history = pd.DataFrame(
        [
            {"season": 2024, "gw": 37, "player_code": 901, "total_points": 4, "minutes": 90},
            {"season": 2024, "gw": 38, "player_code": 901, "total_points": 8, "minutes": 90},
            {"season": 2025, "gw": 1, "player_code": 901, "total_points": 12, "minutes": 90},
            {"season": 2025, "gw": 2, "player_code": 901, "total_points": 0, "minutes": 0},
            # Must not affect the GW2 decision's forecast for GW2 or GW3.
            {"season": 2025, "gw": 3, "player_code": 901, "total_points": 100, "minutes": 90},
        ]
    )
    asof_pool = pd.DataFrame(
        [
            {"season": 2025, "gw": gw, "player_code": code, "price": 50,
             "position": "MID", "team_code": 1, "xp": 20.0, "q0": 0.0}
            for gw in (2, 3)
            for code in (901, 902)
        ]
    )

    frozen = _last5_asof_window(history, 2025, 2, asof_pool, window=5)
    by_gw = frozen.set_index(["gw", "player_code"])

    # (4 + 8 + 12) / 3, repeated across the horizon; GW2/GW3 actuals are excluded.
    assert by_gw.loc[(2, 901), "xp"] == 8.0
    assert by_gw.loc[(3, 901), "xp"] == 8.0
    assert by_gw.loc[(2, 901), "q0"] == 0.0
    assert by_gw.loc[(3, 901), "q0"] == 0.0
    # Same point-in-time player pool: a player with no pre-decision history remains 0/1.
    assert by_gw.loc[(2, 902), "xp"] == 0.0
    assert by_gw.loc[(3, 902), "xp"] == 0.0
    assert by_gw.loc[(2, 902), "q0"] == 1.0


# --------------------------------------------------------------------------------------
# The 3-GW mini-replay: state rolling, autosubs, ledger totals, baselines, metrics
# --------------------------------------------------------------------------------------


class TestMiniReplay:
    def test_ledger_shape_and_labels(self, mini_result: BacktestResult) -> None:
        assert mini_result.season == SEASON and mini_result.gws == [1, 2, 3]
        assert set(mini_result.policies) == {"model", "last5", "set_and_forget"}
        for ledger in mini_result.policies.values():
            assert [r.gw for r in ledger.rows] == [1, 2, 3]
        assert mini_result.references["average_manager"] == 2250
        assert mini_result.references["top_10k"] == 2625

    def test_initial_build_bank_and_unlimited_transfers(
        self, mini_result: BacktestResult
    ) -> None:
        row1 = mini_result.policies["model"].rows[0]
        assert row1.free_transfers is None  # unlimited initial build
        assert row1.hit_points == 0 and row1.n_transfers == 0
        assert len(row1.squad) == 15 and len(set(row1.squad)) == 15
        cost = sum(PRICE_PLAN[1][c] for c in row1.squad)
        assert row1.bank == 1000 - cost
        assert row1.squad_value == cost
        assert row1.team_value == 1000  # purchase == current at build -> sell == price

    def test_free_transfer_rolling(self, mini_result: BacktestResult) -> None:
        rows = mini_result.policies["model"].rows
        assert rows[1].free_transfers == 1  # 1 FT after the unlimited build week
        expected = rules.next_free_transfers(
            rows[1].free_transfers, rows[1].n_transfers, SEASON, False
        )
        assert rows[2].free_transfers == expected

    def test_bank_and_team_value_arithmetic(self, mini_result: BacktestResult) -> None:
        rows = mini_result.policies["model"].rows
        purchase = {c: PRICE_PLAN[1][c] for c in rows[0].squad}
        bank = rows[0].bank
        for row in rows[1:]:
            values = PRICE_PLAN[row.gw]
            for out in row.transfers_out:
                bank += rules.sell_price(purchase.pop(out), values[out])
            for code in row.transfers_in:
                bank -= values[code]
                purchase[code] = values[code]
            assert row.bank == bank
            assert sorted(row.squad) == sorted(purchase)
            assert row.squad_value == sum(values[c] for c in row.squad)
            assert row.team_value == bank + sum(
                rules.sell_price(purchase[c], values[c]) for c in row.squad
            )

    def test_points_recompute_from_planted_data(self, mini_result: BacktestResult) -> None:
        for ledger in mini_result.policies.values():
            for row in ledger.rows:
                points = POINTS_PLAN[row.gw]
                base = sum(points[c] for c in row.lineup)
                extra = (
                    points[row.effective_captain]
                    if row.effective_captain is not None
                    else 0
                )
                assert row.gross_points == base + extra
                assert row.points == row.gross_points - row.hit_points
            assert ledger.total_points == sum(r.points for r in ledger.rows)

    def test_autosub_applied_to_planted_zero_min_starter(
        self, mini_result: BacktestResult
    ) -> None:
        # 921 has dominant xP (always fielded) but 0 planted minutes in GW2
        row2 = mini_result.policies["model"].rows[1]
        assert 921 in [out for out, _in in row2.autosubs]
        assert 921 not in row2.lineup
        sub_in = dict(row2.autosubs)[921]
        assert sub_in in row2.lineup

    def test_captain_fields_consistent(self, mini_result: BacktestResult) -> None:
        for row in mini_result.policies["model"].rows:
            points = POINTS_PLAN[row.gw]
            minutes = MINUTES_PLAN[row.gw]
            if minutes[row.captain] > 0:
                assert row.effective_captain == row.captain
            assert row.captain_points == (
                2 * points[row.effective_captain]
                if row.effective_captain is not None
                else 0
            )
            top = max(points[c] for c in row.lineup)
            assert row.captain_success == (
                row.effective_captain is not None
                and points[row.effective_captain] >= top
            )

    def test_set_and_forget_never_moves(self, mini_result: BacktestResult) -> None:
        ledger = mini_result.policies["set_and_forget"]
        squads = {tuple(sorted(r.squad)) for r in ledger.rows}
        assert len(squads) == 1
        for row in ledger.rows:
            assert row.n_transfers == 0 and row.hit_points == 0 and row.chip is None
            assert row.bank == ledger.rows[0].bank
        # autocaptain = highest-xP XI member = 921 (xp 12) whenever fielded
        assert ledger.rows[0].captain == 921

    def test_metrics_shapes(self, mini_result: BacktestResult) -> None:
        metrics = mini_result.metrics
        assert set(metrics["by_category"]) == {"zeros", "blanks", "tickers", "haulers"}
        assert metrics["overall"]["n"] == 66  # 22 players x 3 GWs
        assert metrics["overall"]["rmse"] >= 0.0
        assert metrics["by_position"] == {}  # synthetic predictions carry no position
        # spearman defined (planted variation exists)
        assert metrics["spearman_within_gw"] is None or -1 <= metrics["spearman_within_gw"] <= 1


def test_predicted_xp_bands_measure_calibration_on_matched_rows_only() -> None:
    preds = pd.DataFrame(
        {
            "season": [SEASON] * 7,
            "gw": [1] * 7,
            "player_code": [1, 2, 3, 4, 5, 6, 7],
            "xp": [0.5, 1.5, 2.5, 4.5, 6.5, 8.5, 8.0],
        }
    )
    actual = pd.DataFrame(
        {
            "season": [SEASON] * 7,
            "gw": [1] * 7,
            # Code 7 has no realized row; code 8 has no prediction.
            "player_code": [1, 2, 3, 4, 5, 6, 8],
            "total_points": [0, 1, 4, 2, 5, 12, 3],
        }
    )

    metrics = compute_xp_metrics(preds, actual, [1])
    bands = metrics["by_predicted_xp_band"]

    assert bands["<1"] == {
        "n": 1,
        "mean_predicted_xp": 0.5,
        "mean_realized_points": 0.0,
        "bias": 0.5,
        "mae": 0.5,
        "rmse": 0.5,
    }
    assert bands["1–2"]["bias"] == 0.5
    assert bands["2–4"]["bias"] == -1.5
    assert bands["4–6"]["bias"] == 2.5
    assert bands["6–8"]["bias"] == 1.5
    assert bands["8+"]["n"] == 1
    assert bands["8+"]["bias"] == -3.5
    # Only matched realized rows enter the six calibration bands.
    assert sum(value["n"] for value in bands.values()) == 6
    assert metrics["coverage"]["missing_predictions"] == 1
    assert metrics["coverage"]["predictions_without_realized_row"] == 1


def test_frozen_xp_calibration_is_monotone_and_clips_negative_values() -> None:
    values = [-1.0, 0.1589, 1.4897, 2.8734, 4.6817, 6.8074, 9.1612, 12.0]
    calibrated = _apply_xp_calibration(values)

    assert calibrated[0] == 0.0
    assert calibrated[1:7].tolist() == pytest.approx(
        [0.1777, 1.6346, 2.9752, 4.1451, 5.2849, 6.4]
    )
    assert all(a <= b for a, b in zip(calibrated, calibrated[1:]))


def test_xp_calibration_pilot_is_diagnostic_for_2026_holdout_only() -> None:
    predictions = pd.DataFrame({
        "season": [2026] * 6, "gw": [1] * 6, "player_code": [1, 2, 3, 4, 5, 6],
        "xp": [0.1589, 1.4897, 2.8734, 4.6817, 6.8074, 9.1612],
    })
    actual = pd.DataFrame({
        "season": [2026] * 6, "gw": [1] * 6, "player_code": [1, 2, 3, 4, 5, 6],
        "total_points": [0.1777, 1.6346, 2.9752, 4.1451, 5.2849, 6.4],
    })

    pilot = compute_xp_metrics(predictions, actual, [1])["xp_calibration_pilot"]
    assert pilot is not None
    assert pilot["source_season"] == 2025
    assert pilot["applied_to_strategy"] is False
    assert pilot["matched_rows"] == 6
    assert pilot["raw"]["mae"] > 0.0
    assert pilot["calibrated"]["mae"] == pytest.approx(0.0, abs=1e-4)
    assert pilot["mae_improvement"] > 0.0


def test_xp_calibration_pilot_is_not_applied_to_2025_source_season() -> None:
    predictions = pd.DataFrame({
        "season": [SEASON], "gw": [1], "player_code": [901], "xp": [1.0]
    })
    actual = pd.DataFrame({
        "season": [SEASON], "gw": [1], "player_code": [901], "total_points": [1]
    })
    assert compute_xp_metrics(predictions, actual, [1])["xp_calibration_pilot"] is None


def test_metrics_by_category_planted_values() -> None:
    preds = make_predictions({1: {901: 0.0, 902: 2.0, 903: 4.0, 911: 8.0}})
    pg = make_player_gw([1])
    # realized: 901..903 = 2 pts (blanks), 911 = 2 -> plant custom values instead
    pg.loc[pg.player_code == 901, "total_points"] = 0
    pg.loc[pg.player_code == 902, "total_points"] = 2
    pg.loc[pg.player_code == 903, "total_points"] = 4
    pg.loc[pg.player_code == 911, "total_points"] = 8
    m = compute_xp_metrics(preds, pg, [1])
    assert m["by_category"]["zeros"] == {"rmse": 0.0, "mae": 0.0, "n": 1}
    assert m["by_category"]["blanks"]["n"] == 1 and m["by_category"]["blanks"]["rmse"] == 0.0
    assert m["by_category"]["tickers"]["n"] == 1
    assert m["by_category"]["haulers"]["n"] == 1
    assert m["overall"]["n"] == 4 and math.isclose(m["overall"]["rmse"], 0.0)


# --------------------------------------------------------------------------------------
# Chip policy: BB trigger fires and the forced-now solve is adopted
# --------------------------------------------------------------------------------------


def test_bb_chip_trigger_fires_and_scores_bench() -> None:
    # GW1: flat 1.0 xP (bench EV 4 < threshold -> no chip solve);
    # GW2: 6.0 xP for everyone (bench EV 24 >= 10 -> BB fires; delta >> margin).
    xp = make_predictions(
        {1: {c: 1.0 for c in CODES}, 2: {c: 6.0 for c in CODES}}
    )
    points = {1: {c: 2 for c in CODES}, 2: {c: 2 for c in CODES}}
    minutes = {1: {c: 90 for c in CODES}, 2: {c: 90 for c in CODES}}
    prices = {1: {c: 50 for c in CODES}, 2: {c: 50 for c in CODES}}
    result = replay(
        season=SEASON,
        gws=[1, 2],
        predictions=xp,
        player_gw=make_player_gw([1, 2], points=points, minutes=minutes, prices=prices),
        params=BacktestParams(
            horizon=2,
            time_limit_s=10.0,
            evaluate_chips=True,
            tc_captain_xp_threshold=99.0,  # keep TC quiet — this test isolates BB
            run_baselines=False,
        ),
    )
    rows = result.policies["model"].rows
    assert rows[0].chip is None
    assert rows[1].chip == "bb1"
    # BB week: all 15 score (2 each) + captain extra
    assert rows[1].gross_points == 15 * 2 + 2
    assert rows[1].bench_points == 0
    assert result.policies["model"].chips_played == ["bb1"]


# --------------------------------------------------------------------------------------
# Result round-trip + validation
# --------------------------------------------------------------------------------------


def test_to_frame_and_save_roundtrip(mini_result: BacktestResult, tmp_path) -> None:
    frame = mini_result.to_frame()
    assert len(frame) == 3 * 3  # 3 policies x 3 GWs
    assert {"policy", "gw", "points", "bank", "team_value", "chip"} <= set(frame.columns)
    paths = mini_result.save(tmp_path)
    assert paths["result"].exists() and paths["ledger"].exists()
    payload = json.loads(paths["result"].read_text())
    assert payload["season"] == SEASON
    assert payload["policies"]["model"]["total_points"] == (
        mini_result.policies["model"].total_points
    )
    assert len(pd.read_parquet(paths["ledger"])) == len(frame)


def test_normalize_gws_rejects_gaps() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        _normalize_gws([1, 3], [1, 2, 3])
    with pytest.raises(ValueError, match="no player_gw rows"):
        _normalize_gws([4], [1, 2, 3])
    assert _normalize_gws(None, [5, 6, 7]) == [5, 6, 7]
    assert _normalize_gws(range(6, 8), [5, 6, 7]) == [6, 7]


def test_asof_prediction_tables_mask_future_outcomes_and_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fplai.pipeline as pipeline

    pm = pd.DataFrame(
        [
            {"season": 2024, "gw": 38, "player_code": 10, "minutes": 90.0},
            {"season": 2025, "gw": 1, "player_code": 10, "minutes": 90.0},
            # This actual future appearance must not reach the decision snapshot.
            {"season": 2025, "gw": 2, "player_code": 10, "minutes": 90.0},
        ]
    )
    fixtures = pd.DataFrame(
        [
            {"season": 2025, "gw": 1, "fpl_fixture_id": 101, "void": False,
             "home_goals": 1.0, "away_goals": 0.0},
            {"season": 2025, "gw": 2, "fpl_fixture_id": 102, "void": False,
             "home_goals": 2.0, "away_goals": 1.0},
            {"season": 2025, "gw": 3, "fpl_fixture_id": 103, "void": False,
             "home_goals": 0.0, "away_goals": 3.0},
            {"season": 2026, "gw": 1, "fpl_fixture_id": 104, "void": False,
             "home_goals": 1.0, "away_goals": 1.0},
        ]
    )
    availability = pd.DataFrame(
        [
            {"season": 2025, "gw": 1, "player_code": 10, "status": "a"},
            {"season": 2025, "gw": 2, "player_code": 10, "status": "d"},
            {"season": 2025, "gw": 3, "player_code": 10, "status": "i"},
        ]
    )
    captured: dict[str, pd.DataFrame] = {}

    def fake_future_player_match(
        history: pd.DataFrame, target_fx: pd.DataFrame
    ) -> pd.DataFrame:
        captured["history"] = history.copy()
        captured["target_fx"] = target_fx.copy()
        return pd.DataFrame(
            [
                {"season": 2025, "gw": 2, "player_code": 10, "minutes": float("nan")},
                {"season": 2025, "gw": 3, "player_code": 10, "minutes": float("nan")},
            ]
        )

    monkeypatch.setattr(pipeline, "_future_player_match", fake_future_player_match)
    snapshot = _asof_prediction_tables(
        {
            "player_match": pm,
            "fixtures": fixtures,
            "availability": availability,
            "teams": pd.DataFrame(
                [
                    {"season": 2025, "team_code": 1},
                    {"season": 2026, "team_code": 1},
                ]
            ),
        },
        season=2025,
        decision_gw=2,
        through_gw=3,
    )

    history = captured["history"]
    assert set(history.loc[history["season"] == 2025, "gw"]) == {1}
    assert set(captured["target_fx"]["gw"]) == {2, 3}
    # The synthetic rows replace, rather than reuse, actual future player outcomes.
    current = snapshot["player_match"].query("season == 2025 and gw == 2")
    assert len(current) == 1 and pd.isna(current.iloc[0]["minutes"])
    fx = snapshot["fixtures"].set_index("gw")
    assert fx.loc[1, "home_goals"] == 1.0
    assert pd.isna(fx.loc[2, "home_goals"]) and pd.isna(fx.loc[3, "away_goals"])
    assert set(snapshot["availability"]["gw"]) == {1, 2}
    assert set(snapshot["teams"]["season"]) == {2025}


def test_live_season_schedule_is_used_only_for_matching_backtest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fplai.data import live

    tables = {"fixtures": pd.DataFrame({"season": [2025], "gw": [38]})}
    live_ctx = type("LiveContext", (), {"season": 2026})()
    calls: list[object] = []

    def fake_augment(
        original: dict[str, pd.DataFrame], context: object
    ) -> dict[str, pd.DataFrame]:
        calls.append(context)
        return {
            **original,
            "fixtures": pd.concat(
                [
                    original["fixtures"],
                    pd.DataFrame({"season": [2026], "gw": [1]}),
                ],
                ignore_index=True,
            ),
        }

    monkeypatch.setattr(live, "augment_tables", fake_augment)

    current = _augment_live_season_schedule(tables, 2026, live_ctx)
    assert set(current["fixtures"]["season"]) == {2025, 2026}
    assert _augment_live_season_schedule(tables, 2025, live_ctx) is tables
    assert _augment_live_season_schedule(tables, 2026, None) is tables
    assert calls == [live_ctx]


# --------------------------------------------------------------------------------------
# Real-data smoke test (slow; needs data/processed + data/models on disk)
# --------------------------------------------------------------------------------------


@pytest.mark.live
def test_real_backtest_gws_30_32() -> None:
    """3-GW real replay of 2025-26 with the existing artifacts: sane, positive totals."""
    result = run_backtest(
        2025,
        gws=range(30, 33),
        policy_params=BacktestParams(horizon=3, time_limit_s=10.0),
    )
    assert result.mode == "coarse-pretrained"
    assert result.gws == [30, 31, 32]
    for name, ledger in result.policies.items():
        assert len(ledger.rows) == 3, name
        assert ledger.total_points > 0, name
        for row in ledger.rows:
            is_bb = row.chip is not None and row.chip.startswith("bb")
            assert len(row.lineup) == (15 if is_bb else 11)
            assert row.bank >= 0
    # existing artifacts were trained on all seasons incl. 2025 -> loud leakage warning
    assert any("LEAKY" in w or "train" in w for w in result.leakage_warnings)
    assert result.metrics["overall"]["n"] > 1000



def test_xp_metrics_report_prediction_coverage_and_position_category() -> None:
    preds = make_predictions({1: {901: 0.0, 902: 2.0, 903: 4.0, 911: 8.0}})
    preds["position"] = ["GKP", "GKP", "GKP", "DEF"]
    pg = make_player_gw([1])
    pg.loc[pg.player_code == 901, "total_points"] = 0
    pg.loc[pg.player_code == 902, "total_points"] = 2
    pg.loc[pg.player_code == 903, "total_points"] = 4
    pg.loc[pg.player_code == 911, "total_points"] = 8

    metrics = compute_xp_metrics(preds, pg, [1])

    assert metrics["coverage"]["realized_player_gw_rows"] == 22
    assert metrics["coverage"]["matched_realized_rows"] == 4
    assert metrics["coverage"]["missing_predictions"] == 18
    assert metrics["coverage"]["realized_row_coverage_pct"] == pytest.approx(18.18)
    assert metrics["coverage"]["by_gw"]["1"]["prediction_rows"] == 4
    assert metrics["by_position_category"]["GKP"]["zeros"]["n"] == 1
    assert metrics["by_position_category"]["DEF"]["haulers"]["n"] == 1


def test_xp_metrics_reject_duplicate_player_gameweek_rows() -> None:
    preds = make_predictions({1: {901: 2.0}})
    duplicated = pd.concat([preds, preds], ignore_index=True)
    pg = make_player_gw([1])

    with pytest.raises(ValueError, match="duplicate prediction rows"):
        compute_xp_metrics(duplicated, pg, [1])


def test_decision_quality_metrics_pair_model_against_baselines(
    mini_result: BacktestResult,
) -> None:
    quality = mini_result.metrics["decision_quality"]

    assert quality["window"] == {
        "gameweeks": 3,
        "from_gw": 1,
        "through_gw": 3,
        "is_full_38_gw_season": False,
    }
    assert set(quality["policies"]) == {"model", "last5", "set_and_forget"}
    assert quality["comparisons"]["model_vs_last5"]["shared_gameweeks"] == 3
    assert quality["comparisons"]["model_vs_set_and_forget"]["shared_gameweeks"] == 3
    assert quality["comparisons"]["model_vs_last5"]["points_delta"] == (
        mini_result.policies["model"].total_points
        - mini_result.policies["last5"].total_points
    )
    assert quality["full_season_references"]["eligible"] is False
    assert quality["full_season_references"]["average_manager_points"] is None


def test_decision_quality_reference_anchors_require_all_38_gws() -> None:
    from fplai.backtest import GwLedger, PolicyLedger

    rows = [
        GwLedger(
            gw=gw,
            points=60,
            gross_points=60,
            bench_points=0,
            hit_points=0,
            n_transfers=0,
            bank=0,
            squad_value=1000,
            team_value=1000,
            free_transfers=1,
        )
        for gw in range(1, 39)
    ]
    ledger = PolicyLedger(
        name="model",
        rows=rows,
        total_points=60 * 38,
        total_gross_points=60 * 38,
    )

    quality = compute_decision_quality_metrics({"model": ledger}, list(range(1, 39)))

    assert quality["full_season_references"]["eligible"] is True
    assert quality["full_season_references"]["average_manager_points"] == 2250
    assert quality["full_season_references"]["top_10k_points"] == 2625


def test_decision_quality_withholds_2025_reference_anchors_for_other_seasons() -> None:
    from fplai.backtest import GwLedger, PolicyLedger

    rows = [
        GwLedger(
            gw=gw,
            points=60,
            gross_points=60,
            bench_points=0,
            hit_points=0,
            n_transfers=0,
            bank=0,
            squad_value=1000,
            team_value=1000,
            free_transfers=1,
        )
        for gw in range(1, 39)
    ]
    ledger = PolicyLedger(
        name="model",
        rows=rows,
        total_points=60 * 38,
        total_gross_points=60 * 38,
    )

    quality = compute_decision_quality_metrics(
        {"model": ledger}, list(range(1, 39)), season=2023
    )

    references = quality["full_season_references"]
    assert references["eligible"] is False
    assert references["average_manager_points"] is None
    assert references["top_10k_points"] is None
    assert "2023" in references["note"]
