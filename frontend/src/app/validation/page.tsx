"use client";

/** Evidence-led model validation: walk-forward strategy results and xP accuracy. */

import { useEffect, useMemo, useState } from "react";
import { DATA_BASE } from "@/lib/staticBundle";
import { LineChart } from "@/components/charts";
import {
  Card,
  CardHead,
  EmptyState,
  PageTitle,
  Skeleton,
  StatusBadge,
} from "@/components/ui";

interface LedgerRow {
  gw: number;
  points: number;
  gross_points: number;
  hit_points: number;
  n_transfers: number;
  chip: string | null;
}

interface PolicyLedger {
  total_points: number;
  total_gross_points: number;
  total_hit_points: number;
  total_transfers: number;
  chips_played: string[];
  rows: LedgerRow[];
}

interface PolicyQuality {
  points_per_gw: number | null;
  hits_per_gw: number | null;
  transfers_per_gw: number | null;
  total_bench_points_left: number;
  captain_success_pct: number | null;
  captain_successes: number;
  captain_attempts: number;
  mean_expected_points: number | null;
  mean_solve_seconds: number | null;
}

interface ErrorMetrics {
  rmse: number | null;
  mae: number | null;
  n: number;
}

interface Comparison {
  points_delta: number;
  gross_points_delta: number;
  mean_points_delta_per_gw: number | null;
  gws_won: number;
  gws_tied: number;
  gws_lost: number;
  win_rate_pct: number | null;
  decisive_win_rate_pct: number | null;
}

interface ValidationReport {
  season: number;
  gws: number[];
  mode: string;
  policies: Record<string, PolicyLedger>;
  metrics: {
    overall: { rmse: number | null; mae: number | null; n: number };
    coverage: {
      realized_row_coverage_pct: number;
      matched_realized_rows: number;
      missing_predictions: number;
      predictions_without_realized_row: number;
      by_gw: Record<string, {
        realized_rows: number;
        prediction_rows: number;
        matched_rows: number;
        missing_predictions: number;
        coverage_pct: number;
      }>;
    };
    spearman_within_gw: number | null;
    by_category: Record<string, ErrorMetrics>;
    by_position: Record<string, ErrorMetrics>;
    by_predicted_xp_band?: Record<string, {
      n: number;
      mean_predicted_xp: number | null;
      mean_realized_points: number | null;
      bias: number | null;
      mae: number | null;
      rmse: number | null;
    }>;
    xp_calibration_pilot?: {
      source_season: number;
      method: string;
      applied_to_strategy: boolean;
      matched_rows: number;
      raw: { mae: number | null; rmse: number | null; mean_bias: number | null; spearman: number | null };
      calibrated: { mae: number | null; rmse: number | null; mean_bias: number | null; spearman: number | null };
      mae_improvement: number | null;
      rmse_improvement: number | null;
      calibration_knots: { mean_predicted_xp: number; mean_realized_points: number; source_rows: number }[];
      note: string;
    } | null;
    decision_quality: {
      policies: Record<string, PolicyQuality>;
      comparisons: Record<string, Comparison>;
      full_season_references: {
        eligible: boolean;
        average_manager_points: number | null;
        top_10k_points: number | null;
        note: string;
      };
      interpretation_note: string;
    };
  };
  leakage_warnings: string[];
}

const POLICY_LABELS: Record<string, string> = {
  model: "PITCHSIDE",
  last5: "LAST FIVE",
  set_and_forget: "SET & FORGET",
};

const RETURN_LABELS: Record<string, string> = {
  zeros: "ZEROS · 0 PTS",
  blanks: "BLANKS · 1–2 PTS",
  tickers: "TICKERS · 3–4 PTS",
  haulers: "HAULERS · 5+ PTS",
};

const POSITION_LABELS: Record<string, string> = {
  GKP: "GOALKEEPERS",
  DEF: "DEFENDERS",
  MID: "MIDFIELDERS",
  FWD: "FORWARDS",
};

const number = (value: number | null | undefined, digits = 0) =>
  value === null || value === undefined || !Number.isFinite(value)
    ? "—"
    : value.toLocaleString(undefined, {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      });

function signed(value: number | null | undefined) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toLocaleString()}`;
}

function cumulative(rows: LedgerRow[], gws: number[]) {
  const byGw = new Map(rows.map((row) => [row.gw, row.points]));
  let total = 0;
  return gws.map((gw) => {
    const points = byGw.get(gw);
    if (points !== undefined) total += points;
    return points === undefined ? null : total;
  });
}

function MetricCard({
  label,
  value,
  note,
}: {
  label: string;
  value: string;
  note?: string;
}) {
  return (
    <Card className="px-4 py-3">
      <div className="microlabel">{label}</div>
      <div className="display mt-2 text-[25px] tnum">{value}</div>
      {note ? <div className="mt-1 text-[10px] leading-relaxed text-ink-dim">{note}</div> : null}
    </Card>
  );
}

export default function ValidationPage() {
  const [reports, setReports] = useState<ValidationReport[]>([]);
  const [selectedSeason, setSelectedSeason] = useState<number | null>(null);
  const [error, setError] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    fetch(`${DATA_BASE}/validation-index.json`, {
      headers: { Accept: "application/json" },
      cache: "no-store",
    })
      .then((response) => {
        if (!response.ok) throw new Error(`validation index ${response.status}`);
        return response.json() as Promise<{ reports?: ValidationReport[] }>;
      })
      .then((data) => {
        const ordered = [...(data.reports ?? [])].sort((a, b) => b.season - a.season);
        if (active) {
          setReports(ordered);
          setSelectedSeason(ordered[0]?.season ?? null);
        }
      })
      .catch(() => {
        if (active) setError(true);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const report = useMemo(
    () => reports.find((candidate) => candidate.season === selectedSeason) ?? reports[0] ?? null,
    [reports, selectedSeason],
  );

  const chartSeries = useMemo(() => {
    if (!report) return [];
    return ["model", "last5", "set_and_forget"]
      .filter((key) => report.policies[key]?.rows?.length)
      .map((key) => ({
        label: POLICY_LABELS[key] ?? key,
        values: cumulative(report.policies[key].rows, report.gws),
      }));
  }, [report]);

  if (loading) {
    return (
      <div className="space-y-5">
        <PageTitle kicker="MODEL VALIDATION" title="EVIDENCE" />
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-28" />)}
        </div>
        <Skeleton className="h-72" />
      </div>
    );
  }

  if (error || !reports.length || !report) {
    return (
      <>
        <PageTitle kicker="MODEL VALIDATION" title="EVIDENCE" />
        <EmptyState
          title="NO VALIDATION REPORT"
          detail="The historical walk-forward report has not been published to this site yet. The live forecast desk is separate; this page will show measured results after a completed backtest artifact is published."
        />
      </>
    );
  }

  const quality = report.metrics.decision_quality;
  const model = report.policies.model;
  const versusLast5 = quality.comparisons.model_vs_last5;
  const references = quality.full_season_references;
  const coverage = report.metrics.coverage;
  const seasonLabel = `${report.season}–${String((report.season + 1) % 100).padStart(2, "0")}`;
  const fullSeasonReports = reports.filter((candidate) => candidate.gws.length === 38);
  const seasonsAboveLast5 = fullSeasonReports.filter(
    (candidate) =>
      (candidate.metrics.decision_quality.comparisons.model_vs_last5?.points_delta ?? 0) > 0,
  ).length;

  return (
    <div className="space-y-5">
      <PageTitle
        kicker={`SEASON ${seasonLabel} · GW${report.gws[0]}–${report.gws[report.gws.length - 1]}`}
        title="MODEL VALIDATION"
        right={
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor="validation-season" className="microlabel">SEASON</label>
            <select
              id="validation-season"
              value={report.season}
              onChange={(event) => setSelectedSeason(Number(event.target.value))}
              className="rounded border border-hairline bg-surface px-2 py-1.5 font-mono text-[11px] text-ink"
            >
              {reports.map((candidate) => (
                <option key={candidate.season} value={candidate.season}>
                  {candidate.season}–{String((candidate.season + 1) % 100).padStart(2, "0")} · {candidate.gws.length} GWs
                </option>
              ))}
            </select>
            <StatusBadge kind="good" label={report.mode.replaceAll("-", " ")} />
          </div>
        }
      />

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="PITCHSIDE NET POINTS"
          value={number(model?.total_points)}
          note={`${number(model?.total_gross_points)} gross · ${number(model?.total_hit_points)} hit points`}
        />
        <MetricCard
          label="VS LAST FIVE"
          value={signed(versusLast5?.points_delta)}
          note={`${number(versusLast5?.gws_won)}W · ${number(versusLast5?.gws_tied)}T · ${number(versusLast5?.gws_lost)}L`}
        />
        <MetricCard
          label="xP MEAN ABSOLUTE ERROR"
          value={number(report.metrics.overall.mae, 3)}
          note={`RMSE ${number(report.metrics.overall.rmse, 3)} · ${number(report.metrics.overall.n)} player-GW rows`}
        />
        <MetricCard
          label="PREDICTION COVERAGE"
          value={`${number(coverage.realized_row_coverage_pct, 1)}%`}
          note={`GW1 ${number(coverage.by_gw["1"]?.coverage_pct, 1)}% · ${number(coverage.matched_realized_rows)} matched · ${number(coverage.missing_predictions)} missing predictions · ${number(coverage.predictions_without_realized_row)} forecasts without a realized row`}
        />
      </div>

      <Card>
        <CardHead
          label="CROSS-SEASON SCORECARD"
          right={`${fullSeasonReports.length} FULL-SEASON EVALUATIONS`}
        />
        <div className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-left">
            <thead>
              <tr className="border-b border-hairline-soft">
                {["SEASON", "GWS", "PITCHSIDE", "LAST FIVE", "UPLIFT", "W-T-L", "xP MAE", "COVERAGE"].map((label) => (
                  <th key={label} className="px-3 py-2 font-mono text-[9px] font-normal tracking-[0.12em] text-ink-dim">{label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {reports.map((candidate) => {
                const comparison = candidate.metrics.decision_quality.comparisons.model_vs_last5;
                const modelLedger = candidate.policies.model;
                const baselineLedger = candidate.policies.last5;
                const isSelected = candidate.season === report.season;
                return (
                  <tr key={candidate.season} className={`border-b border-hairline-soft last:border-0 ${isSelected ? "bg-raised/50" : ""}`}>
                    <td className="px-3 py-2.5">
                      <button
                        type="button"
                        onClick={() => setSelectedSeason(candidate.season)}
                        className="font-mono text-[11px] text-ink underline-offset-2 hover:underline"
                        aria-current={isSelected ? "true" : undefined}
                      >
                        {candidate.season}–{String((candidate.season + 1) % 100).padStart(2, "0")}
                      </button>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{candidate.gws.length}/38</td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{number(modelLedger?.total_points)}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{number(baselineLedger?.total_points)}</td>
                    <td className={`px-3 py-2.5 font-mono text-[11px] tnum ${(comparison?.points_delta ?? 0) >= 0 ? "text-pitch-bright" : "text-neg"}`}>
                      {signed(comparison?.points_delta)}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">
                      {number(comparison?.gws_won)}-{number(comparison?.gws_tied)}-{number(comparison?.gws_lost)}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{number(candidate.metrics.overall.mae, 3)}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{number(candidate.metrics.coverage.realized_row_coverage_pct, 1)}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="px-4 pb-3 text-[10px] leading-relaxed text-ink-dim">
          {fullSeasonReports.length >= 2
            ? `PITCHSIDE exceeded the last-five baseline in ${seasonsAboveLast5} of ${fullSeasonReports.length} completed full seasons. This is an across-season consistency check, not a guarantee of future performance.`
            : `Only ${fullSeasonReports.length} complete season is currently available. The second independent season evaluation is still in progress.`}
        </p>
      </Card>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.5fr)_minmax(18rem,1fr)]">
        <Card>
          <CardHead label="CUMULATIVE NET POINTS" right="REALIZED GW LEDGER" />
          <div className="px-3 pb-3 pt-2">
            {chartSeries.length ? (
              <LineChart
                series={chartSeries}
                xLabels={report.gws.map((gw) => `GW${gw}`)}
                unit=" pts"
                vw={620}
                vh={250}
              />
            ) : (
              <p className="py-8 text-center text-[12px] text-ink-dim">GW ledger is unavailable.</p>
            )}
          </div>
        </Card>

        <Card>
          <CardHead label="PAIRED STRATEGY COMPARISON" />
          <div className="divide-y divide-hairline-soft px-4">
            {(["last5", "set_and_forget"] as const).map((key) => {
              const comparison = quality.comparisons[`model_vs_${key}`];
              return (
                <div key={key} className="py-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="microlabel">{POLICY_LABELS[key]}</span>
                    <span className={`font-mono text-[16px] tnum ${(comparison?.points_delta ?? 0) >= 0 ? "text-pitch-bright" : "text-neg"}`}>
                      {signed(comparison?.points_delta)}
                    </span>
                  </div>
                  <div className="mt-1 flex flex-wrap gap-x-3 text-[10px] text-ink-dim">
                    <span>{number(comparison?.gws_won)} W · {number(comparison?.gws_tied)} T · {number(comparison?.gws_lost)} L</span>
                    <span>{signed(comparison?.mean_points_delta_per_gw)} pts/GW</span>
                  </div>
                </div>
              );
            })}
            <div className="py-3">
              <div className="microlabel mb-2">xP RANKING QUALITY</div>
              <div className="flex items-baseline justify-between">
                <span className="text-[11px] text-ink-dim">Mean within-GW Spearman</span>
                <span className="font-mono text-[15px] tnum">{number(report.metrics.spearman_within_gw, 3)}</span>
              </div>
            </div>
          </div>
        </Card>
      </div>

      <Card>
        <CardHead label="PLAYER-POOL COVERAGE BY GAMEWEEK" right="REALIZED PLAYER-GW ROWS WITH A MATCHED FORECAST" />
        <div className="px-3 pb-3 pt-2">
          <LineChart
            series={[{
              label: "COVERAGE",
              values: report.gws.map((gw) => coverage.by_gw[String(gw)]?.coverage_pct ?? null),
            }]}
            xLabels={report.gws.map((gw) => `GW${gw}`)}
            unit="%"
            vw={620}
            vh={175}
          />
          <p className="px-2 text-[10px] leading-relaxed text-ink-dim">
            GW1 has materially lower coverage because the historical roster reconstruction cannot include every new signing or debutant before their first recorded appearance. The first-week strategy result should therefore be interpreted with that roster limitation in mind.
          </p>
        </div>
      </Card>

      <Card>
        <CardHead label="POLICY DIAGNOSTICS" right="SAME TRANSFER SOLVER · SAME CHIP POLICY" />
        <div className="overflow-x-auto">
          <table className="w-full min-w-[620px] text-left">
            <thead>
              <tr className="border-b border-hairline-soft">
                {["POLICY", "NET PTS", "HITS", "TRANSFERS", "BENCH PTS LEFT", "CAPTAIN TOP-SCORER RATE"].map((label) => (
                  <th key={label} className="px-3 py-2 font-mono text-[9px] font-normal tracking-[0.12em] text-ink-dim">{label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(["model", "last5", "set_and_forget"] as const).map((key) => {
                const ledger = report.policies[key];
                const metrics = quality.policies[key];
                if (!ledger || !metrics) return null;
                return (
                  <tr key={key} className="border-b border-hairline-soft last:border-0">
                    <td className="px-3 py-2.5 text-[11px] font-semibold">{POLICY_LABELS[key]}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{number(ledger.total_points)}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{number(ledger.total_hit_points)}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{number(ledger.total_transfers)}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">{number(metrics.total_bench_points_left)}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px] tnum">
                      {metrics.captain_success_pct === null
                        ? "—"
                        : `${number(metrics.captain_success_pct, 1)}% (${metrics.captain_successes}/${metrics.captain_attempts})`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="px-3 pb-3 text-[10px] leading-relaxed text-ink-dim">
          This strict rate counts gameweeks where the effective captain finished joint-first or outright first among the final XI after automatic substitutions. It is not the percentage of captains who returned points.
        </p>
      </Card>

      <Card>
        <CardHead label="PREDICTED xP CALIBRATION" right="MATCHED REALIZED ROWS ONLY" />
        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] text-left">
            <thead>
              <tr className="border-b border-hairline-soft">
                {["PREDICTED xP", "MODEL MEAN", "ACTUAL MEAN", "BIAS", "MAE", "ROWS"].map((label) => (
                  <th key={label} className="px-3 py-2 font-mono text-[9px] font-normal tracking-[0.12em] text-ink-dim">{label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {report.metrics.by_predicted_xp_band
                ? ["<1", "1–2", "2–4", "4–6", "6–8", "8+"].map((key) => {
                    const band = report.metrics.by_predicted_xp_band?.[key];
                    if (!band) return null;
                    return (
                      <tr key={key} className="border-b border-hairline-soft last:border-0">
                        <td className="px-3 py-2 font-mono text-[11px] tnum">{key}</td>
                        <td className="px-3 py-2 font-mono text-[11px] tnum">{number(band.mean_predicted_xp, 2)}</td>
                        <td className="px-3 py-2 font-mono text-[11px] tnum">{number(band.mean_realized_points, 2)}</td>
                        <td className={`px-3 py-2 font-mono text-[11px] tnum ${(band.bias ?? 0) > 0 ? "text-neg" : "text-pitch-bright"}`}>
                          {signed(band.bias)}
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px] tnum">{number(band.mae, 2)}</td>
                        <td className="px-3 py-2 font-mono text-[11px] tnum">{number(band.n)}</td>
                      </tr>
                    );
                  })
                : <tr><td colSpan={6} className="px-4 py-4 text-[11px] text-ink-dim">This archived report predates predicted-xP calibration bands. New reports will include this breakdown.</td></tr>}
            </tbody>
          </table>
        </div>
        <p className="px-4 pb-3 text-[10px] leading-relaxed text-ink-dim">
          Positive bias means the model&apos;s average xP exceeded realized points in that predicted range; negative bias means it underpredicted. Unmatched forecast rows are excluded here and remain visible in prediction coverage.
        </p>
      </Card>

      {report.metrics.xp_calibration_pilot ? (
        <Card>
          <CardHead
            label="FROZEN xP CALIBRATION PILOT"
            right={`SOURCE SEASON ${report.metrics.xp_calibration_pilot.source_season} · NOT APPLIED TO STRATEGY`}
          />
          <div className="grid gap-3 px-4 py-4 sm:grid-cols-4">
            <div>
              <div className="microlabel">RAW MAE</div>
              <div className="display mt-1 text-[21px] tnum">{number(report.metrics.xp_calibration_pilot.raw.mae, 3)}</div>
            </div>
            <div>
              <div className="microlabel">PILOT MAE</div>
              <div className="display mt-1 text-[21px] tnum">{number(report.metrics.xp_calibration_pilot.calibrated.mae, 3)}</div>
            </div>
            <div>
              <div className="microlabel">MAE IMPROVEMENT</div>
              <div className={`display mt-1 text-[21px] tnum ${(report.metrics.xp_calibration_pilot.mae_improvement ?? 0) > 0 ? "text-pitch-bright" : "text-neg"}`}>
                {signed(report.metrics.xp_calibration_pilot.mae_improvement)}
              </div>
            </div>
            <div>
              <div className="microlabel">MATCHED ROWS</div>
              <div className="display mt-1 text-[21px] tnum">{number(report.metrics.xp_calibration_pilot.matched_rows)}</div>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3 border-t border-hairline-soft px-4 py-3 sm:grid-cols-4">
            <div><div className="microlabel">RAW RMSE</div><div className="font-mono text-[12px] tnum">{number(report.metrics.xp_calibration_pilot.raw.rmse, 3)}</div></div>
            <div><div className="microlabel">PILOT RMSE</div><div className="font-mono text-[12px] tnum">{number(report.metrics.xp_calibration_pilot.calibrated.rmse, 3)}</div></div>
            <div><div className="microlabel">RAW SPEARMAN</div><div className="font-mono text-[12px] tnum">{number(report.metrics.xp_calibration_pilot.raw.spearman, 3)}</div></div>
            <div><div className="microlabel">PILOT SPEARMAN</div><div className="font-mono text-[12px] tnum">{number(report.metrics.xp_calibration_pilot.calibrated.spearman, 3)}</div></div>
          </div>
          <p className="px-4 pb-3 text-[10px] leading-relaxed text-ink-dim">{report.metrics.xp_calibration_pilot.note} This is a forecast-only evaluation; squad selection, captaincy, transfers, hits and displayed live xP remain unchanged.</p>
        </Card>
      ) : null}

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHead label="xP ERROR BY REALIZED RETURN" right="LOWER IS BETTER" />
          <div className="divide-y divide-hairline-soft px-4">
            {["zeros", "blanks", "tickers", "haulers"].map((key) => {
              const metric = report.metrics.by_category[key];
              if (!metric) return null;
              return (
                <div key={key} className="grid grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-4 py-2.5">
                  <div>
                    <div className="microlabel">{RETURN_LABELS[key] ?? key}</div>
                    <div className="mt-0.5 text-[10px] text-ink-dim">{number(metric.n)} player-GW rows</div>
                  </div>
                  <div className="text-right">
                    <div className="microlabel">MAE</div>
                    <div className="font-mono text-[12px] tnum">{number(metric.mae, 3)}</div>
                  </div>
                  <div className="text-right">
                    <div className="microlabel">RMSE</div>
                    <div className="font-mono text-[12px] tnum">{number(metric.rmse, 3)}</div>
                  </div>
                </div>
              );
            })}
          </div>
        </Card>
        <Card>
          <CardHead label="xP ERROR BY POSITION" right="LOWER IS BETTER" />
          <div className="divide-y divide-hairline-soft px-4">
            {["GKP", "DEF", "MID", "FWD"].map((key) => {
              const metric = report.metrics.by_position[key];
              if (!metric) return null;
              return (
                <div key={key} className="grid grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-4 py-2.5">
                  <div>
                    <div className="microlabel">{POSITION_LABELS[key] ?? key}</div>
                    <div className="mt-0.5 text-[10px] text-ink-dim">{number(metric.n)} player-GW rows</div>
                  </div>
                  <div className="text-right">
                    <div className="microlabel">MAE</div>
                    <div className="font-mono text-[12px] tnum">{number(metric.mae, 3)}</div>
                  </div>
                  <div className="text-right">
                    <div className="microlabel">RMSE</div>
                    <div className="font-mono text-[12px] tnum">{number(metric.rmse, 3)}</div>
                  </div>
                </div>
              );
            })}
          </div>
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHead label="FULL-SEASON REFERENCE ANCHORS" />
          <div className="grid grid-cols-2 gap-3 px-4 py-4">
            <div>
              <div className="microlabel">AVERAGE MANAGER</div>
              <div className="display mt-1 text-[21px] tnum">
                {report.season === 2025 && references.eligible ? number(references.average_manager_points) : "—"}
              </div>
            </div>
            <div>
              <div className="microlabel">TOP 10K APPROX.</div>
              <div className="display mt-1 text-[21px] tnum">
                {report.season === 2025 && references.eligible ? number(references.top_10k_points) : "—"}
              </div>
            </div>
            <p className="col-span-2 text-[10px] leading-relaxed text-ink-dim">
              Approximate historical anchors, not season-specific official rankings. {report.season === 2025 && references.eligible ? `PITCHSIDE is ${number((references.average_manager_points ?? 0) - (model?.total_points ?? 0))} points below the average-manager anchor and ${number((references.top_10k_points ?? 0) - (model?.total_points ?? 0))} below the top-10k anchor.` : report.gws.length === 38 ? `No season-specific human/team reference points are configured for ${seasonLabel}.` : "Human/team anchors are withheld for partial evaluation windows."} Anchors are shown only for a complete 38-gameweek replay.
            </p>
          </div>
        </Card>
        <Card>
          <CardHead label="PROVENANCE & CAVEATS" right="READ BEFORE INTERPRETING" />
          <div className="space-y-2 px-4 py-3 text-[11px] leading-relaxed text-ink-dim">
            <p>{quality.interpretation_note}</p>
            {report.leakage_warnings.length ? (
              <ul className="list-disc space-y-1 pl-4">
                {report.leakage_warnings.map((warning, i) => <li key={i}>{warning}</li>)}
              </ul>
            ) : (
              <StatusBadge kind="good" label="No recorded leakage warnings" />
            )}
          </div>
        </Card>
      </div>

      <p className="text-[10px] leading-relaxed text-ink-dim">
        This page reports a historical replay, not a guarantee of future points. The model and benchmark are evaluated against the same realized gameweeks; weekly wins are descriptive and are not independent statistical trials.
      </p>
    </div>
  );
}
