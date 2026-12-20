"use client";

/** Filterable player research desk built on the published prediction index. */

import Link from "next/link";
import { useMemo, useState } from "react";
import { usePlayerIndex, type IndexedPlayer } from "@/lib/playerIndex";
import { type Position } from "@/lib/types";
import { Card, EmptyState, Skeleton } from "@/components/ui";

type SortKey = "xp" | "horizon" | "price" | "risk" | "value" | "differential";

const POSITION_FILTERS: Array<Position | "ALL"> = ["ALL", "GKP", "DEF", "MID", "FWD"];

function nextXp(player: IndexedPlayer, gw: number): number {
  return player.xpByGw.get(gw) ?? 0;
}

function risk(player: IndexedPlayer, gw: number): number {
  return player.q0ByGw.get(gw) ?? 1;
}

function priceLabel(price: number): string {
  return "£" + (price / 10).toFixed(1) + "m";
}

function perMillion(player: IndexedPlayer, gw: number): number {
  return nextXp(player, gw) / Math.max(player.price / 10, 0.1);
}

function differential(player: IndexedPlayer): number {
  if (player.ownership === null) return -1;
  return player.xpHorizon * (1 - Math.min(100, Math.max(0, player.ownership)) / 100);
}

function sortValue(player: IndexedPlayer, key: SortKey, gw: number): number {
  switch (key) {
    case "xp":
      return nextXp(player, gw);
    case "horizon":
      return player.xpHorizon;
    case "price":
      return player.price;
    case "risk":
      return risk(player, gw);
    case "value":
      return perMillion(player, gw);
    case "differential":
      return differential(player);
  }
}

function StatCard({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <Card className="p-4">
      <div className="microlabel">{label}</div>
      <div className="display mt-2 text-2xl text-ink">{value}</div>
      <div className="mt-1 text-[11px] text-ink-dim">{detail}</div>
    </Card>
  );
}

export default function ResearchPage() {
  const { index, isLoading, error } = usePlayerIndex();
  const [query, setQuery] = useState("");
  const [position, setPosition] = useState<Position | "ALL">("ALL");
  const [sort, setSort] = useState<SortKey>("xp");
  const [ascending, setAscending] = useState(false);
  const [differentialsOnly, setDifferentialsOnly] = useState(false);

  const gw = index?.nextGw ?? 0;
  const allPlayers = useMemo(
    () => (index ? [...index.byCode.values()] : []),
    [index],
  );

  const players = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return allPlayers
      .filter((player) => position === "ALL" || player.position === position)
      .filter((player) => {
        if (!needle) return true;
        return (
          player.web_name.toLowerCase().includes(needle) ||
          player.team_short.toLowerCase().includes(needle)
        );
      })
      .filter(
        (player) =>
          !differentialsOnly ||
          (player.ownership !== null && player.ownership < 15 && risk(player, gw) < 0.5),
      )
      .sort((a, b) => {
        const delta = sortValue(a, sort, gw) - sortValue(b, sort, gw);
        return (ascending ? 1 : -1) * delta;
      });
  }, [allPlayers, query, position, sort, ascending, differentialsOnly, gw]);

  const best = players.length ? Math.max(...players.map((player) => nextXp(player, gw))) : 0;
  const highRisk = allPlayers.filter((player) => risk(player, gw) >= 0.5).length;
  const newsCount = allPlayers.filter((player) => player.news?.trim()).length;
  const sortOptions: Array<{ value: SortKey; label: string }> = [
    { value: "xp", label: "Next GW xP" },
    { value: "horizon", label: "Horizon xP" },
    { value: "value", label: "xP per £m" },
    { value: "risk", label: "No-appearance risk" },
    { value: "differential", label: "Differential score" },
    { value: "price", label: "Price" },
  ];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="microlabel">RESEARCH / PLAYER SCANNER</div>
          <h1 className="display mt-2 text-3xl text-ink sm:text-4xl">RESEARCH STUDIO</h1>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-ink-dim">
            Explore the model&apos;s player projections, availability risk, value and differential potential.
            Select a player to open the full profile.
          </p>
        </div>
        <div className="rounded border border-hairline px-3 py-2">
          <div className="microlabel">FORECAST WINDOW</div>
          <div className="mt-1 font-mono text-sm text-ink">
            {index ? "GW" + gw + " · " + index.season + "/" + (index.season + 1) : "DATA PENDING"}
          </div>
        </div>
      </div>

      {isLoading ? (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Skeleton /><Skeleton /><Skeleton /><Skeleton />
        </div>
      ) : error || !index ? (
        <EmptyState title="Research data unavailable" detail="Run the data refresh and prediction pipeline, then reload this page." />
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
            <StatCard label="PLAYER UNIVERSE" value={allPlayers.length.toString()} detail="Players with model forecasts" />
            <StatCard label="TOP NEXT-GW xP" value={best.toFixed(2)} detail="Highest forecast in current filter" />
            <StatCard label="HIGH APPEARANCE RISK" value={highRisk.toString()} detail="q0 ≥ 50% across player universe" />
            <StatCard label="TEAM NEWS FLAGS" value={newsCount.toString()} detail="Players with sourced FPL news text" />
            <StatCard label="RESEARCH RESULTS" value={players.length.toString()} detail="Rows matching current filters" />
          </div>

          <Card className="p-4">
            <div className="flex flex-wrap items-center gap-2">
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search player or club…"
                aria-label="Search player or club"
                className="min-w-[190px] flex-1 rounded border border-hairline bg-raised px-3 py-2 text-sm text-ink outline-none focus:border-ink-dim"
              />
              <select
                value={sort}
                onChange={(event) => setSort(event.target.value as SortKey)}
                aria-label="Sort players"
                className="rounded border border-hairline bg-raised px-3 py-2 text-sm text-ink"
              >
                {sortOptions.map((option) => (
                  <option key={option.value} value={option.value}>{option.label}</option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => setAscending((value) => !value)}
                className="rounded border border-hairline px-3 py-2 font-mono text-[10px] text-ink hover:bg-raised"
              >
                {ascending ? "ASCENDING ↑" : "DESCENDING ↓"}
              </button>
            </div>

            <div className="mt-3 flex flex-wrap items-center gap-2">
              {POSITION_FILTERS.map((item) => (
                <button
                  type="button"
                  key={item}
                  onClick={() => setPosition(item)}
                  className={
                    "rounded px-3 py-1.5 font-mono text-[10px] tracking-wide " +
                    (position === item ? "bg-pitch text-[#071007]" : "border border-hairline text-ink-dim hover:text-ink")
                  }
                >
                  {item}
                </button>
              ))}
              <button
                type="button"
                onClick={() => setDifferentialsOnly((value) => !value)}
                aria-pressed={differentialsOnly}
                className={
                  "rounded px-3 py-1.5 font-mono text-[10px] tracking-wide " +
                  (differentialsOnly ? "bg-raised text-ink" : "border border-hairline text-ink-dim")
                }
              >
                {differentialsOnly ? "✓ DIFFERENTIALS" : "DIFFERENTIALS"}
              </button>
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[1040px] border-collapse text-left">
                <thead>
                  <tr className="border-b border-hairline text-[10px] text-ink-dim">
                    <th className="px-2 py-2 font-mono">PLAYER</th>
                    <th className="px-2 py-2 font-mono">CLUB</th>
                    <th className="px-2 py-2 text-right font-mono">OWN %</th>
                    <th className="px-2 py-2 font-mono">SOURCED NEWS</th>
                    <th className="px-2 py-2 font-mono">POS</th>
                    <th className="px-2 py-2 text-right font-mono">PRICE</th>
                    <th className="px-2 py-2 text-right font-mono">NEXT xP</th>
                    <th className="px-2 py-2 text-right font-mono">HORIZON xP</th>
                    <th className="px-2 py-2 text-right font-mono">q0 RISK</th>
                    <th className="px-2 py-2 text-right font-mono">xP / £m</th>
                  </tr>
                </thead>
                <tbody>
                  {players.slice(0, 250).map((player) => (
                    <tr key={player.player_code} className="border-b border-hairline-soft hover:bg-raised/70">
                      <td className="px-2 py-2.5">
                        <Link href={"/players/" + player.player_code} className="font-medium text-ink hover:underline">
                          {player.web_name}
                        </Link>
                      </td>
                      <td className="px-2 py-2.5 font-mono text-[11px] text-ink-dim">{player.team_short}</td>
                      <td className="px-2 py-2.5 text-right font-mono text-[11px] text-ink">{player.ownership === null ? "—" : `${player.ownership.toFixed(1)}%`}</td>
                      <td className="max-w-[260px] px-2 py-2.5 text-[11px] text-ink-dim">
                        <span title={player.news ?? ""} className="block truncate">
                          {player.news?.trim() || "—"}
                        </span>
                      </td>
                      <td className="px-2 py-2.5 font-mono text-[11px] text-ink-dim">{player.position}</td>
                      <td className="px-2 py-2.5 text-right font-mono text-[11px] text-ink">{priceLabel(player.price)}</td>
                      <td className="px-2 py-2.5 text-right font-mono text-[11px] text-ink">{nextXp(player, gw).toFixed(2)}</td>
                      <td className="px-2 py-2.5 text-right font-mono text-[11px] text-ink">{player.xpHorizon.toFixed(2)}</td>
                      <td className="px-2 py-2.5 text-right font-mono text-[11px]">
                        <span className={risk(player, gw) >= 0.5 ? "text-warn" : "text-ink-dim"}>
                          {(risk(player, gw) * 100).toFixed(0)}%
                        </span>
                      </td>
                      <td className="px-2 py-2.5 text-right font-mono text-[11px] text-ink">{perMillion(player, gw).toFixed(2)}</td>
                    </tr>
                  ))}
                  {players.length === 0 ? (
                    <tr><td colSpan={10} className="px-3 py-8 text-center text-sm text-ink-dim">No players match these filters.</td></tr>
                  ) : null}
                </tbody>
              </table>
            </div>
            <p className="mt-3 text-[10px] leading-relaxed text-ink-dim">
              q0 is the modelled probability of no appearance. xP per £m uses the FPL price in £m.
              Ownership and news are shown only when supplied by the FPL snapshot; selected-by % is not effective ownership.
              Underlying xG/xA and other optional metrics remain unavailable unless a source provides them.
            </p>
          </Card>
        </>
      )}
    </div>
  );
}
