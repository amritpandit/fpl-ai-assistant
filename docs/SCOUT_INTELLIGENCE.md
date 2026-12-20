# Research Studio and Scout-style intelligence

This repository already contains the core FPL prediction, squad optimisation,
captaincy, fixture outlook, set-piece and season-simulation engines. The
Research Studio adds a single place to explore those forecasts and exposes
source-aware research endpoints.

## UI

Open the Research tab after unlocking the desk. The page uses the same published
player index as the dashboard, so it works in the API-backed and static data
modes. It supports player and club search, position filters, differential
filtering, sortable projections, price/value and no-appearance risk. The
Fixtures page also ranks goalkeeper/defence club-pair rotations from modelled
clean-sheet probabilities; these are club-level research aids, not player-level
solver recommendations. The dashboard selected-by exposure panel is an
ownership proxy, not official effective ownership.

## API routes

All endpoints are under /api/research:

- GET /metric-catalog lists data columns actually present in processed artefacts.
- GET /stats returns filtered player projections, optional statistical fields,
  value per £m and ownership-aware differential scores.
- GET /goals-imminent ranks by xG+xA when those fields are available. If not,
  it explicitly labels its fallback as model expected attacking points.
- GET /team-news returns only roster news, status and availability fields
  present in the latest processed data.
- GET /rotation-pairs ranks two-club goalkeeper/defence rotations using the
  modelled clean-sheet probabilities in team fixture forecasts. The Fixtures UI
  uses the same probabilities to rank and show the weekly club choice.

Prices in processed FPL artefacts are stored in tenths of a million. The API
normalises value per £m accordingly.

## Data integrity rules

Missing underlying metrics are never replaced with fabricated xG, xA, injuries
or availability estimates. The metric catalogue distinguishes absent fields
from measured zeroes. Rotation pairs are club-level screening aids; they are
not substitutes for the full legal 15-player and automatic-substitution solver.

The project is an independent, unofficial FPL tool. It is not affiliated with
or endorsed by the Premier League or third-party FPL publishers.
