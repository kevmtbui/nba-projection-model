# NBA Granular Performance Projection Model

End-to-end pipeline for opponent-adjusted NBA projections, Monte Carlo outcome distributions, market de-vigging, and Kelly-sized bet recommendations.

## Phase status

| Phase | Focus | Status |
|-------|--------|--------|
| 1 | Foundation, ingestion & storage | In progress |
| 2 | Feature engineering | Planned |
| 3 | Monte Carlo simulation | Planned |
| 4 | Market de-vigging & EV | Planned |
| 5 | Bankroll / CLI / Discord | Planned |
| 6 | Audit & CLV calibration | Planned |

## Environment

Requires **Python 3.11–3.13** (3.14 is pinned out for now due to ecosystem / macOS packaging issues).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Phase 1 quick start

```bash
# Initialize local DuckDB + Parquet lakehouse layout
nba-ingest init-db

# Optional offline path: seed ~3 seasons of synthetic possessions
nba-ingest seed-synthetic

# Or backfill real regular-season games (rate-limited)
nba-ingest backfill --seasons 2022-23,2023-24,2024-25

# Smoke-test a single game first
nba-ingest backfill --seasons 2023-24 --max-games 1

# Acceptance query: possessions / ORtg / TOV% for all 30 teams
nba-ingest verify-latency
```

Analytical data lands under `data/` (gitignored): DuckDB catalog + season/date-partitioned Parquet. Possession rows are materialized into DuckDB after ingest so the Phase 1 team-metrics query stays under 50ms.