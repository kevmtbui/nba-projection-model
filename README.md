# nba-projection-model

Local lakehouse and pre-tip feature builder for NBA games. Ingestion pulls a regular-season schedule, possessions, and player box scores from nba_api / pbpstats into hive-partitioned Parquet, with a DuckDB catalog on top. `build_matchup_vectors` then turns that history into one 90-length vector per game on a slate date.

## layout

```
src/
  config.py
  schemas/          game, possession, boxscore, tracking
  ingestion/        cli, clients, etl, garbage_time, rate_limit, seed_synthetic
  storage/          parquet_writer, duckdb_store
  features/         io, prep, pace, factors, spatial, adjust, context,
                    officials, roster, reference, assemble, schema, config
tests/
  test_schemas.py
  test_ingestion_core.py
  test_etl.py
  test_storage.py
  test_phase1_acceptance.py
  test_features_leakage.py
  test_features_prep.py
  test_features_pace.py
  test_features_factors.py
  test_features_spatial.py
  test_features_adjust.py
  test_features_context.py
  test_features_officials.py
  test_features_roster.py
  test_features_acceptance.py
data/               gitignored
  nba.duckdb
  parquet/{games,possessions,boxscores,tracking}/season=*/game_date=*/*.parquet
  raw_cache/{game_details,overrides,pbp,schedule}/
```

## setup

Python 3.11–3.13. `.python-version` is 3.13.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev]"
```

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## ingest

```bash
nba-ingest init-db
nba-ingest seed-synthetic          # offline: 3 seasons, 1230 games x 200 possessions
nba-ingest backfill --seasons 2023-24 --max-games 1
nba-ingest backfill --seasons 2022-23,2023-24,2024-25
nba-ingest verify-latency          # 30-team possessions / ORtg / TOV%, median < 50ms
```

`backfill` loads Regular Season games only. Default rate limit is 1.5 requests/second, concurrency 2. Possessions are tagged garbage time when the period is 4 or later and the margin is over 20; win probability outside 5–95% (and any garbage-time possession) is low leverage. Both flags are dropped from the team-metrics query and from feature rates.

`seed-synthetic` writes the same possession partitions without hitting the API. Use it to exercise `verify-latency` offline.

## storage

Parquet is partitioned by `season` and `game_date`. Those two columns are hive keys: they are not stored inside the file, and DuckDB / Polars read them back with hive partitioning.

`init-db` creates views over `games`, `boxscores`, and `tracking`. Possessions are copied into a native DuckDB table so the team-metrics aggregation stays under the 50ms check. The backfill writes games, possessions, and box scores. Tracking has a schema and a writer; the client does not fetch it. Feature code reads a tracking partition when one is there.

## features

```bash
python -c "
from datetime import date
from src.features import FEATURE_COLUMNS, build_matchup_vectors
from src.storage import ParquetLake

slate = build_matchup_vectors(date(2024, 11, 20), lake=ParquetLake())
print(slate.target_date, len(slate.games), len(FEATURE_COLUMNS))
"
```

`build_matchup_vectors(target_date, lake, injuries=None, officials=None)` returns a `MatchupSlate`. Each game is a `MatchupVector`: pace block, home side, away side, context, and `vector` aligned to `FEATURE_COLUMNS` (90 floats). Missing rates are `None` on the object and `NaN` in the vector.

History is `game_date < target_date`. `feature_cutoff` is the slate date. Game scans drop `home_score`, `away_score`, and `ingested_at`. The slate scan selects identity columns only. Regular Season and Playoffs stay in; Pre Season and Play In are removed. Possession, box score, and tracking rows have to belong to a game that survives that filter.

Per side, from competitive possessions in that season: pace over the last 10 and 15 games, an EWMA (half-life 10), a 15-game variance, and a shrink toward a prior (`k = 15`). Oliver four factors, free-throw percentage, points per offensive rebound, and points per possession by start type (live turnover, missed fg, made fg, dead ball, transition, halfcourt). Three-point attempt rate from possessions. Rim frequency from tracking (dunk/layup or inside 4 feet), equal-weight over the last 15 tracked games. Positional eFG hats (PG, SG, Wing, Big) from a ridge fit on the last two seasons that already have a game before tip.

Context is rest (capped at 7 days), back-to-back, three-in-four, haversine miles, time zones crossed, arena elevation, and a shrunk home-court prior. Optional inputs:

- injuries parquet: `team_id`, `player_id`, `game_date`, `status`. `status == out` redistributes that player's usage. `usage_lost`, `ts_delta`, and `pm100_removed` are 0 when the file is missing or nobody is out.
- officials parquet: `game_id`, `official_id`. Crew foul rate, free-throw-rate delta, pace delta, and home-bias residual are null when the file is missing.

## tests

```bash
pytest
```

`test_phase1_acceptance.py` seeds three seasons and checks the team-metrics query. `test_features_acceptance.py` checks that rewriting a slate day's scores, possessions, box scores, and tracking leaves the vector unchanged.

Monte Carlo simulation and market de-vigging are next.
