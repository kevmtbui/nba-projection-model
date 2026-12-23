# nba-projection-model

## Overview

- **Lakehouse.** DuckDB catalogs a hive-partitioned Parquet lake: `games`, `boxscores`, `possessions`, and `tracking`. `season` and `game_date` are partition keys and are not stored inside the files. Played games come from nba_api `LeagueGameFinder`. Unplayed games come from `ScheduleLeagueV2`. Seasons from 2025-26 on load possessions and player box scores from nba_api V3 (`PlayByPlayV3`, `BoxScoreTraditionalV3`). Earlier seasons use pbpstats (`data_nba`, then `stats_nba`) and fall back to those V3 endpoints on a timeout or a missing payload. Tracking has a schema and a writer; the client does not fetch it.
- **Live slate.** A `run` date that is missing from the lake is filled from `ScoreboardV2`, then `ScheduleLeagueV2`, then The Odds API, and written onto the games partition. A season with no pre-tip box scores loads `CommonTeamRoster` and caches each team under `data/raw_cache/rosters/`. Priors then use the latest earlier season already in the lake, which is how a 2026-27 slate prices off 2025-26 (or older) history.
- **Features.** `build_matchup_vectors` turns that history into one 90-length vector per slate game. History is strictly before tip.
- **Simulation.** `simulate_slate` is a Monte Carlo engine (`N_SIMS = 10_000` by default). It returns empirical margin, total, team-total, and player distributions.
- **Pricing.** The Odds API (`ODDS_API_KEY`) supplies the board. `filter_edges` keeps Ontario retail offers whose EV clears the sharp consensus.
- **Sizing.** `size_book` turns that `EdgeBook` into a bankroll-capped quarter-Kelly slip.
- **Ledger, grading, and Discord.** `run_slate` chains the live slate, features, simulation, pricing, and sizing. The ledger records the slip, the closing sharp price, and the settled pnl. `grade` settles tickets against final scores in the lake. `--show-players` prints the simulated box score, `--charts` writes one PNG per game, and `--discord` posts the private tracking card and, when configured, the public picks card.

## Quickstart & Setup

Python 3.11, 3.12, or 3.13. `pyproject.toml` requires `>=3.11,<3.14`. `.python-version` is 3.13. There is no `requirements.txt`; the install is the package extra.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev]"
```

`pytest` is the offline suite. It does not need API keys.

```bash
pytest
```

Environment variables are read at call time. Offline commands and `pytest` leave them unset.

| Variable | Use |
| --- | --- |
| `ODDS_API_KEY` | Live `run`. Sent to `https://api.the-odds-api.com/v4`. |
| `DISCORD_WEBHOOK_URL` | Private tracking channel. `run`, `grade`, and `report` with `--discord` `POST` here: dollar stakes, EV, edge, and any `--charts` PNGs. |
| `DISCORD_PICKS_WEBHOOK_URL` | Optional public picks channel. `run --discord` also posts a unit-sized card here (`1u` = 1% of bankroll). `grade` and `report` stay on the tracking webhook. |
| `DISCORD_BOT_TOKEN` | With `DISCORD_CHANNEL_ID`, posts the tracking card as a bot instead of `DISCORD_WEBHOOK_URL`. |
| `DISCORD_CHANNEL_ID` | Channel id for that bot route. |

Routing precedence:

- `--discord-url` overrides the tracking webhook for one command. It does not redirect the picks card.
- If both the bot pair and `DISCORD_WEBHOOK_URL` are set, the bot route wins for the tracking post unless `--discord-url` is passed.
- The picks card always uses `DISCORD_PICKS_WEBHOOK_URL`.

Local storage is created on first use under `data/` (gitignored). Paths are `src/config.py`. The tree is in [Architecture & Repository Layout](#architecture--repository-layout).

## Daily Pipeline & CLI (`src.pipeline.cli`)

`python -m src.pipeline.cli` has `run`, `close`, `grade`, and `report`. `run` refreshes the official injury report, then calls `build_matchup_vectors`, `simulate_slate`, `normalize`, `filter_edges(..., books=ONTARIO_BOOKS)`, and `size_book`. Every run drops any market whose `commence_time` is missing or inside two minutes of tip, including games already underway. Pass `--allow-stale-clock` to replay a historical board with no cutoff. Open ledger stake is summed by `(date, game_id, market, side, subject)` before a later run sizes the same selection again. Stakes are copied onto the ledger and not resized.

### Ingestion

`nba-ingest` (and `python -m src.ingestion.cli`) writes games, possessions, and player box scores into the lake. `backfill` calls nba_api and, for older seasons, pbpstats. `seed-synthetic` does not.

```bash
nba-ingest init-db
nba-ingest seed-synthetic          # offline: 3 seasons, 1230 games x 200 possessions
nba-ingest backfill --seasons 2023-24 --max-games 1
nba-ingest backfill --seasons 2022-23,2023-24,2024-25
nba-ingest backfill --seasons 2026-27
nba-ingest verify-latency          # 30-team possessions / ORtg / TOV%, median < 50ms
```

- `backfill` loads Regular Season games. The default season list is `2022-23,2023-24,2024-25`. `--max-games` caps each season. `--concurrency` defaults to 2. The shared limiter defaults to 1.5 requests/second, with up to 5 retries.
- Played rows come from `LeagueGameFinder` and are stored as `Final`. `ScheduleLeagueV2` appends games that finder did not return. A row whose status is set and does not contain `final` is written to `games` and is not fetched again for possessions or box scores.
- Possessions and box scores for a season starting in 2025 or later, including regular-season ids `00225…` and `00226…`, go straight to `PlayByPlayV3` and `BoxScoreTraditionalV3`. Older games try pbpstats `data_nba`, then `stats_nba`. A read timeout or a missing `pstsg` result set uses the same V3 endpoints. `PlayByPlayV3` actions are grouped into possessions that end on a made field goal, a defensive rebound, a turnover, or the last free throw of a trip.
- Possessions are tagged garbage time when the period is 4 or later and the margin is over 20. Win probability outside 5-95% (and any garbage-time possession) is low leverage. Both flags are dropped from the team-metrics query and from feature rates.
- `init-db` creates views over `games`, `boxscores`, and `tracking`. Possessions are copied into a native DuckDB table so the team-metrics aggregation stays under the 50ms check.
- Each batch is built with the canonical Polars schema (`_ENTITY_SCHEMA`), so a nullable column that is null in the opening rows stays `String`, `Int64`, or `Datetime` when a later row has a value. Hive keys are dropped before the file is written. Scans pass the matching file schema, so an all-null partition still unions with a populated one.
- Tracking has a schema and a writer; the client does not fetch it. Raw responses are cached under `data/raw_cache/{game_details,overrides,pbp,schedule,rosters}/`.

### Daily paper-trading loop

Live `run` needs `ODDS_API_KEY` and a lake with history before that date. It downloads the latest official NBA injury report PDF from `ak-static.cms.nba.com`, parses it with `pdfplumber` (`src/ingestion/injuries.py`), and writes `data/injuries/date=YYYY-MM-DD/injuries.parquet`. Players with `status == "out"` have their usage redistributed before `build_matchup_vectors` and `simulate_slate`.

If that date has no games in the lake, `run_slate` loads the slate before building vectors. The chain is `ScoreboardV2`, then `ScheduleLeagueV2` for that date's regular season, then Odds API events whose Eastern tip date matches. The first source that returns any games wins, and those rows are written with `write_games`. Odds-only games use a stable 12-digit placeholder id because the odds payload has no NBA game id. When the slate season has no box scores before tip, `load_rosters` calls `CommonTeamRoster` for each team and caches `data/raw_cache/rosters/<team_id>_<season>.parquet`. A timeout or an empty roster tries the previous season, then skips that team. `latest_available_season` points team and player priors at the newest earlier season in the lake, so a 2026-27 date can use 2025-26 history. Once the current season has a pre-tip box score, the live roster fetch is skipped.

`--discord` on `run`, `grade`, and `report` posts the private tracking summary to `DISCORD_WEBHOOK_URL` (or the bot route). That card keeps the bankroll, dollar stake, expected profit, EV, and edge, plus one embed per simulated game. `--charts` together with `--discord` attaches those PNGs on that same tracking post. `grade --discord` and `report --discord` post dollar pnl there and nowhere else. `--offline` from this CLI does not open a Discord socket.

`--show-players` prints a box score under the slip for every simulated game. `--charts` writes one dark-mode PNG per game. Both can run with `--record` and `--discord`.

```bash
export ODDS_API_KEY=your_odds_api_key
export DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/your_tracking_webhook
export DISCORD_PICKS_WEBHOOK_URL=https://discord.com/api/webhooks/your_picks_webhook
python -m src.pipeline.cli run --date YYYY-MM-DD --bankroll 10000 --record --discord --show-players --charts
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --discord --record
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --discord --charts --record
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --discord --discord-url https://discord.com/api/webhooks/...
python -m src.pipeline.cli grade --date 2024-11-20 --discord
python -m src.pipeline.cli report --date 2024-11-20 --discord
```

### Offline testing & CLI flag reference

Offline `run` reads `tests/fixtures/odds/slate.json` and does not construct `OddsClient`. `--offline` remains deterministic (`injuries=None`) unless `--injuries` is explicitly passed. The fixture tip is still subject to the pre-tip cutoff, so a historical replay needs `--allow-stale-clock`. Point `--snapshot` at another local payload to use that file instead. `--record` appends the slip. `--n-sims` and `--seed` override the draw count and seed for that command.

```bash
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --offline --allow-stale-clock
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --offline --allow-stale-clock --n-sims 2000 --seed 0 --record
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --offline --allow-stale-clock --show-players
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --offline --allow-stale-clock --charts
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --offline --allow-stale-clock --show-players --charts
python -m src.pipeline.cli close --date 2024-11-20 --snapshot tests/fixtures/odds/slate.json
python -m src.pipeline.cli grade --date 2024-11-20
python -m src.pipeline.cli report
python -m src.pipeline.cli report --date 2024-11-20
```

### Daily automation

`scripts/afternoon_run.sh` and `scripts/morning_grade.sh` `cd` to the repo that contains them and activate `.venv`. Export the keys in the shell. Do not commit live values.

```bash
export ODDS_API_KEY=your_odds_api_key
export DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/your_tracking_webhook
export DISCORD_PICKS_WEBHOOK_URL=https://discord.com/api/webhooks/your_picks_webhook

# Afternoon: price today's slate, record it, and post tracking plus picks.
python -m src.pipeline.cli run --date "$(date +%Y-%m-%d)" \
  --bankroll 10000 --record --discord --show-players --charts

# Morning, after the lake can see yesterday's finals (macOS date):
python -m src.ingestion.cli backfill --seasons 2026-27
python -m src.pipeline.cli grade --date "$(date -v-1d +%Y-%m-%d)" --discord
```

`afternoon_run.sh` exports the odds key, the tracking webhook, and the picks webhook, then runs today's `run` at a `$10,000` bankroll with `--record --discord --show-players --charts`. `morning_grade.sh` exports the odds key and the tracking webhook, backfills `2026-27`, then grades yesterday with `--discord`. Yesterday uses BSD `date -v-1d`.

Closing prices are stamped with a local snapshot:

```bash
python -m src.pipeline.cli close --date YYYY-MM-DD --snapshot /path/to/close.json
```

`scripts/pretip_close.sh` is the local pre-tip helper. It still imports `src.ingestion.odds_client`, which is not a module in this tree. The client that fetches a board is `src.markets.odds.OddsClient.fetch_snapshot`.

| Flag | Command | Effect |
| --- | --- | --- |
| `--show-players` | `run` | Prints a box score under the slip for every simulated game. Players are grouped by team and sorted by projected minutes. Minutes, PTS, REB, AST, 3PM, and PRA are the means of that player's draws. |
| `--charts` | `run` | Writes one dark-mode PNG per game to `data/reports/date=YYYY-MM-DD/<game_id>_projections.png`. Top 8 players per team (mean PTS, REB, and AST, with the 25th–75th percentile range) plus home and away score distributions. The Pinnacle spread and total are marked when that snapshot has them; otherwise the chart uses the median posted line. matplotlib is a package dependency and uses the Agg backend. With `--discord`, those PNGs attach to the tracking post only. |
| `--reports` | `run` | Replaces the `data/reports` root and keeps the same `date=YYYY-MM-DD/<game_id>_projections.png` layout underneath. |
| `--snapshot` | `run`, `close` | Local odds JSON. `run` uses it instead of the fixture or the live API. `close` requires it. |
| `--ledger` | all | Overrides `data/ledger` for one command. |
| `--lake` | all | Overrides `data/parquet` for one command. |
| `--discord` | `run`, `grade`, `report` | Posts the summary. `run` can also post the public picks card. |
| `--discord-url` | `run`, `grade`, `report` | Overrides the tracking webhook for one command. Does not redirect the picks card. |
| `--record` | `run` | Appends the slip to the ledger. |
| `--injuries` | `run` | Use this injury parquet and skip the PDF fetch. Works with `--offline`. |
| `--no-injuries` | `run` | Do not fetch or apply an injury report. Every prior player stays active. |
| `--offline` | `run` | Reads the local odds fixture and does not open a Discord socket. Injuries stay unset (`injuries=None`) unless `--injuries` is passed. |
| `--allow-stale-clock` | `run`, `pretip-check` | Replays a historical board with no pre-tip cutoff. |
| `--n-sims`, `--seed` | `run` | Override the draw count and seed for that command. |
| `--date` | `run`, `close`, `grade`; optional on `report` | Slate date. `report` with no date sums every partition. |
| `--bankroll` | `run` | Dollar bankroll used to size the slip. |
| `--method`, `--aggregation` | `close` | De-vig method and sharp-book aggregation. Defaults `multiplicative` and `weighted`. |

### Discord picks card

When `DISCORD_PICKS_WEBHOOK_URL` is set, `run --discord` also posts a public picks card to that webhook. If it is unset, the public post is skipped. `grade` and `report` never post there.

- Stakes are units (`1u` = 1% of bankroll). The dollar bankroll is not on the card.
- Each pick shows the matchup and Eastern tip time when the snapshot has one, the bold book price, the unit size, a confidence tier, book American odds versus model fair American odds, EV%, edge%, and the simulated score (`AWAY 108.4 - HOME 110.1 | Total: 218.5`).
- Confidence is `High` when EV is at least 4% or edge is at least 2.5%, `Medium` when EV is at least 2.5% or edge is at least 1.5%, and `Standard` otherwise.
- More than 20 picks continue on the next embed (under Discord's 25-field limit). A picks message still stops at 10 embeds and 6,000 characters.
- Tracking embeds stop at 10 and at 6,000 characters. Chart files travel with the tracking slip as `multipart/form-data`, ten PNGs per message. They are not attached to the picks card.

### CLV, settlement, and idempotency

`close` de-vigs a local closing snapshot and stamps `p_close_fair`.

- `clv_prob = p_close_fair - 1/decimal_odds`
- `clv_ev = p_close_fair * decimal_odds - 1`

`grade` reads final scores from `data/parquet/`.

- A win pays `stake_amount * (decimal_odds - 1)`.
- A push pays 0.
- A loss pays `-stake_amount`.
- A missing score stays unsettled.

`report` with no date sums every partition: tickets, settled counts, stake, pnl, ROI, and mean CLV.

The idempotency key is `(target_date, game_id, book, market, side, line, subject)`. A second insert of that key is a no-op. Open exposure for a later run is coarser: `(target_date, game_id, market, side, subject)`, so a total whose line moved still counts as the same position, while distinct team-total or player subjects do not collide. The later ticket stakes only `max(0, new_target_stake - existing_open_stake)`, dust below `min_bet_pct` is dropped, and a recorded line-tick increment is tagged `is_delta`. The day's open stake plus the new tickets stay inside `max_slate_pct`, and `spreads` plus `h2h` stake on one side of a game stays inside `max_side_pct`. Stakes under `min_stake_amount` are dropped. `is_delta` rows add stake and pnl to a report but not to its ticket or W-L-P counts.

`record_slip` stores `decimal_odds`, `stake_amount`, `stake_pct`, `ev`, `edge`, `p_open_fair`, `expected_profit`, and `bankroll`, and joins `p_win`, `p_push`, and `p_loss` from the `EdgeBook`.

## Configuration Reference

Edit the module defaults, or pass the same fields into the function for one call.

### `src/markets/config.py`

| Name | Default | Role |
| --- | --- | --- |
| `DEVIG_METHOD` | `multiplicative` | `multiplicative`, `additive`, `power`, or `shin`. |
| `AGGREGATION` | `weighted` | `weighted`, `median`, or `trimmed_mean`. |
| `MIN_EV` | `0.025` | `filter_edges(..., threshold=)` keeps rows with EV at least this large. Game totals need only a positive EV. |
| `MIN_EDGE` | `0.025` | `filter_edges(..., min_edge=)` keeps rows with edge at least this large. Game totals have no edge floor. |
| `AWAY_H2H_MIN_EDGE` | `0.045` | Stricter edge floor for away moneylines. |
| `AWAY_H2H_MAX_DECIMAL_ODDS` | `3.25` | Away moneylines longer than this price are dropped. |
| `PRETIP_BUFFER_MINUTES` | `2` | A run drops a market whose `commence_time` is missing or at or before now plus this many minutes. |
| `SHARP_WEIGHTS` | pinnacle 0.55, lowvig 0.25, betonlineag 0.20 | Renormalized over the sharp books present. |
| `ONTARIO_BOOKS` | fanduel, draftkings, betmgm, bet365, pointsbetus, thescorebet, caesars, northstarbets | Retail books `run` is allowed to bet. Sharp books stay in the consensus. |

`close --method` and `--aggregation` take the same names.

- Multiplicative: `p_i = q_i / B`.
- Additive: `p_i = q_i - (B - 1) / n`. Raises when a fair probability is non-positive.
- Power solves `sum q_i^k = 1`.
- Two-outcome Shin uses Clarke's `z`.
- With no sharp book, the aggregate is an equal-weight median and `used_fallback` is true.

```python
from src.markets import filter_edges
from src.markets.config import ONTARIO_BOOKS

book = filter_edges(sims, pairs, method="power", books=ONTARIO_BOOKS, threshold=0.03)
```

Odds conversion and edge pricing:

- `load_snapshot` reads a local Odds API payload and does not open a socket. `OddsClient.fetch_snapshot` and `fetch_event` call the API with `ODDS_API_KEY`.
- Featured markets are `h2h`, `spreads`, and `totals`. Event odds add team totals and player props.
- `normalize` pairs two-way prices per book, event, market, line, and subject. Period keys and one-sided outcomes are dropped. The first listed price wins when a side is repeated.
- American `a > 0` converts as decimal `1 + a/100` and raw `100/(a+100)`. American `a < 0` converts as decimal `1 + 100/|a|` and raw `|a|/(|a|+100)`. Decimal `d > 1` has raw `1/d`.
- `filter_edges` prices a `GameSimulation` or `SlateSimulation`. Moneyline push is 0. Spreads and totals push when the line is an integer. Player props use `GameDraws` counts when those draws are passed. A half-point with only quantiles inverts the grid. An integer prop without draws is left unpriced.
- Every market except game totals must clear `MIN_EV` and `MIN_EDGE`; totals need only a positive EV. Passing `threshold` or `min_edge` applies that floor to every market. Away moneylines must also clear `AWAY_H2H_MIN_EDGE` and stay at or under `AWAY_H2H_MAX_DECIMAL_ODDS`.
- When `now` is set, `filter_edges` drops a pair whose `commence_time` is missing or at or before `now + PRETIP_BUFFER_MINUTES`. A naive tip stamp is read as `America/New_York`. `run_slate` sets `now` from the wall clock unless `allow_stale_clock` is set, including a late-scratch rerun.
- `EV = p_win * (decimal_odds - 1) - p_loss`. `edge = p_win / (1 - p_push) - p_fair`. Every book enters the consensus. `books=ONTARIO_BOOKS` limits the rows that are returned.

### `src/simulation/config.py`

- Draws are `n_sims`, not a separate `n_draws`. The default is `N_SIMS = 10_000`.
- `simulate_slate(..., n_sims=10_000, seed=0)` and `run --n-sims` / `--seed` use that count. Each slate game is drawn with `seed + int(game_id)`.
- `summarize` keeps the distribution and drops the raw draws.
- Pace is clipped to 88-112. With no finite factors, pace is 100 and both offensive ratings are 110.
- Home court is `+3.0` points per 100, clamped to `[2.5, 3.5]`. The edge is split evenly across home and away ORtg, so a one-point lift in the baseline does not move the projected total.
- Null rates shrink to the league prior. `n = 0` returns the prior. A missing injury or officials file leaves the usage adjustment at 0 and the crew adjustment at 0. An empty rotation returns `players = []`.

`simulate_matchup(matchup, *, lake, target_date, injuries=None, n_sims=10_000, seed=0)` returns one `GameSimulation`. `simulate_slate(slate, *, lake, injuries=None, n_sims=10_000, seed=0)` returns a `SlateSimulation` keyed by 10-digit game id.

`load_player_table(lake, matchup, target_date, injuries=None)` is the season-to-date rotation. `prepare_game(matchup, players=None, baseline=None)` turns a matchup into finite pace and offensive ratings. `run_game(params, *, n_sims=10_000, seed=0)` draws the games. `summarize(draws)` returns the `GameSimulation` and does not keep the raw draws.

### `src/sizing/config.py`

Caps must nest: `min_bet_pct <= max_bet_pct <= max_game_pct <= max_slate_pct <= 1`.

| Name | Default | Role |
| --- | --- | --- |
| `kelly_fraction` | `0.25` | Scales the chosen full-Kelly fraction. |
| `min_bet_pct` | `0` | Stakes under this drop. |
| `max_bet_pct` | `0.03` | Per-ticket cap. Stakes over this clip. |
| `max_game_pct` | `0.05` | Per-game cap. |
| `max_side_pct` | `0.02` | Combined spread and moneyline cap on one team in one game, across runs. |
| `min_stake_amount` | `1.0` | Tickets under this many dollars are dropped. |
| `max_slate_pct` | `0.10` | Slate cap. |
| `anchor` | `model` | `model`, `sharp`, or `min`. |
| `unit` | `None` | Dollar size. When set, rounds half away from zero and peels back onto the caps. |
| `FAMILY_RHO` | side/side 0.90, total/total 0.90, player/player 0.25, plus the other same-game pairs in `src/sizing/config.py` | Absolute correlation by market family. Same-game only. |
| `PLAYER_SAME_RHO` | `0.70` | Same player. |
| `PLAYER_CROSS_TEAM_RHO` | `0.05` | Players on opposite teams. |

Same-game correlation lives here, not in the simulator. Cross-game correlation is 0. When `GameDraws` settle every leg, `size_book` uses those draws instead of the scalar.

- `full_kelly` is `EV / (d - 1)`. A -110 price (`d = 21/11`) and a 55% win is full Kelly 0.055 and quarter-Kelly 0.01375.
- `anchor="model"` scales the model fraction. `anchor="sharp"` scales `kelly_sharp`. `anchor="min"` scales the smaller of the two.
- Zero stakes are omitted.
- `sharp_kelly` puts `p_fair` on the no-push win and keeps the same push mass. `size_edge` multiplies the chosen fraction by `kelly_fraction`.
- `size_book` haircuts a game with two or more positive stakes. If `GameDraws` settle every leg, SLSQP maximizes mean log wealth on the unscaled stake, then multiplies by `kelly_fraction`. Team totals need `teams`, a map of `game_id` to `(home, away)`. Otherwise the correlation scalar above discounts the marginal stakes. Stakes are not increased. Caps run after the haircut. `unit` rounds last.

```python
from src.sizing import SizingConfig, size_book

slip = size_book(
    book,
    bankroll=10_000,
    config=SizingConfig(
        bankroll=10_000,
        kelly_fraction=0.25,
        max_bet_pct=0.03,
        max_game_pct=0.05,
        max_slate_pct=0.10,
        anchor="min",
        unit=5.0,
    ),
)
```

## Architecture & Repository Layout

### `data/`

```
data/nba.duckdb
data/parquet/{games,possessions,boxscores,tracking}/season=*/game_date=*/*.parquet
data/injuries/date=YYYY-MM-DD/injuries.parquet
data/raw_cache/{game_details,overrides,pbp,schedule,rosters}/
data/ledger/date=*/bets.parquet
data/reports/date=YYYY-MM-DD/<game_id>_projections.png
```

- `data/raw_cache/rosters/<team_id>_<season>.parquet` is the `CommonTeamRoster` cache (`team_id`, `player_id`, `player_name`, `position`, `season`, plus `cached_at`).

- `data/parquet/` is the hive lake. `season` and `game_date` are partition keys and are not stored inside the Parquet files.
- `data/injuries/` is one `injuries.parquet` per slate date (`team_id`, `player_id`, `game_date`, `status`). `status == "out"` redistributes usage.
- `data/ledger/` is one `bets.parquet` per slate date. The DuckDB view `ledger` reads the hive key `date` back as `target_date`.

### `src/` and `tests/`

```
src/
  config.py
  schemas/          game, possession, boxscore, tracking
  ingestion/        cli, clients, etl, garbage_time, injuries, rate_limit, seed_synthetic
  storage/          parquet_writer, duckdb_store
  features/         io, prep, pace, factors, spatial, adjust, context,
                    officials, roster, rosters, schedule, reference, assemble, schema, config
  simulation/       config, schema, priors, parameters, scoring, players,
                    distributions, engine
  markets/          config, schema, odds, devig, ev
  sizing/           config, schema, kelly, portfolio
  pipeline/         schema, grade, ledger, exposure, runner, cli, discord, boxscore, charts
tests/
  test_schemas.py
  test_ingestion_core.py
  test_ingestion_fallbacks.py
  test_ingestion_injuries.py
  test_etl.py
  test_lake_schema.py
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
  test_simulation_parameters.py
  test_simulation_scoring.py
  test_simulation_players.py
  test_simulation_acceptance.py
  test_markets_odds.py
  test_markets_devig.py
  test_markets_ev.py
  test_markets_acceptance.py
  test_sizing_kelly.py
  test_sizing_portfolio.py
  test_sizing_acceptance.py
  test_pipeline_acceptance.py
  test_pipeline_discord.py
  test_pipeline_live_slate.py
  test_pipeline_projections.py
  test_calibration_safety.py
```

### Technical guarantees

**Zero feature leakage**

- `build_matchup_vectors(target_date, lake, injuries=None, officials=None)` returns a `MatchupSlate`. Each game is a `MatchupVector`: pace block, home side, away side, context, and `vector` aligned to `FEATURE_COLUMNS` (90 floats). Missing rates are `None` on the object and `NaN` in the vector.
- History is `game_date < target_date`. `feature_cutoff` is the slate date.
- Game scans drop `home_score`, `away_score`, and `ingested_at`. The slate scan selects identity columns only.
- Regular Season and Playoffs stay in; Pre Season and Play In are removed.
- Possession, box score, and tracking rows have to belong to a game that survives that filter.

**90-feature summary**

Per side, from competitive possessions in that season:

- Pace over the last 10 and 15 games, an EWMA (half-life 10), a 15-game variance, and a shrink toward a prior (`k = 15`).
- Oliver four factors, free-throw percentage, points per offensive rebound, and points per possession by start type (live turnover, missed fg, made fg, dead ball, transition, halfcourt).
- Three-point attempt rate from possessions.
- Rim frequency from tracking (dunk/layup or inside 4 feet), equal-weight over the last 15 tracked games.
- Positional eFG hats (PG, SG, Wing, Big) from a ridge fit on the last two seasons that already have a game before tip.

Context is rest (capped at 7 days), back-to-back, three-in-four, haversine miles, time zones crossed, arena elevation, and a shrunk home-court prior.

- Injuries parquet: `team_id`, `player_id`, `game_date`, `status`. `status == out` redistributes that player's usage. `usage_lost`, `ts_delta`, and `pm100_removed` are 0 when the file is missing or nobody is out.
- Officials parquet: `game_id`, `official_id`. Crew foul rate, free-throw-rate delta, pace delta, and home-bias residual are null when the file is missing.

**`GameSimulation` output schema**

`GameSimulation` holds `game_id`, `n_sims`, `seed`, `margin`, `total`, `home_total`, `away_total`, and `players`.

- Margin has `mean`, `quantiles`, `median_home_margin`, `fair_home_spread` (the negation of that median), `home_win_prob`, `away_win_prob`, `tie_prob`, `margin_points`, and `margin_pmf`.
- The total has `mean`, `quantiles`, `total_points`, and `over_prob`, where `over_prob[i]` is P(total >= `total_points[i]`).
- Each team total has `side`, `mean`, `quantiles`, `points`, and `pmf`.
- Each player has `player_id`, `team_id`, `player_name`, and `points`, `rebounds`, `assists`, `fg3m`, `pra`, `minutes`. Those six are a `mean` plus `quantiles`.
- The quantile grid is 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95.

**What the acceptance tests lock in**

- `test_phase1_acceptance.py` seeds three seasons and checks the team-metrics query.
- `test_features_acceptance.py` checks that rewriting a slate day's scores, possessions, box scores, and tracking leaves the vector unchanged.
- `test_simulation_acceptance.py` checks a 10,000-draw replay, clip bounds on a null matchup, and that `run_game` plus `summarize` stays under 50ms.
- `test_markets_acceptance.py` checks a -110/-110 price at a 0.55 win probability (fair 0.50/0.50, EV +0.05), the -250/+210 solver order, and an offline slate whose `EdgeBook` keeps Ontario books on the sharp consensus.
- `test_sizing_acceptance.py` checks quarter-Kelly 0.01375, the sharp `min` anchor, same-game and slate caps, and a comoving draw pair.
- `test_pipeline_acceptance.py` runs the offline chain, checks an idempotent insert, stamps CLV, and checks settled pnl without opening a socket.
- `test_pipeline_discord.py` checks slip and ledger embeds, webhook and bot routing, the 10-embed cap, and the picks card (units, the second webhook, and no picks post when `DISCORD_PICKS_WEBHOOK_URL` is unset) through a mock transport.
- `test_pipeline_projections.py` checks `--show-players` tables and `--charts` PNGs on the offline fixture, including the multipart chart attachment on the tracking webhook and the picks card on `DISCORD_PICKS_WEBHOOK_URL`.
- `test_ingestion_fallbacks.py` checks the pbpstats-to-V3 box-score and possession fallbacks, including a 2025-26 game that skips pbpstats.
- `test_lake_schema.py` checks that an all-null `arena` partition unions with a string `arena`, and that `write_games` accepts `"Xfinity Mobile Arena"` after 101 leading nulls.
- `test_pipeline_live_slate.py` checks the ScoreboardV2 / schedule / Odds API chain and a 2026-27 slate priced from the latest priors plus a cached roster.
