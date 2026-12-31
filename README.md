# nba-projection-model

An NBA projection pipeline with a Monte Carlo game simulator, sharp-book consensus pricing, fractional-Kelly sizing, and an automated daily schedule.

> **Paper trading only.** The ledger records simulated tickets to evaluate the model. Nothing in this repository places a wager, and its output is not betting advice.

- [Architecture](#architecture)
- [Calibration and risk controls](#calibration-and-risk-controls)
- [December 2026 results](#december-2026-results-and-known-limitations)
- [Quickstart](#quickstart-and-setup)
- [Ingestion](#ingestion)
- [CLI](#cli)
- [Automation and operations](#automation-and-operations)
- [Configuration reference](#configuration-reference)
- [Repository layout](#repository-layout)

## Architecture

| Layer | Package | Role |
| --- | --- | --- |
| 1. Data | `src/ingestion`, `src/storage`, `src/schemas` | Loads games, possessions, box scores, and injury reports into a hive-partitioned Parquet lake cataloged by DuckDB. |
| 2. Features | `src/features` | Builds one 90-length matchup vector per game from history strictly before tip. |
| 3. Simulation | `src/simulation` | Draws each game 10,000 times and returns margin, total, team-total, and player distributions. |
| 4. Pricing | `src/markets` | De-vigs the sharp books into a consensus fair price and keeps the Ontario offers that qualify. |
| 5. Sizing | `src/sizing` | Turns qualifying edges into a capped quarter-Kelly slip. |
| 6. Operations | `src/pipeline` | Runs the chain, maintains the ledger, stamps closing lines, grades results, and posts to Discord. |

```
nba_api / pbpstats / injury PDF ─> Parquet lake ─> features ─> simulation ─┐
                                                                          ├─> pricing ─> sizing ─> ledger ─> Discord
The Odds API ─────────────────────────────────────────────────────────────┘
```

- **Data sources.** Played games come from nba_api `LeagueGameFinder`, unplayed games from `ScheduleLeagueV2`. Seasons from 2025-26 load possessions and box scores from nba_api V3. Earlier seasons use pbpstats and fall back to V3.
- **Sharp consensus.** Each book is de-vigged (multiplicative by default), then combined with weights of Pinnacle `0.55`, LowVig `0.25`, and BetOnline `0.20`, renormalized over the sharp books present. A market with no sharp quote falls back to equal weight across the books that quoted it.
- **Market shrinkage.** The simulated win probability is pulled toward the consensus in log-odds space. The market gets a base weight of `0.70`, and more as the two disagree.
- **Storage.** The lake and the ledger are Parquet files. DuckDB provides the views over them.
- **Alerting.** A private Discord card carries dollar stakes. An optional public card carries unit stakes.

## Calibration and risk controls

### Home court

The baseline is `+3.0` points per 100 possessions. Each team's observed home edge is shrunk toward it (`k = 20`) and clamped to `[2.5, 3.5]`. The edge is split evenly across the two offensive ratings (`+1.5` home, `-1.5` away at the baseline), so it moves the spread and not the total. Rest, travel, altitude, and officiating adjustments apply after the clamp.

### Market qualification

Every offer needs positive EV. Further floors depend on the market:

| Market | Minimum EV | Minimum edge | Price limit |
| --- | --- | --- | --- |
| Game totals | above 0 | none | none |
| Spreads, home moneylines, team totals, player props | 2.5% | 2.5% | none |
| Away moneylines | 2.5% | 4.5% | decimal odds `<= 3.25` |

`EV = p_win * (decimal_odds - 1) - p_loss`. `edge = p_win / (1 - p_push) - p_fair`.

### Bankroll and correlation sizing

- Quarter-Kelly stakes, with a haircut for correlated bets in the same game.
- Each game keeps its best total and its best side (spread or moneyline), and at most two bets.
- Caps: `3%` of bankroll per ticket, `2%` per team side across `spreads` and `h2h` combined, `5%` per game, `10%` per slate.
- Tickets under `$1` are dropped.
- **Reruns add only the difference.** Open stake is matched on `(date, game_id, market, side, subject)`, so a moved line is still the same position and different players or team totals stay separate. A later run stakes only the new Kelly target minus what is already open, within the side, game, and slate caps. The top-up row is tagged `is_delta`; reports add its stake and PnL without counting a second bet.

### Execution safety

- **Pre-tip cutoff, fail closed.** A market is dropped when its `commence_time` is missing, or is at or before now plus 2 minutes. Times are compared in UTC, and a naive tip time is read as `America/New_York`.
- **Historical replay is explicit.** `--allow-stale-clock` turns the cutoff off. Without it, an old snapshot produces no bets.
- **Late scratches.** `pretip-check` reruns only when a rotation player is newly `Out`: at least 18 projected minutes, or top 6 in usage on the team.

## December 2026 results and known limitations

Paper results for Nov 27 to Dec 29, 2026, on a `$10,000` hypothetical bankroll. There are picks on 28 days.

| Market | Picks | W-L | Profit / loss | Return on stake |
| --- | --- | --- | --- | --- |
| Totals | 223 | 138-85 | +$3,065 | +20.4% |
| Moneyline | 163 | 54-109 | -$727 | -6.4% |
| Spreads | 61 | 26-35 | -$682 | -16.2% |
| All | 447 | 218-229 | +$1,655 | +5.4% |

One month does not establish an edge. On the 246 picks with a closing snapshot, the consensus fair probability barely moved between pick and close. `clv_prob` averaged about -1.4 points, almost all of which is the bookmaker margin in the price taken, so read `sharp_move` for market movement. The rules changed during the period, so these results do not describe one fixed model.

The figures below come from a one-off replay of 221 games with the model as of Dec 30, 2026, using history before each game date. The replay script is not in the repository. Some settings were tuned on results from this period, so this is not an out-of-sample test.

- **Home teams are over-rated.** Mean simulated home win probability was 60%; home teams won 50%. The simulated home margin was 2.6 points too high on average. Review `HCA_BASELINE_PER_100`, which was raised to `3.0` on Dec 19, and its `2.5` floor.
- **Game total ranges held up.** The central 50%, 80%, and 90% ranges contained the final total 53%, 83%, and 93% of the time.
- **Assists and threes run low.** For players projected 20 or more minutes who played, assists averaged 2.8 projected against 3.3 actual, and threes 1.4 against 1.6. Points (14.2 against 14.1) and rebounds (4.9 against 4.9) were close.
- **Player point ranges are too narrow.** The 25th to 75th percentile range contained the actual score 39% of the time.
- **Breakouts are picked up slowly.** In a spot check of star players, those whose scoring jumped this season, such as Barnes and Flagg, were well under-projected. `FORM_PRIOR_GAMES = 40` is a likely cause, not yet tested.

## Quickstart and setup

Python 3.11, 3.12, or 3.13 (`>=3.11,<3.14`). `.python-version` is 3.13. Dependencies are in `pyproject.toml`; there is no `requirements.txt`.

macOS or Linux:

```bash
python3.13 -m venv .venv          # or: uv venv --python 3.13
source .venv/bin/activate
pip install -e ".[dev]"           # or: uv pip install -e ".[dev]"
pytest
```

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

The test suite is offline and needs no API keys.

Environment variables are read at call time. The scheduled scripts load them from a `.env` file in the repository root, which is gitignored. Do not commit live values.

| Variable | Use |
| --- | --- |
| `ODDS_API_KEY` | Live `run` and closing snapshots. |
| `ODDS_API_KEY_BACKUP` | Optional. Used when the main key is rejected (401 or 429). |
| `DISCORD_WEBHOOK_URL` | Private tracking channel for `run`, `pretip-check`, `grade`, and `report` with `--discord`. |
| `DISCORD_PICKS_WEBHOOK_URL` | Optional public picks channel for `run` and `pretip-check`. |
| `DISCORD_BOT_TOKEN`, `DISCORD_CHANNEL_ID` | Post the private card as a bot instead of the webhook. |

`--discord-url` overrides the private route for one command. Otherwise the bot pair wins over `DISCORD_WEBHOOK_URL`. The public card always uses `DISCORD_PICKS_WEBHOOK_URL`.

Local storage is created on first use under `data/` (gitignored). Paths are set in `src/config.py`.

## Ingestion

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

## CLI

`python -m src.pipeline.cli <command>`

| Command | What it does |
| --- | --- |
| `run` | Prices and sizes one slate. `--record` appends it to the ledger. |
| `pretip-check` | Re-fetches injuries and reruns the slate on a new rotation scratch. |
| `close` | Stamps closing sharp probabilities from a saved odds snapshot. |
| `grade` | Settles one date against final scores in the lake. |
| `report` | Summarizes one date, or the whole ledger. |

```bash
# Today's slate
python -m src.pipeline.cli run --date YYYY-MM-DD --bankroll 10000 --record --discord --show-players

# Late-scratch check
python -m src.pipeline.cli pretip-check --date YYYY-MM-DD --bankroll 10000 --record --discord

# Closing line, grading, summary
python -m src.pipeline.cli close --date YYYY-MM-DD --snapshot /path/to/close.json
python -m src.pipeline.cli grade --date YYYY-MM-DD --discord
python -m src.pipeline.cli report

# Offline replay of the bundled fixture
python -m src.pipeline.cli run --date 2024-11-20 --bankroll 10000 --offline --allow-stale-clock
```

| Flag | Commands | Effect |
| --- | --- | --- |
| `--date` | all; optional on `report` | Slate date. |
| `--bankroll` | `run`, `pretip-check` | Required on `run`. Defaults to `10000` on `pretip-check`. |
| `--record` | `run`, `pretip-check` | Appends new tickets to the ledger. |
| `--discord`, `--discord-url` | all but `close` | Posts the result, with an optional private-webhook override. |
| `--show-players` | `run`, `pretip-check` | Prints simulated box scores. |
| `--charts`, `--reports` | `run` | Writes `slate_projections.png` and, when there are bets, `slate_edges.png` under `data/reports/date=YYYY-MM-DD/`. PNGs stay on disk. |
| `--offline` | `run`, `pretip-check` | Reads a local odds file. Offline runs do not post to Discord. |
| `--snapshot` | `run`, `pretip-check`, `close` | Local odds JSON. Required by `close`. |
| `--allow-stale-clock` | `run`, `pretip-check` | Disables the pre-tip cutoff. |
| `--injuries`, `--no-injuries` | `run` | Use a given injury file, or none. |
| `--pretip-rerun` | `run` | Same behavior as `pretip-check`. |
| `--cup`, `--no-cup` | `run`, `pretip-check` | Force NBA Cup or regular-season pricing. |
| `--n-sims`, `--seed` | `run`, `pretip-check` | Draw count and seed. |
| `--method`, `--aggregation` | `close` | De-vig method and consensus aggregation. |
| `--ledger`, `--lake` | all | Override `data/ledger` or `data/parquet`. |

### A live run

1. Downloads the latest official injury report to `data/injuries/`. Usage from `out` players is redistributed.
2. If the lake has no games for the date, loads the slate from `ScoreboardV2`, then `ScheduleLeagueV2`, then The Odds API. Before a season has box scores, it uses cached `CommonTeamRoster` rosters and priors from the latest earlier season.
3. Builds features, simulates, fetches moneylines, spreads, and totals, then prices and sizes them. Team totals and player props are priced only when a supplied snapshot carries them.
4. Subtracts open ledger exposure, then prints, records, and posts as requested.

## Automation and operations

Four jobs run the day. Times are Eastern, and the machine clock must be set to Eastern.

| Job | Weekdays | Weekends | What it runs |
| --- | --- | --- | --- |
| Morning grade | 10:00 AM | 10:00 AM | Backfills `2026-27`, then `grade` for yesterday. |
| Afternoon run | 3:30 PM | 12:15 PM | `run --record --discord --show-players` at a `$10,000` bankroll. |
| Pre-tip | 4:50 PM | 2:35 PM | `pretip-check --record --discord`, then a closing snapshot and `close`. |
| Late pre-tip | 6:35 PM | 5:35 PM | The same as pre-tip. |

**Windows (Task Scheduler).** Set up the virtual environment and register the tasks:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\windows\setup.ps1
```

`setup.ps1` installs the package without the `dev` extra, disables sleep on AC power, and calls `register_tasks.ps1`. Leave the user signed in; signing out skips the jobs. `register_tasks.ps1 -Unregister` removes them. Logs are written to `data/logs/`.

**macOS (launchd).**

```bash
scripts/install_mac_agents.sh            # load the four agents in launchd/
scripts/mac_schedule.sh pause            # or: resume
```

Run the schedule on one machine at a time so Discord gets one set of posts.

### Discord cards

- **What the public picks channel gets.** Only game totals priced at FanDuel, set by `POSTED_BOOK` and `POSTED_MARKET` in `src/config.py`. Where FanDuel qualifies on a total, that offer is sized even if another book is better, so the post and the ledger match. The private model-output channel, `grade`, `report`, and the ledger keep every market and book.
- **Picks balance.** The picks card shows a balance that starts at `PICKS_START_BALANCE` (`$100`) on `PICKS_BALANCE_START`, and a suggested stake per pick. It compounds the posted picks' settled results and assumes each was placed as suggested; it does not read any sportsbook account.
- **Private card.** One message with the bets (odds, book, dollar stake, EV, edge) and the projected score of each game. Player stats are not posted.
- **Public picks card.** Stakes in units (`1u` = 1% of bankroll), no dollar amounts. Each pick shows the FanDuel price, the unit size, a confidence tier, and EV. Each game shows tip time and simulated score.
- Confidence follows edge: `High` at `>= 4.5%`, `Medium` at `>= 3.0%`, otherwise `Low`.
- A late-scratch alert posts only new tickets, or selections whose EV rose by at least 3 points.
- `grade` and `report` post to the private channel only.

### Ledger, closing line, and settlement

- One `bets.parquet` per slate date. The same `(date, game_id, book, market, side, line, subject)` is never inserted twice.
- `close` records `p_close_fair`, with `clv_prob = p_close_fair - 1/decimal_odds` and `clv_ev = p_close_fair * decimal_odds - 1`.
- `grade` pays `stake * (decimal_odds - 1)` on a win, `0` on a push, and `-stake` on a loss. A game with no score stays unsettled.

## Configuration reference

Edit the module defaults, or pass the matching argument for one call.

### `src/markets/config.py`

| Name | Default | Role |
| --- | --- | --- |
| `SHARP_WEIGHTS` | pinnacle `0.55`, lowvig `0.25`, betonlineag `0.20` | Consensus weights. |
| `DEVIG_METHOD` | `multiplicative` | Also `additive`, `power`, or `shin`. |
| `AGGREGATION` | `weighted` | Also `median` or `trimmed_mean`. |
| `MARKET_BLEND` | `0.70` | Base weight on the consensus log-odds. |
| `LOGIT_DAMP_SPAN` | `1.35` | Smaller values shrink large disagreements harder. |
| `MIN_EV`, `MIN_EDGE` | `0.025` | Floors. `filter_edges(threshold=, min_edge=)` overrides them for every market. |
| `FLOOR_EXEMPT_MARKETS` | `("totals",)` | Markets that need only positive EV. |
| `AWAY_H2H_MIN_EDGE` | `0.045` | Away moneyline edge floor. |
| `AWAY_H2H_MAX_DECIMAL_ODDS` | `3.25` | Longest away moneyline kept. |
| `PRETIP_BUFFER_MINUTES` | `2` | Pre-tip cutoff. |
| `ONTARIO_BOOKS` | fanduel, draftkings, betmgm, betrivers, bet365, pointsbetus, thescorebet, caesars, northstarbets | Books a slip may use. |

### `src/features/config.py`

| Name | Default | Role |
| --- | --- | --- |
| `HCA_BASELINE_PER_100` | `3.0` | Home-court baseline. |
| `HCA_MIN_PER_100`, `HCA_MAX_PER_100` | `2.5`, `3.5` | Clamp. |
| `HCA_PRIOR_STRENGTH` | `20` | Shrinkage toward the baseline. |

### `src/sizing/config.py`

| Name | Default | Role |
| --- | --- | --- |
| `kelly_fraction` | `0.25` | Fraction of full Kelly. |
| `max_bet_pct` | `0.03` | Per-ticket cap. |
| `max_side_pct` | `0.02` | Combined spread and moneyline cap per team per game. |
| `max_game_pct` | `0.05` | Per-game cap. |
| `max_slate_pct` | `0.10` | Slate cap. |
| `max_bets_per_game` | `2` | Bet count cap. |
| `min_stake_amount` | `1.0` | Dollar floor per ticket. |
| `min_bet_pct` | `0` | Optional bankroll-share floor. |
| `anchor` | `model` | `model`, `sharp`, or `min`. |
| `unit` | `None` | Optional dollar rounding unit. |
| `FAMILY_RHO` | per market pair | Same-game correlation when draws cannot settle every leg. |

Caps must nest: `min_bet_pct <= max_bet_pct <= max_game_pct <= max_slate_pct <= 1`. `max_side_pct` is checked separately.

When the simulation draws can settle every leg of a game, `size_book` maximizes mean log wealth over those draws. Otherwise it applies the correlation priors. Neither raises a stake. Cross-game correlation is zero.

### `src/simulation/config.py`

`N_SIMS = 10_000` by default. Each game is drawn with `seed + int(game_id)`. Pace is clipped to 88-112.

## Repository layout

### `data/`

```
data/nba.duckdb
data/parquet/{games,possessions,boxscores,tracking}/season=*/game_date=*/*.parquet
data/injuries/date=YYYY-MM-DD/injuries.parquet
data/raw_cache/{game_details,overrides,pbp,schedule,rosters}/
data/ledger/date=*/bets.parquet
data/reports/date=YYYY-MM-DD/{slate_projections,slate_edges}.png
data/logs/*.log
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
  simulation/       config, schema, priors, parameters, scoring, players, distributions, engine
  markets/          config, schema, odds, devig, ev
  sizing/           config, schema, kelly, portfolio
  pipeline/         schema, grade, ledger, exposure, runner, cli, discord, boxscore, charts
scripts/            macOS shell jobs; windows/ holds the Task Scheduler jobs
launchd/            macOS agent definitions
tests/              offline suite, one or more files per layer
```

## Technical guarantees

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
- `test_pipeline_discord.py` checks slip and ledger embeds, webhook and bot routing, the 10-embed cap, and the picks card through a mock transport.
- `test_pipeline_projections.py` checks `--show-players` tables, `--charts` PNGs, and the private and public posts on the offline fixture.
- `test_ingestion_fallbacks.py` checks the pbpstats-to-V3 box-score and possession fallbacks, including a 2025-26 game that skips pbpstats.
- `test_lake_schema.py` checks that an all-null `arena` partition unions with a string `arena`, and that `write_games` accepts `"Xfinity Mobile Arena"` after 101 leading nulls.
- `test_pipeline_live_slate.py` checks the ScoreboardV2 / schedule / Odds API chain and a 2026-27 slate priced from the latest priors plus a cached roster.
- `test_calibration_safety.py` checks home court, the qualification floors, the pre-tip cutoff, the side cap across runs, open-exposure deltas, and ledger counting.
