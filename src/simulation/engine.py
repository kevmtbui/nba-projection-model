"""Seeded matchup and slate simulation.

``run_game`` draws possessions, team scores, and the player copula.
Scoring and players each open a PCG64 at the same seed, so a repeated
seed replays both streams. ``summarize`` keeps the empirical distributions
and drops the raw draws. Lake reads stay in ``simulate_matchup`` and
``simulate_slate``. Slate games are independent, seeded with
``seed + int(game_id)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.features.io import scan_history
from src.features.schema import MatchupSlate, MatchupVector
from src.simulation.config import N_SIMS
from src.simulation.distributions import (
    margin_distribution,
    player_distributions,
    team_total_distribution,
    total_distribution,
)
from src.simulation.parameters import GameParameters, ensure_home_court, prepare_game
from src.simulation.players import PlayerDraws, quarter_margins, simulate_players
from src.simulation.priors import (
    LeagueBaseline,
    blend_team_form,
    build_player_priors,
    league_baseline,
)
from src.simulation.schema import GameSimulation, SlateSimulation
from src.simulation.scoring import ScoringDraws, simulate_scoring
from src.storage import ParquetLake

_Reference = pl.DataFrame | pl.LazyFrame | str | Path | None


@dataclass(frozen=True)
class GameDraws:
    """One seeded batch. Raw arrays stay off ``GameSimulation``."""

    game_id: str
    n_sims: int
    seed: int
    player_names: tuple[str, ...]
    scoring: ScoringDraws
    players: PlayerDraws


def run_game(
    params: GameParameters,
    *,
    n_sims: int = N_SIMS,
    seed: int = 0,
) -> GameDraws:
    """Draw ``n_sims`` games from an in-memory parameter set."""
    scoring = simulate_scoring(params, n_sims=n_sims, seed=seed)
    q3_margin, final_margin = quarter_margins(scoring)
    players = simulate_players(
        params,
        scoring,
        np.random.Generator(np.random.PCG64(seed)),
        q3_margin=q3_margin,
        final_margin=final_margin,
    )
    return GameDraws(
        game_id=params.game_id,
        n_sims=n_sims,
        seed=seed,
        player_names=params.player_names,
        scoring=scoring,
        players=players,
    )


def summarize(draws: GameDraws) -> GameSimulation:
    """Reduce one batch to margin, total, team, and player distributions."""
    home = draws.scoring.home_pts
    away = draws.scoring.away_pts
    if int(home.shape[0]) != draws.n_sims or int(away.shape[0]) != draws.n_sims:
        raise ValueError("score draws must have length n_sims")
    if int(draws.players.points.shape[0]) != draws.n_sims:
        raise ValueError("player draws must have length n_sims")
    return GameSimulation(
        game_id=draws.game_id,
        n_sims=draws.n_sims,
        seed=draws.seed,
        margin=margin_distribution(home, away),
        total=total_distribution(home, away),
        home_total=team_total_distribution(home, "home"),
        away_total=team_total_distribution(away, "away"),
        players=player_distributions(
            draws.players.player_id,
            draws.players.team_id,
            draws.player_names,
            draws.players.points,
            draws.players.rebounds,
            draws.players.assists,
            draws.players.fg3m,
            draws.players.pra,
            draws.players.minutes,
        ),
    )


def simulate_matchup(
    matchup: MatchupVector,
    *,
    lake: ParquetLake,
    target_date: date,
    injuries: _Reference = None,
    roster: pl.DataFrame | None = None,
    n_sims: int = N_SIMS,
    seed: int = 0,
    baseline: LeagueBaseline | None = None,
) -> GameSimulation:
    """Prepare one matchup from the lake, then draw and summarize it.

    Home court is held on the standard NBA band. Team eFG and player rates
    blend the slate season with earlier seasons when both are in the lake.
    """
    prior = baseline if baseline is not None else league_baseline(lake, target_date)
    boxscores = scan_history(lake, "boxscores", target_date).collect()
    tipped = blend_team_form(ensure_home_court(matchup), boxscores)
    players = build_player_priors(
        boxscores,
        season=tipped.season,
        target_date=target_date,
        team_ids=(tipped.home_team_id, tipped.away_team_id),
        injuries=injuries,
        roster=roster,
    )
    params = prepare_game(tipped, players, prior)
    return summarize(run_game(params, n_sims=n_sims, seed=seed))


def simulate_slate(
    slate: MatchupSlate,
    *,
    lake: ParquetLake,
    injuries: _Reference = None,
    roster: pl.DataFrame | None = None,
    n_sims: int = N_SIMS,
    seed: int = 0,
) -> SlateSimulation:
    """Simulate each slate game with seed ``seed + int(game_id)``.

    ``roster`` is the active list for a season the lake has not played. Player
    rates still come from the latest season that has box scores, blended with
    earlier seasons once the slate season has games. Home court is applied on
    every game.
    """
    prior = league_baseline(lake, slate.target_date)
    games = {
        matchup.game_id: simulate_matchup(
            matchup,
            lake=lake,
            target_date=slate.target_date,
            injuries=injuries,
            roster=roster,
            n_sims=n_sims,
            seed=seed + int(matchup.game_id),
            baseline=prior,
        )
        for matchup in slate.games.values()
    }
    return SlateSimulation(target_date=slate.target_date, games=games)
