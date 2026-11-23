"""Copula minutes, foul trouble, and team-total allocation."""

from __future__ import annotations

import numpy as np

from src.simulation.parameters import PLAYER_DTYPE, GameParameters, SideParameters
from src.simulation.players import simulate_players
from src.simulation.scoring import ScoringDraws, simulate_scoring

HOME = 1
AWAY = 2


def test_player_points_sum_to_team_points_on_every_draw() -> None:
    params = _params(_rotation())
    scoring = simulate_scoring(params, n_sims=10_000, seed=4)
    draws = simulate_players(params, scoring, np.random.Generator(np.random.PCG64(4)))
    home = draws.team_id == HOME
    away = draws.team_id == AWAY

    assert np.array_equal(draws.points[:, home].sum(axis=1), scoring.home_pts)
    assert np.array_equal(draws.points[:, away].sum(axis=1), scoring.away_pts)
    assert np.all(3 * draws.fg3m[:, home].sum(axis=1) <= scoring.home_pts)
    assert np.all(3 * draws.fg3m[:, away].sum(axis=1) <= scoring.away_pts)
    assert draws.points.min() >= 0
    assert np.issubdtype(draws.points.dtype, np.integer)


def test_blowout_lead_reduces_starter_minutes() -> None:
    roster = np.array(
        [
            _row(10, HOME, mpg=36.0, usage=0.30, starter=True),
            _row(11, HOME, mpg=24.0, usage=0.20, starter=False),
            _row(20, AWAY, mpg=34.0, usage=0.28, starter=True),
        ],
        dtype=PLAYER_DTYPE,
    )
    params = _params(roster)
    blowout = simulate_players(params, _scores(2_000, (30, 0, 0, 0), (0, 0, 0, 0)), _rng(1))
    close = simulate_players(params, _scores(2_000, (6, 6, 6, 6), (6, 6, 6, 6)), _rng(1))

    starter_drop = close.minutes[:, 0].mean() - blowout.minutes[:, 0].mean()
    bench_drop = close.minutes[:, 1].mean() - blowout.minutes[:, 1].mean()
    away_drop = close.minutes[:, 2].mean() - blowout.minutes[:, 2].mean()
    assert starter_drop >= 6.0
    assert bench_drop < 1.0
    assert away_drop < 1.0


def test_doubled_foul_rate_increases_fouls_and_cuts_minutes() -> None:
    roster = np.array(
        [
            _row(10, HOME, mpg=34.0, usage=0.25, starter=True, fouls_per_min=0.12),
            _row(20, AWAY, mpg=34.0, usage=0.25, starter=True, fouls_per_min=0.12),
        ],
        dtype=PLAYER_DTYPE,
    )
    base = simulate_players(_params(roster, crew_foul_rate=0.20), _scores(4_000, (5, 5, 5, 5), (5, 5, 5, 5)), _rng(2))
    doubled = simulate_players(_params(roster, crew_foul_rate=0.40), _scores(4_000, (5, 5, 5, 5), (5, 5, 5, 5)), _rng(2))

    assert doubled.fouls.mean() > base.fouls.mean() * 1.7
    assert doubled.minutes.mean() < base.minutes.mean() - 1.0


def test_empty_roster_returns_empty_player_arrays() -> None:
    params = _params(np.empty(0, dtype=PLAYER_DTYPE))
    scoring = simulate_scoring(params, n_sims=32, seed=0)
    draws = simulate_players(params, scoring, _rng(0))

    assert draws.player_id.shape == (0,)
    assert draws.minutes.shape == (32, 0)
    assert draws.points.shape == (32, 0)
    assert draws.rebounds.shape == (32, 0)
    assert draws.assists.shape == (32, 0)
    assert draws.fg3m.shape == (32, 0)
    assert draws.fouls.shape == (32, 0)
    assert draws.pra.shape == (32, 0)


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


def _rotation() -> np.ndarray:
    rows = [
        _row(10, HOME, mpg=34.0, usage=0.28, starter=True),
        _row(11, HOME, mpg=30.0, usage=0.24, starter=True),
        _row(12, HOME, mpg=22.0, usage=0.16, starter=False),
        _row(20, AWAY, mpg=33.0, usage=0.27, starter=True),
        _row(21, AWAY, mpg=26.0, usage=0.22, starter=False),
    ]
    return np.array(rows, dtype=PLAYER_DTYPE)


def _row(
    player_id: int,
    team_id: int,
    *,
    mpg: float,
    usage: float,
    starter: bool,
    fouls_per_min: float = 0.08,
) -> tuple[object, ...]:
    return (player_id, team_id, mpg, usage, 0.55, 0.22, 0.16, 0.08, fouls_per_min, starter)


def _params(players: np.ndarray, *, crew_foul_rate: float = 0.20) -> GameParameters:
    return GameParameters(
        game_id="0022400001",
        season="2024-25",
        home_team_id=HOME,
        away_team_id=AWAY,
        pace_mu=100.0,
        pace_sigma=4.5,
        edge_per_100=0.0,
        crew_foul_rate=crew_foul_rate,
        crew_ftr_multiplier=1.0,
        home=_side(),
        away=_side(),
        players=players,
        player_names=tuple(f"p{int(player_id)}" for player_id in players["player_id"]) if players.shape[0] else (),
    )


def _side() -> SideParameters:
    return SideParameters(
        efg=0.545,
        tov_pct=0.128,
        oreb_pct=0.25,
        ftr=0.25,
        ft_pct=0.78,
        three_par=0.39,
        ppp=1.10,
        ortg=110.0,
        season_games=40,
    )


def _scores(n_sims: int, home_quarters: tuple[int, int, int, int], away_quarters: tuple[int, int, int, int]) -> ScoringDraws:
    home_q = np.tile(np.array(home_quarters, dtype=np.int64), (n_sims, 1))
    away_q = np.tile(np.array(away_quarters, dtype=np.int64), (n_sims, 1))
    poss = np.full(n_sims, 100, dtype=np.int64)
    return ScoringDraws(
        pace=np.full(n_sims, 100.0),
        ppp_home=np.full(n_sims, 1.10),
        ppp_away=np.full(n_sims, 1.10),
        quarter_poss=np.full((n_sims, 4), 25, dtype=np.int64),
        home_extra=np.zeros(n_sims, dtype=np.int64),
        home_quarter_pts=home_q,
        away_quarter_pts=away_q,
        home_pts=home_q.sum(axis=1),
        away_pts=away_q.sum(axis=1),
        home_poss=poss,
        away_poss=poss.copy(),
        ot_periods=np.zeros(n_sims, dtype=np.int64),
    )
