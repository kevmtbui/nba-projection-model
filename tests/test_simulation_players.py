"""Copula minutes, foul trouble, and team-total allocation."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from src.pipeline.boxscore import projected_threes
from src.simulation.parameters import PLAYER_DTYPE, GameParameters, SideParameters
from src.simulation.players import simulate_players
from src.simulation.priors import build_player_priors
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


def test_q3_blowout_trims_starters_and_shifts_minutes_to_the_bench() -> None:
    roster = np.array(
        [
            _row(10, HOME, mpg=36.0, usage=0.30, starter=True, fouls_per_min=0.0),
            _row(11, HOME, mpg=24.0, usage=0.20, starter=False, fouls_per_min=0.0),
            _row(12, HOME, mpg=18.0, usage=0.12, starter=False, fouls_per_min=0.0),
            _row(20, AWAY, mpg=34.0, usage=0.28, starter=True, fouls_per_min=0.0),
            _row(21, AWAY, mpg=16.0, usage=0.10, starter=False, fouls_per_min=0.0),
        ],
        dtype=PLAYER_DTYPE,
    )
    params = _params(roster)
    # Up 20 through three quarters, then the fourth quarter ties the game.
    # A final-margin rule would leave the starters in. The Q3 margin sits them.
    blowout = simulate_players(
        params,
        _scores(1_500, (8, 6, 6, 0), (0, 0, 0, 20)),
        _rng(7),
    )
    close = simulate_players(
        params,
        _scores(1_500, (5, 5, 5, 5), (5, 5, 5, 5)),
        _rng(7),
    )
    starter_drop = close.minutes[:, 0].mean() - blowout.minutes[:, 0].mean()
    bench_gain = blowout.minutes[:, 1:3].mean(axis=0) - close.minutes[:, 1:3].mean(axis=0)
    home_close = close.minutes[:, :3].sum(axis=1).mean()
    home_blowout = blowout.minutes[:, :3].sum(axis=1).mean()
    assert 6.0 <= starter_drop <= 9.0
    assert starter_drop == pytest.approx(6.0, abs=0.05)
    assert float(bench_gain.sum()) == pytest.approx(starter_drop, abs=0.05)
    assert home_blowout == pytest.approx(home_close, abs=0.05)
    assert blowout.points[:, 0].mean() < close.points[:, 0].mean()
    assert blowout.points[:, 1:3].sum(axis=1).mean() > close.points[:, 1:3].sum(axis=1).mean()
    assert blowout.pra[:, 0].mean() < close.pra[:, 0].mean()

    heavier = simulate_players(
        params,
        _scores(1_500, (10, 8, 6, 0), (0, 0, 0, 24)),
        _rng(7),
    )
    heavy_drop = close.minutes[:, 0].mean() - heavier.minutes[:, 0].mean()
    assert heavy_drop == pytest.approx(9.0, abs=0.05)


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


def test_rebounds_and_assists_follow_rates_rather_than_points() -> None:
    roster = np.array(
        [
            _row(10, HOME, mpg=34.0, usage=0.45, starter=True, reb_per_min=0.04, ast_per_min=0.04),
            _row(11, HOME, mpg=32.0, usage=0.12, starter=True, reb_per_min=0.45, ast_per_min=0.04),
            _row(12, HOME, mpg=30.0, usage=0.12, starter=True, reb_per_min=0.04, ast_per_min=0.40),
            _row(20, AWAY, mpg=34.0, usage=0.30, starter=True),
        ],
        dtype=PLAYER_DTYPE,
    )
    draws = simulate_players(
        _params(roster),
        _scores(4_000, (28, 28, 28, 28), (26, 26, 26, 26)),
        _rng(7),
    )
    points = draws.points.mean(axis=0)
    rebounds = draws.rebounds.mean(axis=0)
    assists = draws.assists.mean(axis=0)
    assert points[0] > points[1]
    assert points[0] > points[2]
    assert rebounds[1] > rebounds[0] * 2
    assert assists[2] > assists[0] * 2
    assert rebounds[0] < 8.0


def test_one_team_does_not_project_two_thirty_point_scorers() -> None:
    roster = np.array(
        [
            _row(1, HOME, mpg=36.0, usage=0.30, starter=True, pts_per_min=0.85),
            _row(2, HOME, mpg=34.0, usage=0.26, starter=True, pts_per_min=0.62),
            _row(3, HOME, mpg=32.0, usage=0.22, starter=True, pts_per_min=0.50),
            _row(4, HOME, mpg=28.0, usage=0.12, starter=False, pts_per_min=0.42),
            _row(5, HOME, mpg=26.0, usage=0.10, starter=False, pts_per_min=0.40),
            _row(6, HOME, mpg=22.0, usage=0.08, starter=False, pts_per_min=0.38),
            _row(7, HOME, mpg=18.0, usage=0.07, starter=False, pts_per_min=0.36),
            _row(8, HOME, mpg=15.0, usage=0.06, starter=False, pts_per_min=0.34),
            _row(9, HOME, mpg=12.0, usage=0.05, starter=False, pts_per_min=0.32),
            _row(20, AWAY, mpg=34.0, usage=0.28, starter=True, pts_per_min=0.55),
        ],
        dtype=PLAYER_DTYPE,
    )
    draws = simulate_players(_params(roster), _scores(4_000, (29, 29, 29, 28), (28, 28, 28, 28)), _rng(11))
    means = np.sort(draws.points[:, draws.team_id == HOME].mean(axis=0))[::-1]

    assert 30.0 <= means[0] <= 33.0
    assert 20.0 <= means[1] <= 24.0
    assert 14.5 <= means[2] <= 17.5
    assert 10.0 <= means[3] <= 13.0
    assert 9.0 <= means[4] <= 12.0
    assert int(np.sum(means >= 30.0)) <= 1
    assert int(np.sum(means >= 28.0)) <= 1


def test_scoring_rate_separates_stars_on_a_114_point_team() -> None:
    """Minutes stay linear. The exponent is on points per minute only."""
    quarters = (29, 28, 29, 28)
    lineups = (
        [(33.0, 0.85), (33.0, 0.65), (32.0, 0.55), (30.0, 0.35), (28.0, 0.35)],
        [(34.0, 0.90), (33.0, 0.70), (32.0, 0.55), (30.0, 0.40), (28.0, 0.40)],
        [(35.0, 0.95), (34.0, 0.75), (32.0, 0.55), (31.0, 0.45), (30.0, 0.45)],
    )
    bench = [(24.0, 0.34), (20.0, 0.30), (16.0, 0.26), (14.0, 0.22), (12.0, 0.18)]
    for index, starters in enumerate(lineups):
        roster = np.array(
            [
                _row(player_id, HOME, mpg=mpg, usage=0.20, starter=player_id <= 5, pts_per_min=ppm)
                for player_id, (mpg, ppm) in enumerate([*starters, *bench], start=1)
            ]
            + [_row(20, AWAY, mpg=34.0, usage=0.20, starter=True, pts_per_min=0.50)],
            dtype=PLAYER_DTYPE,
        )
        draws = simulate_players(
            _params(roster),
            _scores(4_000, quarters, (28, 28, 28, 28)),
            _rng(11 + index),
        )
        home = draws.team_id == HOME
        means = draws.points[:, home].mean(axis=0)
        assert float(means.sum()) == pytest.approx(114.0)
        assert 27.0 <= float(means[0]) <= 32.0
        assert 20.0 <= float(means[1]) <= 24.0
        assert 9.0 <= float(means[3]) <= 13.0
        assert 9.0 <= float(means[4]) <= 13.0


def test_rookie_scoring_rate_shrinks_toward_the_rotation_prior() -> None:
    tip = date(2024, 11, 20)
    rows = [_rookie_box(on=date(2024, 11, day), game_id=f"r{day}") for day in (1, 2)]
    for player_id, minutes in enumerate((32, 30, 26, 24, 22, 18, 16, 14), start=2):
        for index in range(30):
            rows.append(
                _rookie_box(
                    on=date(2024, 10, 1),
                    game_id=f"v{player_id}-{index}",
                    player_id=player_id,
                    minutes=minutes,
                    points=round(0.45 * minutes),
                )
            )
    priors = build_player_priors(
        pl.DataFrame(rows),
        season="2024-25",
        target_date=tip,
        team_ids=(HOME,),
    )
    rookie = priors.filter(pl.col("player_id") == 1).row(0, named=True)
    assert 0.60 <= float(rookie["pts_per_min"]) < 0.70
    roster = np.array(
        [
            _row(
                int(row["player_id"]),
                HOME,
                mpg=float(row["mpg"]),
                usage=float(row["usage"]),
                starter=bool(row["is_starter"]),
                pts_per_min=float(row["pts_per_min"]),
                fg3m_per_min=float(row["fg3m_per_min"]),
                reb_per_min=float(row["reb_per_min"]),
                ast_per_min=float(row["ast_per_min"]),
                ts_factor=float(row["ts_factor"]),
            )
            for row in priors.sort("mpg", descending=True).iter_rows(named=True)
        ],
        dtype=PLAYER_DTYPE,
    )
    draws = simulate_players(_params(roster), _scores(3_000, (29, 29, 29, 28), (28, 28, 28, 28)), _rng(13))
    rookie_points = draws.points[:, draws.player_id == 1].mean()
    # Two games at 34 points are 56 minutes. The 120-minute prior keeps that
    # rate near 0.69, and the projection stays well under 35 points.
    assert 20.0 <= float(rookie_points) <= 28.0
    assert float(rookie_points) < 35.0


def test_non_shooter_projects_zero_threes_while_scoring() -> None:
    assert projected_threes(32.0, 0.0) == 0.0
    assert projected_threes(32.0, 0.0) != pytest.approx(0.10 * 14.0)
    roster = np.array(
        [
            _row(1, HOME, mpg=34.0, usage=0.22, starter=True, pts_per_min=0.55, fg3m_per_min=0.12),
            _row(2, HOME, mpg=32.0, usage=0.28, starter=True, pts_per_min=0.50, fg3m_per_min=0.0),
            _row(3, HOME, mpg=30.0, usage=0.18, starter=True, pts_per_min=0.48, fg3m_per_min=0.10),
            _row(4, HOME, mpg=24.0, usage=0.12, starter=False, pts_per_min=0.40, fg3m_per_min=0.08),
            _row(20, AWAY, mpg=34.0, usage=0.25, starter=True, pts_per_min=0.55, fg3m_per_min=0.10),
        ],
        dtype=PLAYER_DTYPE,
    )
    draws = simulate_players(_params(roster), _scores(1_500, (29, 29, 29, 28), (28, 28, 28, 28)), _rng(17))
    center = draws.player_id == 2
    assert float(draws.points[:, center].mean()) >= 12.0
    assert float(draws.fg3m[:, center].mean()) == 0.0
    assert float(draws.fg3m[:, draws.player_id == 1].mean()) > 0.5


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
    reb_per_min: float = 0.22,
    ast_per_min: float = 0.16,
    ts_factor: float = 1.0,
    pts_per_min: float = 0.55,
    fg3m_per_min: float = 0.08,
) -> tuple[object, ...]:
    return (
        player_id,
        team_id,
        mpg,
        usage,
        pts_per_min,
        reb_per_min,
        ast_per_min,
        fg3m_per_min,
        fouls_per_min,
        starter,
        ts_factor,
    )


def _rookie_box(
    *,
    on: date,
    game_id: str,
    player_id: int = 1,
    minutes: float = 28.0,
    points: float = 34.0,
) -> dict[str, object]:
    return {
        "season": "2024-25",
        "season_type": "Regular Season",
        "game_date": on,
        "game_id": game_id,
        "team_id": HOME,
        "player_id": player_id,
        "player_name": f"p{player_id}",
        "minutes": minutes,
        "points": points,
        "rebounds": 4,
        "assists": 3,
        "fg3m": 0 if player_id == 1 else 1,
        "fouls": 2,
        "fga": 12,
        "fta": 2,
        "turnovers": 1,
        "start_position": "PG" if player_id <= 5 else "",
    }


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
