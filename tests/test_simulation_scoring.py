"""Seeded quarter scoring, overtime, and mean calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.simulation.config import MAX_OT, SCORE_OVERDISPERSION
from src.simulation.parameters import PLAYER_DTYPE, GameParameters, SideParameters
from src.simulation.scoring import (
    efficiency_shocks,
    overdispersed_points,
    resolve_overtime,
    simulate_scoring,
)


def test_same_seed_replays_the_scoring_draw() -> None:
    params = _params()
    first = simulate_scoring(params, n_sims=256, seed=11)
    second = simulate_scoring(params, n_sims=256, seed=11)
    other = simulate_scoring(params, n_sims=256, seed=12)

    assert np.array_equal(first.home_pts, second.home_pts)
    assert np.array_equal(first.away_pts, second.away_pts)
    assert np.array_equal(first.quarter_poss, second.quarter_poss)
    assert np.array_equal(first.home_extra, second.home_extra)
    assert np.array_equal(first.ot_periods, second.ot_periods)
    assert np.array_equal(first.home_poss, second.home_poss)
    assert not np.array_equal(first.home_pts, other.home_pts)


def test_scores_are_nonnegative_integers_and_quarters_sum_to_pace() -> None:
    draws = simulate_scoring(_params(pace_sigma=0.0), n_sims=2_000, seed=3)

    for points in (draws.home_pts, draws.away_pts, draws.home_quarter_pts, draws.away_quarter_pts):
        assert np.issubdtype(points.dtype, np.integer)
        assert int(points.min()) >= 0
    assert np.array_equal(draws.quarter_poss.sum(axis=1), np.full(2_000, 100))
    assert set(np.unique(draws.home_extra)).issubset({0, 1})
    assert np.array_equal(draws.home_poss - draws.away_poss, draws.home_extra)
    assert draws.home_extra.mean() == pytest.approx(0.5, abs=0.03)
    zeros = overdispersed_points(np.random.Generator(np.random.PCG64(1)), np.array([0.0, -3.0]))
    assert np.array_equal(zeros, np.array([0, 0]))


def test_efficiency_shocks_share_the_environment_factor() -> None:
    environment = np.array([1.0, 0.0])
    home, away = efficiency_shocks(
        environment,
        np.array([0.0, 1.0]),
        np.array([0.0, -1.0]),
        rho=0.25,
    )
    assert home[0] == pytest.approx(0.5)
    assert away[0] == pytest.approx(0.5)
    assert home[1] == pytest.approx(math.sqrt(0.75))
    assert away[1] == pytest.approx(-math.sqrt(0.75))


def test_overtime_runs_only_on_ties_and_stops_at_four() -> None:
    rng = np.random.Generator(np.random.PCG64(5))
    home = np.array([90, 100, 80, 70], dtype=np.int64)
    away = np.array([90, 90, 80, 88], dtype=np.int64)
    pace_poss = np.array([10, 10, 10, 10], dtype=np.int64)
    ppp = np.full(4, 1.10)
    home_out, away_out, added, periods = resolve_overtime(home, away, pace_poss, ppp, ppp, rng)

    assert periods[1] == 0
    assert periods[3] == 0
    assert added[1] == 0
    assert home_out[1] == 100
    assert np.all(periods[[0, 2]] >= 1)
    assert np.all(added[[0, 2]] == 10 * periods[[0, 2]])
    still_tied = home_out == away_out
    assert np.all(periods[still_tied] == MAX_OT)
    assert home_out.min() >= 0 and away_out.min() >= 0

    draws = simulate_scoring(_params(), n_sims=4_000, seed=9)
    regulation_tie = draws.home_quarter_pts.sum(axis=1) == draws.away_quarter_pts.sum(axis=1)
    assert int(regulation_tie.sum()) > 0
    assert int(draws.ot_periods[regulation_tie].min()) >= 1
    assert int(draws.ot_periods[~regulation_tie].max()) == 0
    final_tie = draws.home_pts == draws.away_pts
    assert np.all(draws.ot_periods[final_tie] == MAX_OT)


def test_means_track_pace_and_offensive_rating() -> None:
    params = _params(home_ortg=116.0, away_ortg=104.0, pace_sigma=4.5)
    draws = simulate_scoring(params, n_sims=10_000, seed=21)

    assert draws.pace.mean() == pytest.approx(params.pace_mu, abs=0.2)
    assert draws.quarter_poss.sum(axis=1).mean() == pytest.approx(params.pace_mu, abs=0.3)
    assert draws.home_pts.mean() == pytest.approx(draws.home_poss.mean() * 1.16, abs=1.0)
    assert draws.away_pts.mean() == pytest.approx(draws.away_poss.mean() * 1.04, abs=1.0)
    margin = draws.home_pts - draws.away_pts
    expected_margin = draws.home_poss.mean() * 1.16 - draws.away_poss.mean() * 1.04
    total = draws.home_pts + draws.away_pts
    expected_total = draws.home_poss.mean() * 1.16 + draws.away_poss.mean() * 1.04
    assert margin.mean() == pytest.approx(expected_margin, abs=1.0)
    assert total.mean() == pytest.approx(expected_total, abs=1.0)


def test_totals_and_spreads_match_nba_game_spread() -> None:
    draws = simulate_scoring(_params(), n_sims=8_000, seed=15)
    total = draws.home_pts + draws.away_pts
    margin = draws.home_pts.astype(np.float64) - draws.away_pts.astype(np.float64)
    assert 17.0 <= float(total.std(ddof=1)) <= 19.0
    assert 12.0 <= float(margin.std(ddof=1)) <= 13.5


def test_negative_binomial_dispersion_matches_the_overdispersion() -> None:
    rng = np.random.Generator(np.random.PCG64(4))
    mean = np.full(20_000, 110.0)
    draws = overdispersed_points(rng, mean)
    assert draws.mean() == pytest.approx(110.0, abs=0.5)
    assert np.var(draws, ddof=1) / draws.mean() == pytest.approx(SCORE_OVERDISPERSION, abs=0.05)


def _params(
    *,
    pace_mu: float = 100.0,
    pace_sigma: float = 4.5,
    home_ortg: float = 110.0,
    away_ortg: float = 110.0,
) -> GameParameters:
    return GameParameters(
        game_id="0022400001",
        season="2024-25",
        home_team_id=1,
        away_team_id=2,
        pace_mu=pace_mu,
        pace_sigma=pace_sigma,
        edge_per_100=home_ortg - away_ortg,
        crew_foul_rate=0.20,
        crew_ftr_multiplier=1.0,
        home=_side(home_ortg),
        away=_side(away_ortg),
        players=np.empty(0, dtype=PLAYER_DTYPE),
        player_names=(),
    )


def _side(ortg: float) -> SideParameters:
    return SideParameters(
        efg=0.545,
        tov_pct=0.128,
        oreb_pct=0.25,
        ftr=0.25,
        ft_pct=0.78,
        three_par=0.39,
        ppp=ortg / 100.0,
        ortg=ortg,
        season_games=0,
    )
