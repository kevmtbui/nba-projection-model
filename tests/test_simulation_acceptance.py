"""10k timing, replay, opening-night clips, and distribution identities."""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pytest

from src.features.schema import ContextBlock, MatchupSlate, MatchupVector, PaceBlock
from src.simulation import prepare_game, run_game, simulate_matchup, simulate_slate, summarize
from src.simulation.distributions import player_projection_frame
from src.simulation.config import LEAGUE_ORTG, PACE_MAX, PACE_MIN, PPP_MAX, PPP_MIN, QUANTILE_GRID
from src.simulation.parameters import ensure_home_court
from src.simulation.engine import GameDraws
from src.simulation.players import PlayerDraws
from src.simulation.scoring import ScoringDraws
from src.storage import ParquetLake

HOME = 1610612747
AWAY = 1610612744
SEASON = "2024-25"
TIP = date(2024, 10, 22)


def test_summary_uses_the_integer_sample() -> None:
    home = np.array([110, 110, 100, 108], dtype=np.int64)
    away = np.array([108, 108, 104, 108], dtype=np.int64)
    points = np.array([[0], [0], [0], [9]], dtype=np.int64)
    rebounds = np.array([[0], [0], [9], [0]], dtype=np.int64)
    assists = np.zeros_like(points)
    fg3m = np.zeros_like(points)
    minutes = np.full((4, 1), 30.0)
    draws = _draws(
        home,
        away,
        points=points,
        rebounds=rebounds,
        assists=assists,
        fg3m=fg3m,
        minutes=minutes,
        names=("A",),
    )
    sim = summarize(draws)
    margin = home - away
    total = home + away

    assert sim.margin.mean == pytest.approx(float(margin.mean()))
    assert sim.margin.quantiles.value == pytest.approx(
        np.quantile(margin, QUANTILE_GRID, method="linear").tolist()
    )
    assert sim.margin.median_home_margin == pytest.approx(float(np.quantile(margin, 0.5, method="linear")))
    assert sim.margin.fair_home_spread == pytest.approx(-sim.margin.median_home_margin)
    assert sim.margin.home_win_prob == pytest.approx(0.5)
    assert sim.margin.away_win_prob == pytest.approx(0.25)
    assert sim.margin.tie_prob == pytest.approx(0.25)
    assert sim.margin.margin_pmf[sim.margin.margin_points.index(2)] == pytest.approx(0.5)
    assert sim.total.mean == pytest.approx(214.0)
    assert sim.total.over_prob[0] == pytest.approx(1.0)
    assert sim.total.over_prob[sim.total.total_points.index(216)] == pytest.approx(0.75)
    assert sim.total.over_prob[-1] == pytest.approx(0.5)
    assert sim.total.quantiles.value == pytest.approx(
        np.quantile(total, QUANTILE_GRID, method="linear").tolist()
    )
    assert sim.home_total.side == "home"
    assert sim.away_total.side == "away"
    assert sim.home_total.pmf[sim.home_total.points.index(110)] == pytest.approx(0.5)
    pra = points + rebounds + assists
    pra_quantiles = sim.players[0].pra.quantiles.value
    assert pra_quantiles == pytest.approx(np.quantile(pra[:, 0], QUANTILE_GRID, method="linear").tolist())
    assert pra_quantiles[QUANTILE_GRID.index(0.50)] == pytest.approx(4.5)
    point_q = sim.players[0].points.quantiles.value[QUANTILE_GRID.index(0.50)]
    rebound_q = sim.players[0].rebounds.quantiles.value[QUANTILE_GRID.index(0.50)]
    assert point_q + rebound_q == pytest.approx(0.0)
    assert sim.players[0].pra.mean == pytest.approx(4.5)
    assert sim.players[0].minutes.mean == pytest.approx(30.0)
    assert sim.players[0].player_name == "A"
    player = sim.players[0]
    assert player.pts_p25 == pytest.approx(float(np.percentile(points[:, 0], 25)))
    assert player.pts_p75 == pytest.approx(float(np.percentile(points[:, 0], 75)))
    assert player.reb_p25 == pytest.approx(float(np.percentile(rebounds[:, 0], 25)))
    assert player.reb_p75 == pytest.approx(float(np.percentile(rebounds[:, 0], 75)))
    assert player.ast_p25 == pytest.approx(float(np.percentile(assists[:, 0], 25)))
    assert player.ast_p75 == pytest.approx(float(np.percentile(assists[:, 0], 75)))
    assert player.threes_p25 == pytest.approx(float(np.percentile(fg3m[:, 0], 25)))
    assert player.threes_p75 == pytest.approx(float(np.percentile(fg3m[:, 0], 75)))
    assert player.pra_p25 == pytest.approx(float(np.percentile(pra[:, 0], 25)))
    assert player.pra_p75 == pytest.approx(float(np.percentile(pra[:, 0], 75)))
    assert player.pts_p25 <= player.points.mean <= player.pts_p75
    assert player.reb_p25 <= player.rebounds.mean <= player.reb_p75
    assert player.ast_p25 <= player.assists.mean <= player.ast_p75
    assert player.threes_p25 <= player.fg3m.mean <= player.threes_p75
    assert player.pra_p25 <= player.pra.mean <= player.pra_p75


def test_run_game_and_summarize_meet_the_phase_contract() -> None:
    params = prepare_game(_matchup())
    assert PACE_MIN <= params.pace_mu <= PACE_MAX
    assert PPP_MIN <= params.home.ppp <= PPP_MAX
    assert PPP_MIN <= params.away.ppp <= PPP_MAX
    assert params.home.ortg == pytest.approx(LEAGUE_ORTG)
    assert params.away.ortg == pytest.approx(LEAGUE_ORTG)

    summarize(run_game(params, n_sims=64, seed=0))
    started = time.perf_counter()
    draws = run_game(params, n_sims=10_000, seed=0)
    sim = summarize(draws)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.050

    replay = summarize(run_game(params, n_sims=10_000, seed=0))
    assert sim.model_dump() == replay.model_dump()

    assert draws.scoring.pace.min() >= PACE_MIN
    assert draws.scoring.pace.max() <= PACE_MAX
    expected_home = float(draws.scoring.home_poss.mean() * params.home.ortg / 100.0)
    expected_away = float(draws.scoring.away_poss.mean() * params.away.ortg / 100.0)
    assert sim.margin.mean == pytest.approx(expected_home - expected_away, abs=1.0)
    assert sim.total.mean == pytest.approx(expected_home + expected_away, abs=1.0)
    # Opening night is 100 possessions at 1.175 PPP, about 235 points.
    # A ~97-pace slate game at the same efficiency is about 228.
    assert 232.0 <= sim.total.mean <= 238.0
    assert sim.home_total.mean == pytest.approx(expected_home, abs=1.0)
    assert sim.away_total.mean == pytest.approx(expected_away, abs=1.0)
    assert sim.players == []
    assert sim.n_sims == 10_000
    assert sim.seed == 0
    assert sim.game_id == "0022400001"


def test_projection_frame_percentiles_follow_each_player_column() -> None:
    points = np.array([[10.0, 1.0], [20.0, 3.0], [30.0, 5.0], [40.0, 7.0]])
    rebounds = np.array([[2.0, 0.0], [4.0, 2.0], [6.0, 4.0], [8.0, 6.0]])
    assists = np.array([[1.0, 1.0], [3.0, 1.0], [5.0, 1.0], [7.0, 1.0]])
    threes = np.array([[0.0, 2.0], [1.0, 2.0], [2.0, 2.0], [3.0, 2.0]])
    pra = points + rebounds + assists
    frame = player_projection_frame(
        np.array([11, 12]),
        np.array([HOME, HOME]),
        ("A", "B"),
        points,
        rebounds,
        assists,
        threes,
        pra,
    )
    expected = {
        "pts": points,
        "reb": rebounds,
        "ast": assists,
        "threes": threes,
        "pra": pra,
    }
    for name, sample in expected.items():
        low, high = np.percentile(sample, [25, 75], axis=0)
        assert frame[name].to_list() == pytest.approx(sample.mean(axis=0).tolist())
        assert frame[f"{name}_p25"].to_list() == pytest.approx(np.ravel(low).tolist())
        assert frame[f"{name}_p75"].to_list() == pytest.approx(np.ravel(high).tolist())
        assert np.all(frame[f"{name}_p25"].to_numpy() <= frame[name].to_numpy())
        assert np.all(frame[name].to_numpy() <= frame[f"{name}_p75"].to_numpy())
    empty = player_projection_frame(
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        (),
        np.zeros((4, 0)),
        np.zeros((4, 0)),
        np.zeros((4, 0)),
        np.zeros((4, 0)),
        np.zeros((4, 0)),
    )
    assert empty.height == 0
    assert "pra_p75" in empty.columns


def test_home_court_baseline_and_cup_total() -> None:
    filled = ensure_home_court(_matchup())
    params = prepare_game(filled)
    assert params.edge_per_100 == pytest.approx(2.0)
    assert params.home.ortg - params.away.ortg == pytest.approx(2.0)

    base = prepare_game(_matchup(pace=PaceBlock(expected_pace=100.0)))
    cup = prepare_game(
        _matchup(
            pace=PaceBlock(expected_pace=100.0),
            context=ContextBlock(is_cup_game=True),
        )
    )
    base_total = base.pace_mu * (base.home.ortg + base.away.ortg) / 100.0
    cup_total = cup.pace_mu * (cup.home.ortg + cup.away.ortg) / 100.0
    assert cup.home.ortg == pytest.approx(base.home.ortg - 3.8)
    assert cup.pace_mu == pytest.approx(100.0 - 1.2)
    assert 7.5 <= base_total - cup_total <= 11.0


def test_opening_night_slate_seeds_each_game(tmp_path) -> None:
    lake = ParquetLake(root=tmp_path / "parquet")
    first = _matchup(game_id="0022400001")
    second = _matchup(game_id="0022400002", home_team_id=AWAY, away_team_id=HOME)
    slate = MatchupSlate(
        target_date=TIP,
        feature_cutoff=TIP,
        games={first.game_id: first, second.game_id: second},
    )
    one = simulate_matchup(first, lake=lake, target_date=TIP, n_sims=32, seed=5)
    batch = simulate_slate(slate, lake=lake, n_sims=32, seed=5)

    assert one.players == []
    assert one.seed == 5
    assert batch.target_date == TIP
    assert batch.games["0022400001"].seed == 5 + int("0022400001")
    assert batch.games["0022400002"].seed == 5 + int("0022400002")
    assert batch.games["0022400001"].model_dump() != batch.games["0022400002"].model_dump()


def _matchup(**overrides: object) -> MatchupVector:
    payload: dict[str, object] = {
        "game_id": "22400001",
        "season": SEASON,
        "home_team_id": HOME,
        "away_team_id": AWAY,
    }
    payload.update(overrides)
    return MatchupVector(**payload)


def _draws(
    home: np.ndarray,
    away: np.ndarray,
    *,
    points: np.ndarray,
    rebounds: np.ndarray,
    assists: np.ndarray,
    fg3m: np.ndarray,
    minutes: np.ndarray,
    names: tuple[str, ...],
) -> GameDraws:
    n_sims = int(home.shape[0])
    n_players = int(points.shape[1])
    zeros = np.zeros(n_sims, dtype=np.int64)
    scoring = ScoringDraws(
        pace=np.full(n_sims, 100.0),
        ppp_home=np.full(n_sims, 1.1),
        ppp_away=np.full(n_sims, 1.1),
        quarter_poss=np.full((n_sims, 4), 25, dtype=np.int64),
        home_extra=zeros,
        home_quarter_pts=np.zeros((n_sims, 4), dtype=np.int64),
        away_quarter_pts=np.zeros((n_sims, 4), dtype=np.int64),
        home_pts=home,
        away_pts=away,
        home_poss=np.full(n_sims, 100, dtype=np.int64),
        away_poss=np.full(n_sims, 100, dtype=np.int64),
        ot_periods=zeros.copy(),
    )
    ids = np.arange(1, n_players + 1, dtype=np.int64)
    players = PlayerDraws(
        player_id=ids,
        team_id=np.full(n_players, HOME, dtype=np.int64),
        minutes=minutes,
        points=points,
        rebounds=rebounds,
        assists=assists,
        fg3m=fg3m,
        fouls=np.zeros((n_sims, n_players), dtype=np.int64),
        pra=points + rebounds + assists,
    )
    return GameDraws(
        game_id="22400001",
        n_sims=n_sims,
        seed=1,
        player_names=names,
        scoring=scoring,
        players=players,
    )
