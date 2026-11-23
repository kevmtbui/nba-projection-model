"""Shrinkage, context, injuries, and the ten-player rotation."""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from src.features.config import USAGE_REDIST_GAMMA
from src.features.schema import ContextBlock, MatchupVector, PaceBlock, TeamSide
from src.schemas import GameMeta, PlayerBoxScore
from src.simulation import MarginDistribution, QuantileSet, prepare_game
from src.simulation.config import LEAGUE_EFG, PPP_MAX
from src.simulation.parameters import structural_ppp
from src.simulation.priors import (
    baseline_from_frames,
    build_player_priors,
    fallback_baseline,
    league_baseline,
    load_player_table,
)
from src.storage import ParquetLake

HOME = 1610612747
AWAY = 1610612744
SEASON = "2024-25"
TIP = date(2024, 11, 20)
PRIOR = date(2024, 11, 1)


def test_null_matchup_uses_league_priors() -> None:
    params = prepare_game(_matchup())

    assert params.game_id == "0022400001"
    assert params.pace_mu == pytest.approx(100.0)
    assert params.pace_sigma == pytest.approx(4.5)
    assert params.edge_per_100 == pytest.approx(0.0)
    assert params.crew_foul_rate == pytest.approx(0.20)
    assert params.crew_ftr_multiplier == pytest.approx(1.0)
    assert params.home.season_games == 0
    assert params.away.season_games == 0
    assert params.home.efg == pytest.approx(LEAGUE_EFG)
    assert params.away.efg == pytest.approx(LEAGUE_EFG)
    assert params.home.ppp == pytest.approx(1.10)
    assert params.away.ppp == pytest.approx(1.10)
    assert params.home.ortg == pytest.approx(110.0)
    assert params.away.ortg == pytest.approx(110.0)
    assert params.players.shape == (0,)
    assert params.player_names == ()

    filled = prepare_game(_matchup(home=TeamSide(season_games=0, efg=0.70)))
    assert filled.home.efg == pytest.approx(LEAGUE_EFG)
    assert filled.home.ppp == pytest.approx(1.10)
    assert filled.home.ortg == pytest.approx(110.0)

    observed = prepare_game(
        _matchup(home=TeamSide(season_games=15, efg=0.60), away=TeamSide(season_games=0))
    )
    expected_efg = 0.5 * ((15 * 0.60 + 15 * LEAGUE_EFG) / 30 + LEAGUE_EFG)
    assert observed.home.efg == pytest.approx(expected_efg)
    assert observed.home.ppp == pytest.approx(
        structural_ppp(expected_efg, 0.128, 0.25, 0.25, 0.780, 0.39, 0.365)
    )
    assert observed.home.ortg == pytest.approx(100.0 * observed.home.ppp)
    assert observed.away.ortg == pytest.approx(110.0)

    one_side = prepare_game(_matchup(home=TeamSide(pace_var_15=16.0)))
    assert one_side.pace_sigma == pytest.approx(4.0)
    both = prepare_game(
        _matchup(home=TeamSide(pace_var_15=4.0), away=TeamSide(pace_var_15=16.0))
    )
    assert both.pace_sigma == pytest.approx(math.sqrt(10.0))
    floor = prepare_game(
        _matchup(home=TeamSide(pace_var_15=1.0), away=TeamSide(pace_var_15=1.0))
    )
    assert floor.pace_sigma == pytest.approx(2.5)
    high = prepare_game(_matchup(pace=PaceBlock(expected_pace=130.0)))
    low = prepare_game(_matchup(pace=PaceBlock(expected_pace=70.0)))
    assert high.pace_mu == pytest.approx(112.0)
    assert low.pace_mu == pytest.approx(88.0)


def test_context_and_injury_adjust_offensive_rating() -> None:
    context = prepare_game(
        _matchup(
            pace=PaceBlock(expected_pace=100.0),
            context=ContextBlock(
                hca_pts_per_100=3.0,
                rest_diff=2.0,
                home_b2b=False,
                away_b2b=True,
                home_3in4=False,
                away_3in4=True,
                home_miles=0.0,
                away_miles=1000.0,
                home_tz_crossed=0.0,
                away_tz_crossed=1.0,
                elevation_delta_home=0.0,
                elevation_delta_away=2000.0,
                is_altitude=True,
                crew_home_bias=0.5,
                crew_foul_rate=0.25,
                crew_ftr_delta=0.05,
                crew_pace_delta=1.5,
            ),
        )
    )
    assert context.edge_per_100 == pytest.approx(8.45)
    assert context.home.ortg == pytest.approx(114.225)
    assert context.away.ortg == pytest.approx(105.775)
    assert context.pace_mu == pytest.approx(101.5)
    assert context.crew_foul_rate == pytest.approx(0.25)
    assert context.crew_ftr_multiplier == pytest.approx(1.2)

    null_flags = prepare_game(
        _matchup(context=ContextBlock(hca_pts_per_100=2.0, is_altitude=None, home_b2b=None))
    )
    assert null_flags.edge_per_100 == pytest.approx(2.0)
    assert null_flags.home.ortg == pytest.approx(111.0)
    assert null_flags.away.ortg == pytest.approx(109.0)

    injured = prepare_game(
        _matchup(home=TeamSide(usage_lost=0.25, ts_delta=-0.02, pm100_removed=8.0))
    )
    assert injured.home.ortg == pytest.approx(105.2)
    assert injured.away.ortg == pytest.approx(111.0)

    both = prepare_game(
        _matchup(
            home=TeamSide(usage_lost=0.25, ts_delta=-0.02, pm100_removed=8.0),
            context=ContextBlock(hca_pts_per_100=3.0, crew_home_bias=0.5),
        )
    )
    assert both.edge_per_100 == pytest.approx(3.5)
    assert both.home.ortg == pytest.approx(110.0 + 1.75 - 4.8)
    assert both.away.ortg == pytest.approx(110.0 - 1.75 + 1.0)


def test_structural_ppp_follows_the_oliver_identity() -> None:
    ppp = structural_ppp(0.50, 0.10, 0.25, 0.20, 0.80, 0.40, 0.36)
    assert ppp == pytest.approx(1.0882935473782966)
    assert structural_ppp(0.90, 0.0, 0.90, 0.40, 0.90, 0.10, 0.40) == pytest.approx(PPP_MAX)

    hats = prepare_game(
        _matchup(
            home=TeamSide(
                efg_hat_pg=0.50,
                efg_hat_sg=0.60,
                efg_hat_big=0.55,
                transition_ppp=1.20,
                halfcourt_ppp=1.00,
                live_dead_tov_ratio=4.0,
            )
        )
    )
    hat_efg = (0.50 + 0.60 + 0.55) / 3.0
    assert hats.home.efg == pytest.approx(hat_efg)
    base = structural_ppp(hat_efg, 0.128, 0.25, 0.25, 0.780, 0.39, 0.365)
    mixed = 0.28 * 1.20 + 0.72 * 1.00
    assert hats.home.ppp == pytest.approx(0.5 * base + 0.5 * mixed)


def test_rotation_keeps_ten_players_per_team_and_spreads_usage() -> None:
    rows = [
        _box(player_id, 40 - player_id, PRIOR, team_id=team)
        for team in (HOME, AWAY)
        for player_id in range(1, 13)
    ]
    rows.append(_box(99, 80, PRIOR, team_id=999))
    rows.append(_box(50, 100, PRIOR, season_type="Pre Season"))
    rows.append(_box(51, 100, TIP))
    rotation = build_player_priors(
        pl.DataFrame(rows),
        season=SEASON,
        target_date=TIP,
        team_ids=(HOME, AWAY),
    )

    assert rotation.height == 20
    home = rotation.filter(pl.col("team_id") == HOME)
    away = rotation.filter(pl.col("team_id") == AWAY)
    assert home["player_id"].sort().to_list() == list(range(1, 11))
    assert away["player_id"].sort().to_list() == list(range(1, 11))
    assert home["usage"].to_list() == pytest.approx([0.1] * 10)
    assert away["usage"].to_list() == pytest.approx([0.1] * 10)
    assert bool(home.filter(pl.col("player_id") <= 5)["is_starter"].all())
    assert not bool(home.filter(pl.col("player_id") > 5)["is_starter"].any())

    params = prepare_game(_matchup(), rotation)
    assert params.players.shape == (20,)
    assert list(params.players["player_id"][:10]) == list(range(1, 11))
    assert list(params.players["team_id"][:10]) == [HOME] * 10
    assert list(params.players["team_id"][10:]) == [AWAY] * 10

    tied = build_player_priors(
        pl.DataFrame(
            [_box(player_id, 30, PRIOR) for player_id in range(1, 10)]
            + [_box(20, 20, PRIOR), _box(10, 20, PRIOR)]
        ),
        season=SEASON,
        target_date=TIP,
        team_ids=(HOME, AWAY),
    )
    assert 10 in tied["player_id"].to_list()
    assert 20 not in tied["player_id"].to_list()


def test_out_player_usage_moves_to_the_remaining_rotation(tmp_path: Path) -> None:
    rows = [_box(player_id, 50 - player_id, PRIOR) for player_id in range(1, 13)]
    injuries = pl.DataFrame(
        [
            {"team_id": HOME, "player_id": 1, "game_date": TIP, "status": "Out"},
            {"team_id": HOME, "player_id": 2, "game_date": PRIOR, "status": "Out"},
            {"team_id": HOME, "player_id": 3, "game_date": TIP, "status": "Questionable"},
        ]
    )
    rotation = build_player_priors(
        pl.DataFrame(rows),
        season=SEASON,
        target_date=TIP,
        team_ids=(HOME, AWAY),
        injuries=injuries,
    )
    assert rotation["player_id"].sort().to_list() == list(range(2, 12))
    assert rotation["usage"].to_list() == pytest.approx([0.1] * 10)

    present = build_player_priors(
        pl.DataFrame(rows),
        season=SEASON,
        target_date=TIP,
        team_ids=(HOME, AWAY),
        injuries=tmp_path / "missing.parquet",
    )
    assert 1 in present["player_id"].to_list()

    uneven = build_player_priors(
        pl.DataFrame(
            [
                _box(1, 30, PRIOR, fga=40),
                _box(2, 30, PRIOR, fga=10),
                _box(3, 30, PRIOR, fga=10),
            ]
        ),
        season=SEASON,
        target_date=TIP,
        team_ids=(HOME, AWAY),
        injuries=pl.DataFrame(
            [{"team_id": HOME, "player_id": 3, "game_date": TIP, "status": "OUT"}]
        ),
    )
    lost = 10 / 60
    usage_a = 40 / 60
    usage_b = 10 / 60
    weight_a = usage_a**USAGE_REDIST_GAMMA
    weight_b = usage_b**USAGE_REDIST_GAMMA
    expected = {
        1: usage_a + lost * weight_a / (weight_a + weight_b),
        2: usage_b + lost * weight_b / (weight_a + weight_b),
    }
    got = {int(row["player_id"]): float(row["usage"]) for row in uneven.iter_rows(named=True)}
    assert got.keys() == {1, 2}
    assert got[1] == pytest.approx(expected[1])
    assert got[2] == pytest.approx(expected[2])


def test_slate_box_score_does_not_enter_the_rotation(tmp_path: Path) -> None:
    lake = ParquetLake(root=tmp_path / "parquet")
    lake.write_games(
        [
            _game("0022400100", PRIOR),
            _game("0022400200", TIP),
        ]
    )
    prior_boxes = [
        _player(player_id, "0022400100", PRIOR, minutes=40 - player_id)
        for player_id in range(1, 13)
    ]
    slate_boxes = [
        _player(12, "0022400200", TIP, minutes=48),
        _player(99, "0022400200", TIP, minutes=48),
    ]
    lake.write_boxscores([*prior_boxes, *slate_boxes])

    rotation = load_player_table(lake, _matchup(), TIP)
    assert rotation["player_id"].sort().to_list() == list(range(1, 11))
    assert league_baseline(lake, TIP).pace == pytest.approx(fallback_baseline().pace)


def test_possession_sample_replaces_rates_with_a_positive_denominator() -> None:
    possessions = pl.DataFrame(
        {
            "points_scored": [2, 0],
            "field_goal_attempts": [1, 1],
            "field_goals_made": [1, 0],
            "three_point_attempts": [1, 0],
            "three_points_made": [1, 0],
            "free_throw_attempts": [0, 2],
            "free_throws_made": [0, 1],
            "offensive_rebounds": [0, 1],
            "turnovers": [0, 0],
            "is_garbage_time": [False, False],
            "is_low_leverage": [False, False],
        }
    )
    boxes = pl.DataFrame({"fouls": [3, 1]})
    baseline = baseline_from_frames(pl.DataFrame(), possessions, boxes, TIP)

    assert baseline.ppp == pytest.approx(1.0)
    assert baseline.efg == pytest.approx(0.75)
    assert baseline.tov_pct == pytest.approx(0.0)
    assert baseline.oreb_pct == pytest.approx(1.0)
    assert baseline.ftr == pytest.approx(1.0)
    assert baseline.ft_pct == pytest.approx(0.5)
    assert baseline.three_par == pytest.approx(0.5)
    assert baseline.fg3_pct == pytest.approx(1.0)
    assert baseline.foul_rate == pytest.approx(2.0)
    assert baseline.pace == pytest.approx(100.0)


def test_margin_distribution_requires_a_complementary_spread() -> None:
    quantiles = QuantileSet(q=[0.5], value=[4.0])
    MarginDistribution(
        mean=4.0,
        quantiles=quantiles,
        median_home_margin=4.0,
        fair_home_spread=-4.0,
        home_win_prob=0.6,
        away_win_prob=0.4,
        tie_prob=0.0,
        margin_points=[4],
        margin_pmf=[1.0],
    )
    with pytest.raises(ValidationError):
        MarginDistribution(
            mean=4.0,
            quantiles=quantiles,
            median_home_margin=4.0,
            fair_home_spread=-3.0,
            home_win_prob=0.6,
            away_win_prob=0.4,
            tie_prob=0.0,
            margin_points=[4],
            margin_pmf=[1.0],
        )


def _matchup(**overrides: object) -> MatchupVector:
    payload: dict[str, object] = {
        "game_id": "22400001",
        "season": SEASON,
        "home_team_id": HOME,
        "away_team_id": AWAY,
    }
    payload.update(overrides)
    return MatchupVector(**payload)


def _box(
    player_id: int,
    minutes: float,
    on: date,
    *,
    team_id: int = HOME,
    fga: float = 10.0,
    season_type: str = "Regular Season",
) -> dict[str, object]:
    return {
        "season": SEASON,
        "season_type": season_type,
        "game_date": on,
        "team_id": team_id,
        "player_id": player_id,
        "player_name": f"p{player_id}",
        "minutes": minutes,
        "points": 10,
        "rebounds": 5,
        "assists": 3,
        "fg3m": 1,
        "fouls": 2,
        "fga": fga,
        "fta": 0.0,
        "turnovers": 0.0,
        "start_position": "PG" if player_id <= 5 else "",
    }


def _game(game_id: str, on: date) -> GameMeta:
    return GameMeta(
        game_id=game_id,
        season=SEASON,
        season_type="Regular Season",
        game_date=on,
        home_team_id=HOME,
        away_team_id=AWAY,
        home_score=110,
        away_score=100,
        arena="Crypto.com Arena",
        ingested_at=datetime(2024, 11, 20, 3, 0, 0),
    )


def _player(player_id: int, game_id: str, on: date, *, minutes: float) -> PlayerBoxScore:
    return PlayerBoxScore(
        game_id=game_id,
        season=SEASON,
        game_date=on,
        team_id=HOME,
        player_id=player_id,
        player_name=f"p{player_id}",
        start_position="PG" if player_id <= 5 else None,
        minutes=minutes,
        points=10,
        rebounds=5,
        assists=3,
        fg3m=1,
        fouls=2,
        fga=10,
    )
