"""Shrinkage, context, injuries, and the ten-player rotation."""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from src.features.schema import ContextBlock, MatchupVector, PaceBlock, TeamSide
from src.schemas import GameMeta, PlayerBoxScore
from src.simulation import MarginDistribution, QuantileSet, prepare_game
from src.simulation.engine import run_game, summarize
from src.simulation.config import (
    CREATOR_SCRATCH_ORTG_MAX,
    FORM_PRIOR_GAMES,
    LEAGUE_EFG,
    LEAGUE_ORTG,
    LEAGUE_PPP,
    PPP_BASELINE_MAX,
    PPP_BASELINE_MIN,
    PPP_MAX,
    PTS_PER_MIN_PRIOR,
    PTS_PER_MIN_PRIOR_MINUTES,
    RATING_PRIOR_GAMES,
    USAGE_CAP,
    USAGE_REDIST_TEMPERATURE,
)
from src.simulation.parameters import GameParameters, ensure_home_court, structural_ppp
from src.simulation.priors import (
    baseline_from_frames,
    blend_team_form,
    build_player_priors,
    fallback_baseline,
    home_court_points,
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
    assert params.home.ppp == pytest.approx(LEAGUE_PPP)
    assert params.away.ppp == pytest.approx(LEAGUE_PPP)
    assert params.home.ortg == pytest.approx(LEAGUE_ORTG)
    assert params.away.ortg == pytest.approx(LEAGUE_ORTG)
    assert params.players.shape == (0,)
    assert params.player_names == ()

    filled = prepare_game(_matchup(home=TeamSide(season_games=0, efg=0.70)))
    assert filled.home.efg == pytest.approx(LEAGUE_EFG)
    assert filled.home.ppp == pytest.approx(LEAGUE_PPP)
    assert filled.home.ortg == pytest.approx(LEAGUE_ORTG)

    observed = prepare_game(
        _matchup(home=TeamSide(season_games=15, efg=0.60), away=TeamSide(season_games=0))
    )
    expected_efg = 0.5 * ((15 * 0.60 + 15 * LEAGUE_EFG) / 30 + LEAGUE_EFG)
    assert observed.home.efg == pytest.approx(expected_efg)
    raw_ppp = structural_ppp(expected_efg, 0.128, 0.25, 0.25, 0.780, 0.39, 0.365)
    anchored = (15 * raw_ppp + RATING_PRIOR_GAMES * LEAGUE_PPP) / (15 + RATING_PRIOR_GAMES)
    assert observed.home.ppp == pytest.approx(anchored)
    assert observed.home.ortg == pytest.approx(100.0 * observed.home.ppp)
    assert observed.away.ortg == pytest.approx(LEAGUE_ORTG)

    one_side = prepare_game(_matchup(home=TeamSide(pace_var_15=16.0)))
    assert one_side.pace_sigma == pytest.approx(4.0)
    both = prepare_game(
        _matchup(home=TeamSide(pace_var_15=4.0), away=TeamSide(pace_var_15=16.0))
    )
    assert both.pace_sigma == pytest.approx(4.0)
    floor = prepare_game(
        _matchup(home=TeamSide(pace_var_15=1.0), away=TeamSide(pace_var_15=1.0))
    )
    assert floor.pace_sigma == pytest.approx(4.0)
    high = prepare_game(_matchup(pace=PaceBlock(expected_pace=130.0)))
    low = prepare_game(_matchup(pace=PaceBlock(expected_pace=70.0)))
    assert high.pace_mu == pytest.approx(112.0)
    assert low.pace_mu == pytest.approx(88.0)
    slow = prepare_game(
        _matchup(
            home=TeamSide(pace_shrunk=97.0),
            away=TeamSide(pace_shrunk=98.0),
            pace=PaceBlock(expected_pace=97.5),
        )
    )
    assert slow.pace_mu == pytest.approx(98.75)
    from_sides = prepare_game(
        _matchup(home=TeamSide(pace_shrunk=96.0), away=TeamSide(pace_shrunk=98.0))
    )
    assert from_sides.pace_mu == pytest.approx(98.5)
    held = prepare_game(_matchup(pace=PaceBlock(expected_pace=101.0)))
    assert held.pace_mu == pytest.approx(101.0)
    # A 94-pace estimate is lifted to 97. At 1.175 PPP that is about 114 a side.
    assert 97.0 * LEAGUE_PPP == pytest.approx(114.0, abs=0.2)
    typical = prepare_game(_matchup(pace=PaceBlock(expected_pace=94.0)))
    assert typical.pace_mu == pytest.approx(97.0)
    assert typical.home.ppp == pytest.approx(LEAGUE_PPP)
    projected = typical.pace_mu * (typical.home.ppp + typical.away.ppp)
    assert projected == pytest.approx(228.0, abs=1.0)
    assert 227.0 <= projected <= 230.0


def test_broken_possession_feed_uses_league_pace_and_scoring() -> None:
    """A zero-duration feed reports pace in the thousands and a ~90 ORTG.

    Threes, free-throw makes, and offensive rebounds are missing from that
    feed. The simulator puts the league identity back before it draws a total.
    """
    broken = TeamSide(
        season_games=40,
        pace_var_15=1_000_000.0,
        efg=0.545,
        efg_allowed=0.545,
        tov_pct=0.128,
        tov_forced=0.128,
        oreb_pct=0.05,
        dreb_pct=0.95,
        ftr=0.25,
        ftr_allowed=0.25,
        ft_pct=0.20,
        three_par=0.05,
        three_par_allowed=0.05,
    )
    params = prepare_game(
        _matchup(home=broken, away=broken, pace=PaceBlock(expected_pace=2000.0))
    )
    assert params.pace_mu == pytest.approx(100.0)
    assert params.pace_sigma == pytest.approx(4.5)
    assert params.home.ft_pct == pytest.approx(0.780)
    assert params.away.oreb_pct == pytest.approx(0.25)
    assert params.home.three_par == pytest.approx(0.39)
    assert params.home.ortg == pytest.approx(112.6, abs=1.5)
    assert params.away.ortg == pytest.approx(params.home.ortg)

    draws = summarize(run_game(params, n_sims=2_000, seed=0))
    assert draws.total.mean == pytest.approx(226.0, abs=12.0)
    assert draws.home_total.mean == pytest.approx(114.0, abs=8.0)
    assert draws.away_total.mean == pytest.approx(112.0, abs=8.0)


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
    assert context.home.ortg == pytest.approx(LEAGUE_ORTG + 4.225)
    assert context.away.ortg == pytest.approx(LEAGUE_ORTG - 4.225)
    assert context.pace_mu == pytest.approx(101.5)
    assert context.crew_foul_rate == pytest.approx(0.25)
    assert context.crew_ftr_multiplier == pytest.approx(1.2)

    null_flags = prepare_game(
        _matchup(context=ContextBlock(hca_pts_per_100=2.0, is_altitude=None, home_b2b=None))
    )
    assert null_flags.edge_per_100 == pytest.approx(2.0)
    assert null_flags.home.ortg == pytest.approx(LEAGUE_ORTG + 1.0)
    assert null_flags.away.ortg == pytest.approx(LEAGUE_ORTG - 1.0)

    injured = prepare_game(
        _matchup(home=TeamSide(usage_lost=0.25, ts_delta=-0.02, pm100_removed=8.0))
    )
    assert injured.home.ortg == pytest.approx(LEAGUE_ORTG - 4.8)
    assert injured.away.ortg == pytest.approx(LEAGUE_ORTG + 1.0)

    both = prepare_game(
        _matchup(
            home=TeamSide(usage_lost=0.25, ts_delta=-0.02, pm100_removed=8.0),
            context=ContextBlock(hca_pts_per_100=3.0, crew_home_bias=0.5),
        )
    )
    assert both.edge_per_100 == pytest.approx(3.5)
    assert both.home.ortg == pytest.approx(LEAGUE_ORTG + 1.75 - 4.8)
    assert both.away.ortg == pytest.approx(LEAGUE_ORTG - 1.75 + 1.0)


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
    weight_a = math.exp(usage_a / USAGE_REDIST_TEMPERATURE)
    weight_b = math.exp(usage_b / USAGE_REDIST_TEMPERATURE)
    expected = {
        1: usage_a + lost * weight_a / (weight_a + weight_b),
        2: usage_b + lost * weight_b / (weight_a + weight_b),
    }
    got = {int(row["player_id"]): float(row["usage"]) for row in uneven.iter_rows(named=True)}
    factors = {int(row["player_id"]): float(row["ts_factor"]) for row in uneven.iter_rows(named=True)}
    assert got.keys() == {1, 2}
    assert got[1] == pytest.approx(expected[1])
    assert got[2] == pytest.approx(expected[2])
    assert factors[1] < factors[2] < 1.0


def test_usage_cap_spreads_vacated_possessions_past_the_star() -> None:
    volumes = {1: 50.0, 2: 4.0, 3: 4.0, 4: 4.0, 5: 4.0, 6: 4.0, 7: 25.0, 8: 25.0, 9: 25.0, 10: 25.0}
    rows = [
        _box(player_id, 40 - player_id, PRIOR, fga=volume)
        for player_id, volume in volumes.items()
    ]
    rotation = build_player_priors(
        pl.DataFrame(rows),
        season=SEASON,
        target_date=TIP,
        team_ids=(HOME, AWAY),
        injuries=pl.DataFrame(
            [
                {"team_id": HOME, "player_id": player_id, "game_date": TIP, "status": "Out"}
                for player_id in (7, 8, 9, 10)
            ]
        ),
    )
    shares = {int(row["player_id"]): float(row["usage"]) for row in rotation.iter_rows(named=True)}
    assert set(shares) == {1, 2, 3, 4, 5, 6}
    assert max(shares.values()) <= USAGE_CAP + 1e-9
    assert shares[1] == pytest.approx(USAGE_CAP)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert min(shares[player_id] for player_id in range(2, 7)) > 4.0 / sum(volumes.values())
    star = rotation.filter(pl.col("player_id") == 1).row(0, named=True)
    assert float(star["ts_factor"]) < 1.0


def test_player_rates_blend_current_form_with_prior_seasons() -> None:
    rows = []
    for index in range(4):
        rows.append(_box(1, 20, date(2024, 11, index + 1), fga=20, points=40))
    for index in range(40):
        rows.append(
            _box(
                1,
                20,
                date(2024, 3, 1),
                fga=10,
                points=10,
                season="2023-24",
                game_id=f"old-{index}",
            )
        )
    rotation = build_player_priors(
        pl.DataFrame(rows),
        season=SEASON,
        target_date=TIP,
        team_ids=(HOME, AWAY),
    )
    blended = (4 * 2.0 + FORM_PRIOR_GAMES * 0.5) / (4 + FORM_PRIOR_GAMES)
    sample_minutes = 4 * 20 + 40 * 20
    shrunk = (
        sample_minutes * blended + PTS_PER_MIN_PRIOR_MINUTES * PTS_PER_MIN_PRIOR
    ) / (sample_minutes + PTS_PER_MIN_PRIOR_MINUTES)
    assert rotation.filter(pl.col("player_id") == 1)["pts_per_min"].item() == pytest.approx(shrunk)


def test_team_efg_blends_current_form_toward_history() -> None:
    current = [_shot("2024-25", f"c{index}", fgm=12, fg3m=4, fga=20) for index in range(15)]
    history = [_shot("2023-24", f"h{index}", fgm=8, fg3m=2, fga=20) for index in range(40)]
    matchup = _matchup(home=TeamSide(season_games=15, efg=0.70))
    blended = blend_team_form(matchup, pl.DataFrame([*current, *history]))
    current_efg = (12 + 0.5 * 4) / 20
    history_efg = (8 + 0.5 * 2) / 20
    target = (15 * current_efg + FORM_PRIOR_GAMES * history_efg) / (15 + FORM_PRIOR_GAMES)
    assert blended.home.efg == pytest.approx(min(max(0.70 * target / current_efg, 0.42), 0.68))
    assert blended.home.efg < 0.70


def test_short_sample_hats_shrink_toward_the_league_mean() -> None:
    rated = prepare_game(
        _matchup(
            home=TeamSide(
                season_games=12,
                efg=0.50,
                efg_hat_pg=0.62,
                efg_hat_sg=0.62,
                efg_hat_wing=0.62,
                efg_hat_big=0.62,
            )
        )
    )
    offense = (12 * 0.50 + 15 * LEAGUE_EFG) / (12 + 15)
    shrunk = 0.5 * (offense + LEAGUE_EFG)
    expected = (12 * 0.62 + RATING_PRIOR_GAMES * shrunk) / (12 + RATING_PRIOR_GAMES)
    assert rated.home.efg == pytest.approx(expected)
    assert LEAGUE_EFG < rated.home.efg < 0.62
    assert rated.home.ppp == pytest.approx(LEAGUE_PPP, abs=0.04)


def test_home_court_prior_fills_a_missing_sample_and_stays_in_band() -> None:
    assert home_court_points() == pytest.approx(2.0)
    filled = ensure_home_court(_matchup())
    assert filled.context.hca_pts_per_100 == pytest.approx(2.0)
    params = prepare_game(filled)
    assert params.edge_per_100 == pytest.approx(2.0)
    assert params.home.ortg == pytest.approx(LEAGUE_ORTG + 1.0)
    assert params.away.ortg == pytest.approx(LEAGUE_ORTG - 1.0)

    low = ensure_home_court(_matchup(context=ContextBlock(hca_pts_per_100=0.4)))
    high = ensure_home_court(_matchup(context=ContextBlock(hca_pts_per_100=9.0)))
    kept = ensure_home_court(_matchup(context=ContextBlock(hca_pts_per_100=2.2)))
    assert low.context.hca_pts_per_100 == pytest.approx(1.5)
    assert high.context.hca_pts_per_100 == pytest.approx(2.5)
    assert kept.context.hca_pts_per_100 == pytest.approx(2.2)


def test_cup_game_drops_the_total_by_about_eight_points() -> None:
    base = prepare_game(_matchup(pace=PaceBlock(expected_pace=100.0)))
    cup = prepare_game(
        _matchup(
            pace=PaceBlock(expected_pace=100.0),
            context=ContextBlock(is_cup_game=True),
        )
    )
    assert cup.game_id == base.game_id
    assert cup.home.ortg == pytest.approx(base.home.ortg - 3.8)
    assert cup.away.ortg == pytest.approx(base.away.ortg - 3.8)
    assert cup.pace_mu == pytest.approx(base.pace_mu - 1.2)
    base_total = base.pace_mu * (base.home.ortg + base.away.ortg) / 100.0
    cup_total = cup.pace_mu * (cup.home.ortg + cup.away.ortg) / 100.0
    efficiency_drop = base.pace_mu * (3.8 + 3.8) / 100.0
    assert efficiency_drop == pytest.approx(7.6)
    assert 7.5 <= base_total - cup_total <= 11.0
    assert _matchup(context=ContextBlock(is_cup_game=True)).game_type == "cup"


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

    assert baseline.ppp == pytest.approx(PPP_BASELINE_MIN)
    assert PPP_BASELINE_MIN == pytest.approx(1.165)
    assert PPP_BASELINE_MAX == pytest.approx(1.185)
    rich = possessions.with_columns(pl.Series("points_scored", [8, 8]))
    high = baseline_from_frames(pl.DataFrame(), rich, boxes, TIP)
    assert high.ppp == pytest.approx(PPP_BASELINE_MAX)
    assert baseline.efg == pytest.approx(0.75)
    assert baseline.tov_pct == pytest.approx(0.0)
    assert baseline.oreb_pct == pytest.approx(1.0)
    assert baseline.ftr == pytest.approx(1.0)
    assert baseline.ft_pct == pytest.approx(0.5)
    assert baseline.three_par == pytest.approx(0.5)
    assert baseline.fg3_pct == pytest.approx(1.0)
    assert baseline.foul_rate == pytest.approx(2.0)
    assert baseline.pace == pytest.approx(100.0)


def test_creator_scratch_cuts_team_points_more_than_a_bench_out() -> None:
    healthy_rows = _creator_rotation()
    star_rows = _creator_rotation()
    bench_rows = _creator_rotation()
    healthy = _rotation(healthy_rows, out=None)
    star = _rotation(star_rows, out=1)
    bench = _rotation(bench_rows, out=2)
    matchup = _matchup(pace=PaceBlock(expected_pace=100.0))
    base = prepare_game(matchup, healthy)
    without_star = prepare_game(matchup, star)
    without_bench = prepare_game(matchup, bench)

    star_ortg = base.home.ortg - without_star.home.ortg
    bench_ortg = base.home.ortg - without_bench.home.ortg
    assert 1.5 <= star_ortg <= CREATOR_SCRATCH_ORTG_MAX + 1e-9
    assert bench_ortg < 0.25
    assert star_ortg > bench_ortg + 1.2
    assert without_star.away.ortg == pytest.approx(base.away.ortg)
    assert without_bench.away.ortg == pytest.approx(base.away.ortg)

    base_home, base_total, base_margin = _projected(base)
    star_home, star_total, star_margin = _projected(without_star)
    bench_home, bench_total, bench_margin = _projected(without_bench)
    assert base_home - star_home > base_home - bench_home + 1.2
    assert base_total - star_total > base_total - bench_total + 1.2
    assert base_margin - star_margin > base_margin - bench_margin + 1.2

    base_draws = summarize(run_game(base, n_sims=2_000, seed=3))
    star_draws = summarize(run_game(without_star, n_sims=2_000, seed=3))
    bench_draws = summarize(run_game(without_bench, n_sims=2_000, seed=3))
    star_total_drop = base_draws.total.mean - star_draws.total.mean
    bench_total_drop = base_draws.total.mean - bench_draws.total.mean
    star_margin_drop = base_draws.margin.mean - star_draws.margin.mean
    bench_margin_drop = base_draws.margin.mean - bench_draws.margin.mean
    assert star_total_drop > bench_total_drop + 1.0
    assert star_margin_drop > bench_margin_drop + 1.0


def test_long_term_absence_does_not_take_the_full_creator_penalty() -> None:
    """A creator missing from most of the sample is already out of the team rating."""
    matchup = _matchup(pace=PaceBlock(expected_pace=100.0))
    played = prepare_game(matchup, _rotation(_sample_rotation(star_games=20), out=None))
    recent = prepare_game(matchup, _rotation(_sample_rotation(star_games=20), out=1))
    long_term = prepare_game(matchup, _rotation(_sample_rotation(star_games=2), out=1))
    full_drop = played.home.ortg - recent.home.ortg
    damped = played.home.ortg - long_term.home.ortg
    assert full_drop >= 1.5
    assert damped < 0.5
    assert full_drop > damped + 1.0


def _creator_rotation() -> list[dict[str, object]]:
    rows = [
        _box(1, 36, PRIOR, fga=40, assists=12, points=28),
        _box(2, 14, PRIOR, fga=3, assists=1, points=4),
    ]
    rows.extend(
        _box(player_id, 24, PRIOR, fga=8, assists=2, points=10) for player_id in range(3, 9)
    )
    return rows


def _sample_rotation(*, star_games: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for game in range(star_games):
        rows.append(
            _box(1, 36, PRIOR, fga=120, assists=10, points=30, game_id=f"star-{game}")
        )
    for player_id in range(2, 8):
        for game in range(20):
            rows.append(
                _box(
                    player_id,
                    28,
                    PRIOR,
                    fga=6,
                    assists=2,
                    points=8,
                    game_id=f"role-{player_id}-{game}",
                )
            )
    return rows


def _rotation(rows: list[dict[str, object]], *, out: int | None) -> pl.DataFrame:
    injuries = None
    if out is not None:
        injuries = pl.DataFrame(
            [{"team_id": HOME, "player_id": out, "game_date": TIP, "status": "Out"}]
        )
    return build_player_priors(
        pl.DataFrame(rows),
        season=SEASON,
        target_date=TIP,
        team_ids=(HOME, AWAY),
        injuries=injuries,
    )


def _projected(params: GameParameters) -> tuple[float, float, float]:
    home = params.pace_mu * params.home.ortg / 100.0
    away = params.pace_mu * params.away.ortg / 100.0
    return home, home + away, home - away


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
    points: float = 10,
    assists: float = 3,
    season: str = SEASON,
    season_type: str = "Regular Season",
    game_id: str = "0022400100",
) -> dict[str, object]:
    return {
        "season": season,
        "season_type": season_type,
        "game_date": on,
        "game_id": game_id,
        "team_id": team_id,
        "player_id": player_id,
        "player_name": f"p{player_id}",
        "minutes": minutes,
        "points": points,
        "rebounds": 5,
        "assists": assists,
        "fg3m": 1,
        "fouls": 2,
        "fga": fga,
        "fta": 0.0,
        "turnovers": 0.0,
        "start_position": "PG" if player_id <= 5 else "",
    }


def _shot(season: str, game_id: str, *, fgm: float, fg3m: float, fga: float) -> dict[str, object]:
    return {
        "season": season,
        "team_id": HOME,
        "game_id": game_id,
        "minutes": 30.0,
        "fga": fga,
        "fgm": fgm,
        "fg3m": fg3m,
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
