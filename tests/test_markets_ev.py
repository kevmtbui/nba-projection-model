"""Win, push, and loss from a simulation, and Ontario-only edge rows."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from src.markets.config import MARKET_BLEND, ONTARIO_BOOKS
from src.markets.devig import consensus, devig
from src.markets.ev import blend_toward_market, expected_value, filter_edges, outcome_probabilities
from src.markets.odds import american_to_decimal, implied_from_american, normalize, parse_snapshot
from src.markets.schema import BookOutcome, MarketKey, MarketPair, ProbabilitySource, Side
from src.simulation.engine import GameDraws
from src.simulation.players import PlayerDraws
from src.simulation.schema import (
    GameSimulation,
    MarginDistribution,
    PlayerStatDistribution,
    QuantileSet,
    StatSummary,
    TeamTotalDistribution,
    TotalDistribution,
)
from src.simulation.scoring import ScoringDraws

_GRID = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def _quantiles(values: list[float]) -> QuantileSet:
    return QuantileSet(q=_GRID, value=values)


def _stat(mean: float, values: list[float]) -> StatSummary:
    return StatSummary(mean=mean, quantiles=_quantiles(values))


def _flat_stat() -> StatSummary:
    return _stat(1.0, [0, 0, 1, 1, 2, 2, 3])


def _margin(points: list[int], pmf: list[float]) -> MarginDistribution:
    home = sum(mass for point, mass in zip(points, pmf) if point > 0)
    away = sum(mass for point, mass in zip(points, pmf) if point < 0)
    tie = sum(mass for point, mass in zip(points, pmf) if point == 0)
    median = float(points[len(points) // 2])
    return MarginDistribution(
        mean=sum(point * mass for point, mass in zip(points, pmf)),
        quantiles=_quantiles([points[0], points[0], points[0], median, points[-1], points[-1], points[-1]]),
        median_home_margin=median,
        fair_home_spread=-median,
        home_win_prob=home,
        away_win_prob=away,
        tie_prob=tie,
        margin_points=points,
        margin_pmf=pmf,
    )


def _total(points: list[int], over_prob: list[float]) -> TotalDistribution:
    middle = float(points[len(points) // 2])
    return TotalDistribution(
        mean=middle,
        quantiles=_quantiles([points[0], points[0], points[0], middle, points[-1], points[-1], points[-1]]),
        total_points=points,
        over_prob=over_prob,
    )


def _team(side: Literal["home", "away"], points: list[int], pmf: list[float]) -> TeamTotalDistribution:
    middle = float(points[len(points) // 2])
    return TeamTotalDistribution(
        side=side,
        mean=sum(point * mass for point, mass in zip(points, pmf)),
        quantiles=_quantiles([points[0], points[0], points[0], middle, points[-1], points[-1], points[-1]]),
        points=points,
        pmf=pmf,
    )


def _player_row(values: list[float], *, fg3m: list[float] | None = None) -> PlayerStatDistribution:
    threes = fg3m if fg3m is not None else [0, 0, 1, 1, 2, 2, 3]
    return PlayerStatDistribution(
        player_id=7,
        team_id=1,
        player_name="Jayson Tatum",
        points=_stat(float(values[3]), values),
        rebounds=_flat_stat(),
        assists=_flat_stat(),
        fg3m=_stat(float(threes[3]), threes),
        pra=_flat_stat(),
        minutes=_stat(32.0, [20, 24, 28, 32, 36, 38, 40]),
    )


def _game(
    *,
    game_id: str = "15",
    margin: MarginDistribution | None = None,
    total: TotalDistribution | None = None,
    home_total: TeamTotalDistribution | None = None,
    away_total: TeamTotalDistribution | None = None,
    players: list[PlayerStatDistribution] | None = None,
    home_win: float = 0.55,
    away_win: float = 0.45,
) -> GameSimulation:
    return GameSimulation(
        game_id=game_id,
        n_sims=100,
        seed=0,
        margin=margin if margin is not None else _margin([-1, 1], [away_win, home_win]),
        total=total if total is not None else _total([200, 201], [1.0, 0.5]),
        home_total=home_total if home_total is not None else _team("home", [100, 101], [0.4, 0.6]),
        away_total=away_total if away_total is not None else _team("away", [99, 100], [0.5, 0.5]),
        players=players or [],
    )


def _offer(
    market: MarketKey,
    side: Side,
    name: str,
    american: int,
    *,
    book: str = "pinnacle",
    line: float | None = None,
    description: str | None = None,
) -> BookOutcome:
    return BookOutcome(
        book=book,
        event_id="evt",
        market=market,
        side=side,
        name=name,
        description=description,
        line=line,
        american=american,
        decimal=american_to_decimal(american),
        p_raw=implied_from_american(american),
    )


def _pair(
    market: MarketKey,
    left: BookOutcome,
    right: BookOutcome,
    *,
    subject: str | None = None,
    home: str = "Home",
    away: str = "Away",
) -> MarketPair:
    return MarketPair(
        book=left.book,
        event_id="evt",
        game_id="15",
        market=market,
        line=None if market is MarketKey.h2h else left.line,
        subject=subject,
        home_team=home,
        away_team=away,
        outcomes=[left, right],
        overround=left.p_raw + right.p_raw - 1.0,
    )


def _h2h(home_price: int, away_price: int, *, book: str = "pinnacle") -> MarketPair:
    return _pair(
        MarketKey.h2h,
        _offer(MarketKey.h2h, Side.home, "Home", home_price, book=book),
        _offer(MarketKey.h2h, Side.away, "Away", away_price, book=book),
    )


def _draws(points: list[int], fg3m: list[int]) -> GameDraws:
    sample = np.asarray(points, dtype=np.int64)
    threes = np.asarray(fg3m, dtype=np.int64)
    count = int(sample.size)
    zeros = np.zeros(count, dtype=np.float64)
    column = sample.reshape(count, 1)
    return GameDraws(
        game_id="15",
        n_sims=count,
        seed=0,
        player_names=("Jayson Tatum",),
        scoring=ScoringDraws(
            pace=zeros,
            ppp_home=zeros,
            ppp_away=zeros,
            quarter_poss=np.zeros((count, 4)),
            home_extra=zeros,
            home_quarter_pts=np.zeros((count, 4)),
            away_quarter_pts=np.zeros((count, 4)),
            home_pts=np.zeros(count, dtype=np.int64),
            away_pts=np.zeros(count, dtype=np.int64),
            home_poss=zeros,
            away_poss=zeros,
            ot_periods=np.zeros(count, dtype=np.int64),
        ),
        players=PlayerDraws(
            player_id=np.array([7], dtype=np.int64),
            team_id=np.array([1], dtype=np.int64),
            minutes=np.zeros((count, 1)),
            points=column,
            rebounds=np.zeros((count, 1), dtype=np.int64),
            assists=np.zeros((count, 1), dtype=np.int64),
            fg3m=threes.reshape(count, 1),
            fouls=np.zeros((count, 1), dtype=np.int64),
            pra=column.copy(),
        ),
    )


def test_moneyline_push_is_zero_and_tie_loses() -> None:
    simulation = _game(margin=_margin([-1, 0, 1], [0.40, 0.10, 0.50]))
    pair = _h2h(-110, -110)
    home = outcome_probabilities(simulation, pair, pair.outcomes[0])
    away = outcome_probabilities(simulation, pair, pair.outcomes[1])
    assert home is not None and away is not None
    assert home.p_push == 0.0
    assert home.p_win == pytest.approx(0.50)
    assert home.p_loss == pytest.approx(0.50)
    assert away.p_push == 0.0
    assert away.p_win == pytest.approx(0.40)
    assert away.p_loss == pytest.approx(0.60)
    assert home.source is ProbabilitySource.pmf


def test_spread_cover_and_push() -> None:
    simulation = _game(margin=_margin([-1, 0, 1, 2, 3], [0.1, 0.1, 0.2, 0.2, 0.4]))
    half = _pair(
        MarketKey.spreads,
        _offer(MarketKey.spreads, Side.home, "Home", -110, line=-1.5),
        _offer(MarketKey.spreads, Side.away, "Away", -110, line=1.5),
    )
    whole = _pair(
        MarketKey.spreads,
        _offer(MarketKey.spreads, Side.home, "Home", -110, line=-1.0),
        _offer(MarketKey.spreads, Side.away, "Away", -110, line=1.0),
    )
    home_half = outcome_probabilities(simulation, half, half.outcomes[0])
    away_half = outcome_probabilities(simulation, half, half.outcomes[1])
    home_whole = outcome_probabilities(simulation, whole, whole.outcomes[0])
    away_whole = outcome_probabilities(simulation, whole, whole.outcomes[1])
    assert home_half is not None and away_half is not None
    assert home_whole is not None and away_whole is not None
    assert (home_half.p_win, home_half.p_push, home_half.p_loss) == pytest.approx((0.6, 0.0, 0.4))
    assert (away_half.p_win, away_half.p_push, away_half.p_loss) == pytest.approx((0.4, 0.0, 0.6))
    assert (home_whole.p_win, home_whole.p_push, home_whole.p_loss) == pytest.approx((0.6, 0.2, 0.2))
    assert (away_whole.p_win, away_whole.p_push, away_whole.p_loss) == pytest.approx((0.2, 0.2, 0.6))

    long_dog = _offer(MarketKey.spreads, Side.home, "Home", -110, line=20.0)
    long_favorite = _offer(MarketKey.spreads, Side.home, "Home", -110, line=-20.0)
    dog = outcome_probabilities(simulation, half, long_dog)
    favorite = outcome_probabilities(simulation, half, long_favorite)
    assert dog is not None and dog.p_win == pytest.approx(1.0)
    assert favorite is not None and favorite.p_win == pytest.approx(0.0)
    assert favorite.p_loss == pytest.approx(1.0)


def test_total_integer_push_and_half_point() -> None:
    simulation = _game(total=_total([220, 221, 222], [1.0, 0.7, 0.4]))
    whole = _pair(
        MarketKey.totals,
        _offer(MarketKey.totals, Side.over, "Over", -110, line=221.0),
        _offer(MarketKey.totals, Side.under, "Under", -110, line=221.0),
    )
    half = _pair(
        MarketKey.totals,
        _offer(MarketKey.totals, Side.over, "Over", -110, line=220.5),
        _offer(MarketKey.totals, Side.under, "Under", -110, line=220.5),
    )
    over = outcome_probabilities(simulation, whole, whole.outcomes[0])
    under = outcome_probabilities(simulation, whole, whole.outcomes[1])
    half_over = outcome_probabilities(simulation, half, half.outcomes[0])
    half_under = outcome_probabilities(simulation, half, half.outcomes[1])
    assert over is not None and under is not None
    assert half_over is not None and half_under is not None
    assert over.source is ProbabilitySource.over_curve
    assert (over.p_win, over.p_push, over.p_loss) == pytest.approx((0.4, 0.3, 0.3))
    assert (under.p_win, under.p_push, under.p_loss) == pytest.approx((0.3, 0.3, 0.4))
    assert (half_over.p_win, half_over.p_push, half_over.p_loss) == pytest.approx((0.7, 0.0, 0.3))
    assert (half_under.p_win, half_under.p_push, half_under.p_loss) == pytest.approx((0.3, 0.0, 0.7))


def test_team_total_tail() -> None:
    simulation = _game(home_total=_team("home", [100, 101, 102], [0.2, 0.5, 0.3]))
    whole = _pair(
        MarketKey.team_totals,
        _offer(MarketKey.team_totals, Side.over, "Over", -110, line=101.0, description="Home"),
        _offer(MarketKey.team_totals, Side.under, "Under", -110, line=101.0, description="Home"),
        subject="Home",
    )
    half = _pair(
        MarketKey.team_totals,
        _offer(MarketKey.team_totals, Side.over, "Over", -110, line=100.5, description="Home"),
        _offer(MarketKey.team_totals, Side.under, "Under", -110, line=100.5, description="Home"),
        subject="Home",
    )
    over = outcome_probabilities(simulation, whole, whole.outcomes[0])
    under = outcome_probabilities(simulation, whole, whole.outcomes[1])
    half_over = outcome_probabilities(simulation, half, half.outcomes[0])
    assert over is not None and under is not None and half_over is not None
    assert over.source is ProbabilitySource.pmf
    assert (over.p_win, over.p_push, over.p_loss) == pytest.approx((0.3, 0.5, 0.2))
    assert (under.p_win, under.p_push, under.p_loss) == pytest.approx((0.2, 0.5, 0.3))
    assert (half_over.p_win, half_over.p_push, half_over.p_loss) == pytest.approx((0.8, 0.0, 0.2))


def test_player_props_use_draws_or_quantile_grid() -> None:
    values = [5, 8, 12, 18, 24, 30, 34]
    simulation = _game(players=[_player_row(values)])
    half = _pair(
        MarketKey.player_points,
        _offer(MarketKey.player_points, Side.over, "Over", -110, line=20.5, description="Jayson Tatum"),
        _offer(MarketKey.player_points, Side.under, "Under", -110, line=20.5, description="Jayson Tatum"),
        subject="Jayson Tatum",
    )
    cdf = 0.50 + 0.25 * (20 - 18) / (24 - 18)
    over = outcome_probabilities(simulation, half, half.outcomes[0])
    under = outcome_probabilities(simulation, half, half.outcomes[1])
    assert over is not None and under is not None
    assert over.source is ProbabilitySource.quantiles
    assert over.extrapolated is False
    assert over.p_push == 0.0
    assert over.p_win == pytest.approx(1.0 - cdf)
    assert under.p_win == pytest.approx(cdf)

    below = _offer(MarketKey.player_points, Side.over, "Over", -110, line=1.5, description="Jayson Tatum")
    above = _offer(MarketKey.player_points, Side.over, "Over", -110, line=40.5, description="Jayson Tatum")
    low = outcome_probabilities(simulation, half, below)
    high = outcome_probabilities(simulation, half, above)
    assert low is not None and low.extrapolated is True and low.p_win == pytest.approx(0.95)
    assert high is not None and high.extrapolated is True and high.p_win == pytest.approx(0.05)

    integer = _pair(
        MarketKey.player_points,
        _offer(MarketKey.player_points, Side.over, "Over", -110, line=18.0, description="Jayson Tatum"),
        _offer(MarketKey.player_points, Side.under, "Under", -110, line=18.0, description="Jayson Tatum"),
        subject="Jayson Tatum",
    )
    assert outcome_probabilities(simulation, integer, integer.outcomes[0]) is None
    assert filter_edges(simulation, [integer]).edges == []

    draws = _draws([3, 3, 3, 2], [0, 1, 2, 3])
    on_draws = _pair(
        MarketKey.player_points,
        _offer(MarketKey.player_points, Side.over, "Over", -110, line=2.0, description="Jayson Tatum"),
        _offer(MarketKey.player_points, Side.under, "Under", -110, line=2.0, description="Jayson Tatum"),
        subject="Jayson Tatum",
    )
    priced = outcome_probabilities(simulation, on_draws, on_draws.outcomes[0], draws=draws)
    assert priced is not None
    assert priced.source is ProbabilitySource.draws
    assert (priced.p_win, priced.p_push, priced.p_loss) == pytest.approx((0.75, 0.25, 0.0))
    board = filter_edges(simulation, [on_draws], draws=draws, market_blend=0.0)
    assert len(board.edges) == 1
    assert board.edges[0].side is Side.over
    assert board.edges[0].source is ProbabilitySource.draws
    assert board.edges[0].p_push == pytest.approx(0.25)
    assert board.edges[0].ev == pytest.approx(0.75 * (21 / 11 - 1.0))

    threes = _pair(
        MarketKey.player_threes,
        _offer(MarketKey.player_threes, Side.over, "Over", -110, line=1.5, description="Jayson Tatum"),
        _offer(MarketKey.player_threes, Side.under, "Under", -110, line=1.5, description="Jayson Tatum"),
        subject="Jayson Tatum",
    )
    made = outcome_probabilities(simulation, threes, threes.outcomes[0], draws=draws)
    assert made is not None
    assert made.p_win == pytest.approx(0.5)
    assert made.p_push == 0.0


def test_market_blend_shrinks_a_large_edge_into_the_pre_tip_band() -> None:
    board = filter_edges(_game(home_win=0.90, away_win=0.10), [_h2h(-110, -110)])
    assert len(board.edges) == 1
    edge = board.edges[0]
    shrunk, _push, _loss = blend_toward_market(0.90, 0.0, 0.10, 0.5, MARKET_BLEND)
    assert edge.p_fair == pytest.approx(0.5)
    assert edge.p_win == pytest.approx(shrunk)
    assert edge.p_win < 0.60
    assert 0.01 <= edge.edge < 0.15
    assert edge.ev < 0.15


def test_logit_shrinkage_keeps_a_long_underdog_under_fifteen_percent() -> None:
    """+290 is decimal 3.90. Fair 0.256 and a raw sim of 0.468 must land near 0.29."""
    p_win, p_push, p_loss = blend_toward_market(0.468, 0.0, 0.532, 0.256, MARKET_BLEND)
    assert p_push == pytest.approx(0.0)
    assert 0.29 <= p_win <= 0.30
    assert 0.035 <= p_win - 0.256 <= 0.045
    assert expected_value(p_win, p_loss, 3.90) < 0.15


def test_even_money_edge_is_five_percent() -> None:
    board = filter_edges(_game(), [_h2h(-110, -110)], market_blend=0.0)
    assert len(board.edges) == 1
    edge = board.edges[0]
    assert edge.book == "pinnacle"
    assert edge.p_fair == pytest.approx(0.5)
    assert edge.p_push == 0.0
    assert edge.p_win == pytest.approx(0.55)
    assert edge.ev == pytest.approx(0.05, abs=1e-12)
    assert edge.edge == pytest.approx(0.05, abs=1e-12)


def test_ontario_books_keep_sharp_prices_out_of_the_card() -> None:
    assert "fanduel" in ONTARIO_BOOKS
    assert "betrivers" in ONTARIO_BOOKS
    assert "pinnacle" not in ONTARIO_BOOKS
    payload = [
        {
            "id": "evt-home-away",
            "home_team": "Home",
            "away_team": "Away",
            "game_id": "15",
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Home", "price": -110},
                                {"name": "Away", "price": -110},
                            ],
                        }
                    ],
                },
                {
                    "key": "lowvig",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Home", "price": -150},
                                {"name": "Away", "price": 130},
                            ],
                        }
                    ],
                },
                {
                    "key": "fanduel",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Home", "price": 100},
                                {"name": "Away", "price": -120},
                            ],
                        }
                    ],
                },
            ],
        }
    ]
    pairs = normalize(parse_snapshot(payload))
    simulation = _game(home_win=0.62, away_win=0.38)
    open_board = filter_edges(simulation, pairs)
    ontario = filter_edges(simulation, pairs, books=ONTARIO_BOOKS)
    fair = consensus([devig([outcome.p_raw for outcome in pair.outcomes], book=pair.book) for pair in pairs])
    assert set(fair.books) == {"pinnacle", "lowvig"}
    assert "pinnacle" in {edge.book for edge in open_board.edges}
    assert {edge.book for edge in ontario.edges} == {"fanduel"}
    home = next(edge for edge in ontario.edges if edge.side is Side.home)
    assert home.p_fair == pytest.approx(fair.p_fair[0])
    own = devig([outcome.p_raw for outcome in pairs[-1].outcomes], book="fanduel")
    assert home.p_fair != pytest.approx(own.p_fair[0])
    assert home.ev > 0.0


def test_retail_books_are_devigged_when_no_sharp_book_quoted() -> None:
    pairs = [
        _h2h(-200, 170, book="draftkings"),
        _h2h(-110, -110, book="fanduel"),
        _h2h(150, -170, book="betrivers"),
    ]
    board = filter_edges(
        _game(home_win=0.70, away_win=0.30),
        pairs,
        books=ONTARIO_BOOKS,
        market_blend=0.0,
    )
    assert board.edges
    priced = [devig([outcome.p_raw for outcome in pair.outcomes], book=pair.book) for pair in pairs]
    mean = consensus(priced, weights={book.book: 1.0 for book in priced})
    median = consensus(priced)
    assert mean.p_fair[0] != pytest.approx(median.p_fair[0])
    assert mean.books == ["draftkings", "fanduel", "betrivers"]
    home = next(edge for edge in board.edges if edge.book == "draftkings" and edge.side is Side.home)
    assert home.p_fair == pytest.approx(mean.p_fair[0])
    assert home.ev > 0.0
