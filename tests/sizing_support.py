"""Shared Edge builders for the sizing tests."""

from __future__ import annotations

from datetime import date

import numpy as np

from src.markets.schema import DevigMethod, Edge, EdgeBook, MarketKey, ProbabilitySource, Side
from src.simulation.engine import GameDraws
from src.simulation.players import PlayerDraws
from src.simulation.scoring import ScoringDraws


def make_edge(
    game_id: str,
    *,
    book: str = "fanduel",
    market: MarketKey = MarketKey.h2h,
    side: Side = Side.home,
    line: float | None = None,
    subject: str | None = None,
    decimal_odds: float = 21 / 11,
    p_win: float = 0.55,
    p_push: float = 0.0,
    p_loss: float | None = None,
    p_fair: float | None = None,
) -> Edge:
    if p_loss is None:
        p_loss = 1.0 - p_win - p_push
    if p_fair is None:
        p_fair = p_win / (1.0 - p_push)
    net_odds = decimal_odds - 1.0
    return Edge(
        game_id=game_id,
        book=book,
        market=market,
        side=side,
        line=line,
        subject=subject,
        decimal_odds=decimal_odds,
        p_raw=1.0 / decimal_odds,
        p_fair=p_fair,
        p_win=p_win,
        p_push=p_push,
        p_loss=p_loss,
        ev=p_win * net_odds - p_loss,
        edge=p_win / (1.0 - p_push) - p_fair,
        method=DevigMethod.multiplicative,
        source=ProbabilitySource.pmf,
    )


def make_book(edges: list[Edge], target_date: date | None = date(2024, 11, 20)) -> EdgeBook:
    return EdgeBook(
        target_date=target_date,
        edges=edges,
        threshold=0.0,
        method=DevigMethod.multiplicative,
    )


def make_draws(
    game_id: str,
    home: list[float] | np.ndarray,
    away: list[float] | np.ndarray,
    names: tuple[str, ...] = (),
    team_ids: list[int] | None = None,
    points: np.ndarray | None = None,
) -> GameDraws:
    home_pts = np.asarray(home, dtype=np.float64)
    away_pts = np.asarray(away, dtype=np.float64)
    n_sims = int(home_pts.shape[0])
    zeros = np.zeros(n_sims, dtype=np.float64)
    quarters = np.zeros((n_sims, 4), dtype=np.float64)
    n_players = len(names)
    columns = np.zeros((n_sims, n_players), dtype=np.float64)
    point_columns = columns if points is None else np.asarray(points, dtype=np.float64)
    ids = np.arange(n_players, dtype=np.int64)
    teams = np.asarray(team_ids if team_ids is not None else [1] * n_players, dtype=np.int64)
    return GameDraws(
        game_id=game_id,
        n_sims=n_sims,
        seed=0,
        player_names=names,
        scoring=ScoringDraws(
            pace=zeros,
            ppp_home=zeros,
            ppp_away=zeros,
            quarter_poss=quarters,
            home_extra=zeros,
            home_quarter_pts=quarters,
            away_quarter_pts=quarters,
            home_pts=home_pts,
            away_pts=away_pts,
            home_poss=zeros,
            away_poss=zeros,
            ot_periods=zeros,
        ),
        players=PlayerDraws(
            player_id=ids,
            team_id=teams,
            minutes=columns,
            points=point_columns,
            rebounds=columns,
            assists=columns,
            fg3m=columns,
            fouls=columns,
            pra=columns,
        ),
    )
