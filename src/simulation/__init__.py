"""Pre-tip parameters, possession scoring, player allocation, and slate simulation."""

from src.simulation.engine import GameDraws, run_game, simulate_matchup, simulate_slate, summarize
from src.simulation.parameters import GameParameters, SideParameters, prepare_game, shrink
from src.simulation.players import PlayerDraws, simulate_players
from src.simulation.scoring import ScoringDraws, simulate_scoring
from src.simulation.priors import (
    LeagueBaseline,
    build_player_priors,
    empty_players,
    fallback_baseline,
    league_baseline,
    load_player_table,
)
from src.simulation.schema import (
    GameSimulation,
    MarginDistribution,
    PlayerStatDistribution,
    QuantileSet,
    SlateSimulation,
    StatSummary,
    TeamTotalDistribution,
    TotalDistribution,
)

__all__ = [
    "GameDraws",
    "GameParameters",
    "GameSimulation",
    "LeagueBaseline",
    "MarginDistribution",
    "PlayerDraws",
    "PlayerStatDistribution",
    "QuantileSet",
    "ScoringDraws",
    "SideParameters",
    "SlateSimulation",
    "StatSummary",
    "TeamTotalDistribution",
    "TotalDistribution",
    "build_player_priors",
    "empty_players",
    "fallback_baseline",
    "league_baseline",
    "load_player_table",
    "prepare_game",
    "run_game",
    "shrink",
    "simulate_matchup",
    "simulate_players",
    "simulate_scoring",
    "simulate_slate",
    "summarize",
]
