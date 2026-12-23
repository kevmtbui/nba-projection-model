"""Fractional Kelly defaults and same-game correlation priors.

Cross-game correlation is zero. Slate games are independent.
"""

from __future__ import annotations

KELLY_FRACTION = 0.25
MAX_BET_PCT = 0.03
MIN_BET_PCT = 0.0
MAX_GAME_PCT = 0.05
# Spread plus moneyline stake on one team in one game, across every run that day.
MAX_SIDE_PCT = 0.02
# Tickets under this many dollars are dropped, so no card shows a $0 stake.
MIN_STAKE_AMOUNT = 1.0
MAX_SLATE_PCT = 0.10
# One price per contract, then the two highest-EV bets on a game.
MAX_BETS_PER_GAME = 2
UNIT = None

# Absolute correlation by unordered market family. Sign is applied separately.
# Player/player is the different-player, unknown-team default.
FAMILY_RHO = {
    ("player", "side"): 0.25,
    ("player", "team_total"): 0.45,
    ("player", "total"): 0.30,
    ("side", "side"): 0.90,
    ("side", "team_total"): 0.55,
    ("side", "total"): 0.05,
    ("team_total", "team_total"): 0.25,
    ("total", "total"): 0.90,
    ("team_total", "total"): 0.60,
    ("player", "player"): 0.25,
}

# Same player is tighter than two teammates. Opposite teams are weaker.
PLAYER_SAME_RHO = 0.70
PLAYER_CROSS_TEAM_RHO = 0.05
