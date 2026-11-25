"""Sharp-book weights, market aliases, and de-vig solver tolerances."""

from __future__ import annotations

# Keep a row when EV is strictly above this stake-fraction.
EV_THRESHOLD = 0.0
DEVIG_METHOD = "multiplicative"
AGGREGATION = "weighted"

# Cross-book weights for the sharp consensus. Names are Odds API book keys.
SHARP_WEIGHTS = {
    "pinnacle": 0.45,
    "circa": 0.25,
    "bookmaker": 0.20,
    "betcris": 0.10,
}

# Retail books a bettor can place. Sharp offshore books stay in the consensus.
ONTARIO_BOOKS = (
    "fanduel",
    "draftkings",
    "betmgm",
    "bet365",
    "pointsbetus",
    "thescorebet",
    "caesars",
    "northstarbets",
)

# brentq / newton tolerance for the power and Shin roots.
SOLVER_XTOL = 1e-14
SOLVER_MAXITER = 100

# Spread points and the two sides of a total agree within this absolute gap.
LINE_ATOL = 1e-6

ODDS_API_BASE_URL = "https://api.the-odds-api.com/v4"
ODDS_API_SPORT = "basketball_nba"
ODDS_API_REGIONS = "us"
ODDS_API_TIMEOUT = 30.0
ODDS_API_KEY_ENV = "ODDS_API_KEY"

FEATURED_MARKETS = ("h2h", "spreads", "totals")
EVENT_MARKETS = (
    "team_totals",
    "player_points",
    "player_rebounds",
    "player_assists",
    "player_threes",
    "player_points_rebounds_assists",
)

# Alternate ladders share the full-game contract. Period keys are absent and dropped.
MARKET_ALIASES = {
    "h2h": "h2h",
    "spreads": "spreads",
    "alternate_spreads": "spreads",
    "totals": "totals",
    "alternate_totals": "totals",
    "team_totals": "team_totals",
    "alternate_team_totals": "team_totals",
    "player_points": "player_points",
    "player_points_alternate": "player_points",
    "player_rebounds": "player_rebounds",
    "player_rebounds_alternate": "player_rebounds",
    "player_assists": "player_assists",
    "player_assists_alternate": "player_assists",
    "player_threes": "player_threes",
    "player_threes_alternate": "player_threes",
    "player_points_rebounds_assists": "player_points_rebounds_assists",
    "player_points_rebounds_assists_alternate": "player_points_rebounds_assists",
}

STAT_BY_MARKET = {
    "player_points": "points",
    "player_rebounds": "rebounds",
    "player_assists": "assists",
    "player_threes": "fg3m",
    "player_points_rebounds_assists": "pra",
}
