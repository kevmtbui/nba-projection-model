"""Sharp-book weights, market aliases, and de-vig solver tolerances."""

from __future__ import annotations

# Minimum stake-fraction EV and probability edge. Game totals are exempt and
# keep any positive EV: their settled low-edge bets were profitable.
MIN_EV = 0.025
MIN_EDGE = 0.025
FLOOR_EXEMPT_MARKETS = ("totals",)
# Away moneylines were the leak in the settled h2h ledger: mid-dogs and
# longshots were systematically over-projected, so they carry a stricter edge
# floor and a price ceiling. Both away thresholds must clear.
AWAY_H2H_MIN_EDGE = 0.045
AWAY_H2H_MAX_DECIMAL_ODDS = 3.25
# A quote at or inside this many minutes of tip is treated as in-play.
# Pre-game projections must not price a live board.
PRETIP_BUFFER_MINUTES = 2
# Base weight on the sharp fair log-odds. The model keeps the rest (0.30)
# until |logit(p_model) - logit(p_fair)| is large, which damps the model
# further. 0 leaves the raw simulation probability in place. A +290
# underdog (p_fair ≈ 0.256) the sim prices at 0.468 lands near 0.29.
MARKET_BLEND = 0.70
# Logit-gap scale for that extra damping. Larger gaps shrink harder.
LOGIT_DAMP_SPAN = 1.35
DEVIG_METHOD = "multiplicative"
AGGREGATION = "weighted"

# Cross-book weights for the sharp consensus. Names are Odds API book keys
# on a ``us,eu`` snapshot. Retail books are the fallback when none of these quote.
SHARP_WEIGHTS = {
    "pinnacle": 0.55,
    "lowvig": 0.25,
    "betonlineag": 0.20,
}

# Retail books a bettor can place. Sharp offshore books stay in the consensus.
ONTARIO_BOOKS = (
    "fanduel",
    "draftkings",
    "betmgm",
    "betrivers",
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
# ``eu`` is what puts Pinnacle on the snapshot next to the US books.
ODDS_API_REGIONS = "us,eu"
ODDS_API_TIMEOUT = 30.0
ODDS_API_KEY_ENV = "ODDS_API_KEY"
ODDS_API_BACKUP_KEY_ENV = "ODDS_API_KEY_BACKUP"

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
