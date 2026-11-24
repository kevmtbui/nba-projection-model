"""Multi-book odds, de-vigging, and EV filtering."""

from src.markets.config import ONTARIO_BOOKS
from src.markets.devig import DevigError, consensus, devig
from src.markets.ev import expected_value, filter_edges, model_edge, outcome_probabilities
from src.markets.odds import (
    OddsClient,
    QuotedPrice,
    american_to_decimal,
    decimal_to_raw,
    implied_from_american,
    load_snapshot,
    normalize,
    parse_snapshot,
    quote_price,
)
from src.markets.schema import (
    BookOutcome,
    ConsensusFair,
    DevigMethod,
    Edge,
    EdgeBook,
    FairBook,
    MarketKey,
    MarketPair,
    OddsFormat,
    OddsSnapshot,
    OutcomeProbability,
    Side,
)

__all__ = [
    "BookOutcome",
    "ConsensusFair",
    "DevigError",
    "DevigMethod",
    "Edge",
    "EdgeBook",
    "FairBook",
    "MarketKey",
    "MarketPair",
    "OddsClient",
    "OddsFormat",
    "ONTARIO_BOOKS",
    "OddsSnapshot",
    "OutcomeProbability",
    "QuotedPrice",
    "Side",
    "american_to_decimal",
    "consensus",
    "decimal_to_raw",
    "devig",
    "expected_value",
    "filter_edges",
    "model_edge",
    "outcome_probabilities",
    "implied_from_american",
    "load_snapshot",
    "normalize",
    "parse_snapshot",
    "quote_price",
]
