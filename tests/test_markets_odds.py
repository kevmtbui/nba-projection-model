"""American and decimal implied probabilities, two-way pairing, and the offline odds client."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from src.markets.config import EVENT_MARKETS, FEATURED_MARKETS, ODDS_API_BASE_URL
from src.markets.odds import (
    OddsClient,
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
    DevigMethod,
    Edge,
    MarketKey,
    MarketPair,
    OutcomeProbability,
    ProbabilitySource,
    Side,
)

FIXTURE = Path(__file__).parent / "fixtures" / "odds" / "slate.json"


def _one(pairs: list[MarketPair], **wanted: object) -> MarketPair:
    matches = [pair for pair in pairs if all(getattr(pair, key) == value for key, value in wanted.items())]
    assert len(matches) == 1
    return matches[0]


def _h2h_event(home_price: float, away_price: float, *, home_name: str = "Boston Celtics") -> dict:
    return {
        "id": "evt-inline",
        "home_team": "Boston Celtics",
        "away_team": "Philadelphia 76ers",
        "bookmakers": [
            {
                "key": "pinnacle",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": home_name, "price": home_price},
                            {"name": "Philadelphia 76ers", "price": away_price},
                        ],
                    }
                ],
            }
        ],
    }


def test_american_implied_probabilities() -> None:
    assert american_to_decimal(-110) == pytest.approx(21 / 11)
    assert implied_from_american(-110) == pytest.approx(11 / 21)
    assert american_to_decimal(210) == pytest.approx(3.1)
    assert implied_from_american(210) == pytest.approx(10 / 31)
    assert american_to_decimal(-250) == pytest.approx(1.4)
    assert implied_from_american(-250) == pytest.approx(5 / 7)
    assert american_to_decimal(100) == pytest.approx(2.0)
    assert implied_from_american(100) == pytest.approx(0.5)

    quoted = quote_price(-110, "american")
    assert quoted.american == -110
    assert quoted.decimal == pytest.approx(21 / 11)
    assert quoted.p_raw == pytest.approx(11 / 21)


def test_decimal_implied_probability() -> None:
    assert decimal_to_raw(1.91) == pytest.approx(1 / 1.91)
    quoted = quote_price(1.4, "decimal")
    assert quoted.american is None
    assert quoted.decimal == pytest.approx(1.4)
    assert quoted.p_raw == pytest.approx(1 / 1.4)


@pytest.mark.parametrize(
    ("price", "odds_format"),
    [
        (0, "american"),
        (50, "american"),
        (-50, "american"),
        (-110.5, "american"),
        (1, "decimal"),
        (0.5, "decimal"),
        (1.0, "decimal"),
    ],
)
def test_invalid_prices_are_rejected(price: float, odds_format: str) -> None:
    with pytest.raises(ValueError):
        quote_price(price, odds_format)


def test_book_outcome_raw_probability_matches_decimal() -> None:
    with pytest.raises(ValidationError):
        BookOutcome(
            book="pinnacle",
            event_id="evt",
            market=MarketKey.h2h,
            side=Side.home,
            name="Boston Celtics",
            american=-110,
            decimal=21 / 11,
            p_raw=0.4,
        )


def test_spread_pair_requires_opposite_points() -> None:
    home = BookOutcome(
        book="pinnacle",
        event_id="evt",
        market=MarketKey.spreads,
        side=Side.home,
        name="Boston Celtics",
        line=-6.5,
        american=-110,
        decimal=21 / 11,
        p_raw=11 / 21,
    )
    away = home.model_copy(update={"side": Side.away, "name": "Philadelphia 76ers", "line": -6.5})
    with pytest.raises(ValidationError):
        MarketPair(
            book="pinnacle",
            event_id="evt",
            market=MarketKey.spreads,
            line=-6.5,
            home_team="Boston Celtics",
            away_team="Philadelphia 76ers",
            outcomes=[home, away],
            overround=home.p_raw + away.p_raw - 1.0,
        )


def test_edge_uses_push_adjusted_ev() -> None:
    decimal = 21 / 11
    edge = Edge(
        game_id="22400123",
        book="pinnacle",
        market=MarketKey.h2h,
        side=Side.home,
        decimal_odds=decimal,
        p_raw=11 / 21,
        p_fair=0.5,
        p_win=0.55,
        p_push=0.0,
        p_loss=0.45,
        ev=0.55 * (decimal - 1.0) - 0.45,
        edge=0.05,
        method=DevigMethod.multiplicative,
        source=ProbabilitySource.pmf,
    )
    assert edge.game_id == "0022400123"
    assert edge.ev == pytest.approx(0.05, abs=1e-12)
    assert edge.edge == pytest.approx(0.05)

    broken = edge.model_dump()
    broken["ev"] = 0.0
    with pytest.raises(ValidationError):
        Edge.model_validate(broken)
    with pytest.raises(ValidationError):
        OutcomeProbability(p_win=0.6, p_push=0.0, p_loss=0.2, source=ProbabilitySource.pmf)


def test_fixture_normalizes_each_market() -> None:
    pairs = normalize(load_snapshot(FIXTURE))
    assert len(pairs) == 15
    assert {pair.game_id for pair in pairs} == {"0022400123"}

    moneyline = _one(pairs, book="pinnacle", market=MarketKey.h2h, line=None, subject=None)
    assert [outcome.side for outcome in moneyline.outcomes] == [Side.home, Side.away]
    assert moneyline.outcomes[0].american == -250
    assert moneyline.outcomes[0].p_raw == pytest.approx(5 / 7)
    assert moneyline.outcomes[0].decimal == pytest.approx(1.4)
    assert moneyline.outcomes[1].american == 210
    assert moneyline.outcomes[1].p_raw == pytest.approx(10 / 31)
    assert moneyline.overround == pytest.approx(5 / 7 + 10 / 31 - 1.0)
    assert moneyline.home_team == "Boston Celtics"
    assert moneyline.away_team == "Philadelphia 76ers"
    assert moneyline.commence_time == datetime(2024, 11, 20, 0, 30, tzinfo=timezone.utc)

    spread = _one(pairs, book="pinnacle", market=MarketKey.spreads, line=-6.5, subject=None)
    assert [outcome.line for outcome in spread.outcomes] == [-6.5, 6.5]
    assert [outcome.american for outcome in spread.outcomes] == [-110, -110]
    assert spread.outcomes[0].p_raw == pytest.approx(11 / 21)

    alt = _one(pairs, book="pinnacle", market=MarketKey.spreads, line=-5.5, subject=None)
    assert alt.outcomes[0].p_raw == pytest.approx(105 / 205)
    assert alt.outcomes[1].p_raw == pytest.approx(115 / 215)

    total = _one(pairs, book="pinnacle", market=MarketKey.totals, line=224.5, subject=None)
    assert [outcome.side for outcome in total.outcomes] == [Side.over, Side.under]
    assert total.outcomes[0].american == -108
    assert total.outcomes[1].american == -112

    boston = _one(pairs, book="pinnacle", market=MarketKey.team_totals, subject="Boston Celtics", line=116.5)
    assert boston.outcomes[0].p_raw == pytest.approx(115 / 215)
    phi = _one(pairs, book="pinnacle", market=MarketKey.team_totals, subject="Philadelphia 76ers", line=108.5)
    assert phi.overround == pytest.approx(1 / 21)

    points = _one(pairs, book="pinnacle", market=MarketKey.player_points, subject="Jayson Tatum", line=27.5)
    assert points.outcomes[1].american == 100
    assert points.outcomes[1].p_raw == pytest.approx(0.5)
    alt_points = _one(pairs, book="pinnacle", market=MarketKey.player_points, subject="Jayson Tatum", line=31.5)
    assert alt_points.outcomes[0].american == 130

    _one(pairs, book="pinnacle", market=MarketKey.player_rebounds, subject="Joel Embiid", line=11.5)
    _one(pairs, book="pinnacle", market=MarketKey.player_assists, subject="Tyrese Maxey", line=6.5)
    _one(pairs, book="pinnacle", market=MarketKey.player_threes, subject="Jayson Tatum", line=3.5)
    _one(pairs, book="pinnacle", market=MarketKey.player_points_rebounds_assists, subject="Jayson Tatum", line=42.5)

    listed_away_first = _one(pairs, book="draftkings", market=MarketKey.h2h, line=None)
    assert listed_away_first.outcomes[0].name == "Boston Celtics"
    assert listed_away_first.outcomes[0].american == -240
    assert listed_away_first.outcomes[0].p_raw == pytest.approx(240 / 340)
    assert listed_away_first.outcomes[1].american == 200
    assert listed_away_first.outcomes[1].decimal == pytest.approx(3.0)

    dk_spread = _one(pairs, book="draftkings", market=MarketKey.spreads, line=-6.5)
    assert [outcome.side for outcome in dk_spread.outcomes] == [Side.home, Side.away]
    dk_total = _one(pairs, book="draftkings", market=MarketKey.totals, line=224.5)
    assert [outcome.side for outcome in dk_total.outcomes] == [Side.over, Side.under]
    assert dk_total.outcomes[0].p_raw == pytest.approx(11 / 21)
    assert dk_total.overround == pytest.approx(1 / 21)
    assert all(pair.book != "betmgm" for pair in pairs)


def test_fixture_drops_unpaired_and_period_markets() -> None:
    pairs = normalize(load_snapshot(FIXTURE))
    assert all(pair.line != -7.5 for pair in pairs)
    assert all(outcome.line != 7.5 for pair in pairs for outcome in pair.outcomes)
    assert all(outcome.american != -180 for pair in pairs for outcome in pair.outcomes)
    assert not any(
        pair.market is MarketKey.player_points and pair.subject == "Joel Embiid" and pair.line == 30.5
        for pair in pairs
    )


def test_game_id_map_overrides_the_fixture() -> None:
    pairs = normalize(load_snapshot(FIXTURE), game_ids={"evt-phi-bos": "15"})
    assert {pair.game_id for pair in pairs} == {"0000000015"}


def test_decimal_wrapper_and_single_event_payload() -> None:
    wrapped = {
        "odds_format": "decimal",
        "fetched_at": "2024-11-19T22:00:00Z",
        "events": [_h2h_event(1.4, 3.1)],
    }
    snapshot = parse_snapshot(wrapped, odds_format="american")
    assert snapshot.odds_format.value == "decimal"
    pair = normalize(snapshot)[0]
    assert pair.outcomes[0].american is None
    assert pair.outcomes[0].p_raw == pytest.approx(1 / 1.4)
    assert pair.outcomes[1].p_raw == pytest.approx(1 / 3.1)

    single = parse_snapshot(_h2h_event(-250, 210))
    assert len(single.events) == 1
    assert normalize(single)[0].outcomes[0].p_raw == pytest.approx(5 / 7)


def test_loader_does_not_construct_a_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*args: object, **kwargs: object) -> None:
        raise AssertionError("loader must not construct an HTTP client")

    monkeypatch.setattr(httpx, "Client", explode)
    snapshot = load_snapshot(FIXTURE)
    assert snapshot.events[0].id == "evt-phi-bos"
    assert normalize(snapshot)


def test_unmatched_name_and_bad_spread_are_dropped() -> None:
    unmatched = parse_snapshot(_h2h_event(-250, 210, home_name="Boston"))
    assert normalize(unmatched) == []

    contradictory = {
        "id": "evt-bad-spread",
        "home_team": "Boston Celtics",
        "away_team": "Philadelphia 76ers",
        "bookmakers": [
            {
                "key": "pinnacle",
                "markets": [
                    {
                        "key": "spreads",
                        "outcomes": [
                            {"name": "Boston Celtics", "price": -110, "point": -6.5},
                            {"name": "Philadelphia 76ers", "price": -110, "point": -6.5},
                        ],
                    }
                ],
            }
        ],
    }
    assert normalize(parse_snapshot(contradictory)) == []

    foreign_team = {
        "id": "evt-team-total",
        "home_team": "Boston Celtics",
        "away_team": "Philadelphia 76ers",
        "bookmakers": [
            {
                "key": "pinnacle",
                "markets": [
                    {
                        "key": "team_totals",
                        "outcomes": [
                            {"name": "Over", "description": "New York Knicks", "price": -110, "point": 110.5},
                            {"name": "Under", "description": "New York Knicks", "price": -110, "point": 110.5},
                        ],
                    }
                ],
            }
        ],
    }
    assert normalize(parse_snapshot(foreign_team)) == []


def test_non_integer_american_price_raises() -> None:
    with pytest.raises(ValueError):
        normalize(parse_snapshot(_h2h_event(-110.5, 110)))


def test_client_requests_featured_and_event_odds() -> None:
    featured = _h2h_event(-110, -110)
    event_payload = _h2h_event(-110, -110)
    event_payload["id"] = "evt phi"

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        assert params["apiKey"] == "test-key"
        assert params["regions"] == "us,eu"
        assert params["oddsFormat"] == "american"
        if request.url.path == "/v4/sports/basketball_nba/odds":
            assert params["markets"] == ",".join(FEATURED_MARKETS)
            return httpx.Response(200, json=[featured])
        assert request.url.path == "/v4/sports/basketball_nba/events/evt phi/odds"
        assert "/events/evt%20phi/odds" in str(request.url)
        assert params["markets"] == ",".join(EVENT_MARKETS)
        return httpx.Response(200, json=event_payload)

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url=ODDS_API_BASE_URL, transport=transport) as http:
        client = OddsClient("test-key", client=http)
        featured_pairs = normalize(client.fetch_snapshot())
        event_pairs = normalize(client.fetch_event("evt phi"))
    assert featured_pairs[0].outcomes[0].p_raw == pytest.approx(11 / 21)
    assert event_pairs[0].event_id == "evt phi"
    assert event_pairs[0].overround == pytest.approx(1 / 21)


def test_default_timeout_is_thirty_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ODDS_API_KEY", "env-key")
    client = OddsClient()
    try:
        assert client._client.timeout.read == 30.0
        assert client._client.timeout.connect == 30.0
    finally:
        client.close()


@pytest.mark.parametrize("timeout_type", [httpx.ReadTimeout, httpx.ConnectTimeout])
def test_timeout_is_retried_twice(monkeypatch: pytest.MonkeyPatch, timeout_type: type[httpx.TimeoutException]) -> None:
    monkeypatch.setattr("src.markets.odds.time.sleep", lambda _seconds: None)
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise timeout_type("slow odds", request=request)
        return httpx.Response(200, json=[_h2h_event(-110, -110)])

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url=ODDS_API_BASE_URL, transport=transport) as http:
        client = OddsClient("test-key", client=http)
        snapshot = client.fetch_snapshot()
    assert attempts["n"] == 3
    assert snapshot.events[0].home_team == "Boston Celtics"


def test_read_timeout_raises_after_two_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.markets.odds.time.sleep", lambda _seconds: None)
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        raise httpx.ReadTimeout("still slow", request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url=ODDS_API_BASE_URL, transport=transport) as http:
        client = OddsClient("test-key", client=http)
        with pytest.raises(httpx.ReadTimeout):
            client.fetch_snapshot()
    assert attempts["n"] == 3


def test_client_decimal_format_and_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["oddsFormat"] == "decimal":
            assert request.url.params["apiKey"] == "env-key"
            return httpx.Response(200, json=[_h2h_event(1.4, 3.1)])
        return httpx.Response(401, json={"message": "unauthorized"})

    monkeypatch.setenv("ODDS_API_KEY", "env-key")
    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url=ODDS_API_BASE_URL, transport=transport) as http:
        client = OddsClient(client=http)
        pair = normalize(client.fetch_snapshot(odds_format="decimal"))[0]
        with pytest.raises(httpx.HTTPStatusError):
            client.fetch_snapshot()
    assert pair.outcomes[0].american is None
    assert pair.outcomes[0].p_raw == pytest.approx(1 / 1.4)

    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    with pytest.raises(ValueError):
        OddsClient()


def test_rejected_key_falls_back_to_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ODDS_API_KEY", "spent-key")
    monkeypatch.setenv("ODDS_API_KEY_BACKUP", "backup-key")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.url.params["apiKey"]
        seen.append(key)
        return httpx.Response(401) if key == "spent-key" else httpx.Response(200, json=[])

    with httpx.Client(base_url=ODDS_API_BASE_URL, transport=httpx.MockTransport(handler)) as http:
        client = OddsClient(client=http)
        client.fetch_snapshot()
        client.fetch_snapshot()

    assert seen == ["spent-key", "backup-key", "backup-key"]
