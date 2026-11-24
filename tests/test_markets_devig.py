"""Multiplicative, additive, power, and Shin devigs, plus sharp-book consensus."""

from __future__ import annotations

import pytest

from src.markets.devig import DevigError, consensus, devig
from src.markets.odds import implied_from_american
from src.markets.schema import Aggregation, DevigMethod, FairBook

EVEN = [implied_from_american(-110), implied_from_american(-110)]
ASYMMETRIC = [implied_from_american(-250), implied_from_american(210)]


def _fair(book: str, probabilities: list[float], method: DevigMethod = DevigMethod.multiplicative) -> FairBook:
    return FairBook(method=method, p_fair=probabilities, book=book)


def test_symmetric_book_is_even_money() -> None:
    for method in DevigMethod:
        fair = devig(EVEN, method, book="pinnacle")
        assert fair.p_fair == pytest.approx([0.5, 0.5], abs=1e-12)
        assert sum(fair.p_fair) == pytest.approx(1.0)
        assert fair.method is method
    multiplicative = devig(EVEN, DevigMethod.multiplicative, book="pinnacle")
    additive = devig(EVEN, DevigMethod.additive, book="pinnacle")
    assert multiplicative.parameter is None
    assert multiplicative.p_fair == [0.5, 0.5]
    assert additive.parameter == pytest.approx((sum(EVEN) - 1.0) / 2.0)
    assert additive.p_fair == [0.5, 0.5]


def test_asymmetric_favorite_longshot_order() -> None:
    fair = {method: devig(ASYMMETRIC, method, book="pinnacle") for method in DevigMethod}
    favorite = {method: priced.p_fair[0] for method, priced in fair.items()}
    assert favorite[DevigMethod.power] > favorite[DevigMethod.shin]
    assert favorite[DevigMethod.shin] == pytest.approx(favorite[DevigMethod.additive], abs=1e-12)
    assert favorite[DevigMethod.additive] > favorite[DevigMethod.multiplicative]
    booksum = sum(ASYMMETRIC)
    assert fair[DevigMethod.multiplicative].p_fair == pytest.approx(
        [probability / booksum for probability in ASYMMETRIC]
    )
    assert fair[DevigMethod.multiplicative].parameter is None
    assert fair[DevigMethod.additive].parameter == pytest.approx((booksum - 1.0) / 2.0)
    assert fair[DevigMethod.power].parameter is not None
    assert fair[DevigMethod.power].parameter > 1.0
    assert fair[DevigMethod.shin].parameter is not None
    assert 0.0 < fair[DevigMethod.shin].parameter < 1.0
    for priced in fair.values():
        assert sum(priced.p_fair) == pytest.approx(1.0)
        assert all(0.0 < probability < 1.0 for probability in priced.p_fair)


def test_power_brentq_matches_newton() -> None:
    bracket = devig(ASYMMETRIC, DevigMethod.power, book="pinnacle", solver="brentq")
    stepped = devig(ASYMMETRIC, DevigMethod.power, book="pinnacle", solver="newton")
    assert bracket.p_fair == pytest.approx(stepped.p_fair, abs=1e-12)
    assert bracket.parameter == pytest.approx(stepped.parameter, abs=1e-12)


def test_two_way_shin_matches_additive() -> None:
    shin = devig(ASYMMETRIC, DevigMethod.shin, book="pinnacle")
    additive = devig(ASYMMETRIC, DevigMethod.additive, book="pinnacle")
    assert shin.p_fair == pytest.approx(additive.p_fair, abs=1e-12)
    booksum = sum(ASYMMETRIC)
    delta = ASYMMETRIC[0] - ASYMMETRIC[1]
    clarke_z = ((booksum - 1.0) * (delta * delta - booksum)) / (booksum * (delta * delta - 1.0))
    assert shin.parameter == pytest.approx(clarke_z, abs=1e-12)


def test_shin_many_outcomes_matches_newton() -> None:
    raw = [0.60, 0.30, 0.25]
    bracket = devig(raw, DevigMethod.shin, book="pinnacle", solver="brentq")
    stepped = devig(raw, DevigMethod.shin, book="pinnacle", solver="newton")
    multiplicative = devig(raw, DevigMethod.multiplicative, book="pinnacle")
    assert bracket.p_fair == pytest.approx(stepped.p_fair, abs=1e-12)
    assert bracket.parameter == pytest.approx(stepped.parameter, abs=1e-12)
    assert bracket.parameter is not None
    assert 0.0 < bracket.parameter < 1.0
    assert bracket.p_fair[0] > multiplicative.p_fair[0]
    assert sum(bracket.p_fair) == pytest.approx(1.0)


def test_additive_rejects_non_positive_probability() -> None:
    feasible = devig([0.50, 0.40, 0.30], DevigMethod.additive, book="pinnacle")
    shift = (1.2 - 1.0) / 3.0
    assert feasible.parameter == pytest.approx(shift)
    assert feasible.p_fair == pytest.approx([0.50 - shift, 0.40 - shift, 0.30 - shift])
    with pytest.raises(DevigError):
        devig([0.90, 0.90, 0.04], DevigMethod.additive, book="soft")


@pytest.mark.parametrize("probabilities", [[0.5], [0.0, 0.5], [1.0, 0.4], [-0.1, 0.6]])
def test_raw_probabilities_must_lie_in_the_unit_interval(probabilities: list[float]) -> None:
    with pytest.raises(DevigError):
        devig(probabilities, DevigMethod.multiplicative, book="pinnacle")


def test_sharp_consensus_weights_median_and_trim() -> None:
    books = [
        _fair("pinnacle", [0.60, 0.40]),
        _fair("circa", [0.62, 0.38]),
        _fair("bookmaker", [0.58, 0.42]),
        _fair("betcris", [0.70, 0.30]),
        _fair("draftkings", [0.90, 0.10]),
    ]
    weighted = consensus(books, aggregation="weighted")
    assert weighted.used_fallback is False
    assert weighted.aggregation is Aggregation.weighted
    assert weighted.books == ["pinnacle", "circa", "bookmaker", "betcris"]
    assert weighted.p_fair[0] == pytest.approx(0.45 * 0.60 + 0.25 * 0.62 + 0.20 * 0.58 + 0.10 * 0.70)
    assert sum(weighted.p_fair) == pytest.approx(1.0)

    partial = consensus(books[:3], aggregation=Aggregation.weighted)
    assert partial.books == ["pinnacle", "circa", "bookmaker"]
    assert partial.p_fair[0] == pytest.approx((0.45 * 0.60 + 0.25 * 0.62 + 0.20 * 0.58) / 0.90)

    med = consensus(books, aggregation="median")
    assert med.books == ["pinnacle", "circa", "bookmaker", "betcris"]
    assert med.p_fair[0] == pytest.approx(0.61)
    assert med.used_fallback is False

    trimmed = consensus(books, aggregation="trimmed_mean")
    assert trimmed.p_fair == pytest.approx(med.p_fair)

    wider = [
        _fair("a", [0.50, 0.50]),
        _fair("b", [0.52, 0.48]),
        _fair("c", [0.55, 0.45]),
        _fair("d", [0.80, 0.20]),
        _fair("e", [0.90, 0.10]),
    ]
    weights = {book.book: 1.0 for book in wider}
    assert consensus(wider, aggregation="median", weights=weights).p_fair[0] == pytest.approx(0.55)
    assert consensus(wider, aggregation="trimmed_mean", weights=weights).p_fair[0] == pytest.approx(
        (0.52 + 0.55 + 0.80) / 3.0
    )

    three_way = [
        _fair("pinnacle", [0.50, 0.30, 0.20]),
        _fair("circa", [0.40, 0.40, 0.20]),
        _fair("bookmaker", [0.45, 0.25, 0.30]),
    ]
    renormalized = consensus(three_way, aggregation="median")
    assert renormalized.p_fair == pytest.approx([0.45 / 0.95, 0.30 / 0.95, 0.20 / 0.95])


def test_consensus_falls_back_when_no_sharp_book() -> None:
    books = [
        _fair("draftkings", [0.90, 0.10]),
        _fair("fanduel", [0.80, 0.20]),
    ]
    fair = consensus(books, aggregation="weighted")
    assert fair.used_fallback is True
    assert fair.aggregation is Aggregation.median
    assert fair.books == ["draftkings", "fanduel"]
    assert fair.n_books == 2
    assert fair.p_fair == pytest.approx([0.85, 0.15])
    with pytest.raises(DevigError):
        consensus([])
    with pytest.raises(DevigError):
        consensus([_fair("pinnacle", [0.6, 0.4]), _fair("pinnacle", [0.7, 0.3])])
