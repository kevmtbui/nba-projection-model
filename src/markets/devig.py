"""Remove overround from raw implied probabilities.

Multiplicative: ``p_i = q_i / B``. Additive: ``p_i = q_i - c``, ``c = (B - 1) / n``.
Power: ``p_i = q_i^k`` with ``sum q_i^k = 1``. Shin, in the stable form

``p_i = (2 q_i^2 / B) / (sqrt(z^2 + 4(1 - z) q_i^2 / B) + z)``,

uses Clarke's two-outcome ``z``. More than two outcomes solve ``sum p_i = 1`` for ``z``.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Literal

from scipy.optimize import brentq, newton

from src.markets.config import AGGREGATION, DEVIG_METHOD, SHARP_WEIGHTS, SOLVER_MAXITER, SOLVER_XTOL
from src.markets.schema import Aggregation, ConsensusFair, DevigMethod, FairBook

Solver = Literal["brentq", "newton"]
_FAIR_SUM = 1e-14


class DevigError(ValueError):
    """Raw prices have no positive fair solution."""


def devig(
    probabilities: Sequence[float],
    method: DevigMethod | str = DEVIG_METHOD,
    *,
    book: str,
    solver: Solver = "brentq",
) -> FairBook:
    """Fair probabilities for one book. ``solver`` selects the power and Shin root."""
    chosen = DevigMethod(method)
    raw = _raw(probabilities)
    root_solver = _solver(solver)
    if chosen is DevigMethod.multiplicative:
        fair, parameter = _multiplicative(raw)
    elif chosen is DevigMethod.additive:
        fair, parameter = _additive(raw)
    elif chosen is DevigMethod.power:
        fair, parameter = _power(raw, root_solver)
    else:
        fair, parameter = _shin(raw, root_solver)
    return FairBook(method=chosen, p_fair=fair, parameter=parameter, book=book)


def consensus(
    books: Sequence[FairBook],
    *,
    aggregation: Aggregation | str = AGGREGATION,
    weights: Mapping[str, float] | None = None,
) -> ConsensusFair:
    """Aggregate aligned fair prices.

    Sharp weights are renormalized over the books that are present. With no
    sharp book, the aggregate is the equal-weight componentwise median.
    Median and trimmed mean are divided through so the result sums to 1.
    """
    if not books:
        raise DevigError("consensus needs at least one book")
    method = books[0].method
    width = len(books[0].p_fair)
    names = [book.book for book in books]
    if any(book.method != method for book in books):
        raise DevigError("fair books must use one devig method")
    if any(len(book.p_fair) != width for book in books):
        raise DevigError("fair books must cover the same outcomes")
    if len(names) != len(set(names)):
        raise DevigError("consensus book keys must be unique")
    try:
        requested = Aggregation(aggregation)
    except ValueError as exc:
        raise DevigError("unknown consensus aggregation") from exc

    weight_map = SHARP_WEIGHTS if weights is None else weights
    sharp = [(book, float(weight_map[book.book])) for book in books if float(weight_map.get(book.book, 0.0)) > 0.0]
    if not sharp:
        rows = [list(book.p_fair) for book in books]
        return ConsensusFair(
            method=method,
            aggregation=Aggregation.median,
            p_fair=_renormalize(_median(rows)),
            n_books=len(books),
            books=names,
            used_fallback=True,
        )

    selected = [book for book, _weight in sharp]
    rows = [list(book.p_fair) for book in selected]
    if requested is Aggregation.weighted:
        fair = _weighted(sharp)
    elif requested is Aggregation.median:
        fair = _median(rows)
    else:
        fair = _trimmed_mean(rows)
    return ConsensusFair(
        method=method,
        aggregation=requested,
        p_fair=_renormalize(fair),
        n_books=len(selected),
        books=[book.book for book in selected],
        used_fallback=False,
    )


def _raw(probabilities: Sequence[float]) -> list[float]:
    raw = [float(probability) for probability in probabilities]
    if len(raw) < 2:
        raise DevigError("devig needs at least two outcomes")
    if any(not math.isfinite(probability) or not 0.0 < probability < 1.0 for probability in raw):
        raise DevigError("raw probabilities must lie in (0, 1)")
    return raw


def _solver(solver: str) -> Solver:
    if solver == "brentq":
        return "brentq"
    if solver == "newton":
        return "newton"
    raise ValueError("solver must be brentq or newton")


def _multiplicative(raw: list[float]) -> tuple[list[float], None]:
    booksum = sum(raw)
    return _simplex([probability / booksum for probability in raw]), None


def _additive(raw: list[float]) -> tuple[list[float], float]:
    count = len(raw)
    shift = (sum(raw) - 1.0) / count
    fair = [probability - shift for probability in raw]
    if any(probability <= 0.0 for probability in fair):
        raise DevigError("additive fair probability is non-positive")
    return _simplex(fair), shift


def _power(raw: list[float], solver: Solver) -> tuple[list[float], float]:
    if abs(sum(raw) - 1.0) <= _FAIR_SUM:
        return _simplex(raw), 1.0

    def objective(exponent: float) -> float:
        return sum(probability**exponent for probability in raw) - 1.0

    def derivative(exponent: float) -> float:
        return sum((probability**exponent) * math.log(probability) for probability in raw)

    lo, hi = _power_bracket(raw, objective)
    exponent = _root(objective, derivative, lo, hi, solver)
    return _simplex([probability**exponent for probability in raw]), exponent


def _shin(raw: list[float], solver: Solver) -> tuple[list[float], float]:
    booksum = sum(raw)
    if abs(booksum - 1.0) <= _FAIR_SUM:
        return _simplex(raw), 0.0
    if len(raw) == 2:
        return _shin_two(raw, booksum)
    return _shin_many(raw, booksum, solver)


def _shin_two(raw: list[float], booksum: float) -> tuple[list[float], float]:
    # Clarke (2017): two-outcome Shin z, equal to the additive solution.
    delta = raw[0] - raw[1]
    denominator = booksum * (delta * delta - 1.0)
    if denominator == 0.0 or not math.isfinite(denominator):
        raise DevigError("shin z is undefined")
    z = ((booksum - 1.0) * (delta * delta - booksum)) / denominator
    if not math.isfinite(z):
        raise DevigError("shin z is undefined")
    return _simplex([_shin_probability(probability, z, booksum) for probability in raw]), z


def _shin_many(raw: list[float], booksum: float, solver: Solver) -> tuple[list[float], float]:
    count = len(raw)
    inside = [probability * probability / booksum for probability in raw]

    def objective(z: float) -> float:
        total = sum(math.sqrt(z * z + 4.0 * (1.0 - z) * term) for term in inside)
        return total - 2.0 - (count - 2) * z

    def derivative(z: float) -> float:
        slope = 0.0
        for term in inside:
            radical = math.sqrt(z * z + 4.0 * (1.0 - z) * term)
            slope += (z - 2.0 * term) / radical
        return slope - (count - 2)

    lo, hi = _shin_bracket(objective, booksum)
    z = _root(objective, derivative, lo, hi, solver)
    return _simplex([_shin_probability(probability, z, booksum) for probability in raw]), z


def _shin_probability(raw: float, z: float, booksum: float) -> float:
    radical = math.sqrt(z * z + 4.0 * (1.0 - z) * raw * raw / booksum)
    denominator = radical + z
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise DevigError("shin probability is undefined")
    return (2.0 * raw * raw / booksum) / denominator


def _power_bracket(raw: list[float], objective) -> tuple[float, float]:
    count = len(raw)
    if sum(raw) > 1.0:
        lo = 1.0
        hi = math.log(1.0 / count) / math.log(max(raw))
        if not math.isfinite(hi) or hi <= lo:
            hi = lo + 1.0
        steps = 0
        while objective(hi) > 0.0:
            hi *= 2.0
            steps += 1
            if steps > 50 or hi > 1e6:
                raise DevigError("power root has no bracket")
        return lo, hi
    hi = 1.0
    lo = 0.5
    steps = 0
    while objective(lo) <= 0.0:
        lo *= 0.5
        steps += 1
        if steps > 50:
            raise DevigError("power root has no bracket")
    return lo, hi


def _shin_bracket(objective, booksum: float) -> tuple[float, float]:
    if booksum > 1.0:
        lo = 0.0
        hi = 1e-6
        steps = 0
        while objective(hi) > 0.0:
            hi *= 2.0
            steps += 1
            # z = 1 is an extraneous root. The overround root stays in (0, 1).
            if hi >= 1.0 or steps > 50:
                raise DevigError("shin root has no bracket")
        return lo, hi
    hi = 0.0
    lo = -1e-6
    steps = 0
    while objective(lo) < 0.0:
        lo *= 2.0
        steps += 1
        if steps > 50 or lo < -1.0:
            raise DevigError("shin root has no bracket")
    return lo, hi


def _root(objective, derivative, lo: float, hi: float, solver: Solver) -> float:
    try:
        if solver == "brentq":
            root = brentq(objective, lo, hi, xtol=SOLVER_XTOL, maxiter=SOLVER_MAXITER)
        else:
            root = newton(
                objective,
                0.5 * (lo + hi),
                fprime=derivative,
                tol=SOLVER_XTOL,
                maxiter=SOLVER_MAXITER,
                disp=True,
            )
    except (RuntimeError, ValueError) as exc:
        raise DevigError("devig root did not converge") from exc
    root = float(root)
    if not math.isfinite(root) or root < lo - 1e-10 or root > hi + 1e-10:
        raise DevigError("devig root left the bracket")
    return root


def _simplex(fair: list[float]) -> list[float]:
    cleaned = [float(probability) for probability in fair]
    if any(not math.isfinite(probability) or not 0.0 < probability < 1.0 for probability in cleaned):
        raise DevigError("fair probability is not in (0, 1)")
    if abs(sum(cleaned) - 1.0) > 1e-8:
        raise DevigError("fair probabilities must sum to 1")
    return cleaned


def _weighted(sharp: list[tuple[FairBook, float]]) -> list[float]:
    scale = sum(weight for _book, weight in sharp)
    width = len(sharp[0][0].p_fair)
    return [
        sum(weight * book.p_fair[index] for book, weight in sharp) / scale
        for index in range(width)
    ]


def _median(rows: list[list[float]]) -> list[float]:
    width = len(rows[0])
    return [float(statistics.median(row[index] for row in rows)) for index in range(width)]


def _trimmed_mean(rows: list[list[float]]) -> list[float]:
    count = len(rows)
    width = len(rows[0])
    if count < 3:
        return [sum(row[index] for row in rows) / count for index in range(width)]
    fair: list[float] = []
    for index in range(width):
        column = [row[index] for row in rows]
        column.remove(min(column))
        column.remove(max(column))
        fair.append(sum(column) / len(column))
    return fair


def _renormalize(fair: list[float]) -> list[float]:
    total = sum(fair)
    if not math.isfinite(total) or total <= 0.0:
        raise DevigError("consensus probabilities are not positive")
    return _simplex([probability / total for probability in fair])
