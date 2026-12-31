"""CLI for the daily slate, the closing line, and the settled ledger."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path

import httpx

from src.config import (
    LEDGER_DIR,
    PICKS_BALANCE_START,
    PICKS_START_BALANCE,
    POSTED_BOOK,
    POSTED_MARKET,
    REPORTS_DIR,
)
from src.markets import load_snapshot
from src.pipeline.boxscore import format_player_box_scores
from src.pipeline.discord import extra_picks_webhook, narrow_slip, post_picks, post_pretip_alert, post_report, post_slip
from src.pipeline.ledger import Ledger, grade_settled, record_slip, stamp_closing
from src.pipeline.runner import close_slate, prepare_closing_pairs, pretip_check, run_slate
from src.pipeline.schema import CloseReport, LedgerReport
from src.simulation.config import N_SIMS
from src.sizing.schema import BetRecommendation, BetSlip
from src.storage import ParquetLake


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ledger", type=Path, default=None, help="Ledger root. Default: data/ledger")
    common.add_argument("--lake", type=Path, default=None, help="Parquet lake root. Default: data/parquet")

    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline.cli",
        description="Phase 6 slate runner and paper-trading ledger",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", parents=[common], help="Price and size one slate")
    run.add_argument("--date", required=True, type=_parse_date)
    run.add_argument("--bankroll", required=True, type=float)
    run.add_argument("--offline", action="store_true", help="Read the local odds fixture")
    run.add_argument("--snapshot", type=Path, default=None, help="Odds snapshot JSON")
    run.add_argument("--injuries", type=Path, default=None, help="Injury parquet. Skips the live fetch.")
    run.add_argument("--no-injuries", action="store_true", help="Do not fetch or apply an injury report.")
    run.add_argument("--n-sims", type=int, default=N_SIMS)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--record", action="store_true", help="Append the slip to the ledger")
    run.add_argument(
        "--allow-stale-clock",
        action="store_true",
        help="Replay a historical board with no pre-tip cutoff",
    )
    run.add_argument(
        "--pretip-rerun",
        action="store_true",
        help="Rerun only when the injury report has a new Out since the afternoon snapshot",
    )
    _cup_args(run)
    run.add_argument("--show-players", action="store_true", help="Print simulated player box scores")
    run.add_argument(
        "--charts",
        action="store_true",
        help="Write slate_projections.png and, when the slip has bets, slate_edges.png",
    )
    run.add_argument("--reports", type=Path, default=None, help="Chart root. Default: data/reports")
    _discord_args(run)

    close = sub.add_parser("close", parents=[common], help="Stamp closing sharp probabilities")
    close.add_argument("--date", required=True, type=_parse_date)
    close.add_argument("--snapshot", required=True, type=Path)
    close.add_argument("--method", default="multiplicative")
    close.add_argument("--aggregation", default="weighted")

    check = sub.add_parser(
        "pretip-check",
        parents=[common],
        help="Rerun the slate when a rotation player is newly ruled Out",
    )
    check.add_argument("--date", required=True, type=_parse_date)
    check.add_argument("--bankroll", type=float, default=10_000.0)
    check.add_argument("--offline", action="store_true", help="Read the local odds fixture")
    check.add_argument("--snapshot", type=Path, default=None, help="Odds snapshot JSON")
    check.add_argument("--n-sims", type=int, default=N_SIMS)
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--record", action="store_true", help="Append newly unlocked tickets")
    check.add_argument(
        "--allow-stale-clock",
        action="store_true",
        help="Replay a historical board with no pre-tip cutoff",
    )
    check.add_argument("--show-players", action="store_true", help="Print simulated player box scores")
    _cup_args(check)
    _discord_args(check)

    grade = sub.add_parser("grade", parents=[common], help="Settle one date against the lake")
    grade.add_argument("--date", required=True, type=_parse_date)
    _discord_args(grade)

    report = sub.add_parser("report", parents=[common], help="Summarize the ledger")
    report.add_argument("--date", type=_parse_date, default=None)
    _discord_args(report)
    return parser


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    args = build_parser().parse_args(argv)
    lake = ParquetLake(args.lake) if args.lake is not None else ParquetLake()
    if args.command == "pretip-check" or (args.command == "run" and args.pretip_rerun):
        return _run_pretip(args, lake, client)

    if args.command == "run":
        priced = run_slate(
            args.date,
            args.bankroll,
            lake=lake,
            offline=args.offline,
            snapshot_path=args.snapshot,
            n_sims=args.n_sims,
            seed=args.seed,
            injuries=args.injuries,
            no_injuries=args.no_injuries,
            cup=_cup_value(args),
            ledger=args.ledger if args.ledger is not None else LEDGER_DIR,
            allow_stale_clock=args.allow_stale_clock,
        )
        _print_slip(priced.slip)
        if args.show_players:
            table = format_player_box_scores(priced.simulations, priced.slate, priced.pairs)
            if table:
                print()
                print(table)
        chart_paths: list[Path] = []
        has_games = priced.slate is not None and bool(priced.slate.games)
        if args.charts and has_games:
            from src.pipeline.charts import write_projection_charts

            chart_paths = write_projection_charts(
                priced.simulations,
                slate=priced.slate,
                pairs=priced.pairs,
                bets=priced.slip.bets,
                root=args.reports if args.reports is not None else REPORTS_DIR,
            )
            if chart_paths:
                print()
            for path in chart_paths:
                print(f"chart={path}")
        if args.record:
            inserted = record_slip(
                priced.slip,
                priced.edge_book,
                placed_at=datetime.now(timezone.utc),
                root=args.ledger,
            )
            print(f"recorded={len(inserted)}")
        if _wants_discord(args, client):
            post_slip(
                priced.slip,
                url=args.discord_url,
                client=client,
                simulations=priced.simulations,
                slate=priced.slate,
                pairs=priced.pairs,
            )
            picks_url = extra_picks_webhook(args.discord_url)
            if picks_url:
                post_picks(
                    narrow_slip(priced.slip, _posted(priced.slip.bets)),
                    url=picks_url,
                    client=client,
                    pairs=priced.pairs,
                    simulations=priced.simulations,
                    balance=_picks_balance(args.ledger, args.date),
                )
        return 0

    if args.command == "close":
        snapshot = load_snapshot(args.snapshot)
        report = stamp_closing(
            args.date,
            prepare_closing_pairs(snapshot, close_slate(args.date, lake)),
            method=args.method,
            aggregation=args.aggregation,
            as_of=snapshot.fetched_at,
            root=args.ledger,
        )
        _print_close(report)
        return 0

    if args.command == "grade":
        graded = grade_settled(args.date, lake, root=args.ledger)
        _print_report(graded)
        if _wants_discord(args, client):
            post_report(graded, url=args.discord_url, client=client)
        return 0

    if args.command == "report":
        summary = Ledger(args.ledger).report(args.date)
        _print_report(summary)
        if _wants_discord(args, client):
            post_report(summary, url=args.discord_url, client=client)
        return 0
    return 2


def _run_pretip(args: argparse.Namespace, lake: ParquetLake, client: httpx.Client | None) -> int:
    result = pretip_check(
        args.date,
        args.bankroll,
        lake=lake,
        offline=getattr(args, "offline", False),
        snapshot_path=getattr(args, "snapshot", None),
        n_sims=args.n_sims,
        seed=args.seed,
        record=args.record,
        ledger=args.ledger if args.ledger is not None else LEDGER_DIR,
        cup=_cup_value(args),
        allow_stale_clock=getattr(args, "allow_stale_clock", False),
    )
    names = ",".join(str(player_id) for player_id in result.new_outs) or "none"
    print(f"pretip reran={str(result.reran).lower()} new_outs={names} recorded={result.recorded}")
    if not result.reran or result.run is None:
        return 0
    priced = result.run
    _print_slip(priced.slip)
    if args.show_players:
        table = format_player_box_scores(priced.simulations, priced.slate, priced.pairs)
        if table:
            print()
            print(table)
    if _wants_discord(args, client) and result.notify:
        post_pretip_alert(
            priced.slip,
            result.unlocked,
            result.affected_games,
            notice=result.notice,
            url=args.discord_url,
            client=client,
            simulations=priced.simulations,
            slate=priced.slate,
            pairs=priced.pairs,
            picks_url=extra_picks_webhook(args.discord_url),
            picks_bets=_posted(result.unlocked),
            balance=_picks_balance(args.ledger, args.date),
        )
    return 0


def _posted(tickets: Sequence[BetRecommendation]) -> list[BetRecommendation]:
    """The tickets the public picks channel may show: the posted market at the posted book."""
    return [
        ticket
        for ticket in tickets
        if ticket.market.value == POSTED_MARKET and ticket.book.casefold() == POSTED_BOOK
    ]


def _picks_balance(ledger: Path | None, day: date) -> float:
    """The starting balance, compounded over posted picks settled before ``day``.

    Each day returns its profit as a share of the bankroll it was sized on, so
    the figure assumes every posted pick was placed at the suggested stake.
    """
    returns: dict[date, float] = {}
    for row in _posted(Ledger(ledger).records()):
        if PICKS_BALANCE_START <= row.target_date < day and row.pnl is not None:
            returns[row.target_date] = returns.get(row.target_date, 0.0) + row.pnl / row.bankroll
    balance = PICKS_START_BALANCE
    for settled_day in sorted(returns):
        balance *= 1.0 + returns[settled_day]
    return balance


def _cup_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cup", action="store_true", help="Price every game as an NBA Cup game")
    group.add_argument("--no-cup", action="store_true", help="Price every game as a regular-season game")


def _cup_value(args: argparse.Namespace) -> bool | None:
    if getattr(args, "cup", False):
        return True
    if getattr(args, "no_cup", False):
        return False
    return None


def _print_slip(slip: BetSlip) -> None:
    rows = [
        [
            bet.game_id,
            bet.book,
            bet.market.value,
            bet.side.value,
            "" if bet.line is None else f"{bet.line:.4g}",
            f"{bet.decimal_odds:.4f}",
            f"{bet.stake_pct:.4f}",
            f"{bet.stake_amount:.2f}",
            f"{bet.ev:.4f}",
            f"{bet.edge:.4f}",
        ]
        for bet in slip.bets
    ]
    print(
        _table(
            ["game_id", "book", "market", "side", "line", "odds", "stake_pct", "stake", "ev", "edge"],
            rows,
        )
    )
    print(
        f"bets={len(slip.bets)} stake_pct={slip.slate_stake_pct:.4f} "
        f"stake={slip.slate_stake_amount:.2f} expected_profit={slip.expected_profit:.2f}"
    )


def _print_close(report: CloseReport) -> None:
    print(
        _table(
            ["date", "stamped", "already_stamped", "unmatched"],
            [[report.target_date.isoformat(), report.stamped, report.already_stamped, report.unmatched]],
        )
    )


def _print_report(report: LedgerReport) -> None:
    rows = [
        ("date", "" if report.target_date is None else report.target_date.isoformat()),
        ("tickets", report.tickets),
        ("settled", report.settled),
        ("wins", report.wins),
        ("pushes", report.pushes),
        ("losses", report.losses),
        ("unsettled", report.unsettled),
        ("staked", f"{report.staked:.2f}"),
        ("pnl", f"{report.pnl:.2f}"),
        ("roi", "" if report.roi is None else f"{report.roi:.4f}"),
        ("mean_clv", "" if report.mean_clv is None else f"{report.mean_clv:.4f}"),
        ("mean_clv_ev", "" if report.mean_clv_ev is None else f"{report.mean_clv_ev:.4f}"),
    ]
    print(_table(["field", "value"], rows))


def _table(headers: list[str], rows: list[list[object]]) -> str:
    text = [[str(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in text:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render(row: list[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))

    lines = [render(headers), render(["-" * width for width in widths])]
    lines.extend(render(row) for row in text)
    return "\n".join(lines)


def _discord_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--discord", action="store_true", help="Post the model output embed")
    parser.add_argument("--discord-url", default=None, help="Webhook URL override")


def _wants_discord(args: argparse.Namespace, client: httpx.Client | None) -> bool:
    """Offline runs stay local unless a caller passed an HTTP client with ``--discord``."""
    if not getattr(args, "discord", False):
        return False
    if getattr(args, "offline", False) and client is None:
        return False
    return True


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


if __name__ == "__main__":
    sys.exit(main())
