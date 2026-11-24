"""Daily slate runner and the paper-trading CLV ledger."""

from src.pipeline.grade import FinalScore, closing_value, settle, settlement_pnl
from src.pipeline.ledger import Ledger, LedgerError, grade_settled, record_slip, stamp_closing
from src.pipeline.runner import DEFAULT_SNAPSHOT, SlateRun, run_slate
from src.pipeline.schema import BetRecord, CloseReport, Grade, LedgerReport, TicketStatus

__all__ = [
    "DEFAULT_SNAPSHOT",
    "BetRecord",
    "CloseReport",
    "FinalScore",
    "Grade",
    "Ledger",
    "LedgerError",
    "LedgerReport",
    "SlateRun",
    "TicketStatus",
    "closing_value",
    "grade_settled",
    "record_slip",
    "run_slate",
    "settle",
    "settlement_pnl",
    "stamp_closing",
]
