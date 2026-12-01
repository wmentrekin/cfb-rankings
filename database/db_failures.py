"""End-of-run DB_FAILURE reporting (plan R1).

database/db.py records every database error that escapes a backend call -- including ones the
caller then tolerates on purpose -- in a process-wide failure log. Every entry point that touches
the database calls ``report_db_failures()`` (or runs its main function through
``run_with_db_failure_check``) as its very last step, so any database error turns the run red:
a line starting with ``DB_FAILURE`` on stdout, which the workflows grep for exactly like
INGEST_FAILURE and OVERRIDE_FAILURE, and a non-zero exit.

A successful run records nothing, so prints nothing.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Optional

from database import db

# One failure's text is cut to this many characters: enough for the error class and message,
# short enough that a burst of identical errors cannot flood the log.
MAX_MESSAGE_CHARS = 300


def db_failure_line() -> Optional[str]:
    """The DB_FAILURE line for the failures recorded so far, or None if there are none."""
    recorded = db.failures()
    if not recorded:
        return None
    parts = []
    for exc in recorded:
        text = " ".join(str(exc).split())
        if len(text) > MAX_MESSAGE_CHARS:
            text = text[:MAX_MESSAGE_CHARS] + "..."
        parts.append(f"{type(exc).__name__}: {text}")
    return (
        f"{db.DB_FAILURE_MARKER}: {len(recorded)} database error(s) during this run "
        f"(backend={_backend_name()}): " + " | ".join(parts)
    )


def _backend_name() -> str:
    backend = getattr(db, "_BACKEND", None)
    return getattr(backend, "name", "unknown") if backend is not None else "unknown"


def report_db_failures(emit: Callable[[str], Any] = None) -> bool:
    """Print the DB_FAILURE line if any database error was recorded. True if one was printed."""
    line = db_failure_line()
    if line is None:
        return False
    if emit is None:
        print(line, flush=True)
    else:
        emit(line)
    return True


def run_with_db_failure_check(fn: Callable[[], Any]) -> Any:
    """Call ``fn()`` (a script's main), then report database failures and exit non-zero if any.

    The check also runs when ``fn`` exits early through ``sys.exit`` or raises: the DB_FAILURE
    line is printed either way. An exit code ``fn`` already chose that is non-zero is kept; a
    zero/None exit or a normal return becomes ``sys.exit(1)`` when a failure was recorded.
    Otherwise ``fn``'s return value is passed back unchanged.
    """
    try:
        result = fn()
    except SystemExit as exc:
        failed = report_db_failures()
        if failed and exc.code in (None, 0):
            sys.exit(1)
        raise
    except BaseException:
        report_db_failures()
        raise
    if report_db_failures():
        sys.exit(1)
    return result
