import sqlite3
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT_DB = Path.home() / ".llm_cost" / "usage.db"
_local = threading.local()


def _get_db_path() -> Path:
    env = os.environ.get("LLM_COST_DB")
    return Path(env) if env else _DEFAULT_DB


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # safe concurrent writes
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS calls (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ts          TEXT    NOT NULL,
            label       TEXT    NOT NULL,
            model       TEXT    NOT NULL,
            input_tok   INTEGER NOT NULL DEFAULT 0,
            output_tok  INTEGER NOT NULL DEFAULT 0,
            cost_usd    REAL    NOT NULL DEFAULT 0,
            api_key     TEXT,
            provider    TEXT,
            latency_ms  INTEGER
        )
    """)
    conn.commit()


def get_connection() -> sqlite3.Connection:
    db_path = _get_db_path()
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = _connect(db_path)
    return _local.conn


def record_call(
    label: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    api_key: str | None = None,
    provider: str | None = None,
    latency_ms: int | None = None,
) -> None:
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO calls (ts, label, model, input_tok, output_tok, cost_usd, api_key, provider, latency_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            label,
            model,
            input_tokens,
            output_tokens,
            cost_usd,
            _mask_key(api_key),
            provider,
            latency_ms,
        ),
    )
    conn.commit()


def get_summary(since: str | None = None) -> list[dict]:
    """Return cost/token breakdown grouped by label."""
    conn = get_connection()
    where = "WHERE ts >= ?" if since else ""
    params = (since,) if since else ()
    rows = conn.execute(
        f"""
        SELECT label, model, COUNT(*) as calls,
               SUM(input_tok) as input_tok, SUM(output_tok) as output_tok,
               SUM(cost_usd) as cost_usd
        FROM calls {where}
        GROUP BY label, model
        ORDER BY cost_usd DESC
        """,
        params,
    ).fetchall()
    return [dict(r) for r in rows]


def get_total(since: str | None = None) -> dict:
    conn = get_connection()
    where = "WHERE ts >= ?" if since else ""
    params = (since,) if since else ()
    row = conn.execute(
        f"""
        SELECT COUNT(*) as calls,
               SUM(input_tok) as input_tok,
               SUM(output_tok) as output_tok,
               SUM(cost_usd) as cost_usd
        FROM calls {where}
        """,
        params,
    ).fetchone()
    return dict(row) if row else {}


def clear_all() -> None:
    conn = get_connection()
    conn.execute("DELETE FROM calls")
    conn.commit()


def _mask_key(key: str | None) -> str | None:
    if not key:
        return None
    if len(key) <= 8:
        return "***"
    return key[:4] + "..." + key[-4:]
