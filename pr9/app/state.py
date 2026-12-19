from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import TicketRecord


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """Сховище стану поза пам'яттю процесу. Не знає про LLM та магазин."""

    def __init__(self, db_path: str | Path = "data/pr9_state.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS idempotency_mutations (
                    idempotency_key TEXT PRIMARY KEY,
                    ticket_id TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )

    def save_ticket(self, record: TicketRecord) -> None:
        record.updated_at = utc_now_iso()
        payload = record.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tickets (ticket_id, status, mode, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(ticket_id) DO UPDATE SET
                    status = excluded.status,
                    mode = excluded.mode,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (record.ticket_id, record.status.value, record.mode, payload, record.updated_at),
            )

    def get_ticket(self, ticket_id: str) -> TicketRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        if not row:
            return None
        return TicketRecord.model_validate_json(row["payload_json"])

    def list_tickets(self, limit: int = 100) -> list[TicketRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM tickets ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [TicketRecord.model_validate_json(r["payload_json"]) for r in rows]

    def get_mutation_result(self, idempotency_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM idempotency_mutations WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        return json.loads(row["result_json"]) if row else None

    def record_mutation_once(
        self, idempotency_key: str, ticket_id: str, result: dict[str, Any]
    ) -> tuple[bool, dict[str, Any]]:
        """Повертає (newly_applied, result). Гарантує рівно одне застосування."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO idempotency_mutations
                    (idempotency_key, ticket_id, result_json, applied_at)
                VALUES (?, ?, ?, ?)
                """,
                (idempotency_key, ticket_id, json.dumps(result, ensure_ascii=False), utc_now_iso()),
            )
            if cur.rowcount == 1:
                return True, result
            row = conn.execute(
                "SELECT result_json FROM idempotency_mutations WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            return False, json.loads(row["result_json"])