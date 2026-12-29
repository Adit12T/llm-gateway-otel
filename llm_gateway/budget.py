"""Daily spend per client (UTC day). In SQLite when a file is configured, so a restart does not reset the budgets."""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)
KEEP_DAYS = 90


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


class Budget:
    def __init__(self, today=utc_today, path: str | Path | None = None):
        self._today = today
        self._lock = threading.Lock()
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False, isolation_level=None, timeout=5)
        if path:
            self._db.execute("pragma journal_mode = wal")
        self._db.execute("create table if not exists spend (client text not null, day text not null, usd real not null, "
                         "primary key (client, day))")
        self._db.execute("delete from spend where day < ?", ((today() - timedelta(days=KEEP_DAYS)).isoformat(),))
        # Spend that could not be written (for example: disk full). It still counts while this process runs.
        self._unsaved: dict[tuple[str, str], float] = {}

    def spent(self, client: str) -> float:
        key = (client, self._today().isoformat())
        with self._lock:
            row = self._db.execute("select usd from spend where client = ? and day = ?", key).fetchone()
            return (row[0] if row else 0.0) + self._unsaved.get(key, 0.0)

    def add(self, client: str, usd: float) -> None:
        if usd <= 0:
            return
        key = (client, self._today().isoformat())
        with self._lock:
            total = usd + self._unsaved.pop(key, 0.0)
            try:
                # One statement, so two gateways that share the file do not lose each other's spend.
                self._db.execute("insert into spend (client, day, usd) values (?, ?, ?) "
                                 "on conflict (client, day) do update set usd = usd + excluded.usd", (*key, total))
            except sqlite3.Error as exc:
                self._unsaved[key] = total   # the caller has its answer already: count the cost, do not fail the call
                log.error("cannot save the spend of %s: %s", client, exc)

    def exceeded(self, client: str, limit: float | None) -> bool:
        return limit is not None and self.spent(client) >= limit

    def close(self) -> None:
        self._db.close()
