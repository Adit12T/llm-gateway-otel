"""Daily spend per client (UTC day), held in memory."""

from __future__ import annotations

import threading
from datetime import date, datetime, timezone


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


class Budget:
    def __init__(self, today=utc_today):
        self._today = today
        self._spent: dict[tuple[str, date], float] = {}
        self._lock = threading.Lock()

    def spent(self, client: str) -> float:
        with self._lock:
            return self._spent.get((client, self._today()), 0.0)

    def add(self, client: str, usd: float) -> None:
        if usd <= 0:
            return
        with self._lock:
            key = (client, self._today())
            self._spent[key] = self._spent.get(key, 0.0) + usd

    def exceeded(self, client: str, limit: float | None) -> bool:
        return limit is not None and self.spent(client) >= limit
