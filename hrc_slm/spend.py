"""Persistent spend ledger with a hard cap per purpose.

Every paid model call appends one JSON line to data/spend/ledger.jsonl (model, token usage, cost: never prompt
text). SpendGuard(cap_usd, purpose).check() raises SpendCapExceeded before a call once the ledger total for that
purpose has reached the cap, so a run can overshoot by at most the calls in flight. The ledger is shared across
runs and processes: the cap is a budget for the project, not per run.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

LEDGER_PATH = Path("data/spend/ledger.jsonl")
DEFAULT_CAPS: dict[str, float] = {"teacher": 25.0, "baseline": 15.0}


class SpendCapExceeded(RuntimeError):
    pass


def default_cap(purpose: str) -> float:
    """Env HRC_SPEND_CAP_<PURPOSE> (USD) overrides the built-in default (teacher 25, baseline 15)."""
    env = os.environ.get(f"HRC_SPEND_CAP_{purpose.upper()}")
    if env:
        return float(env)
    if purpose not in DEFAULT_CAPS:
        raise KeyError(f"no default spend cap for purpose {purpose!r}; pass cap_usd")
    return DEFAULT_CAPS[purpose]


class SpendGuard:
    def __init__(
        self, cap_usd: float | None = None, purpose: str = "baseline", path: str | Path | None = None
    ):
        self.purpose = purpose
        self.cap_usd = default_cap(purpose) if cap_usd is None else float(cap_usd)
        self.path = Path(path) if path else LEDGER_PATH
        self._lock = threading.Lock()
        self._pos = 0
        self._total = 0.0

    def _refresh(self) -> None:
        """Fold in ledger lines appended (by us or another process) since the last read."""
        if not self.path.exists():
            return
        with self.path.open("rb") as f:
            f.seek(self._pos)
            data = f.read()
        end = data.rfind(b"\n") + 1  # ignore a partially written last line
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("purpose") == self.purpose:
                self._total += float(row.get("cost_usd", 0.0))
        self._pos += end

    def total(self) -> float:
        with self._lock:
            self._refresh()
            return self._total

    def check(self) -> None:
        total = self.total()
        if total >= self.cap_usd:
            raise SpendCapExceeded(
                f"{self.purpose} spend ${total:.2f} has reached the cap ${self.cap_usd:.2f} "
                f"(ledger {self.path}); raise the cap explicitly to continue"
            )

    def record(self, model: str, usage: dict, cost_usd: float) -> None:
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "purpose": self.purpose,
            "model": model,
            "usage": usage,
            "cost_usd": cost_usd,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open(
                "a"
            ) as f:  # one write per line: appends from several processes interleave safely
                f.write(json.dumps(row) + "\n")
