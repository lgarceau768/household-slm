"""The final-project roadmap board: a tracked, human-readable YAML file plus pure functions over it.

The file is board/board.yaml at the repo root (override with FINAL_LLM_BOARD or --board). Writes take a lock,
write a temp file in the same directory and rename it over the original, so a reader never sees half a file.
Items are kept sorted by id and keys sorted, so diffs stay small.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import os
import tempfile
from pathlib import Path

import yaml

LANES = ("categorize", "agent", "infra", "eval", "docs", "demo", "presentation")
STATUSES = ("todo", "doing", "blocked", "done")
RUBRIC = {
    "I.model": ("Model functionality", 20),
    "I.innovation": ("Innovation & creativity", 20),
    "II.env": ("Environment setup", 15),
    "II.pipeline": ("Inference pipeline", 15),
    "III.docs": ("Technical documentation", 15),
    "III.demo": ("Demo & presentation", 15),
}
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "board" / "board.yaml"


class BoardError(Exception):
    pass


def board_path(explicit: str | None = None) -> Path:
    return Path(explicit or os.environ.get("FINAL_LLM_BOARD") or DEFAULT_PATH)


def today() -> dt.date:
    forced = os.environ.get("FINAL_LLM_TODAY")
    return dt.date.fromisoformat(forced) if forced else dt.date.today()


def now_stamp() -> str:
    forced = os.environ.get("FINAL_LLM_NOW")
    if forced:
        return forced
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _norm(value):
    """YAML turns bare dates into date objects; keep everything as plain strings."""
    if isinstance(value, dt.datetime | dt.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_norm(v) for v in value]
    return value


def normalize_item(item: dict) -> dict:
    out = {
        "id": item["id"],
        "title": item.get("title", ""),
        "lane": item.get("lane", "eval"),
        "rubric": item.get("rubric", "I.model"),
        "status": item.get("status", "todo"),
        "owner": item.get("owner", "agent"),
        "due": item.get("due"),
        "priority": int(item.get("priority", 2)),
        "depends_on": list(item.get("depends_on") or []),
        "notes": list(item.get("notes") or []),
        "links": list(item.get("links") or []),
    }
    validate_item(out)
    return out


def validate_item(item: dict) -> None:
    if item["lane"] not in LANES:
        raise BoardError(f"{item['id']}: lane {item['lane']!r} not in {LANES}")
    if item["status"] not in STATUSES:
        raise BoardError(f"{item['id']}: status {item['status']!r} not in {STATUSES}")
    if item["rubric"] not in RUBRIC:
        raise BoardError(f"{item['id']}: rubric {item['rubric']!r} not in {tuple(RUBRIC)}")
    if item["due"]:
        dt.date.fromisoformat(item["due"])


def parse(text: str) -> dict:
    raw = _norm(yaml.safe_load(text) or {})
    board = {
        "title": raw.get("title", "Final project board"),
        "goal": raw.get("goal", ""),
        "deadline": raw.get("deadline", "2026-12-30"),
        "milestones": sorted(raw.get("milestones") or [], key=lambda m: (m["due"], m["id"])),
        "risks": list(raw.get("risks") or []),
        "items": [normalize_item(i) for i in raw.get("items") or []],
    }
    ids = [i["id"] for i in board["items"]]
    if len(ids) != len(set(ids)):
        raise BoardError("duplicate item ids")
    for i in board["items"]:
        missing = [d for d in i["depends_on"] if d not in ids]
        if missing:
            raise BoardError(f"{i['id']}: depends on unknown {missing}")
    board["items"].sort(key=lambda i: i["id"])
    return board


def dump(board: dict) -> str:
    data = dict(board)
    data["items"] = sorted(board["items"], key=lambda i: i["id"])
    return yaml.safe_dump(data, sort_keys=True, allow_unicode=True, width=1000, default_flow_style=False)


def load(path: Path) -> dict:
    if not path.exists():
        raise BoardError(f"no board at {path}")
    return parse(path.read_text())


def save(path: Path, board: dict) -> None:
    text = dump(board)
    parse(text)  # never write something we cannot read back
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".board-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


@contextlib.contextmanager
def editing(path: Path):
    """Lock, load, yield the board, then save it atomically (other sessions may write at the same time)."""
    lock = path.with_name(path.name + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            board = load(path)
            yield board
            save(path, board)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def get(board: dict, item_id: str) -> dict:
    for i in board["items"]:
        if i["id"] == item_id:
            return i
    raise BoardError(f"no item {item_id!r}")


def add_note(item: dict, text: str, by: str) -> dict:
    note = {"at": now_stamp(), "by": by, "text": text}
    item["notes"].append(note)
    return note


def set_status(item: dict, status: str, by: str, reason: str | None = None) -> None:
    if status not in STATUSES:
        raise BoardError(f"bad status {status!r}")
    old = item["status"]
    item["status"] = status
    add_note(item, f"status {old} -> {status}" + (f": {reason}" if reason else ""), by)


def is_overdue(item: dict, on: dt.date) -> bool:
    return item["status"] != "done" and bool(item["due"]) and dt.date.fromisoformat(item["due"]) < on


def next_items(board: dict) -> list[dict]:
    """Unblocked todo items whose dependencies are all done, by priority then due date."""
    done = {i["id"] for i in board["items"] if i["status"] == "done"}
    ready = [i for i in board["items"] if i["status"] == "todo" and all(d in done for d in i["depends_on"])]
    return sorted(ready, key=lambda i: (i["priority"], i["due"] or "9999", i["id"]))


def rubric_rollup(board: dict) -> list[dict]:
    rows = []
    for key, (name, points) in RUBRIC.items():
        items = [i for i in board["items"] if i["rubric"] == key]
        done = sum(i["status"] == "done" for i in items)
        rows.append(
            {
                "section": key,
                "name": name,
                "points": points,
                "items": [i["id"] for i in items],
                "done": done,
                "total": len(items),
                "pct_done": round(100 * done / len(items)) if items else 0,
            }
        )
    return rows


def all_notes(board: dict) -> list[dict]:
    notes = [{"item": i["id"], **n} for i in board["items"] for n in i["notes"]]
    return sorted(notes, key=lambda n: (n["at"], n["item"]))


def days_left(board: dict, on: dt.date) -> int:
    return (dt.date.fromisoformat(board["deadline"]) - on).days


def next_milestone(board: dict, on: dt.date) -> dict | None:
    return next((m for m in board["milestones"] if dt.date.fromisoformat(m["due"]) >= on), None)
