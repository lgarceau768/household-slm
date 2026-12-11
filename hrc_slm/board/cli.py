"""final-llm: the roadmap board for the household-slm final project. Stdlib argparse, no network.

Every verb takes --json for agents. Start a session with `final-llm status`, update items with start/note/done
as you work, and end it with `final-llm handoff`. `status` is the only verb that looks outside the board file:
it reads results/*.json and, unless --offline, asks scripts/aws_cost_watch.py about live AWS spend.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

from hrc_slm.board import store
from hrc_slm.board.store import LANES, RUBRIC, STATUSES, BoardError

COLORS = {"todo": "37", "doing": "36", "blocked": "31", "done": "32", "warn": "33;1", "dim": "2", "bold": "1"}
STATUS_ORDER = ("doing", "blocked", "todo", "done")


def _color(on: bool):
    def paint(text: str, kind: str) -> str:
        return f"\033[{COLORS[kind]}m{text}\033[0m" if on else text

    return paint


def _emit(args, data, text: str) -> None:
    print(json.dumps(data, indent=2, sort_keys=True) if args.json else text)


def _line(item: dict, paint, on) -> str:
    due = item["due"] or "-"
    flag = " " + paint("OVERDUE", "warn") if store.is_overdue(item, on) else ""
    deps = (
        f"  after {','.join(item['depends_on'])}" if item["depends_on"] and item["status"] != "done" else ""
    )
    return (
        f"  [{item['status']:<7}] {item['id']:<24} P{item['priority']} due {due}  {item['lane']:<12} "
        f"{item['owner']:<9} {item['title']}{flag}{paint(deps, 'dim')}"
    )


def _countdown(board: dict, on) -> str:
    left = store.days_left(board, on)
    m = store.next_milestone(board, on)
    ms = f"  next milestone: {m['title']} ({m['due']})" if m else ""
    return f"Deadline {board['deadline']}: {left} days left (today {on.isoformat()}).{ms}"


# ---- verbs -----------------------------------------------------------------------------------------------


def cmd_board(args, board, paint) -> int:
    on = store.today()
    groups = {s: [i for i in board["items"] if i["status"] == s] for s in STATUS_ORDER}
    overdue = [i["id"] for i in board["items"] if store.is_overdue(i, on)]
    if args.json:
        _emit(
            args,
            {
                "deadline": board["deadline"],
                "days_left": store.days_left(board, on),
                "next_milestone": store.next_milestone(board, on),
                "overdue": overdue,
                "columns": groups,
            },
            "",
        )
        return 0
    out = [paint(board["title"], "bold"), _countdown(board, on)]
    if overdue:
        out.append(paint(f"OVERDUE: {', '.join(overdue)}", "warn"))
    for s in STATUS_ORDER:
        items = sorted(groups[s], key=lambda i: (i["priority"], i["due"] or "9999", i["id"]))
        out.append("")
        out.append(paint(f"{s.upper()} ({len(items)})", s))
        out.extend(_line(i, paint, on) for i in items)
    print("\n".join(out))
    return 0


def _filtered(board: dict, args) -> list[dict]:
    items = board["items"]
    for field in ("lane", "status", "owner", "rubric"):
        want = getattr(args, field, None)
        if want:
            items = [i for i in items if i[field] == want]
    return items


def cmd_list(args, board, paint) -> int:
    items = _filtered(board, args)
    on = store.today()
    _emit(args, items, "\n".join(_line(i, paint, on) for i in items) or "(no items)")
    return 0


def _show_text(item: dict) -> str:
    out = [f"{item['id']}: {item['title']}"]
    for k in ("status", "lane", "rubric", "owner", "due", "priority"):
        out.append(f"  {k}: {item[k]}")
    out.append(f"  depends_on: {', '.join(item['depends_on']) or '-'}")
    out.append(f"  links: {', '.join(item['links']) or '-'}")
    out.append("  notes:")
    out.extend(f"    {n['at']} [{n['by']}] {n['text']}" for n in item["notes"])
    return "\n".join(out)


def cmd_show(args, board, paint) -> int:
    item = store.get(board, args.id)
    _emit(args, item, _show_text(item))
    return 0


def _mutate(args, fn) -> int:
    path = store.board_path(args.board)
    with store.editing(path) as board:
        item = fn(board)
    _emit(args, item, _show_text(item))
    return 0


def cmd_add(args, board, paint) -> int:
    def fn(b):
        if any(i["id"] == args.id for i in b["items"]):
            raise BoardError(f"item {args.id!r} already exists")
        item = store.normalize_item(
            {
                "id": args.id,
                "title": args.title,
                "lane": args.lane,
                "rubric": args.rubric,
                "owner": args.owner,
                "due": args.due,
                "priority": args.priority,
                "depends_on": [d for d in (args.depends_on or "").split(",") if d],
                "links": args.link or [],
            }
        )
        unknown = [d for d in item["depends_on"] if d not in {i["id"] for i in b["items"]}]
        if unknown:
            raise BoardError(f"unknown dependencies {unknown}")
        store.add_note(item, "added" + (f": {args.note}" if args.note else ""), args.by)
        b["items"].append(item)
        return item

    return _mutate(args, fn)


def _status_verb(status: str):
    def cmd(args, board, paint) -> int:
        def fn(b):
            item = store.get(b, args.id)
            if getattr(args, "owner", None):
                item["owner"] = args.owner
            store.set_status(
                item, status, args.by, getattr(args, "reason", None) or getattr(args, "note", None)
            )
            return item

        return _mutate(args, fn)

    return cmd


def cmd_note(args, board, paint) -> int:
    def fn(b):
        item = store.get(b, args.id)
        store.add_note(item, args.text, args.by)
        for link in args.link or []:
            if link not in item["links"]:
                item["links"].append(link)
        return item

    return _mutate(args, fn)


def cmd_next(args, board, paint) -> int:
    items = store.next_items(board)[: args.limit]
    on = store.today()
    _emit(
        args, items, "\n".join(_line(i, paint, on) for i in items) or "(nothing ready: check blocked items)"
    )
    return 0


def cmd_rubric(args, board, paint) -> int:
    rows = store.rubric_rollup(board)
    text = []
    for r in rows:
        text.append(
            f"{r['section']:<13} {r['name']:<26} {r['points']:>3} pts  {r['done']}/{r['total']} done  {r['pct_done']:>3}%"
        )
        for item_id in r["items"]:
            i = store.get(board, item_id)
            text.append(f"    [{i['status']:<7}] {item_id}")
    _emit(args, rows, "\n".join(text))
    return 0


def aws_facts(root: Path, timeout: int = 60) -> dict:
    """Live, read-only AWS facts from scripts/aws_cost_watch.py; never raises (offline is normal)."""
    script = root / "scripts" / "aws_cost_watch.py"
    if not script.exists():
        return {"available": False, "error": "scripts/aws_cost_watch.py not found"}
    env = {**os.environ, "AWS_PROFILE": os.environ.get("AWS_PROFILE") or "llm_class"}
    cmd = ["uv", "run", "--project", str(root), "--group", "aws", "python", str(script), "--json"]
    try:
        r = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=timeout, env=env, cwd=root
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"available": False, "error": f"{type(e).__name__}: {e}"}
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
        return {"available": False, "error": tail[0][:200]}
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"available": False, "error": "unparseable cost-watch output"}
    endpoints = [x for x in data.get("resources", []) if x.get("kind") == "endpoint"]
    return {
        "available": True,
        "hourly_usd": data.get("hourly_usd", 0.0),
        "endpoints": endpoints,
        "warnings": data.get("warnings", []),
    }


def newest_results(root: Path, n: int = 5) -> list[dict]:
    files = sorted((root / "results").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:n]
    return [
        {
            "file": str(p.relative_to(root)),
            "modified": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="minutes"),
        }
        for p in files
    ]


def cmd_status(args, board, paint) -> int:
    on = store.today()
    root = store.board_path(args.board).resolve().parent.parent
    offline = args.offline or os.environ.get("FINAL_LLM_OFFLINE") == "1"
    aws = {"available": False, "error": "skipped (--offline)"} if offline else aws_facts(root)
    data = {
        "deadline": board["deadline"],
        "days_left": store.days_left(board, on),
        "next_milestone": store.next_milestone(board, on),
        "doing": [i for i in board["items"] if i["status"] == "doing"],
        "blocked": [i for i in board["items"] if i["status"] == "blocked"],
        "overdue": [i["id"] for i in board["items"] if store.is_overdue(i, on)],
        "next": [i["id"] for i in store.next_items(board)[:5]],
        "recent_notes": store.all_notes(board)[-10:],
        "aws": aws,
        "newest_results": newest_results(root),
    }
    if args.json:
        _emit(args, data, "")
        return 0
    out = [paint(board["title"], "bold"), _countdown(board, on)]
    if data["overdue"]:
        out.append(paint(f"OVERDUE: {', '.join(data['overdue'])}", "warn"))
    out.append(paint("\nDOING", "doing"))
    out.extend([_line(i, paint, on) for i in data["doing"]] or ["  (none)"])
    out.append(paint("BLOCKED", "blocked"))
    out.extend([_line(i, paint, on) for i in data["blocked"]] or ["  (none)"])
    out.append(paint("NEXT", "bold") + "  " + (", ".join(data["next"]) or "(nothing ready)"))
    out.append(paint("RECENT NOTES", "bold"))
    out.extend(f"  {n['at']} {n['item']} [{n['by']}] {n['text']}" for n in data["recent_notes"])
    out.append(paint("AWS", "bold"))
    if aws["available"]:
        out.append(f"  live burn about ${aws['hourly_usd']:.2f}/h, {len(aws['endpoints'])} endpoint(s)")
        out.extend(
            f"  endpoint {e['name']} ({e['region']}) {e['status']} ${e['hourly_usd']}/h"
            for e in aws["endpoints"]
        )
        out.extend("  " + paint("WARNING: " + w, "warn") for w in aws["warnings"])
    else:
        out.append(f"  unavailable: {aws['error']}")
    out.append(paint("NEWEST RESULTS", "bold"))
    out.extend([f"  {r['modified']}  {r['file']}" for r in data["newest_results"]] or ["  (none)"])
    print("\n".join(out))
    return 0


def handoff_markdown(board: dict) -> str:
    on = store.today()
    m = store.next_milestone(board, on)
    lines = [
        f"# Handoff: {board['title']} ({on.isoformat()})",
        "",
        "## Goal",
        "",
        board["goal"] or "(no goal set)",
        "",
        f"Deadline **{board['deadline']}** ({store.days_left(board, on)} days left)."
        + (f" Next milestone: **{m['title']}** by {m['due']}." if m else ""),
        "",
        "## State",
        "",
    ]
    counts = {s: sum(i["status"] == s for i in board["items"]) for s in STATUSES}
    lines.append(", ".join(f"{counts[s]} {s}" for s in STATUSES) + f" (of {len(board['items'])} items).")
    lines.append("")
    for s in ("doing", "blocked"):
        for i in board["items"]:
            if i["status"] == s:
                last = i["notes"][-1]["text"] if i["notes"] else ""
                lines.append(
                    f"- **{s}** `{i['id']}` ({i['owner']}, due {i['due']}): {i['title']}. Last: {last}"
                )
    lines += ["", "## Next actions", ""]
    nxt = store.next_items(board)[:7]
    lines += [f"{n}. `{i['id']}` ({i['owner']}, due {i['due']}): {i['title']}" for n, i in enumerate(nxt, 1)]
    if not nxt:
        lines.append("(nothing ready; unblock or finish doing items)")
    lines += ["", "## Risks", ""]
    risks = [f"- {r}" for r in board["risks"]]
    risks += [f"- Overdue: `{i['id']}` (due {i['due']})" for i in board["items"] if store.is_overdue(i, on)]
    risks += [
        f"- Blocked: `{i['id']}`: {i['notes'][-1]['text'] if i['notes'] else ''}"
        for i in board["items"]
        if i["status"] == "blocked"
    ]
    lines += risks or ["- none recorded"]
    lines += ["", "## Recent notes", ""]
    lines += [f"- {n['at']} `{n['item']}` [{n['by']}] {n['text']}" for n in store.all_notes(board)[-10:]]
    lines += [
        "",
        "Run `final-llm status` to start, `final-llm start|note|done ID` while working, `final-llm handoff` to end.",
    ]
    return "\n".join(lines)


def cmd_handoff(args, board, paint) -> int:
    md = handoff_markdown(board)
    _emit(args, {"markdown": md}, md)
    return 0


def cmd_log(args, board, paint) -> int:
    notes = store.all_notes(board)[-args.limit :]
    _emit(args, notes, "\n".join(f"{n['at']} {n['item']:<24} [{n['by']}] {n['text']}" for n in notes))
    return 0


# ---- parser ----------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable output")
    common.add_argument("--board", help="board file (default board/board.yaml or $FINAL_LLM_BOARD)")
    common.add_argument("--by", default=os.environ.get("FINAL_LLM_WHO", "cli"), help="who is writing (notes)")
    common.add_argument("--no-color", action="store_true")

    ap = argparse.ArgumentParser(
        prog="final-llm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="verb", required=True)

    def verb(name, fn, help_):
        p = sub.add_parser(name, parents=[common], help=help_)
        p.set_defaults(fn=fn)
        return p

    verb("board", cmd_board, "kanban view with deadline countdown")
    p = verb("list", cmd_list, "list items with filters")
    p.add_argument("--lane", choices=LANES)
    p.add_argument("--status", choices=STATUSES)
    p.add_argument("--owner")
    p.add_argument("--rubric", choices=tuple(RUBRIC))
    verb("show", cmd_show, "one item with its notes").add_argument("id")
    p = verb("add", cmd_add, "add an item")
    p.add_argument("id")
    p.add_argument("title")
    p.add_argument("--lane", choices=LANES, required=True)
    p.add_argument("--rubric", choices=tuple(RUBRIC), required=True)
    p.add_argument("--owner", default="agent")
    p.add_argument("--due")
    p.add_argument("--priority", type=int, default=2, choices=(1, 2, 3))
    p.add_argument("--depends-on", help="comma-separated ids")
    p.add_argument("--link", action="append")
    p.add_argument("--note")
    p = verb("start", _status_verb("doing"), "mark an item doing")
    p.add_argument("id")
    p.add_argument("--owner")
    p.add_argument("--note")
    p = verb("done", _status_verb("done"), "mark an item done")
    p.add_argument("id")
    p.add_argument("--note")
    p = verb("block", _status_verb("blocked"), "mark an item blocked")
    p.add_argument("id")
    p.add_argument("--reason", required=True)
    p = verb("note", cmd_note, "append a timestamped note")
    p.add_argument("id")
    p.add_argument("text")
    p.add_argument("--link", action="append")
    verb("next", cmd_next, "ready todo items by priority").add_argument("--limit", type=int, default=5)
    verb("rubric", cmd_rubric, "progress per rubric section")
    verb("status", cmd_status, "one-screen briefing (+ live AWS/results facts)").add_argument(
        "--offline", action="store_true", help="skip the AWS cost watch"
    )
    verb("handoff", cmd_handoff, "markdown brief for the next session")
    verb("log", cmd_log, "recent notes and status changes").add_argument("--limit", type=int, default=20)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paint = _color(
        sys.stdout.isatty() and not args.no_color and not args.json and "NO_COLOR" not in os.environ
    )
    try:
        board = store.load(store.board_path(args.board))
        return args.fn(args, board, paint)
    except BoardError as e:
        if args.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"final-llm: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
