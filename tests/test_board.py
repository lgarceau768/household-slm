"""Offline tests for the final-llm roadmap board and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hrc_slm.board import cli, store
from hrc_slm.board.store import BoardError

BOARD = """
title: test board
goal: ship it
deadline: 2026-12-30
milestones:
  - {id: m2, title: Second, due: 2026-12-20}
  - {id: m1, title: First, due: 2026-12-12}
risks: [endpoints cost money]
items:
  - {id: b, title: Bee, lane: agent, rubric: I.model, status: todo, owner: agent, due: 2026-12-15, priority: 1, depends_on: [a]}
  - {id: a, title: Ay, lane: eval, rubric: I.model, status: doing, owner: operator, due: 2026-12-11, priority: 2}
  - {id: c, title: Cee, lane: docs, rubric: III.docs, status: todo, owner: agent, due: 2026-12-20, priority: 2}
  - {id: d, title: Dee, lane: infra, rubric: II.env, status: done, owner: agent, due: 2026-12-09, priority: 1}
  - {id: e, title: Eee, lane: demo, rubric: III.demo, status: todo, owner: agent, due: 2026-12-18, priority: 1, depends_on: [d]}
"""


@pytest.fixture
def board_file(tmp_path, monkeypatch):
    p = tmp_path / "board" / "board.yaml"
    p.parent.mkdir()
    p.write_text(BOARD)
    monkeypatch.setenv("FINAL_LLM_BOARD", str(p))
    monkeypatch.setenv("FINAL_LLM_TODAY", "2026-12-12")
    monkeypatch.setenv("FINAL_LLM_NOW", "2026-12-12T10:00:00-05:00")
    monkeypatch.setenv("FINAL_LLM_WHO", "tester")
    monkeypatch.setenv("FINAL_LLM_OFFLINE", "1")
    return p


def run(capsys, *argv) -> tuple[int, str]:
    code = cli.main(list(argv))
    return code, capsys.readouterr().out


def run_json(capsys, *argv):
    code, out = run(capsys, *argv, "--json")
    assert code == 0, out
    return json.loads(out)


# ---- store -------------------------------------------------------------------------------------------------


def test_parse_normalizes_dates_and_sorts(board_file):
    b = store.load(board_file)
    assert [i["id"] for i in b["items"]] == ["a", "b", "c", "d", "e"]
    assert b["deadline"] == "2026-12-30"
    assert [m["id"] for m in b["milestones"]] == ["m1", "m2"]
    assert b["items"][0]["due"] == "2026-12-11"


@pytest.mark.parametrize(
    "bad",
    [
        "items: [{id: x, lane: nope}]",
        "items: [{id: x, status: nope}]",
        "items: [{id: x, rubric: IV.fun}]",
        "items: [{id: x}, {id: x}]",
        "items: [{id: x, depends_on: [ghost]}]",
        "items: [{id: x, due: not-a-date}]",
    ],
)
def test_parse_rejects_bad_boards(bad):
    with pytest.raises((BoardError, ValueError)):
        store.parse(bad)


def test_dump_roundtrip_is_stable(board_file):
    b = store.load(board_file)
    once = store.dump(b)
    assert store.dump(store.parse(once)) == once


def test_save_is_atomic_and_leaves_no_temp_files(board_file, monkeypatch):
    b = store.load(board_file)
    before = board_file.read_text()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(store.os, "replace", boom)
    with pytest.raises(OSError):
        store.save(board_file, b)
    assert board_file.read_text() == before
    assert sorted(p.name for p in board_file.parent.iterdir()) == ["board.yaml"]


def test_save_refuses_unreadable_board(board_file):
    b = store.load(board_file)
    b["items"][0]["lane"] = "nope"
    with pytest.raises(BoardError):
        store.save(board_file, b)


def test_next_respects_dependencies_and_priority(board_file):
    b = store.load(board_file)
    assert [i["id"] for i in store.next_items(b)] == ["e", "c"]  # b waits on a
    store.get(b, "a")["status"] = "done"
    assert [i["id"] for i in store.next_items(b)] == ["b", "e", "c"]


def test_blocked_items_are_not_next(board_file):
    b = store.load(board_file)
    store.get(b, "e")["status"] = "blocked"
    assert [i["id"] for i in store.next_items(b)] == ["c"]


def test_rubric_rollup(board_file):
    rows = {r["section"]: r for r in store.rubric_rollup(store.load(board_file))}
    assert rows["I.model"]["total"] == 2 and rows["I.model"]["pct_done"] == 0
    assert rows["II.env"]["pct_done"] == 100 and rows["II.env"]["points"] == 15
    assert rows["II.pipeline"]["total"] == 0
    assert sum(r["points"] for r in rows.values()) == 100


def test_overdue(board_file):
    b = store.load(board_file)
    on = store.today()
    assert store.is_overdue(store.get(b, "a"), on)
    assert not store.is_overdue(store.get(b, "d"), on)  # done items are never overdue


# ---- CLI verbs ---------------------------------------------------------------------------------------------


def test_board_text_and_json(board_file, capsys):
    code, out = run(capsys, "board")
    assert code == 0
    assert "18 days left" in out and "OVERDUE: a" in out
    assert out.index("DOING") < out.index("TODO") < out.index("DONE")
    assert "\033[" not in out  # not a TTY: no color
    data = run_json(capsys, "board")
    assert data["days_left"] == 18 and data["overdue"] == ["a"]
    assert [i["id"] for i in data["columns"]["todo"]] == ["b", "c", "e"]
    assert data["next_milestone"]["id"] == "m1"


def test_list_filters(board_file, capsys):
    assert [i["id"] for i in run_json(capsys, "list", "--status", "todo")] == ["b", "c", "e"]
    assert [i["id"] for i in run_json(capsys, "list", "--lane", "docs")] == ["c"]
    assert [i["id"] for i in run_json(capsys, "list", "--owner", "operator")] == ["a"]
    assert [i["id"] for i in run_json(capsys, "list", "--rubric", "I.model", "--status", "todo")] == ["b"]


def test_show(board_file, capsys):
    assert run_json(capsys, "show", "b")["depends_on"] == ["a"]
    code, out = run(capsys, "show", "b")
    assert "b: Bee" in out
    code, out = run(capsys, "show", "zzz", "--json")
    assert code == 2 and "no item" in json.loads(out)["error"]


def test_add(board_file, capsys):
    item = run_json(
        capsys,
        "add",
        "f",
        "Eff",
        "--lane",
        "eval",
        "--rubric",
        "I.innovation",
        "--due",
        "2026-12-21",
        "--depends-on",
        "a,c",
        "--link",
        "results/x.json",
        "--note",
        "why",
    )
    assert item["depends_on"] == ["a", "c"] and item["links"] == ["results/x.json"]
    assert item["notes"][0] == {"at": "2026-12-12T10:00:00-05:00", "by": "tester", "text": "added: why"}
    assert "f" in [i["id"] for i in store.load(board_file)["items"]]
    code, _ = run(capsys, "add", "f", "dup", "--lane", "eval", "--rubric", "I.model")
    assert code == 2
    code, _ = run(capsys, "add", "g", "G", "--lane", "eval", "--rubric", "I.model", "--depends-on", "ghost")
    assert code == 2


def test_start_done_block_note(board_file, capsys):
    item = run_json(capsys, "start", "c", "--owner", "session-2")
    assert item["status"] == "doing" and item["owner"] == "session-2"
    item = run_json(capsys, "block", "c", "--reason", "AWS token expired")
    assert item["status"] == "blocked"
    assert item["notes"][-1]["text"] == "status doing -> blocked: AWS token expired"
    item = run_json(capsys, "note", "c", "refreshed creds", "--link", "docs/x.md")
    assert item["notes"][-1]["text"] == "refreshed creds" and item["links"] == ["docs/x.md"]
    item = run_json(capsys, "done", "c", "--note", "shipped")
    assert item["status"] == "done"
    saved = store.get(store.load(board_file), "c")
    assert [n["text"] for n in saved["notes"]] == [
        "status todo -> doing",
        "status doing -> blocked: AWS token expired",
        "refreshed creds",
        "status blocked -> done: shipped",
    ]


def test_block_requires_reason(board_file):
    with pytest.raises(SystemExit):
        cli.main(["block", "c"])


def test_next_verb(board_file, capsys):
    assert [i["id"] for i in run_json(capsys, "next")] == ["e", "c"]
    run(capsys, "done", "a")
    assert [i["id"] for i in run_json(capsys, "next", "--limit", "1")] == ["b"]


def test_rubric_verb(board_file, capsys):
    rows = run_json(capsys, "rubric")
    assert rows[0]["section"] == "I.model" and rows[0]["items"] == ["a", "b"]
    code, out = run(capsys, "rubric")
    assert code == 0
    assert "II.env" in out and "100%" in out


def test_log_verb(board_file, capsys):
    run(capsys, "note", "a", "first")
    run(capsys, "note", "b", "second")
    notes = run_json(capsys, "log", "--limit", "1")
    assert notes == [{"at": "2026-12-12T10:00:00-05:00", "by": "tester", "item": "b", "text": "second"}]


def test_handoff(board_file, capsys):
    run(capsys, "block", "c", "--reason", "waiting on operator")
    md = run_json(capsys, "handoff")["markdown"]
    assert md.startswith("# Handoff: test board")
    for section in ("## Goal", "ship it", "## State", "## Next actions", "## Risks", "## Recent notes"):
        assert section in md
    assert "endpoints cost money" in md
    assert "Overdue: \x60a\x60" in md and "Blocked: \x60c\x60" in md
    assert "1. \x60e\x60" in md


def test_status_offline(board_file, capsys, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "old.json").write_text("{}")
    os.utime(results / "old.json", (1, 1))
    (results / "new.json").write_text("{}")
    data = run_json(capsys, "status")
    assert data["days_left"] == 18
    assert [i["id"] for i in data["doing"]] == ["a"]
    assert data["aws"]["available"] is False
    assert [r["file"] for r in data["newest_results"]] == ["results/new.json", "results/old.json"]
    code, out = run(capsys, "status")
    assert code == 0
    assert "AWS" in out and "unavailable" in out and "results/new.json" in out


def test_status_uses_cost_watch_when_online(board_file, capsys, monkeypatch):
    monkeypatch.delenv("FINAL_LLM_OFFLINE")
    fake = {
        "available": True,
        "hourly_usd": 1.52,
        "warnings": ["idle"],
        "endpoints": [{"name": "hrc-slm", "region": "us-west-2", "status": "InService", "hourly_usd": 1.52}],
    }
    monkeypatch.setattr(cli, "aws_facts", lambda root: fake)
    code, out = run(capsys, "status")
    assert code == 0
    assert "$1.52/h" in out and "hrc-slm" in out and "WARNING: idle" in out


def test_aws_facts_degrades_gracefully(tmp_path, monkeypatch):
    assert cli.aws_facts(tmp_path)["available"] is False  # no script
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "aws_cost_watch.py").write_text("")

    class R:
        returncode, stdout, stderr = (
            1,
            "",
            "botocore.exceptions.NoCredentialsError: Unable to locate credentials",
        )

    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: R())
    assert "NoCredentials" in cli.aws_facts(tmp_path)["error"]

    class OK:
        returncode, stderr = 0, ""
        stdout = json.dumps({"hourly_usd": 0.0, "warnings": [], "resources": [{"kind": "s3"}]})

    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: OK())
    assert cli.aws_facts(tmp_path) == {"available": True, "hourly_usd": 0.0, "endpoints": [], "warnings": []}


def test_missing_board(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FINAL_LLM_BOARD", str(tmp_path / "nope.yaml"))
    assert cli.main(["board"]) == 2


def test_repo_board_is_valid():
    board = store.load(Path(store.DEFAULT_PATH))
    assert board["deadline"] == "2026-12-30"
    assert {i["lane"] for i in board["items"]} >= {
        "categorize",
        "agent",
        "infra",
        "eval",
        "docs",
        "demo",
        "presentation",
    }
    assert all(r["total"] > 0 for r in store.rubric_rollup(board))
