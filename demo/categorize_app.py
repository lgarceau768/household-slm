"""Categorization showcase web page: the tuned Qwen3.5-9B on SageMaker vs Claude on Bedrock, one transaction at a time.

Replaces step 1 of the terminal demo (demo.side_by_side) during the live talk. SYNTHETIC data only: the household comes
from hrc_slm.tools.household (test seed, never used in training); nothing private is read. The SageMaker endpoint must be
on (uv run hrc-demo up) and bills hourly; Bedrock calls are billed per token and go to the spend ledger (purpose "demo").

    AWS_PROFILE=llm_class uv run --group aws --group demo streamlit run demo/categorize_app.py -- --region us-east-2 --endpoint hrc-slm-demo
    uv run --group demo streamlit run demo/categorize_app.py -- --dry-run     # offline rehearsal, fake arms, no network

Arguments after the bare "--" are ours: --endpoint, --region (SageMaker), --bedrock-region, --profile, --household,
--arms (default: the tuned endpoint, Haiku and Sonnet with JSON output), --dry-run.
The core (run_arms, Scoreboard, transaction_queue) has no Streamlit import and is unit-tested offline.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)  # streamlit puts demo/ on sys.path, not the repo root

from demo import side_by_side as sbs
from hrc_slm.eval.arms import Completion
from hrc_slm.prompts import categorize_system, parse_categorize_output, render_categorize_user
from hrc_slm.tools.household import generate_household

DEFAULT_ENDPOINT = "hrc-slm-demo"
DEFAULT_REGION = "us-east-2"
QUEUE_EXTRA = 40  # other synthetic merchants after the held-back demo rows


def default_arm_specs(endpoint: str) -> list[str]:
    return [f"sagemaker:{endpoint}", "bedrock:claude-haiku-5-5?json", "bedrock:claude-sonnet-5-5?json"]


def is_tuned(arm_name: str) -> bool:
    return "sagemaker:" in arm_name


# ---------------------------------------------------------------- the transaction queue
def transaction_queue(state: dict, n_held: int = 5, n_extra: int = QUEUE_EXTRA) -> list[dict]:
    """Held-back demo rows first, then other synthetic spend rows from distinct merchants.

    Items: {"source", "description", "expected": {merchant_group, category, subcategory, kind}, "input": model input}.
    """
    held = sbs.demo_transactions(state, n_held)
    seen = {r["id"] for r in held}
    seen_merchants = {r["merchant_group"] for r in held}
    rest: list[dict] = []
    for r in sorted(state["transactions"], key=lambda r: (r["date"], r["id"])):
        if r["kind"] != "spend" or not r["brand"] or r["id"] in seen:
            continue
        if r["merchant_group"] in seen_merchants:
            continue
        seen_merchants.add(r["merchant_group"])
        rest.append(r)
    rows = [("held-back demo", r) for r in held] + [("other synthetic", r) for r in rest[:n_extra]]
    return [
        {
            "source": src,
            "description": r["description"],
            "expected": {k: r[k] for k in sbs.LABEL_KEYS},
            "input": sbs.categorize_input(r, state),
        }
        for src, r in rows
    ]


def custom_item(description: str, amount: float, account_kind: str) -> dict:
    """A typed row: no expected label. account_kind is "credit" or "checking" (depository)."""
    return {
        "source": "custom",
        "description": description.strip(),
        "expected": None,
        "input": {"description": description.strip(), "amount": amount, "account_kind": account_kind},
    }


# ---------------------------------------------------------------- calling the arms
def _call_arm(arm, system: str, user: str, want: dict | None) -> dict:
    row: dict = {
        "arm": arm.name,
        "tuned": is_tuned(arm.name),
        "ok": None,
        "category": "",
        "subcategory": "",
        "kind": "",
        "latency_s": 0.0,
        "cost_usd": 0.0,
        "raw": "",
        "error": "",
    }
    t0 = time.perf_counter()
    try:
        c: Completion = arm.complete(system, user)
    except Exception as e:  # noqa: BLE001 an endpoint that is off must show in its row, not crash the page
        row["latency_s"] = time.perf_counter() - t0
        row["error"] = f"{type(e).__name__}: {e}"[:300]
        return row
    got = parse_categorize_output(c.text)
    row.update(raw=c.text, latency_s=c.latency_s, cost_usd=c.cost_usd)
    if got:
        row.update(category=got["category"], subcategory=got["subcategory"], kind=got["kind"])
    else:
        row["error"] = "invalid reply (not the categorize JSON)"
    if want is not None:
        row["ok"] = sbs.grade_categorize(got, want)
    return row


def run_arms(arms: list, item: dict) -> dict:
    """Call every arm in parallel on one item; returns {"system", "user", "rows"} with one row per arm, in arm order.
    Never raises for an arm failure."""
    system = categorize_system()
    user = render_categorize_user(item["input"])
    if not arms:
        return {"system": system, "user": user, "rows": []}
    with ThreadPoolExecutor(max_workers=len(arms)) as pool:
        futures = [pool.submit(_call_arm, a, system, user, item["expected"]) for a in arms]
        rows = [f.result() for f in futures]
    return {"system": system, "user": user, "rows": rows}


# ---------------------------------------------------------------- running scoreboard
@dataclass
class ArmScore:
    tried: int = 0  # rows this arm was called on
    answered: int = 0  # calls that returned a reply (no transport error)
    graded: int = 0  # answered rows that had an expected label
    correct: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    errors: int = 0


@dataclass
class Scoreboard:
    rows_tried: int = 0
    arms: dict[str, ArmScore] = field(default_factory=dict)

    def add(self, rows: list[dict]) -> None:
        self.rows_tried += 1
        for r in rows:
            s = self.arms.setdefault(r["arm"], ArmScore())
            s.tried += 1
            if r["error"] and not r["raw"]:
                s.errors += 1
                continue
            s.answered += 1
            s.latency_s += r["latency_s"]
            s.cost_usd += r["cost_usd"]
            if r["ok"] is not None:
                s.graded += 1
                s.correct += bool(r["ok"])
            if r["error"]:
                s.errors += 1

    def table(self) -> list[dict]:
        out = []
        for name, s in self.arms.items():
            out.append(
                {
                    "arm": name,
                    "rows": s.tried,
                    "accuracy": f"{s.correct}/{s.graded} ({100 * s.correct / s.graded:.0f}%)"
                    if s.graded
                    else "n/a",
                    "mean latency": f"{s.latency_s / s.answered:.2f}s" if s.answered else "n/a",
                    "total $": sbs.usd(s.cost_usd),
                    "$ per 1,000 calls": f"${1000 * s.cost_usd / s.answered:.2f}" if s.answered else "n/a",
                    "errors": s.errors,
                }
            )
        return out


# ---------------------------------------------------------------- arms and arguments
class FailedArm:
    """An arm that could not be built (bad spec, missing boto3): every call reports why, in its own row."""

    def __init__(self, name: str, error: Exception):
        self.name, self.error = name, error

    def complete(self, system: str, user: str) -> Completion:
        raise RuntimeError(f"arm unavailable: {type(self.error).__name__}: {self.error}")


def build_arms(specs: list[str], args, state: dict) -> list:
    if args.dry_run:
        labels = {r["description"]: {k: r[k] for k in sbs.LABEL_KEYS} for r in state["transactions"]}
        tasks = sbs.demo_tasks(state)
        return [sbs.ScriptedArm(s, labels, tasks) for s in specs]
    arms = []
    for s in specs:
        try:
            arms.append(sbs.make_arms([s], args.region, args.bedrock_region, args.profile)[0])
        except Exception as e:  # noqa: BLE001 a bad spec shows in its own row
            arms.append(FailedArm(s, e))
    return arms


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="categorize_app", description=__doc__)
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="SageMaker endpoint name")
    p.add_argument("--region", default=DEFAULT_REGION, help="SageMaker region")
    p.add_argument("--bedrock-region", default="us-east-1")
    p.add_argument("--profile", help="AWS profile (default: env AWS_PROFILE)")
    p.add_argument("--household", type=int, default=sbs.DEMO_SEED, help="test-split household seed")
    p.add_argument(
        "--arms", nargs="+", help="arm specs (default: tuned endpoint, Haiku, Sonnet, both with ?json)"
    )
    p.add_argument("--dry-run", action="store_true", help="fake arms, no network: rehearse offline")
    args, _ = p.parse_known_args(argv)
    bad = [s for s in args.arms or [] if not s.startswith(("sagemaker:", "bedrock:claude-"))]
    if bad:
        p.error(f"only sagemaker: and bedrock:claude-* arms are allowed in the page, got {bad}")
    return args


# ---------------------------------------------------------------- the page
def render(argv: list[str] | None = None) -> None:
    import streamlit as st

    args = parse_args(sys.argv[1:] if argv is None else argv)
    st.set_page_config(page_title="Categorization: tuned Qwen3.5-9B vs Claude", layout="wide")
    st.title("Categorization: tuned Qwen3.5-9B vs Claude")
    st.warning(
        "Synthetic data only. The SageMaker endpoint must be on (uv run hrc-demo up) and bills hourly. "
        "Bedrock calls bill per token." + ("  DRY RUN: fake arms, no network." if args.dry_run else "")
    )

    with st.sidebar:
        st.header("Setup")
        # Endpoint, region and arms are fixed at launch (argv), never editable in the page: the page runs with the
        # operator's AWS credentials, so a web-editable arm spec would let a visitor call any model or URL with them.
        specs = list(args.arms or default_arm_specs(args.endpoint))
        st.caption(f"Endpoint: {args.endpoint} ({args.region})")
        st.caption("Arms: " + ", ".join(specs))
        seed = int(st.number_input("Household seed (test range)", value=args.household, step=1))
        if st.button("Reset scoreboard and queue"):
            for k in ("board", "pos", "last", "scored", "custom_n"):
                st.session_state.pop(k, None)

    @st.cache_resource
    def household(seed: int):
        state = generate_household(seed, "test")
        return state, transaction_queue(state)

    @st.cache_resource
    def arms_for(
        specs: tuple[str, ...], region: str, bedrock_region: str, profile: str | None, dry: bool, seed: int
    ):
        return build_arms(list(specs), args, household(seed)[0])

    _state, queue = household(seed)
    arms = arms_for(tuple(specs), args.region, args.bedrock_region, args.profile, args.dry_run, seed)
    ss = st.session_state
    ss.setdefault("board", Scoreboard())
    ss.setdefault("pos", -1)
    ss.setdefault("scored", set())
    ss.setdefault("custom_n", 0)

    st.subheader("Transaction")
    tab_next, tab_custom = st.tabs(["Next synthetic transaction", "Type your own"])
    with tab_next:
        if st.button("Next synthetic transaction"):
            ss["pos"] = (ss["pos"] + 1) % len(queue)
            ss["item"], ss["item_key"] = queue[ss["pos"]], f"q{ss['pos']}"
            ss.pop("last", None)
    with tab_custom, st.form("custom"):
        desc = st.text_input("Description", "TRADER JOES #123 CHARLOTTE NC")
        amount = st.number_input("Amount (negative = money out)", value=-42.10, step=1.0)
        kind = st.selectbox("Account type", ["credit", "depository"])
        if st.form_submit_button("Use this row"):
            ss["custom_n"] += 1
            ss["item"] = custom_item(desc, float(amount), "credit" if kind == "credit" else "checking")
            ss["item_key"] = f"c{ss['custom_n']}"
            ss.pop("last", None)

    item = ss.get("item")
    if item is None:
        st.info("Press 'Next synthetic transaction' or type a row.")
    else:
        inp, want = item["input"], item["expected"]
        c1, c2, c3, c4 = st.columns([4, 1, 1, 3])
        c1.text(f"description: {item['description']}")
        c2.text(f"amount: {inp['amount']}")
        c3.text(f"account: {inp['account_kind']}")
        c4.text(
            "expected: "
            + (f"{want['category']} / {want['subcategory']} ({want['kind']})" if want else "n/a")
            + f"   [{item['source']}]"
        )
        if st.button("Categorize", type="primary"):
            with st.spinner(f"Calling {len(arms)} arms in parallel"):
                ss["last"] = run_arms(arms, item)
            if ss["item_key"] not in ss["scored"]:
                ss["scored"].add(ss["item_key"])
                ss["board"].add(ss["last"]["rows"])

    last = ss.get("last")
    if last:
        st.subheader("Results")
        for r in last["rows"]:
            with st.container(border=r["tuned"]):
                a, b, c, d, e = st.columns([3, 5, 1, 1, 1])
                a.text(("TUNED  " if r["tuned"] else "") + r["arm"])
                if r["error"] and not r["category"]:
                    b.text("ERROR: " + r["error"])
                else:
                    b.text(f"{r['category']} / {r['subcategory']} ({r['kind']})")
                c.text("n/a" if r["ok"] is None else ("OK" if r["ok"] else "MISS"))
                d.text(f"{r['latency_s']:.2f}s")
                e.text(sbs.usd(r["cost_usd"]))
        with st.expander("Exact prompt and raw replies"):
            st.caption("System prompt")
            st.code(last["system"], language=None)
            st.caption("User message")
            st.code(last["user"], language=None)
            for r in last["rows"]:
                st.caption(r["arm"])
                st.code(r["raw"] or "(no reply) " + r["error"], language=None)

    st.subheader("Scoreboard")
    board: Scoreboard = ss["board"]
    st.text(f"rows tried: {board.rows_tried}")
    if board.arms:
        st.dataframe(board.table(), hide_index=True)


if __name__ == "__main__":
    render()
