"""Two deck charts that include the 9B v3.1 (no model calls; saved results only).

    uv run --with matplotlib python scripts/fig_headline.py

acc_misata1_v31: category accuracy on the external Misata set, from results/external/stats_misata1_v31.json.
cost_vs_accuracy_v31: measured cost per 1,000 against quality, both jobs. Claude is measured tokens at list price;
self-hosted is measured endpoint time at the instance price, the same basis as the per-arm cost slide.
Agent points are pipeline v3 and grader v3, test plus held-out (600 tasks); 95% intervals resample households.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import figures as f

V31 = "sagemaker:hrc-slm-qwen35-9b-v31s"
AGENT = {
    "bedrock:claude-haiku-5-5": ("v3/agent_bedrock-claude-haiku-5-5_test_v3nr", "v3/agent_bedrock-claude-haiku-5-5_test_heldout_v3nr"),
    "bedrock:claude-sonnet-5-5": ("v3/agent_bedrock-claude-sonnet-5-5_test_v3nr", "v3/agent_bedrock-claude-sonnet-5-5_test_heldout_v3full"),
    "sagemaker:hrc-slm-tuned-qwen35-v3": ("v3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_v3", "v3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_heldout_v3"),
    V31: ("v31/agent_sagemaker-hrc-slm-qwen35-9b-v31s_test_v31", "v31/agent_sagemaker-hrc-slm-qwen35-9b-v31s_test_heldout_v31"),
}  # fmt: skip
SYNTH = {
    "bedrock:claude-haiku-5-5": "bedrock-claude-haiku-5-5",
    "sagemaker:hrc-slm-tuned-v2": "sagemaker-hrc-slm-tuned-v2",
    "sagemaker:hrc-slm-tuned-qwen35-v3": "sagemaker-hrc-slm-tuned-qwen35-v3",
    V31: "sagemaker-hrc-slm-qwen35-9b-v31s",
}

# label offsets in points, so names do not overlap
OFFSET = {
    "categorize": {
        "sagemaker:hrc-slm-tuned-v2": (-12, 0, "right"),
        "sagemaker:hrc-slm-tuned-qwen35-v3": (-12, 12, "right"),
        V31: (14, -4, "left"),
    },
    "agent": {
        "bedrock:claude-haiku-5-5": (-12, 0, "right"),
        "sagemaker:hrc-slm-tuned-qwen35-v3": (12, -8, "left"),
        V31: (-14, 6, "right"),
    },
}


def household_ci(rows: list[dict], reps: int = 2000, seed: int = 0) -> list[float]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["household_seed"]].append(bool(r["grade"]["task_success"]))
    gs, rng, out = list(groups.values()), random.Random(seed), []
    for _ in range(reps):
        pick = [g for _ in gs for g in [rng.choice(gs)]]
        out.append(sum(map(sum, pick)) / sum(map(len, pick)))
    out.sort()
    return [out[int(0.025 * reps)], out[int(0.975 * reps) - 1]]


def points(root: Path) -> list[dict]:
    pts = []
    stats = json.loads((root / "results/stats_synth8k_v31.json").read_text())["arms"]
    for arm, stem in SYNTH.items():
        m = json.loads((root / f"results/categorize_{stem}_full8k.json").read_text())["metrics"]
        m = m.get("overall", m)
        pts.append({"lane": "categorize", "arm": arm, "label": f.label(arm), "n": stats[arm]["n"],
                    "acc": stats[arm]["accuracy"], "ci": stats[arm]["ci95"], "usd_per_1k": m["cost_per_1k_calls_usd"]})  # fmt: skip
    for arm, stems in AGENT.items():
        rows = []
        for s in stems:
            d = json.loads((root / f"results/{s}.json").read_text())
            assert d["grader"] == "v3" and not d["partial"], s
            rows += d["results"]
        pts.append({"lane": "agent", "arm": arm, "label": f.label(arm), "n": len(rows),
                    "acc": sum(bool(r["grade"]["task_success"]) for r in rows) / len(rows), "ci": household_ci(rows),
                    "usd_per_1k": 1000 * sum(r["trajectory"]["cost_usd"] for r in rows) / len(rows)})  # fmt: skip
    return pts


def scatter(pts: list[dict], out: Path) -> None:
    plt = f._plt()
    fig, axes = plt.subplots(1, 2, figsize=f.SIZE)
    for ax, lane in zip(axes, ("categorize", "agent"), strict=True):
        for p in (p for p in pts if p["lane"] == lane):
            head = p["arm"] == V31
            c = f.arm_color(p["arm"]) if "claude" in p["arm"] or head else f.TUNED_V1
            x, y = p["usd_per_1k"], 100 * p["acc"]
            ax.plot([x, x], [100 * v for v in p["ci"]], color=c, lw=2 if head else 1.3)
            ax.plot(x, y, "o", ms=12 if head else 8, color=c)
            name = p["label"].replace("Tuned ", "").replace("Claude ", "")
            dx, dy, ha = OFFSET[lane].get(p["arm"], (12, 0, "left"))
            ax.annotate(f"{name}\n{y:.1f}% at ${x:.2f}", (x, y), xytext=(dx, dy), va="center",
                        textcoords="offset points", fontsize=12, color=f.INK, ha=ha,
                        fontweight="bold" if head else "normal")  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlim((0.08, 5) if lane == "categorize" else (0.15, 150))
        ax.set_ylim((87, 100) if lane == "categorize" else (89, 101))
        f._logfmt(ax, "x", money=True)
        ax.set_xlabel("USD per 1,000 " + ("calls" if lane == "categorize" else "tasks") + " (log)")
        ax.set_ylabel("accuracy (%)" if lane == "categorize" else "task success (%)")
        ax.set_title("Categorization (synthetic, 8,000)" if lane == "categorize" else "Agent (test + held-out, 600)",
                     loc="left", color=f.INK, fontsize=17)  # fmt: skip
        ax.grid(color=f.GRID, lw=0.8)
        ax.set_axisbelow(True)
    f._note(axes[0], "Claude: measured tokens at list price. Self-hosted: measured endpoint time at the instance price, so it "
            "only holds while the endpoint is busy. Bars are 95% intervals. Agent: pipeline v3, grader v3; only v3.1 had the sum tool.")  # fmt: skip
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.24, top=0.92, wspace=0.22)
    f._save(fig, out, "cost_vs_accuracy_v31", pts)


def main() -> None:
    out = ROOT / "results/figures"
    d = f.categorize_points(json.loads((ROOT / "results/external/stats_misata1_v31.json").read_text()))
    d["points"] = [p for p in d["points"] if "encoder" not in p["arm"] and "4b" not in p["arm"]]
    f.fig_accuracy(
        d, "External test (Misata): category accuracy by arm", out, "acc_misata1_v31", "category accuracy (%)"
    )
    pts = points(ROOT)
    scatter(pts, out)
    for p in pts:
        print(
            p["lane"],
            p["label"],
            round(100 * p["acc"], 1),
            [round(100 * c, 1) for c in p["ci"]],
            round(p["usd_per_1k"], 2),
        )


if __name__ == "__main__":
    main()
