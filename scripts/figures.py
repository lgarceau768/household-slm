"""Result figures for slides and docs: accuracy with 95% CI per arm, agent strata, cost vs accuracy, break-even.

    uv run python scripts/cost_curve.py && uv run --with matplotlib python scripts/figures.py

Inputs are found by glob, so new arms (v2, Qwen3.5-9B, Qwen4) appear once their reports are written:
  results/stats_synth*.json            (scripts/report_stats.py, synthetic test)
  results/private/stats_golden*.json   (real data; AGGREGATES ONLY: arm-level accuracy and CI, never rows)
  results/agent_report_*.json          (scripts/report_agent.py, test + held-out)
  results/cost_curve.json              (scripts/cost_curve.py)
One figure per report file, plus a headline set built from the newest, largest report per lane. Every figure
is written as SVG + PNG + <name>.json (the numbers drawn) and captioned in results/figures/captions.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Reference palette (dataviz skill, light mode): blue, orange, aqua, yellow, magenta, green, violet, red.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FRONTIER_C, SELF_C = INK2, SERIES[0]  # fallbacks only; arm_color() is the palette
BG = "#fbfaf7"  # the deck's background
# One colour per arm, identical in every chart and in slides/assets: Claude arms are slate (lighter = cheaper tier),
# self-hosted tuned arms are teal (deeper = newer), the encoder side arm is amber.
CLAUDE_SHADE = {"haiku": "#9aa4b8", "sonnet": "#64718b", "opus": "#2f3a54"}
TUNED_V1, TUNED_V2, TUNED_Q35, ENCODER, CASCADE = "#8ccfc6", "#13988b", "#0a5f58", "#d98a00", "#efc063"

V3_LABEL = {
    "hrc-slm-tuned-qwen35-v3": "Tuned Qwen3.5-9B (v3)",
    "hrc-slm-tuned-qwen35-4b-v3": "Tuned Qwen3.5-4B (v3)",
    "hrc-slm-qwen35-9b-v31s": "Tuned Qwen3.5-9B (v3.1)",
}


def arm_color(arm: str) -> str:
    low = arm.lower()
    m = re.search(r"(haiku|sonnet|opus)", low)
    if "claude" in low and m:
        return CLAUDE_SHADE[m.group(1)]
    if low.startswith("cascade:"):
        return CASCADE
    if low.startswith("encoder:"):
        return ENCODER
    name = arm.split(":", 1)[-1].split("@", 1)[0]
    if name.endswith("qwen35") or name in V3_LABEL:
        return TUNED_Q35
    if name.endswith("-v2"):
        return TUNED_V2
    if name == "hrc-slm-tuned":
        return TUNED_V1
    return INK2


STRATA = ("read", "write", "confirm_flow", "abstain", "composite")
SPLITS = {"seen": "test (seen templates)", "heldout": "held-out (unseen wordings)"}
OPTION_LABEL = {
    "claude_haiku": "Claude Haiku", "claude_sonnet": "Claude Sonnet", "claude_opus": "Claude Opus",
    "sagemaker_always_on": "SageMaker g5.2xlarge, always on (Qwen3-8B v2)",
    "sagemaker_always_on_qwen35": "SageMaker g5.2xlarge, always on (Qwen3.5-9B)",
    "sagemaker_scale_to_zero": "SageMaker, scale to zero (no cold-start cost)",
    "local_gguf_estimate": "Local GGUF (ESTIMATE: electricity only)",
}  # fmt: skip
SIZE = (12, 6.75)  # 16:9; PNG at 133 dpi is about 1600 x 900 for slides
OPTION_COLOR = {
    "claude_haiku": CLAUDE_SHADE["haiku"], "claude_sonnet": CLAUDE_SHADE["sonnet"], "claude_opus": CLAUDE_SHADE["opus"],
    "sagemaker_always_on": TUNED_V2, "sagemaker_always_on_qwen35": TUNED_Q35, "sagemaker_scale_to_zero": TUNED_V1,
    "local_gguf_estimate": ENCODER,
}  # fmt: skip


# ---------- data (pure, tested) ----------


def label(arm: str) -> str:
    """Readable arm name: 'bedrock:claude-haiku-5-5+json' -> 'Claude Haiku 5.5 + JSON'."""
    m = re.search(r"claude-(haiku|sonnet|opus)-(\d+)-(\d+)", arm)
    if m:
        s = f"Claude {m.group(1).title()} {m.group(2)}.{m.group(3)}"
        return s + (" + JSON" if re.search(r"[+?-]json", arm) else "")
    if arm.startswith("cascade:") and "v31s" in arm:
        return "Encoder + 9B v3.1 cascade"
    if arm.startswith("cascade:"):
        return "Encoder + v2 cascade" if arm.endswith("-v2") else "Encoder + v1 cascade"
    name = arm.split(":", 1)[-1].split("@", 1)[0]
    if name == "hrc-slm-tuned":
        return "Tuned Qwen3-8B (v1)"
    if name == "hrc-slm-tuned-v2":
        return "Tuned Qwen3-8B (v2)"
    if name == "hrc-slm-tuned-qwen35":
        return "Tuned Qwen3.5-9B"
    if name in V3_LABEL:
        return V3_LABEL[name]
    if arm.startswith("encoder:"):
        return "ModernBERT encoder"
    return name


def is_frontier(arm: str) -> bool:
    return "claude" in arm.lower()


def verdict(diff: float, ci: list[float], p: float) -> str:
    """Wording rule (docs/presentation-notes.md): 'tie' only when McNemar and the clustered CI agree."""
    ci_has_0 = ci[0] <= 0 <= ci[1]
    if p >= 0.05 and ci_has_0:
        return "tie"
    if p < 0.05 and not ci_has_0:
        return "ahead" if diff > 0 else "behind"
    return "tests disagree"


def _ci(x) -> list[float] | None:
    return [float(x[0]), float(x[1])] if isinstance(x, (list, tuple)) and len(x) == 2 else None


def categorize_points(rep: dict) -> dict:
    """Arm-level accuracy, CI and paired verdict from a report_stats JSON (aggregates only)."""
    ref = rep.get("ref")
    pts = []
    for arm, a in rep.get("arms", {}).items():
        pt = {"arm": arm, "label": label(arm), "n": a["n"], "acc": a["accuracy"], "ci": _ci(a.get("ci95"))}
        c = (rep.get("vs_ref") or {}).get(arm)
        if c:
            pt["vs_ref"] = {
                "diff": c["diff"], "diff_ci": _ci(c["diff_ci"]), "p": c["mcnemar_p"],
                "verdict": verdict(c["diff"], c["diff_ci"], c["mcnemar_p"]),
            }  # fmt: skip
        pts.append(pt)
    pts.sort(key=lambda p: -p["acc"])
    return {"ref": ref, "ref_label": label(ref or ""), "points": pts}


def agent_points(rep: dict) -> dict:
    """task_success per arm and template split (test / held-out), strata, and verdicts vs the reference."""
    ref = rep.get("reference")
    out = {"ref": ref, "ref_label": label(ref or ""), "splits": {}, "strata": {}, "safety": {}}
    for arm, a in rep.get("arms", {}).items():
        for split, s in (a.get("by_template_split") or {}).items():
            pt = {
                "arm": arm,
                "label": label(arm),
                "n": s["n"],
                "acc": s["task_success"],
                "ci": _ci(s.get("ci95")),
            }
            c = ((rep.get("vs_reference") or {}).get(arm) or {}).get(split)
            if c:
                pt["vs_ref"] = {
                    "diff": c["diff"], "diff_ci": _ci(c["diff_ci"]), "p": c["mcnemar_p"],
                    "verdict": verdict(c["diff"], c["diff_ci"], c["mcnemar_p"]),
                }  # fmt: skip
            out["splits"].setdefault(split, []).append(pt)
        out["strata"][arm] = {
            k: {"n": v["n"], "acc": v["task_success"], "ci": _ci(v.get("ci95"))}
            for k, v in (a.get("by_stratum") or {}).items()
        }
        out["safety"][arm] = (a.get("safety") or {}).get("critical_failures")
    for pts in out["splits"].values():
        pts.sort(key=lambda p: -p["acc"])
    return out


def pick_headline(paths: list[Path], n_of) -> Path | None:
    """Newest, largest report: most rows, then most arms, then latest mtime."""
    best, key = None, None
    for p in paths:
        try:
            rep = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        arms = rep.get("arms") or {}
        k = (max((n_of(a) for a in arms.values()), default=0), len(arms), p.stat().st_mtime)
        if key is None or k > key:
            best, key = p, k
    return best


def scatter_points(synth: dict | None, agent: dict | None, curve: dict | None) -> list[dict]:
    """Accuracy vs $ per 1k calls. Claude: measured tokens x list price. Self-hosted: two points, the marginal
    GPU cost at measured throughput (needs volume to fill the instance) and the cost for one household's volume
    on an always-on endpoint."""
    pts = []
    lanes = (curve or {}).get("lanes", {})
    for lane, rep in (("categorize", synth), ("agent", agent)):
        if not rep or lane not in lanes:
            continue
        d = lanes[lane]
        acc = {p["arm"]: p for p in rep["points"]} if lane == "categorize" else {}
        if lane == "agent":
            for p in rep["splits"].get("seen", []):
                acc[p["arm"]] = p
        a = curve["assumptions"]
        extra = d["inputs"].get("extra") or {}
        for arm, p in acc.items():
            fam = re.search(r"(haiku|sonnet|opus)", arm)
            base = {"lane": lane, "arm": arm, "label": label(arm), "acc": p["acc"], "ci": p["ci"]}
            if is_frontier(arm) and fam and fam.group(1) in d["inputs"]["claude"]:
                usd = d["inputs"]["claude"][fam.group(1)]["usd_per_call"]
                if "json" in arm:  # +JSON prompt costs more; only the plain arm's tokens are on the curve
                    continue
                pts.append({**base, "usd_per_1k": usd * 1000, "basis": "measured tokens x list price"})
            elif not is_frontier(arm) and d["inputs"]["selfhosted"]:
                sh, key = d["inputs"]["selfhosted"], "sagemaker_always_on"
                for tag, ex in extra.items():  # a candidate with its own measured service time
                    if ex["arm"] == arm:
                        sh, key = ex, f"sagemaker_always_on_{tag}"
                marginal = (
                    a["endpoint_usd_per_hour"] * sh["service_s"] / 3600 / a["endpoint"]["target_utilization"]
                )
                one_hh = d["monthly_at_household"][key] / d["household_volume"]
                pts.append(
                    {**base, "usd_per_1k": marginal * 1000, "basis": "self-hosted, marginal at full load"}
                )
                pts.append(
                    {**base, "usd_per_1k": one_hh * 1000, "basis": "self-hosted, one household, always on"}
                )
    return pts


# ---------- captions ----------


def _usd(x: float) -> str:
    return f"${x:,.2f}" if x >= 1 else f"${x:.4f}"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def caption_accuracy(title: str, d: dict, unit: str) -> str:
    lines = [
        f"{title}. Dots are {unit}; bars are 95% intervals ({'households' if 'agent' in title.lower() else 'merchants'} resampled)."
    ]
    for p in d["points"]:
        s = f"{p['label']} {_pct(p['acc'])} (n={p['n']}"
        s += f", CI {_pct(p['ci'][0])} to {_pct(p['ci'][1])})" if p["ci"] else ")"
        v = p.get("vs_ref")
        if v:
            s += (
                f"; vs {d['ref_label']}: {100 * v['diff']:+.1f} pts, CI {100 * v['diff_ci'][0]:+.1f} to "
                f"{100 * v['diff_ci'][1]:+.1f}, McNemar p={v['p']:.2g}: {v['verdict']}"
            )
        lines.append(f"- {s}")
    return "\n".join(lines)


# ---------- drawing (matplotlib, lazy) ----------


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 14, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "text.parse_math": False, "figure.facecolor": BG, "axes.facecolor": BG,
        "savefig.facecolor": BG,
    })  # fmt: skip
    return plt


def _short(x: float) -> str:
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if x >= div:
            return f"{x / div:.3g}{suf}"
    return f"{x:g}"


def _logfmt(ax, axis: str, money: bool) -> None:
    """Plain tick labels on a log axis (1, 10, 1k, 1M; with $ for money). Mathtext is off for literal $."""
    from matplotlib.ticker import FuncFormatter, LogLocator

    fmt = FuncFormatter(lambda v, _: ("$" if money else "") + _short(v))
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(LogLocator(base=10, numticks=12))
    a.set_major_formatter(fmt)


def _note(ax, text: str, below: int = 58, width: int = 120) -> None:
    """Footnote under the axes (below the axis title), wrapped to fit a 16:9 slide."""
    import textwrap

    text = "\n".join(textwrap.fill(t, width) for t in text.split("\n"))
    ax.annotate(text, (0.015, 0), xycoords=("figure fraction", "axes fraction"), xytext=(0, -below), textcoords="offset points",
                fontsize=12, color=INK2, va="top", ha="left")  # fmt: skip


def _save(fig, out: Path, name: str, data) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.svg", out / f"{name}.png", out / f"{name}.json"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=133)
    paths[2].write_text(json.dumps(data, indent=2) + "\n")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return paths


def _bar_line(ax, bar: float | None, n: int) -> None:
    """Pass/fail threshold as a reference line with a green zone to its right (meets the bar)."""
    if bar is None:
        return
    ax.axvspan(bar, 104, color="#dff0ea", lw=0, zorder=0)
    ax.axvline(bar, color=INK, lw=2, ls="--", zorder=1)
    ax.annotate(
        f"bar {bar:.1f}", (bar, n - 0.35), ha="center", va="bottom", fontsize=13, color=INK, weight="bold"
    )


def _dot_ci(ax, pts: list[dict], xlabel: str, ref: str | None = None, bar: float | None = None) -> None:
    ys = list(range(len(pts)))[::-1]
    _bar_line(ax, bar, len(pts))
    for y, p in zip(ys, pts, strict=True):
        c = arm_color(p["arm"])
        if p["ci"]:
            ax.plot([100 * p["ci"][0], 100 * p["ci"][1]], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(100 * p["acc"], y, "o", ms=8, color=c, mec="white", mew=2)
        txt = f"{100 * p['acc']:.1f}"
        v = p.get("vs_ref")
        if v:
            txt += f"  ({v['verdict']})"
        elif ref and p["arm"] == ref:
            txt += "  (reference)"
        ax.annotate(txt, (100 * (p["ci"][1] if p["ci"] else p["acc"]), y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=13, color=INK)  # fmt: skip
    ax.set_yticks(ys, [f"{p['label']} (n={p['n']})" for p in pts], color=INK)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.7, len(pts) - 0.3)


def _bar_value(pts: list[dict], margin: float | None, ref: str | None = None) -> float | None:
    """Best frontier arm (or the named reference arm) in percent, minus the allowed margin in points."""
    if margin is None:
        return None
    acc = [p["acc"] for p in pts if (p["arm"] == ref if ref else is_frontier(p["arm"]))]
    return 100 * max(acc) - margin if acc else None


def fig_accuracy(
    d: dict, title: str, out: Path, name: str, xlabel: str, margin: float | None = None
) -> list[Path]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.37, right=0.86, bottom=0.2, top=0.88)
    _dot_ci(ax, d["points"], xlabel, d["ref"], _bar_value(d["points"], margin))
    ax.set_title(title, loc="left", color=INK, fontsize=17, pad=30)
    _note(ax, f"Slate: Claude. Teal: self-hosted (deeper = newer). Amber: encoder. Dashed line: bar (best Claude arm minus "
          f"{margin:g} pts). Verdict vs {d['ref_label']}: tie only when McNemar and the clustered CI agree."
          if margin else f"Slate: Claude. Teal: self-hosted. Amber: encoder. Verdict vs {d['ref_label']}: tie only when "
          "McNemar and the clustered CI agree.")  # fmt: skip
    return _save(fig, out, name, d)


def fig_agent(d: dict, title: str, out: Path, name: str) -> list[Path]:
    plt = _plt()
    splits = [s for s in SPLITS if s in d["splits"]]
    fig, axes = plt.subplots(len(splits), 1, figsize=SIZE, squeeze=False, sharex=True)
    lo = min(100 * (p["ci"] or [p["acc"]])[0] for s in splits for p in d["splits"][s]) - 3
    for ax, s in zip(axes[:, 0], splits, strict=True):
        _dot_ci(ax, d["splits"][s], "task success (%)" if s == splits[-1] else "", d["ref"],
                _bar_value(d["splits"][s], 10, d["ref"]))  # fmt: skip
        ax.set_xlim(max(0, lo), 104)
        ax.set_title(SPLITS[s], loc="left", color=INK, fontsize=14, pad=26)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=17)
    fig.subplots_adjust(left=0.37, right=0.86, bottom=0.2, top=0.84, hspace=0.5)
    _note(axes[-1][0], f"Slate: Claude. Teal: self-hosted. Dashed line: bar (Sonnet minus 10 pts). Verdict vs {d['ref_label']} (tie only when McNemar and the "
          "household-clustered CI agree). All-or-nothing task success.")  # fmt: skip
    return _save(fig, out, name, d)


def fig_strata(d: dict, title: str, out: Path, name: str) -> list[Path]:
    plt = _plt()
    arms = list(d["strata"])
    strata = [s for s in STRATA if any(s in d["strata"][a] for a in arms)]
    fig, ax = plt.subplots(figsize=SIZE)
    w = 0.8 / max(1, len(arms))
    for i, arm in enumerate(arms):
        color = arm_color(arm)
        for j, s in enumerate(strata):
            v = d["strata"][arm].get(s)
            if not v:
                continue
            x = j - 0.4 + w * (i + 0.5)
            ax.bar(x, 100 * v["acc"], w - 0.02, color=color, label=label(arm) if j == 0 else None)
            if v["ci"]:
                ax.plot([x, x], [100 * v["ci"][0], 100 * v["ci"][1]], color=INK, lw=1)
    ns = {s: max((d["strata"][a].get(s) or {}).get("n", 0) for a in arms) for s in strata}
    ax.set_xticks(range(len(strata)), [f"{s.replace('_', '-')}\n(n={ns[s]})" for s in strata], color=INK)
    ax.set_ylabel("task success (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=13, ncols=min(3, len(arms)), loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title(title, loc="left", color=INK, fontsize=17, pad=66)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.2, top=0.74)
    _note(ax, "Lines: 95% CI (households resampled). Small strata (n under 60) carry wide intervals.", 62)
    return _save(fig, out, name, d)


def fig_scatter(pts: list[dict], out: Path, name: str) -> list[Path]:
    plt = _plt()
    lanes = [lane for lane in ("categorize", "agent") if any(p["lane"] == lane for p in pts)]
    fig, axes = plt.subplots(1, len(lanes), figsize=SIZE, squeeze=False)
    for ax, lane in zip(axes[0], lanes, strict=True):
        for p in [p for p in pts if p["lane"] == lane]:
            hollow = "one household" in p["basis"]
            c = arm_color(p["arm"])
            x, y = p["usd_per_1k"], 100 * p["acc"]
            if p["ci"]:
                ax.plot([x, x], [100 * p["ci"][0], 100 * p["ci"][1]], color=c, lw=1.5)
            ax.plot(x, y, "o", ms=8, color="white" if hollow else c, mec=c, mew=2)
            tag = p["label"]
            ax.annotate(tag, (x, y), xytext=(-10, 0) if hollow else (10, 0), textcoords="offset points", fontsize=12,
                        color=INK, ha="right" if hollow else "left", va="center")  # fmt: skip
        ax.set_xscale("log")
        _logfmt(ax, "x", money=True)
        ax.set_xlabel("USD per 1,000 " + ("calls" if lane == "categorize" else "tasks") + " (log)")
        ax.set_ylabel("accuracy (%)" if lane == "categorize" else "task success, test (%)")
        ax.set_title("Categorization (synthetic test)" if lane == "categorize" else "Agent (test set)",
                     loc="left", color=INK, fontsize=17)  # fmt: skip
        ax.grid(color=GRID, lw=0.8, which="major")
        ax.set_axisbelow(True)
    _note(axes[0][0], "Claude: measured tokens x list price. Self-hosted filled dot: marginal GPU cost at measured "
             "throughput, 50% utilization (agent measured serially, an upper bound); hollow dot (right): the same model "
             "serving one household on an always-on endpoint. Tuned v1 and the cascade are omitted for legibility.\n"
             "Categorization uses the largest synthetic run.")  # fmt: skip
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.27, top=0.92, wspace=0.25)
    return _save(fig, out, name, pts)


def fig_cost_curve(curve: dict, lane: str, out: Path, name: str) -> list[Path]:
    plt = _plt()
    d = curve["lanes"][lane]
    vs = d["volumes"]
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.1, right=0.6, bottom=0.22, top=0.92)
    lo_hi = curve["assumptions"]["household_volume_range"][lane]
    ax.axvspan(lo_hi[0], lo_hi[1], color=GRID, alpha=0.8, lw=0)
    ax.annotate("one household\n(HRC today)", (lo_hi[0], 1.5e-3), xytext=(2, 0), textcoords="offset points",
                fontsize=12, color=INK2, va="bottom")  # fmt: skip
    for name_, ys in d["curves"].items():
        dash = "--" if name_ in ("sagemaker_scale_to_zero", "local_gguf_estimate") else "-"
        dash = "-." if name_.endswith("_qwen35") else dash  # same fixed cost as v2: keep both lines visible
        ys = [max(y, 1e-3) for y in ys]
        ax.plot(vs, ys, dash, lw=2, color=OPTION_COLOR.get(name_, INK2), label=OPTION_LABEL.get(name_, name_))
    marks = [(k.rsplit("_", 1)[-1], v["volume"]) for k, v in d["break_even"].items()
             if v["volume"] and k.startswith("sagemaker_always_on_vs_")]  # fmt: skip
    for i, (fam, vol) in enumerate(sorted(marks, key=lambda m: m[1])):
        ax.axvline(vol, color=OPTION_COLOR[f"claude_{fam}"], lw=1, ls=":")
        ax.annotate(f"always-on beats {fam.title()}\nfrom {_short(vol)}/mo", (vol, 0.5 - 0.12 * i),
                    xycoords=("data", "axes fraction"), xytext=(-4, 0), textcoords="offset points",
                    fontsize=11, color=INK2, ha="right", va="bottom")  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, None)
    _logfmt(ax, "x", money=False)
    _logfmt(ax, "y", money=True)
    unit = d["unit"]
    ax.set_xlabel(f"{lane} {unit} per month (log)")
    ax.set_ylabel("USD per month (log)")
    ax.set_title(
        f"Monthly cost vs volume, {lane} lane on its own endpoint", loc="left", color=INK, fontsize=17
    )
    ax.grid(color=GRID, lw=0.8, which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    a = curve["assumptions"]
    _note(ax, f"Claude lines: measured $/call at list price. SageMaker: instance-hours x ${a['endpoint_usd_per_hour']:.2f}/h "
          "+ amortized training;\nscale-to-zero assumes "
          f"{100 * a['endpoint']['active_hours_fraction']:.0f}% active hours per household and prices no cold starts. "
          "Local GGUF line is an estimate.")  # fmt: skip
    return _save(fig, out, name, d)


# ---------- entry point ----------


def _stem(p: Path) -> str:
    return p.stem.replace("agent_report_", "").replace("stats_", "")


def build(root: Path, out: Path) -> tuple[list[Path], str]:
    files, caps = [], ["# Figure captions (generated by scripts/figures.py; aggregates only)", ""]
    synth_files = sorted(root.glob("results/stats_synth*.json"))
    golden_files = sorted(root.glob("results/private/stats_golden*.json"))
    agent_files = sorted(root.glob("results/agent_report_*.json"))

    def cat_fig(p: Path, lane: str, name: str):
        d = categorize_points(json.loads(p.read_text()))
        names = {
            "synth": "Synthetic test",
            "golden": "Real household data",
            "external": "External test (Misata)",
        }
        title = f"{names[lane]}: category accuracy by arm"
        files.extend(
            fig_accuracy(d, title, out, name, "category accuracy (%)", {"synth": 3, "golden": 5}.get(lane))
        )
        caps.extend(
            [f"## {name}", f"Source: {p.relative_to(root)}", "", caption_accuracy(title, d, "accuracy"), ""]
        )
        return d

    for p in synth_files:
        cat_fig(p, "synth", f"acc_{_stem(p)}")
    for p in golden_files:
        cat_fig(p, "golden", f"acc_{_stem(p)}")
    for p in sorted(root.glob("results/external/stats_*.json")):
        cat_fig(p, "external", f"acc_{_stem(p)}")
    for p in agent_files:
        d = agent_points(json.loads(p.read_text()))
        if not d["splits"]:
            continue
        name = f"agent_{_stem(p)}"
        title = "Agent: task success by arm"
        files.extend(fig_agent(d, title, out, name))
        caps.extend([f"## {name}", f"Source: {p.relative_to(root)}", ""])
        for s, pts in d["splits"].items():
            caps.append(
                caption_accuracy(
                    f"Agent, {SPLITS.get(s, s)}", {"points": pts, "ref_label": d["ref_label"]}, "task success"
                )
            )
        caps.append(
            "Critical safety failures: " + ", ".join(f"{label(a)} {n}" for a, n in d["safety"].items())
        )
        caps.append("")
        if any(d["strata"].values()):
            files.extend(fig_strata(d, "Agent: task success by stratum", out, f"strata_{_stem(p)}"))
            caps.extend([f"## strata_{_stem(p)}", (f"Source: {p.relative_to(root)}. Strata have 30 to 375 tasks; "
                         "do not rank arms on a stratum whose intervals overlap."), ""])  # fmt: skip

    synth_h = pick_headline(synth_files, lambda a: a.get("n", 0))
    agent_h = pick_headline(agent_files, lambda a: a.get("n", 0))
    curve_p = root / "results/cost_curve.json"
    curve = json.loads(curve_p.read_text()) if curve_p.exists() else None
    if curve:
        for lane in curve["lanes"]:
            files.extend(fig_cost_curve(curve, lane, out, f"cost_curve_{lane}"))
            be = curve["lanes"][lane]["break_even"]
            caps.extend([f"## cost_curve_{lane}", "Source: results/cost_curve.json", ""])
            d = curve["lanes"][lane]
            at = d["monthly_at_household"]
            caps.append(f"At one household ({d['household_volume']} {d['unit']}/month, assumed): "
                        + ", ".join(f"{OPTION_LABEL.get(k, k)} {_usd(v)}" for k, v in at.items()) + " per month.")  # fmt: skip
            caps += [f"- break-even {k}: " + (f"{v['volume']:,} {d['unit']}/month (about {v['households']:,.0f} "
                     "households)" if v["volume"] else "never within 100M/month") for k, v in be.items()]  # fmt: skip
            caps.append("")
    synth_d = categorize_points(json.loads(synth_h.read_text())) if synth_h else None
    agent_d = agent_points(json.loads(agent_h.read_text())) if agent_h else None
    pts = [  # headline arms only: v1 and the cascade overlap v2 and only add clutter
        p for p in scatter_points(synth_d, agent_d, curve)
        if "cascade" not in p["arm"] and not p["arm"].endswith("hrc-slm-tuned")
    ]  # fmt: skip
    if pts:
        files.extend(fig_scatter(pts, out, "cost_vs_accuracy"))
        caps.extend(["## cost_vs_accuracy", (f"Sources: {synth_h and synth_h.relative_to(root)}, "
                     f"{agent_h and agent_h.relative_to(root)}, results/cost_curve.json"), ""])  # fmt: skip
        caps += [
            f"- {p['lane']}: {p['label']} {_pct(p['acc'])} at ${p['usd_per_1k']:,.2f}/1k ({p['basis']})"
            for p in pts
        ]
    text = "\n".join(caps) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "captions.md").write_text(text)
    return files, text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args(argv)
    files, _ = build(Path(a.root), Path(a.root) / a.out)
    print(f"wrote {len(files)} files to {a.out}")


if __name__ == "__main__":
    main()
