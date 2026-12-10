"""Cost model and break-even curve: frontier models on Bedrock vs a SageMaker-hosted small model.

Pure functions over the results/*.json written by the eval harness; formulas are in
docs/cost-method.md. matplotlib is optional (lazy): without it a Vega-Lite spec is written.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from hrc_slm.pricing import GPU_HOURLY, cost_claude

TASKS = ("categorize", "ask")  # config/cost names; result files call the second one "agent"
FRONTIER = {  # family -> pricing.py model id
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}
_RESULT_TASK = {"categorize": "categorize", "agent": "ask", "ask": "ask"}
_QUALITY_KEYS = {
    "categorize": ("category_acc",),
    "ask": ("answer_numeric_acc", "answer_acc", "numeric_acc", "final_answer_acc"),
}
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


@dataclass
class ArmStats:
    """Measured per-call averages for one (task, arm) result file."""

    task: str
    arm: str
    runid: str
    n: int
    usage: dict  # mean tokens per call
    latency_p50: float
    latency_p95: float
    service_s: float | None  # instance seconds per call (self-hosted)
    quality: float | None
    family: str | None = None  # haiku/sonnet/opus for Claude arms


@dataclass
class Model:
    cfg: dict
    frontier_cost: dict = field(default_factory=dict)  # family -> {task: usd/call}
    service_s: dict = field(default_factory=dict)  # task -> seconds/call (self-hosted)
    stats: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    selfhosted_arm: str | None = None


# ---------- loading ----------


def claude_family(arm: str) -> str | None:
    m = re.search(r"(haiku|sonnet|opus)", arm.lower())
    return m.group(1) if m and "claude" in arm.lower() else None


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for key in (
        "calls_per_household_month",
        "households",
        "training",
        "endpoint",
        "capacity_seconds_per_call",
    ):
        if key not in cfg:
            raise ValueError(f"cost config missing {key!r}")
    for t in TASKS:
        if t not in cfg["calls_per_household_month"]:
            raise ValueError(f"calls_per_household_month missing {t!r}")
    return cfg


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


def _quality(task: str, body: dict) -> float | None:
    m = body.get("metrics") or {}
    for scope in (m.get("overall"), m):
        if isinstance(scope, dict):
            for k in _QUALITY_KEYS[task]:
                if isinstance(scope.get(k), (int, float)):
                    return float(scope[k])
    return None


def stats_from_result(body: dict) -> ArmStats | None:
    task = _RESULT_TASK.get(body.get("task"))
    preds = body.get("predictions") or [
        {
            "usage": (r.get("trajectory") or {}).get("usage"),
            "latency_s": (r.get("trajectory") or {}).get("latency", 0.0),
        }
        for r in body.get("results") or []
    ]  # agent runs store one trajectory per task; its usage is already summed over all turns
    if task is None or not preds:
        return None
    n = len(preds)
    usage = {k: sum((p.get("usage") or {}).get(k, 0) or 0 for p in preds) / n for k in USAGE_KEYS}
    lat = [float(p.get("latency_s", 0.0)) for p in preds]
    wall = body.get("wall_seconds")
    service = float(wall) / n if wall else (sum(lat) / n if any(lat) else None)
    arm = str(body.get("arm", ""))
    return ArmStats(
        task, arm, str(body.get("runid", "")), n, usage, _pct(lat, 0.5), _pct(lat, 0.95),
        service, _quality(task, body), claude_family(arm),
    )  # fmt: skip


def load_results(results_dir: str | Path) -> list[ArmStats]:
    """Latest run (by runid) per (task, arm) from results/*.json (non-recursive)."""
    latest: dict[tuple[str, str], ArmStats] = {}
    for p in sorted(Path(results_dir).glob("*.json")):
        try:
            body = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(body, dict):
            continue
        s = stats_from_result(body)
        if s is None:
            continue
        key = (s.task, s.arm)
        if key not in latest or s.runid >= latest[key].runid:
            latest[key] = s
    return list(latest.values())


# ---------- cost formulas ----------


def endpoint_rate(cfg: dict) -> float:
    e = cfg["endpoint"]
    return float(e["usd_per_hour"]) if e.get("usd_per_hour") else GPU_HOURLY[e["instance"]]


def training_monthly(cfg: dict) -> float:
    t = cfg["training"]
    rate = float(t["usd_per_hour"]) if t.get("usd_per_hour") else GPU_HOURLY[t["instance"]]
    return t["gpu_hours"] * rate / t["amortize_months"]


def build_model(cfg: dict, stats: list[ArmStats], selfhosted: str = "tuned") -> Model:
    m = Model(cfg, stats=stats)
    by_family: dict[str, dict[str, ArmStats]] = {}
    for s in stats:
        if s.family:
            by_family.setdefault(s.family, {})[s.task] = s
    for fam, tasks in by_family.items():
        missing = [t for t in TASKS if t not in tasks]
        if missing:
            m.warnings.append(f"{fam}: no result for {missing}; excluded from monthly curves")
            continue
        m.frontier_cost[fam] = {t: cost_claude(FRONTIER[fam], tasks[t].usage) for t in TASKS}
    own = [s for s in stats if not s.family and selfhosted in s.arm]
    arms = sorted({s.arm for s in own})
    if len(arms) > 1:
        m.warnings.append(f"several self-hosted arms match {selfhosted!r}: {arms}; using {arms[-1]}")
    if arms:
        m.selfhosted_arm = arms[-1]
    measured = {s.task: s.service_s for s in own if s.arm == m.selfhosted_arm and s.service_s}
    for t in TASKS:
        if t in measured:
            m.service_s[t] = measured[t]
        else:
            m.service_s[t] = float(cfg["capacity_seconds_per_call"][t])
            m.warnings.append(f"{t}: no measured self-hosted seconds/call; using assumed {m.service_s[t]}s")
    return m


def frontier_monthly(model: Model, family: str, households: int) -> float:
    calls = model.cfg["calls_per_household_month"]
    return households * sum(calls[t] * model.frontier_cost[family][t] for t in TASKS)


def active_fraction(model: Model, households: int, mode: str) -> float:
    if mode == "always_on":
        return 1.0
    f = float(model.cfg["endpoint"]["active_hours_fraction"])
    return 1.0 - (1.0 - f) ** households  # union of independent households' active windows


def sagemaker_monthly(model: Model, households: int, mode: str) -> float:
    """Endpoint instance-hours x rate + amortized training. mode: always_on | scale_to_zero."""
    e = model.cfg["endpoint"]
    calls = model.cfg["calls_per_household_month"]
    busy_s = households * sum(calls[t] * model.service_s[t] for t in TASKS)
    frac = active_fraction(model, households, mode)
    up_hours = e["hours_per_month"] * frac
    need = math.ceil(busy_s / (up_hours * 3600 * e["target_utilization"]))
    floor = e["min_instances"] if mode == "always_on" else 1
    return max(need, floor) * up_hours * endpoint_rate(model.cfg) + training_monthly(model.cfg)


def self_per_1k(model: Model, task: str) -> float:
    """Marginal GPU $/1k calls at target utilization plus training amortized over the reference volume."""
    e = model.cfg["endpoint"]
    calls = model.cfg["calls_per_household_month"]
    gpu = endpoint_rate(model.cfg) * model.service_s[task] * 1000 / 3600 / e["target_utilization"]
    ref_calls = model.cfg.get("reference_households", 1000) * sum(calls[t] for t in TASKS)
    return gpu + training_monthly(model.cfg) / ref_calls * 1000


def break_even(model: Model, family: str, mode: str) -> int | None:
    """Smallest N such that SageMaker <= frontier for every N' in [N, max_households]."""
    best = None
    for n in range(int(model.cfg.get("max_households", 10000)), 0, -1):
        if sagemaker_monthly(model, n, mode) <= frontier_monthly(model, family, n):
            best = n
        else:
            break
    return best


# ---------- tables ----------


def monthly_table(model: Model) -> list[dict]:
    rows = []
    for n in model.cfg["households"]:
        row = {"households": n}
        for fam in FRONTIER:
            if fam in model.frontier_cost:
                row[f"bedrock_{fam}"] = frontier_monthly(model, fam, n)
        row["sagemaker_always_on"] = sagemaker_monthly(model, n, "always_on")
        row["sagemaker_scale_to_zero"] = sagemaker_monthly(model, n, "scale_to_zero")
        rows.append(row)
    return rows


def break_even_table(model: Model) -> list[dict]:
    return [
        {"frontier": fam, "mode": mode, "break_even_households": break_even(model, fam, mode)}
        for fam in FRONTIER
        if fam in model.frontier_cost
        for mode in ("always_on", "scale_to_zero")
    ]


def arm_table(model: Model) -> list[dict]:
    rows = []
    for s in sorted(model.stats, key=lambda s: (s.task, s.arm)):
        if s.family:
            per_1k = cost_claude(FRONTIER[s.family], s.usage) * 1000
        elif s.arm == model.selfhosted_arm:
            per_1k = self_per_1k(model, s.task)
        else:
            continue
        rows.append(
            {
                "task": s.task, "arm": s.arm, "n": s.n, "quality": s.quality,
                "usd_per_1k_calls": per_1k, "input_tokens": s.usage["input_tokens"],
                "output_tokens": s.usage["output_tokens"],
                "latency_p50_s": s.latency_p50, "latency_p95_s": s.latency_p95,
            }
        )  # fmt: skip
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def markdown_table(rows: list[dict]) -> str:
    if not rows:
        return ""
    cols = list(dict.fromkeys(k for r in rows for k in r))

    def fmt(v):
        if v is None:
            return "n/a"
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


# ---------- charts ----------


def _scatter_points(arms: list[dict]) -> list[dict]:
    return [a for a in arms if a["quality"] is not None and a["usd_per_1k_calls"] > 0]


def _vega_specs(monthly: list[dict], arms: list[dict]) -> dict[str, dict]:
    series = [k for k in monthly[0] if k != "households"] if monthly else []
    long = [
        {"households": r["households"], "option": k, "monthly_usd": r[k]} for r in monthly for k in series
    ]
    line = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": long},
        "mark": {"type": "line", "point": True},
        "encoding": {
            "x": {"field": "households", "type": "quantitative", "scale": {"type": "log"}},
            "y": {"field": "monthly_usd", "type": "quantitative", "scale": {"type": "log"}, "title": "USD / month"},
            "color": {"field": "option", "type": "nominal"},
        },
    }  # fmt: skip
    scatter = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": _scatter_points(arms)},
        "mark": {"type": "point", "filled": True, "size": 80},
        "encoding": {
            "x": {"field": "usd_per_1k_calls", "type": "quantitative", "scale": {"type": "log"}, "title": "USD / 1k calls"},
            "y": {"field": "quality", "type": "quantitative", "title": "quality (accuracy)"},
            "color": {"field": "arm", "type": "nominal"},
            "shape": {"field": "task", "type": "nominal"},
        },
    }  # fmt: skip
    return {"monthly_vs_households": line, "quality_vs_cost": scatter}


def write_charts(monthly: list[dict], arms: list[dict], out: Path) -> list[Path]:
    """PNG via matplotlib if installed, else Vega-Lite JSON specs. Returns files written."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        paths = []
        for name, spec in _vega_specs(monthly, arms).items():
            p = out / f"{name}.vl.json"
            p.write_text(json.dumps(spec, indent=2))
            paths.append(p)
        return paths

    paths = []
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = [r["households"] for r in monthly]
    for k in [k for k in monthly[0] if k != "households"]:
        ax.plot(xs, [r[k] for r in monthly], marker="o", label=k)
    ax.set(xscale="log", yscale="log", xlabel="households", ylabel="USD / month")
    ax.set_title("Monthly cost vs households")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    p = out / "monthly_vs_households.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {"categorize": "o", "ask": "s"}
    for a in _scatter_points(arms):
        ax.scatter(a["usd_per_1k_calls"], a["quality"], marker=markers.get(a["task"], "o"), s=60)
        ax.annotate(f"{a['arm']} ({a['task']})", (a["usd_per_1k_calls"], a["quality"]), fontsize=7)
    ax.set(xscale="log", xlabel="USD / 1k calls", ylabel="quality (accuracy)")
    ax.set_title("Quality vs cost per 1k calls")
    ax.grid(True, which="both", alpha=0.3)
    p = out / "quality_vs_cost.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    return paths


# ---------- entry point ----------


def run(results_dir, config_path, out_dir, selfhosted: str = "tuned") -> dict:
    cfg = load_config(config_path)
    model = build_model(cfg, load_results(results_dir), selfhosted)
    if not model.frontier_cost:
        raise SystemExit("no frontier arm has results for both tasks; run the eval harness first")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    monthly, be, arms = monthly_table(model), break_even_table(model), arm_table(model)
    write_csv(out / "monthly_cost.csv", monthly)
    write_csv(out / "break_even.csv", be)
    write_csv(out / "arms.csv", arms)
    charts = write_charts(monthly, arms, out)
    report = "\n\n".join(
        [
            "## Monthly USD vs households\n\n" + markdown_table(monthly),
            "## Break-even households (SageMaker <= frontier)\n\n" + markdown_table(be),
            "## Per-arm measured quality and $/1k calls\n\n" + markdown_table(arms),
            "## Warnings\n\n" + ("\n".join(f"- {w}" for w in model.warnings) or "none"),
        ]
    )
    (out / "report.md").write_text(report + "\n")
    return {"report": report, "files": [str(p) for p in charts], "model": model}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--config", default="configs/cost.yaml")
    ap.add_argument("--out", default="results/cost")
    ap.add_argument("--selfhosted", default="tuned", help="substring of the self-hosted arm name")
    a = ap.parse_args(argv)
    r = run(a.results, a.config, a.out, a.selfhosted)
    print(r["report"])
    print("\ncharts:", *r["files"], sep="\n  ")


if __name__ == "__main__":
    main()
