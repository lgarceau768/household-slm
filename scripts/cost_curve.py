"""Per-lane break-even curve: monthly volume vs monthly USD, Claude (Bedrock) vs a self-hosted small model.

    uv run python scripts/cost_curve.py            # writes results/cost_curve.{json,csv,md}
    uv run --with matplotlib python scripts/figures.py   # charts, incl. this curve

One lane at a time (categorize calls, agent tasks), each priced as if it had the endpoint to itself (the
conservative case for self-hosting). Measured inputs come from results/*.json via hrc_slm.cost; every other
number is an assumption listed in ASSUME and written to the output. Formulas: docs/cost-method.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrc_slm import cost
from hrc_slm.pricing import GPU_HOURLY, GPU_HOURLY_UNVERIFIED, cost_claude

LANES = {"categorize": "categorize", "agent": "ask"}  # lane -> hrc_slm.cost task name
UNIT = {"categorize": "calls", "agent": "tasks"}

# Assumptions (not measured). Household volume: the private real-data set has 1,237 labelled transactions over
# about 11.3 months, about 110 a month (calendar months range up to about 250); computed from aggregate counts only.
ASSUME = {
    "household_volume": {
        "categorize": 150,
        "agent": 40,  # operator's estimate, 2026-12-11
    },  # per month; categorize = every transaction, upper end
    "household_volume_range": {"categorize": [110, 250], "agent": [10, 80]},
    "local": {  # ESTIMATE: llama.cpp GGUF on hardware the operator already owns; electricity only
        "power_kw": 0.06,
        "usd_per_kwh": 0.17,
        "slowdown_vs_g5": 2.0,  # seconds per call vs the measured unloaded g5 latency
    },
}
VOLUMES = [round(10 ** (k / 20)) for k in range(20, 161)]  # 10 .. 1e8 per month, 20 points per decade


EXTRA_SELFHOSTED = {"qwen35": "tuned-qwen35"}  # tag -> arm-name substring; drawn next to the primary arm


def _own_summary(s: cost.ArmStats) -> dict:
    body = _body_for(s)
    conc = max(1, int(body.get("concurrency") or 1))
    lat = s.service_s if not body.get("wall_seconds") else s.service_s * conc
    return {
        "arm": s.arm, "runid": s.runid, "n": s.n, "concurrency": conc,
        "latency_mean_s": lat,  # one request, as measured (under the run's concurrency)
        "service_s": s.service_s / conc if not body.get("wall_seconds") else s.service_s,
    }  # fmt: skip


def lane_inputs(stats: list[cost.ArmStats], selfhosted: str, extras: dict[str, str] | None = None) -> dict:
    """Measured $/call per Claude family (plain arm, latest run) and self-hosted seconds per call, per lane.

    "selfhosted" is the primary arm (latest by name among those matching, minus the extras); "extra" holds one
    more self-hosted arm per tag (e.g. the Qwen3.5-9B candidate), each with its own measured service time."""
    extras = EXTRA_SELFHOSTED if extras is None else extras
    out = {}
    for lane, task in LANES.items():
        claude, own, extra = {}, None, {}
        for s in stats:
            if s.task != task:
                continue
            if s.family and "json" not in s.arm and "?" not in s.arm:
                claude[s.family] = {
                    "arm": s.arm, "runid": s.runid, "n": s.n,
                    "usd_per_call": cost_claude(cost.FRONTIER[s.family], s.usage),
                }  # fmt: skip
            elif s.family or not s.service_s:
                continue
            else:
                tag = next((t for t, sub in extras.items() if sub in s.arm), None)
                if tag:
                    if tag not in extra or s.arm > extra[tag].arm:
                        extra[tag] = s
                elif selfhosted in s.arm and (own is None or s.arm > own.arm):
                    own = s
        out[lane] = {"claude": dict(sorted(claude.items())), "selfhosted": None, "extra": {}}
        if own:
            out[lane]["selfhosted"] = _own_summary(own)
        out[lane]["extra"] = {t: _own_summary(s) for t, s in extra.items()}
    return out


_BODIES: dict[tuple[str, str, str], dict] = {}  # (task, arm, runid) -> concurrency, wall_seconds


def _body_for(s: cost.ArmStats) -> dict:
    return _BODIES.get((s.task, s.arm, s.runid), {})


def load(results_dir: str | Path) -> list[cost.ArmStats]:
    """hrc_slm.cost.load_results, also remembering each file's concurrency (needed for throughput)."""
    for p in Path(results_dir).glob("*.json"):
        try:
            b = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(b, dict) and "arm" in b:
            task = cost._RESULT_TASK.get(b.get("task"), "")
            _BODIES[(task, str(b["arm"]), str(b.get("runid", "")))] = {
                k: b.get(k) for k in ("concurrency", "wall_seconds")
            }
    return cost.load_results(results_dir)


def sagemaker_monthly(
    cfg: dict, volume: float, service_s: float, mode: str, household_volume: float
) -> float:
    """Instances x up-hours x rate + amortized training, for one lane on its own endpoint."""
    e = cfg["endpoint"]
    rate = cost.endpoint_rate(cfg)
    if mode == "always_on":
        frac = 1.0
    else:  # scale-to-zero: up whenever any household is active (independent windows); cold starts not priced
        households = volume / household_volume
        frac = 1.0 - (1.0 - float(e["active_hours_fraction"])) ** households
    up_hours = e["hours_per_month"] * frac
    if up_hours <= 0:
        return cost.training_monthly(cfg)
    need = math.ceil(volume * service_s / (up_hours * 3600 * e["target_utilization"]))
    floor = e["min_instances"] if mode == "always_on" else 1
    return max(need, floor) * up_hours * rate + cost.training_monthly(cfg)


def local_monthly(volume: float, latency_s: float, local: dict) -> float:
    """ESTIMATE: electricity for the busy seconds on an already-owned machine (no hardware, no operator time)."""
    return volume * latency_s * local["slowdown_vs_g5"] * local["power_kw"] / 3600 * local["usd_per_kwh"]


def options(cfg: dict, lane: dict, household_volume: float) -> dict:
    """option name -> function(volume) -> USD/month."""
    opts = {}
    for fam, c in lane["claude"].items():
        opts[f"claude_{fam}"] = lambda v, p=c["usd_per_call"]: v * p
    sh = lane["selfhosted"]
    if sh:
        s = sh["service_s"]
        opts["sagemaker_always_on"] = lambda v: sagemaker_monthly(cfg, v, s, "always_on", household_volume)
        opts["sagemaker_scale_to_zero"] = lambda v: sagemaker_monthly(
            cfg, v, s, "scale_to_zero", household_volume
        )
        opts["local_gguf_estimate"] = lambda v: local_monthly(v, sh["latency_mean_s"], ASSUME["local"])
    for tag, ex in (lane.get("extra") or {}).items():
        opts[f"sagemaker_always_on_{tag}"] = lambda v, s=ex["service_s"]: sagemaker_monthly(
            cfg, v, s, "always_on", household_volume
        )
    return opts


def break_even(self_fn, claude_fn, volumes: list[int]) -> int | None:
    """Smallest grid volume from which self-hosting is <= Claude at every larger grid volume (curves are steps)."""
    best = None
    for v in reversed(volumes):
        if self_fn(v) <= claude_fn(v):
            best = v
        else:
            break
    return best


def build(results_dir: str | Path, config: str | Path, selfhosted: str = "tuned") -> dict:
    """Training is amortized with the config's training line for every self-hosted arm (not measured per arm)."""
    cfg = cost.load_config(config)
    inputs = lane_inputs(load(results_dir), selfhosted)
    rate_key = cfg["endpoint"]["instance"]
    out = {
        "assumptions": {
            **ASSUME,
            "endpoint": cfg["endpoint"],
            "endpoint_usd_per_hour": cost.endpoint_rate(cfg),
            "endpoint_rate_verified": rate_key in GPU_HOURLY and rate_key not in GPU_HOURLY_UNVERIFIED,
            "training_usd_per_month": cost.training_monthly(cfg),
            "training": cfg["training"],
        },
        "lanes": {},
    }
    for lane, li in inputs.items():
        hv = ASSUME["household_volume"][lane]
        opts = options(cfg, li, hv)
        curves = {name: [fn(v) for v in VOLUMES] for name, fn in opts.items()}
        be = {}
        for fam in li["claude"]:
            modes = ["sagemaker_always_on", "sagemaker_scale_to_zero"]
            modes += [k for k in opts if k.startswith("sagemaker_always_on_")]
            for mode in modes:
                if mode in opts:
                    v = break_even(opts[mode], opts[f"claude_{fam}"], VOLUMES)
                    be[f"{mode}_vs_{fam}"] = {"volume": v, "households": None if v is None else v / hv}
        at_household = {name: fn(hv) for name, fn in opts.items()}
        out["lanes"][lane] = {
            "unit": UNIT[lane], "inputs": li, "household_volume": hv, "volumes": VOLUMES,
            "curves": curves, "break_even": be, "monthly_at_household": at_household,
        }  # fmt: skip
    return out


def _fmt(x) -> str:
    if x is None:
        return "never (in range)"
    return f"{x:,.0f}" if x >= 100 else f"{x:.3g}"


def to_markdown(r: dict) -> str:
    a = r["assumptions"]
    L = ["# Break-even by lane (self-hosted vs Claude)", ""]
    L.append(
        f"Endpoint {a['endpoint']['instance']} at ${a['endpoint_usd_per_hour']:.2f}/h"
        f"{'' if a['endpoint_rate_verified'] else ' (UNVERIFIED rate)'}, target utilization "
        f"{a['endpoint']['target_utilization']}, training amortized ${a['training_usd_per_month']:.2f}/month. "
        "Each lane priced as if it had the endpoint to itself."
    )
    for lane, d in r["lanes"].items():
        u = d["unit"]
        L += [
            "",
            f"## {lane} (per {u[:-1]})",
            "",
            "| option | measured from | $ per " + u[:-1] + " | n |",
            "|---|---|---|---|",
        ]
        for fam, c in d["inputs"]["claude"].items():
            L.append(f"| Claude {fam} | {c['arm']} ({c['runid']}) | {c['usd_per_call']:.5f} | {c['n']} |")
        sh = d["inputs"]["selfhosted"]
        for ex in (d["inputs"].get("extra") or {}).values():
            L.append(
                f"| self-hosted | {ex['arm']} ({ex['runid']}) | {ex['service_s']:.3f} instance-s "
                f"(latency {ex['latency_mean_s']:.2f} s / concurrency {ex['concurrency']}) | {ex['n']} |"
            )
        if sh:
            L.append(
                f"| self-hosted | {sh['arm']} ({sh['runid']}) | {sh['service_s']:.3f} instance-s "
                f"(latency {sh['latency_mean_s']:.2f} s / concurrency {sh['concurrency']}) | {sh['n']} |"
            )
        L += ["", f"Monthly $ at one household ({d['household_volume']} {u}/month, assumed):", ""]
        L += [
            f"- {k}: ${v:,.2f}" if v >= 1 else f"- {k}: ${v:.4f}"
            for k, v in d["monthly_at_household"].items()
        ]
        L += [
            "",
            f"| break-even (self-hosted <= Claude from here up) | {u}/month | households |",
            "|---|---|---|",
        ]
        for k, v in d["break_even"].items():
            L.append(f"| {k} | {_fmt(v['volume'])} | {_fmt(v['households'])} |")
    L += [
        "",
        (
            "Caveats: scale-to-zero cold starts (minutes) are not priced and hurt interactive agent use; the local "
            "GGUF line is an estimate (electricity only, owned hardware, assumed speed); a lane sharing the endpoint "
            "with the other lane would reach break-even sooner."
        ),
    ]
    return "\n".join(L) + "\n"


def write(r: dict, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".json"), stem.with_suffix(".csv"), stem.with_suffix(".md")]
    paths[0].write_text(json.dumps(r, indent=2) + "\n")
    with paths[1].open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lane", "volume_per_month", "option", "usd_per_month"])
        for lane, d in r["lanes"].items():
            for name, ys in d["curves"].items():
                w.writerows([lane, v, name, round(y, 6)] for v, y in zip(d["volumes"], ys, strict=True))
    paths[2].write_text(to_markdown(r))
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--config", default="configs/cost.yaml")
    ap.add_argument("--out", default="results/cost_curve", help="output stem (.json/.csv/.md)")
    ap.add_argument("--selfhosted", default="tuned", help="substring of the self-hosted arm name")
    a = ap.parse_args(argv)
    r = build(a.results, a.config, a.selfhosted)
    for p in write(r, Path(a.out)):
        print("wrote", p)


if __name__ == "__main__":
    main()
