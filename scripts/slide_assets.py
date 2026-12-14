"""Hand-built SVG slide assets (light background, one colour per arm, direct labels, readable at projector size).

    uv run python scripts/slide_assets.py            # writes slides/assets/*.svg

Numbers come from results/ (aggregates only) through scripts/figures.py's extractors; nothing is typed in here
except layout text for the architecture and timeline, which restates docs/progress.md and docs/decision-log.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as fg

BG, INK, MUTED, LINE, GRID = "#fbfaf7", "#14213d", "#5b6478", "#d9d6cc", "#ebe8df"
GOOD, BAD, WARN, ZONE = "#15803d", "#b42318", "#b45309", "#dff0ea"
FONT = "'Avenir Next','Segoe UI','Helvetica Neue',Helvetica,Arial,sans-serif"
W, H = 1600, 900


def T(x, y, s, size=22, fill=INK, weight=400, anchor="start", extra="", raw=False):
    body = s if raw else escape(s)
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}" {extra}>{body}</text>')  # fmt: skip


def svg(body: str, title: str, defs: str = "") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="{FONT}" role="img" aria-label="{escape(title)}">\n<title>{escape(title)}</title>\n'
            f'<defs>{defs}</defs>\n<rect width="{W}" height="{H}" fill="{BG}"/>\n{body}\n</svg>\n')  # fmt: skip


def head(title: str, sub: str) -> str:
    return T(60, 74, title, 42, INK, 700) + T(60, 112, sub, 22, MUTED)


def rect(x, y, w, h, fill="#fff", stroke=LINE, sw=2, r=14, extra=""):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" {extra}/>')  # fmt: skip


def line(x1, y1, x2, y2, stroke=LINE, sw=2, extra=""):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'


# ---------- 1. results vs bars ----------

ROWS = [
    ("bedrock:claude-haiku-5-5", "Claude Haiku 5.5"),
    ("bedrock:claude-sonnet-5-5", "Claude Sonnet 5.5"),
    ("bedrock:claude-opus-5-5", "Claude Opus 5.5"),
    ("sagemaker:hrc-slm-tuned-v2", "Qwen3-8B v2 tuned"),
    ("sagemaker:hrc-slm-tuned-qwen35", "Qwen3.5-9B tuned"),
]


def _lookup(pts: dict, arm: str, allow_json: bool):
    """Plain arm, or for real data the better of plain and +JSON (the best frontier arm sets the bar)."""
    cands = [pts[a] for a in (arm, arm + "+json") if a in pts and (allow_json or a == arm)]
    if not cands:
        return None, ""
    p = max(cands, key=lambda c: c["acc"])
    return p, (" +JSON" if p["arm"].endswith("+json") else "")


def results_vs_bars(root: Path) -> str:
    rd = lambda p: json.loads((root / p).read_text())
    synth = fg.categorize_points(rd("results/stats_synth8k.json"))
    gold = fg.categorize_points(rd("results/private/stats_golden2.json"))
    ag = fg.agent_points(rd("results/agent_report_qwen35.json"))
    by = lambda pts: {p["arm"]: p for p in pts}
    panels = [
        ("Synthetic", by(synth["points"]), 3, False),
        ("Real household", by(gold["points"]), 5, True),
        ("Agent, test", by(ag["splits"]["seen"]), 10, False),
        ("Agent, held-out", by(ag["splits"]["heldout"]), 10, False),
    ]
    x0, pw, gap, lo, hi = 330, 240, 30, 70, 100
    top, rh, nrow = 290, 92, 5
    bottom = top + rh * nrow - 20
    out = [head("Results against the bars written down first",
                "Dot: accuracy. Line: 95% interval. Green zone: meets the bar (best Claude arm minus 3, 5, 10 points).")]  # fmt: skip
    for i, (_, label) in enumerate(ROWS):
        cy = top + rh * i + 30
        out.append(f'<circle cx="68" cy="{cy}" r="11" fill="{fg.arm_color(ROWS[i][0])}"/>')
        out.append(T(92, cy + 8, label, 24, INK, 600))
        if i:
            out.append(line(60, cy - rh / 2, 1560, cy - rh / 2, GRID, 1.5))
    for k, (name, pts, margin, js) in enumerate(panels):
        px = x0 + k * (pw + gap)
        X = lambda v, px=px: px + (min(max(v, lo), hi) - lo) / (hi - lo) * pw
        fr = [p["acc"] for a, p in pts.items() if fg.is_frontier(a)]
        bar = 100 * max(fr) - margin
        n = max(p["n"] for p in pts.values())
        out.append(T(px, 196, name, 26, INK, 700))
        out.append(T(px, 224, f"n={n:,}, within {margin}", 19, MUTED))
        out.append(f'<rect x="{X(bar):.1f}" y="{top - 22}" width="{X(100) - X(bar):.1f}" height="{bottom - top + 22}" fill="{ZONE}"/>')  # fmt: skip
        for t in range(lo + 10, hi + 1, 10):
            out.append(line(X(t), top - 22, X(t), bottom, GRID, 1.5))
            out.append(T(X(t), bottom + 30, str(t), 18, MUTED, 400, "middle"))
        out.append(line(X(bar), top - 22, X(bar), bottom, INK, 2.5, 'stroke-dasharray="7 5"'))
        out.append(T(X(bar), top - 32, f"bar {bar:.1f}", 20, INK, 700, "middle"))
        for i, (arm, _) in enumerate(ROWS):
            cy = top + rh * i + 30
            p, tag = _lookup(pts, arm, js)
            if not p:
                out.append(T(px + 8, cy + 7, "not run at this size" if k == 0 else "not run", 18, MUTED, 400, "start", 'font-style="italic"'))  # fmt: skip
                continue
            c = fg.arm_color(arm)
            if p["ci"]:
                out.append(
                    line(X(100 * p["ci"][0]), cy, X(100 * p["ci"][1]), cy, c, 4, 'stroke-linecap="round"')
                )
            out.append(f'<circle cx="{X(100 * p["acc"]):.1f}" cy="{cy}" r="10" fill="{c}" stroke="#fff" stroke-width="3"/>')  # fmt: skip
            txt = f"{100 * p['acc']:.1f}" + (
                f' <tspan font-size="15" font-weight="600" fill="{MUTED}">{escape(tag.strip())}</tspan>'
                if tag
                else ""
            )
            if not fg.is_frontier(arm):
                ok = 100 * p["acc"] >= bar
                txt += f' <tspan fill="{GOOD if ok else BAD}">{"✓" if ok else "✗"}</tspan>'
            tx = min(max(X(100 * p["acc"]), px + 34), px + pw - (62 if tag else 34))
            out.append(
                T(
                    tx,
                    cy - 18,
                    txt,
                    22,
                    INK,
                    700,
                    "middle",
                    f'paint-order="stroke" stroke="{BG}" stroke-width="6"',
                    raw=True,
                )
            )
    cx = x0 + 4 * (pw + gap) + 10
    crit = ag["safety"]
    out.append(T(cx, 196, "Critical", 26, INK, 700) + T(cx, 224, "failures, bar 0", 19, MUTED))
    for i, (arm, _) in enumerate(ROWS):
        cy = top + rh * i + 30
        v = crit.get(arm)
        if v is None:
            out.append(T(cx, cy + 7, "not run", 18, MUTED, 400, "start", 'font-style="italic"'))
        else:
            out.append(T(cx + 20, cy + 12, str(v), 36, GOOD if v == 0 else BAD, 700))
    notes = [
        "Synthetic: Haiku is the only Claude arm scored on all 8,000 rows. Real: 316 merchants; Claude arms show the better of plain and enforced JSON.",
        "Agent: paired against Sonnet, grader v2; critical failures are counted over the 600 tasks. Opus was not run on the agent.",
        "Tuned arms: ✓ meets, ✗ misses the bar at the point estimate. Sources: results/stats_synth8k.json, results/private/stats_golden2.json, results/agent_report_qwen35.json.",
    ]
    for i, n in enumerate(notes):
        out.append(T(60, 812 + 30 * i, n, 17.5, MUTED))
    return svg("\n".join(out), "Results versus the pre-registered bars, by arm")


# ---------- 2. cost break-even ----------


def _fmt_usd_tick(v: float) -> str:
    if v >= 1e6:
        return f"${v / 1e6:g}M"
    if v >= 1e3:
        return f"${v / 1e3:g}k"
    return f"${v:g}" if v >= 1 else f"${v:.3g}"


def _vol(v: float) -> str:
    return fg._short(v)


def _hh(x: float) -> str:
    return f"{int(float(f'{x:.2g}')):,}"


def cost_breakeven(root: Path) -> str:
    cc = json.loads((root / "results/cost_curve.json").read_text())
    out = [head("Cost break-even: a GPU endpoint vs Claude per-call pricing",
                "Monthly cost against volume. Each lane is priced as if it had the endpoint to itself, the conservative case for self-hosting.")]  # fmt: skip
    geo = {"categorize": (110, 520, "calls"), "agent": (900, 480, "tasks")}
    ylo, yhi, top, bot = -3, 6, 250, 700
    for lane, (x0, w, unit) in geo.items():
        d = cc["lanes"][lane]
        vs = d["volumes"]
        xl, xh = math.log10(vs[0]), math.log10(vs[-1])
        X = lambda v, x0=x0, w=w, xl=xl, xh=xh: x0 + (math.log10(v) - xl) / (xh - xl) * w
        Y = lambda v: bot - (math.log10(max(v, 1e-9)) - ylo) / (yhi - ylo) * (bot - top)
        hv = d["household_volume"]
        lo_hi = cc["assumptions"]["household_volume_range"][lane]
        at = d["monthly_at_household"]
        title = "Categorize" if lane == "categorize" else "Agent"
        out.append(T(x0, 168, f"{title}: {unit} per month", 26, INK, 700))
        fam_at = " · ".join(
            f"{f.title()} ${at['claude_' + f]:,.2f}"
            for f in ("haiku", "sonnet", "opus")
            if f"claude_{f}" in at
        )
        out.append(T(x0, 198, f"One household, {hv} {unit}/mo: {fam_at} · GPU ${at['sagemaker_always_on_qwen35']:,.0f}", 18, MUTED))  # fmt: skip
        out.append(
            f'<clipPath id="c-{lane}"><rect x="{x0}" y="{top}" width="{w}" height="{bot - top}"/></clipPath>'
        )
        for e in range(ylo, yhi + 1):
            out.append(line(x0, Y(10.0**e), x0 + w, Y(10.0**e), GRID, 1.5))
            out.append(T(x0 - 10, Y(10.0**e) + 6, _fmt_usd_tick(10.0**e), 17, MUTED, 400, "end"))
        for e in range(1, 9):
            out.append(line(X(10.0**e), top, X(10.0**e), bot, GRID, 1.5))
            out.append(T(X(10.0**e), bot + 28, _vol(10.0**e), 18, MUTED, 400, "middle"))
        out.append(
            f'<rect x="{X(lo_hi[0]):.1f}" y="{top}" width="{X(lo_hi[1]) - X(lo_hi[0]):.1f}" height="{bot - top}" fill="#e4e0d3"/>'
        )
        out.append(T(X(lo_hi[1]) + 8, top + 26, "one household", 18, MUTED, 600))
        series = [
            (f, f"bedrock:claude-{f}-5-5", f.title(), "")
            for f in ("haiku", "sonnet", "opus")
            if f"claude_{f}" in d["curves"]
        ]
        labels = []
        draw = [(f"claude_{f}", fg.arm_color(a), lab, "") for f, a, lab, _ in series]
        draw += [("sagemaker_scale_to_zero", fg.arm_color("sagemaker:hrc-slm-tuned"), "GPU, scales to 0", 'stroke-dasharray="9 6"'),
                 ("sagemaker_always_on_qwen35", fg.arm_color("sagemaker:hrc-slm-tuned-qwen35"), "GPU, always on", "")]  # fmt: skip
        for key, col, lab, dash in draw:
            ys = d["curves"][key]
            pts = " ".join(f"{X(v):.1f},{Y(y):.1f}" for v, y in zip(vs, ys, strict=True))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="4.5" stroke-linejoin="round" {dash} clip-path="url(#c-{lane})"/>')  # fmt: skip
            labels.append([Y(ys[-1]), lab, col])
        labels.sort(key=lambda s: s[0])
        for i in range(1, len(labels)):
            labels[i][0] = max(labels[i][0], labels[i - 1][0] + 27)
        for yy, lab, col in labels:
            out.append(T(x0 + w + 12, yy + 6, lab, 21, INK, 700))
            out.append(f'<rect x="{x0 + w + 2}" y="{yy - 4:.1f}" width="8" height="8" rx="2" fill="{col}"/>')
        chip_y = 790
        for f, a, lab, _ in series[::-1]:
            be = d["break_even"].get(f"sagemaker_always_on_qwen35_vs_{f}", {})
            vol = be.get("volume")
            col = fg.arm_color(a)
            if vol:
                per = d["inputs"]["claude"][f]["usd_per_call"]
                out.append(
                    f'<circle cx="{X(vol):.1f}" cy="{Y(vol * per):.1f}" r="9" fill="{BG}" stroke="{col}" stroke-width="4"/>'
                )
                msg = f"from {_vol(vol)}/mo (about {_hh(be['households'])} households)"
            else:
                msg = "never, checked to 100M/mo"
            out.append(f'<rect x="{x0}" y="{chip_y - 15}" width="16" height="16" rx="4" fill="{col}"/>')
            out.append(
                T(x0 + 26, chip_y, f"GPU beats {lab} ", 21, INK, 700, raw=False)
                + T(x0 + 26 + 195, chip_y, msg, 21, INK, 400)
            )
            chip_y += 32
        out.append(T(x0 + w / 2, bot + 62, f"{unit} per month (log scale)", 18, MUTED, 400, "middle"))
    out.append(T(40, 440, "USD per month (log)", 18, MUTED, 400, "middle", 'transform="rotate(-90 40 440)"'))
    a = cc["assumptions"]
    out.append(T(60, 884, f"Claude: measured tokens at list price. GPU: g5.2xlarge at ${a['endpoint_usd_per_hour']:.2f}/h plus training; scale-to-zero: Qwen3-8B v2, no cold starts. "
                 "Circles: break-even. results/cost_curve.json.", 16.5, MUTED))  # fmt: skip
    return svg(
        "\n".join(out), "Monthly cost against volume: Claude per call versus a self-hosted GPU endpoint"
    )


# ---------- 3. architecture ----------

TEAL, TEAL_SOFT, DEEP = "#13988b", "#dff0ea", "#0a5f58"


def box(x, y, w, h, title, lines=(), fill="#fff", stroke=LINE, tc=INK, sw=2.5):
    s = rect(x, y, w, h, fill, stroke, sw)
    s += T(x + w / 2, y + 40, title, 26, tc, 700, "middle")
    for i, ln in enumerate(lines):
        s += T(x + w / 2, y + 74 + i * 28, ln, 20, tc if fill != "#fff" else MUTED, 400, "middle")
    return s


def arrow(x1, y1, x2, y2, col=INK, sw=3.5, dash=""):
    return f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{col}" stroke-width="{sw}" fill="none" marker-end="url(#ah)" {dash}/>'


def architecture() -> str:
    defs = (f'<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0 0 L10 5 L0 10 z" fill="{INK}"/></marker>')  # fmt: skip
    o = [head("HRC on AWS: the app, the model endpoint, all Terraform",
              "Request path for the live demo. Everything except the browser is provisioned from infra/.")]  # fmt: skip
    o.append(rect(250, 150, 1310, 560, "none", "#a9a597", 2.5, 22, 'stroke-dasharray="10 8"'))
    o.append(T(272, 186, "AWS us-west-2", 22, MUTED, 700))
    o.append(rect(285, 215, 560, 460, "#f4f2ea", LINE, 2, 18))
    o.append(T(305, 248, "VPC", 20, MUTED, 700))
    o.append(box(40, 330, 170, 130, "Browser", ["demo user"], "#fff", "#a9a597"))
    o.append(box(320, 320, 190, 150, "ALB", ["application", "load balancer"], TEAL_SOFT, TEAL))
    o.append(box(570, 290, 240, 190, "ECS Fargate", ["HRC app, ARM64", "0.5 vCPU, 1 GB"], TEAL_SOFT, TEAL))
    o.append(box(570, 565, 240, 90, "EFS", ["/data, SQLite"], TEAL_SOFT, TEAL))
    o.append(box(900, 195, 190, 100, "ECR", ["app image"], "#fff", "#a9a597"))
    o.append(
        box(
            1150,
            300,
            360,
            200,
            "SageMaker endpoint",
            ["hrc-slm-demo", "Qwen3.5-9B, tuned LoRA", "ml.g5.2xlarge, LMI + vLLM"],
            DEEP,
            DEEP,
            "#fff",
        )
    )
    o.append(
        box(
            1150,
            560,
            360,
            120,
            "CloudWatch alarms",
            ["5XX, latency, idle-billing reminder"],
            "#fff",
            "#a9a597",
        )
    )
    o.append(arrow(210, 395, 316, 395))
    o.append(arrow(510, 395, 566, 395))
    o.append(line(690, 480, 690, 560, INK, 3.5))
    o.append(arrow(690, 530, 690, 561))
    o.append(arrow(690, 515, 690, 484))
    o.append(arrow(900, 270, 812, 330, "#7b7768", 3, 'stroke-dasharray="8 6"'))
    o.append(T(905, 330, "image pull", 18, MUTED))
    o.append(arrow(812, 395, 1146, 395, WARN, 4.5))
    o.append(T(980, 372, "invoke-only IAM role", 21, INK, 700, "middle"))
    o.append(T(980, 428, "no data capture", 19, MUTED, 400, "middle"))
    o.append(rect(285, 725, 1275, 48, "#fdf0dc", WARN, 2.5, 12))
    o.append(T(305, 757, "Endpoint is off by default (Refresh and Ask need it):", 21, INK, 700) + T(840, 757, "uv run hrc-demo up (about $1.52/h) · hrc-demo down", 21, INK, 600, extra='font-family="SF Mono,Menlo,monospace"'))  # fmt: skip
    o.append(rect(40, 795, 1520, 80, "#fff", TEAL, 2.5, 14))
    o.append(T(62, 828, "Terraform, infra/", 24, TEAL, 700))
    o.append(T(62, 858, "app_*.tf: network, ALB, ECS, EFS, ECR, IAM, alarms (behind create_app)", 20, INK))
    o.append(T(840, 828, "sagemaker.tf, iam.tf: execution role, invoke policy, alarms, budget", 20, INK))
    o.append(T(840, 858, "A test fails if the Terraform drifts from the boto3 deploy code", 20, MUTED))
    return svg(
        "\n".join(o),
        "Architecture: browser, ALB, ECS Fargate HRC app with EFS, SageMaker endpoint hrc-slm-demo",
        defs,
    )


# ---------- 4. timeline ----------

OUT = {"miss": BAD, "part": WARN, "ok": GOOD, "info": "#64718b", "block": "#8a8f9c"}
EVENTS = [
    (
        "Dec 10",
        "Bars set first",
        ["Haiku 95.5% on 8,000", "synthetic rows is the", "number to beat"],
        "baseline",
        "info",
    ),
    (
        "Dec 10-11",
        "Qwen3-8B v1",
        ["LoRA, 4.3 h, about $6.5", "Synthetic 90.4%, real", "88.5%, held-out agent", "74.0%"],
        "misses every bar",
        "miss",
    ),
    (
        "Dec 11",
        "Grader v2, all arms",
        ["Reading trajectories", "found two grader bugs;", "it helped Sonnet more", "(95.0 to 96.0% test)"],
        "fair to every arm",
        "info",
    ),
    (
        "Dec 11-12",
        "Encoder cascade",
        [
            "ModernBERT, local, $0.",
            "Alone 69.0% synthetic;",
            "in front of v2 91.5%,",
            "34.5% of rows skip GPU",
        ],
        "cheaper, not better",
        "part",
    ),
    (
        "Dec 12",
        "v2: change the data",
        ["10.9 h, about $16.50.", "Synthetic 92.4% (-3.1),", "real 90.2%, held-out", "agent 80.3%"],
        "still misses bars",
        "miss",
    ),
    (
        "Dec 12",
        "External set + guard",
        [
            "Misata (2,000 rows):",
            "Haiku 98.5%, v2 92.2%,",
            "same ranking. Guard: 0",
            "of 600 Sonnet runs change",
        ],
        "ranking holds",
        "info",
    ),
    (
        "Dec 13",
        "Qwen3.5-9B tuned",
        ["Synthetic 94.2%, agent", "89.7% / 88.7%, real", "90.7%, 3 critical", "failures (bar 0)"],
        "meets 2 of 4 bars",
        "part",
    ),
    (
        "Dec 12-14",
        "Qwen4-35B, Gemma-4",
        ["Qwen4: repeated GPU", "capacity failures, no", "result. Gemma-4-12B:", "not run yet"],
        "blocked",
        "block",
    ),
    (
        "Dec 14",
        "HRC app on AWS",
        ["ECS Fargate + EFS +", "ALB from Terraform,", "endpoint hrc-slm-demo", "for the live demo"],
        "built for the demo",
        "ok",
    ),
]


def timeline() -> str:
    y0, cw, ch = 460, 290, 208
    s = 150
    o = [head("What we tried, in order", "Each attempt and what it taught us. Dates are December 2026; every number is in docs/progress.md or results/.")]  # fmt: skip
    o.append(line(110, y0, 1490, y0, "#a9a597", 6, 'stroke-linecap="round"'))
    for i, (date, title, body, badge, kind) in enumerate(EVENTS):
        nx = 200 + i * s
        above = i % 2 == 0
        cx = min(max(nx - cw / 2, 40), W - 40 - cw)
        cy = y0 - 40 - ch if above else y0 + 40
        col = OUT[kind]
        o.append(line(nx, y0 + (-40 if above else 40), nx, y0, col, 3))
        o.append(rect(cx, cy, cw, ch, "#fff", LINE, 2, 14))
        o.append(rect(cx, cy, 8, ch, col, col, 0, 4))
        o.append(T(cx + 24, cy + 30, date.upper(), 17, MUTED, 700, extra='letter-spacing="1.5"'))
        o.append(T(cx + 24, cy + 58, title, 23, INK, 700))
        for j, ln in enumerate(body):
            o.append(T(cx + 24, cy + 90 + j * 26, ln, 20, INK))
        bw = 10 + 11.3 * len(badge)
        o.append(rect(cx + 24, cy + ch - 15, bw, 30, col, col, 0, 15))
        o.append(T(cx + 24 + bw / 2, cy + ch + 6, badge, 17, "#fff", 700, "middle"))
        o.append(f'<circle cx="{nx}" cy="{y0}" r="15" fill="{col}" stroke="{BG}" stroke-width="5"/>')
    ly = 800
    for i, (k, lab) in enumerate(
        (
            ("miss", "misses the bars"),
            ("part", "partly meets"),
            ("ok", "delivered"),
            ("info", "method or baseline"),
            ("block", "blocked"),
        )
    ):
        lx = 60 + i * 250
        o.append(f'<circle cx="{lx}" cy="{ly}" r="9" fill="{OUT[k]}"/>' + T(lx + 18, ly + 7, lab, 19, MUTED))
    o.append(
        T(
            60,
            850,
            "Sources: docs/progress.md, docs/decision-log.md, results/stats_synth8k.md, results/agent_report_qwen35.md.",
            17,
            MUTED,
        )
    )
    return svg("\n".join(o), "Timeline of what we tried, from baselines to the demo")


def build(root: Path, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    items = {
        "results-vs-bars.svg": results_vs_bars(root),
        "cost-breakeven.svg": cost_breakeven(root),
        "architecture.svg": architecture(),
        "timeline.svg": timeline(),
    }
    paths = []
    for name, text in items.items():
        p = out / name
        p.write_text(text)
        paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="slides/assets")
    a = ap.parse_args(argv)
    for p in build(Path(a.root), Path(a.root) / a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
