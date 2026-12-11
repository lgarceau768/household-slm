"""Offline re-scoring statistics over saved categorize results.

Pure functions: merchant-clustered bootstrap, merchant-macro accuracy, paired
McNemar + clustered CI of the accuracy difference, and corrected seen/unseen
strata. No model calls and no I/O.
"""

from __future__ import annotations

import random
from collections import defaultdict
from math import comb

from hrc_slm.eval.categorize import norm

NON_MERCHANT_CATEGORIES = frozenset({"Transfers & Payments", "Income & Credits", "Fees & Interest"})
MIN_SUBSTRING_LEN = 4  # shorter normalized names would match almost anything


def correct(row: dict) -> bool:
    pred = row.get("pred")
    return pred is not None and pred.get("category") == row["target"]["category"]


def cluster_key(row: dict) -> str:
    """Normalized target merchant_group, else meta.brand, else the row id."""
    for v in ((row.get("target") or {}).get("merchant_group"), (row.get("meta") or {}).get("brand")):
        k = norm(v or "")
        if k:
            return k
    return "id:" + str(row["id"])


def _clusters(rows: list[dict], score) -> list[tuple[float, int]]:
    agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for r in rows:
        a = agg[cluster_key(r)]
        a[0] += score(r)
        a[1] += 1
    return [(s, int(n)) for s, n in agg.values()]


def _boot(
    clusters: list[tuple[float, int]], reps: int, seed: int, alpha: float = 0.05
) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(clusters)
    if k == 0:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(reps):
        s = n = 0
        for _ in range(k):
            cs, cn = clusters[rng.randrange(k)]
            s += cs
            n += cn
        vals.append(s / n)
    vals.sort()
    lo = vals[int(reps * alpha / 2)]
    hi = vals[min(reps - 1, int(reps * (1 - alpha / 2)))]
    return (lo, hi)


def grouped_ci(
    scores: list[float], groups: list[str], reps: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile CI of the mean of scores, resampling the given groups (e.g. household seeds)."""
    agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for s, g in zip(scores, groups, strict=True):
        agg[g][0] += s
        agg[g][1] += 1
    return _boot([(s, int(n)) for s, n in agg.values()], reps, seed)


def paired_binary(
    a: dict[str, bool], b: dict[str, bool], groups: dict[str, str], reps: int = 2000, seed: int = 0
) -> dict:
    """Paired comparison of two arms' pass/fail on shared ids: exact McNemar and a group-clustered CI of the
    difference in pass rate (A minus B)."""
    ids = [i for i in a if i in b]
    a_only = sum(a[i] and not b[i] for i in ids)
    b_only = sum(b[i] and not a[i] for i in ids)
    d = [float(a[i]) - float(b[i]) for i in ids]
    lo, hi = grouped_ci(d, [groups.get(i, "id:" + i) for i in ids], reps, seed)
    return {
        "n": len(ids),
        "a_rate": sum(a[i] for i in ids) / len(ids) if ids else float("nan"),
        "b_rate": sum(b[i] for i in ids) / len(ids) if ids else float("nan"),
        "a_only": a_only,
        "b_only": b_only,
        "diff": sum(d) / len(d) if d else float("nan"),
        "diff_ci": [lo, hi],
        "mcnemar_p": mcnemar_exact(a_only, b_only),
    }


def accuracy(rows: list[dict]) -> float:
    return sum(correct(r) for r in rows) / len(rows) if rows else float("nan")


def clustered_ci(rows: list[dict], reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of accuracy, resampling merchant clusters with replacement."""
    return _boot(_clusters(rows, lambda r: float(correct(r))), reps, seed)


def merchant_macro_accuracy(rows: list[dict]) -> float:
    """Mean over merchant clusters of each cluster's accuracy."""
    cl = _clusters(rows, lambda r: float(correct(r)))
    return sum(s / n for s, n in cl) / len(cl) if cl else float("nan")


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact binomial McNemar p-value from the discordant counts."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_comparison(rows_a: list[dict], rows_b: list[dict], reps: int = 2000, seed: int = 0) -> dict:
    """Compare arm A against arm B on the row ids they share."""
    by_b = {r["id"]: r for r in rows_b}
    pairs = [(r, by_b[r["id"]]) for r in rows_a if r["id"] in by_b]
    a_only = sum(correct(a) and not correct(b) for a, b in pairs)
    b_only = sum(correct(b) and not correct(a) for a, b in pairs)
    # cluster by A's row (same id => same target) with a score of (a_correct - b_correct)
    diff_rows = [{**a, "_d": float(correct(a)) - float(correct(b))} for a, b in pairs]
    lo, hi = _boot(_clusters(diff_rows, lambda r: r["_d"]), reps, seed)
    n = len(pairs)
    diff = sum(r["_d"] for r in diff_rows) / n if n else float("nan")
    return {
        "n": n,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "diff": diff,
        "diff_ci": [lo, hi],
        "mcnemar_p": mcnemar_exact(a_only, b_only),
    }


def train_brand_keys(train_rows: list[dict]) -> set[str]:
    """Normalized meta.brand and spend-row target merchant_group across train rows."""
    keys: set[str] = set()
    for r in train_rows:
        b = norm((r.get("meta") or {}).get("brand") or "")
        if b:
            keys.add(b)
        t = r.get("target") or {}
        if t.get("kind") == "spend":
            g = norm(t.get("merchant_group") or "")
            if g:
                keys.add(g)
    return keys


def is_non_merchant(row: dict) -> bool:
    t = row["target"]
    return t.get("kind") != "spend" or t.get("category") in NON_MERCHANT_CATEGORIES


def _matches(text: str, brands: set[str]) -> bool:
    if not text:
        return False
    if text in brands:
        return True
    return any(
        (len(b) >= MIN_SUBSTRING_LEN and b in text) or (len(text) >= MIN_SUBSTRING_LEN and text in b)
        for b in brands
    )


def stratum(row: dict, brands: set[str], description: str | None = None) -> str:
    """'non_merchant', 'seen' or 'strict_unseen'.

    Seen = exact or substring match of the normalized merchant_group (or, when
    given, the input description) against the train brands.
    """
    if is_non_merchant(row):
        return "non_merchant"
    mg = norm(row["target"].get("merchant_group") or "")
    desc = norm(description or "")
    if _matches(mg, brands) or (desc and any(len(b) >= MIN_SUBSTRING_LEN and b in desc for b in brands)):
        return "seen"
    return "strict_unseen"


def strata_accuracy(
    rows: list[dict], brands: set[str], descriptions: dict[str, str] | None = None
) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {"seen": [], "strict_unseen": [], "non_merchant": []}
    for r in rows:
        groups[stratum(r, brands, (descriptions or {}).get(r["id"]))].append(r)
    return {k: {"n": len(v), "accuracy": accuracy(v) if v else None} for k, v in groups.items()}
