"""Load and validate the merchant brand catalog (catalog/*.yaml).

Each file has a top-level `category` and a list of brands. A brand may override `category` itself.
Brands are deduplicated across files by lower-cased name: identical labels merge (descriptors are
unioned); conflicting labels (same brand, different category/subcategory) are dropped entirely because
an ambiguous brand would teach the model noise. Dropped names are reported in `Catalog.conflicts`.
Entries that differ only in subcategory within one category are resolved: a specific subcategory beats
the generic ones ("General merchandise", "Online retail"), otherwise the first file (alphabetical) wins.
"""

from __future__ import annotations

import string
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hrc_slm.taxonomy import CATEGORIES

CATALOG_DIR = Path(__file__).parent / "catalog"
CATALOG_V2_DIR = Path(__file__).parent / "catalog_v2"  # retrain-v2 additions, loaded for versions v2 and v3
CATALOG_V3_DIR = Path(__file__).parent / "catalog_v3"  # retrain-v3 additions, loaded only for version v3
PLACEHOLDERS = frozenset({"city", "state", "store"})
PROCESSORS = frozenset({"none", "square", "toast", "paypal", "clover", "stripe", "google", "apple"})
GENERIC_SUBCATEGORIES = frozenset({"General merchandise", "Online retail"})
ISSUER_KEYS = ("capitalone", "chase", "truist", "simplefin")


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class Brand:
    brand: str
    merchant_group: str
    category: str
    subcategory: str
    descriptors: tuple[str, ...]
    amount: tuple[float, float]
    processor: str
    issuer: dict[str, str]
    source: str = ""

    @property
    def key(self) -> str:
        return self.brand.lower()


@dataclass
class Catalog:
    brands: list[Brand]
    conflicts: list[str] = field(default_factory=list)  # brand names dropped for conflicting labels
    merged: int = 0  # duplicate entries folded into an earlier identical-label brand

    def by_category(self) -> dict[str, list[Brand]]:
        out: dict[str, list[Brand]] = defaultdict(list)
        for b in self.brands:
            out[b.category].append(b)
        return dict(out)

    def summary(self) -> dict[str, Any]:
        return {
            "brands": len(self.brands),
            "per_category": dict(sorted(Counter(b.category for b in self.brands).items())),
            "conflicts_dropped": sorted(self.conflicts),
            "duplicates_merged": self.merged,
        }


def _fail(where: str, msg: str) -> CatalogError:
    return CatalogError(f"{where}: {msg}")


def _text(where: str, field_name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, f"{field_name} must be a non-empty string, got {value!r}")
    return value.strip()


def _parse_brand(raw: Any, file_category: str, source: str) -> Brand:
    if not isinstance(raw, dict):
        raise _fail(source, f"brand entry must be a mapping, got {raw!r}")
    name = _text(source, "brand", raw.get("brand"))
    where = f"{source}:{name}"
    category = _text(where, "category", raw.get("category", file_category))
    if category not in CATEGORIES:
        raise _fail(where, f"category {category!r} is not in the taxonomy")
    sub = _text(where, "subcategory", raw.get("subcategory"))
    if sub not in CATEGORIES[category]:
        raise _fail(where, f"subcategory {sub!r} is not a {category} subcategory")
    descs = raw.get("descriptors")
    if not isinstance(descs, list) or not descs:
        raise _fail(where, "descriptors must be a non-empty list")
    descriptors = tuple(_text(where, "descriptor", d) for d in descs)
    for d in descriptors:
        try:
            fields = {f for _, f, _, _ in string.Formatter().parse(d) if f}
        except ValueError as e:
            raise _fail(where, f"bad descriptor {d!r}: {e}") from e
        if not fields <= PLACEHOLDERS:
            raise _fail(where, f"descriptor {d!r} uses unknown placeholders {sorted(fields - PLACEHOLDERS)}")
    amt = raw.get("amount")
    if (
        not isinstance(amt, list)
        or len(amt) != 2
        or not all(isinstance(x, int | float) and not isinstance(x, bool) for x in amt)
        or not 0 < amt[0] <= amt[1]
    ):
        raise _fail(where, f"amount must be [lo, hi] with 0 < lo <= hi, got {amt!r}")
    processor = raw.get("processor", "none")
    if processor not in PROCESSORS:
        raise _fail(where, f"unknown processor {processor!r}")
    issuer = raw.get("issuer")
    if not isinstance(issuer, dict):
        raise _fail(where, "issuer must be a mapping")
    issuer_hints = {k: _text(where, f"issuer.{k}", issuer.get(k)) for k in ISSUER_KEYS}
    return Brand(
        brand=name,
        merchant_group=_text(where, "merchant_group", raw.get("merchant_group")),
        category=category,
        subcategory=sub,
        descriptors=descriptors,
        amount=(float(amt[0]), float(amt[1])),
        processor=processor,
        issuer=issuer_hints,
        source=source,
    )


def load_catalog(directory: str | Path | None = None, extra_dirs: list[str | Path] | None = None) -> Catalog:
    """Load every catalog/*.yaml (files starting with "_" are ignored), validate, and dedupe.

    extra_dirs are loaded after the main directory and deduped together with it (same conflict rules).
    """
    root = Path(directory) if directory else CATALOG_DIR
    files = sorted(p for p in root.glob("*.yaml") if not p.name.startswith("_"))
    if not files:
        raise CatalogError(f"no catalog files in {root}")
    for extra in extra_dirs or []:
        more = sorted(p for p in Path(extra).glob("*.yaml") if not p.name.startswith("_"))
        if not more:
            raise CatalogError(f"no catalog files in {extra}")
        files += more
    groups: dict[str, list[Brand]] = {}
    for path in files:
        try:
            doc = yaml.safe_load(path.read_text())
        except yaml.YAMLError as e:
            raise _fail(path.name, f"invalid YAML: {e}") from e
        if not isinstance(doc, dict) or not isinstance(doc.get("brands"), list):
            raise _fail(path.name, "expected a mapping with a 'brands' list")
        file_category = _text(path.name, "category", doc.get("category"))
        for raw in doc["brands"]:
            b = _parse_brand(raw, file_category, path.name)
            groups.setdefault(b.key, []).append(b)

    brands: list[Brand] = []
    conflicts: list[str] = []
    merged = 0
    for entries in groups.values():
        if len({b.category for b in entries}) > 1:
            conflicts.append(entries[0].brand)
            continue
        specific = [b for b in entries if b.subcategory not in GENERIC_SUBCATEGORIES]
        first = (specific or entries)[0]
        if len(entries) > 1:
            merged += len(entries) - 1
            descs = tuple(dict.fromkeys(d for b in entries for d in b.descriptors))
            first = Brand(**{**first.__dict__, "descriptors": descs})
        brands.append(first)
    return Catalog(brands=brands, conflicts=conflicts, merged=merged)
