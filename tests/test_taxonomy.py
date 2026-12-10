import os
import re
from pathlib import Path

import pytest

from hrc_slm.taxonomy import CATEGORIES, TXN_KINDS

HRC = Path(os.environ.get("HRC_REPO", "/Users/lgarceau/Code/personal/household-report-card"))
TS = HRC / "apps/server/src/taxonomy.ts"


@pytest.mark.skipif(not TS.exists(), reason="HRC repo not available")
def test_taxonomy_matches_ts():
    text = TS.read_text()
    body = re.search(r"CATEGORIES: Record<string, string\[\]> = \{(.*?)\n\};", text, re.DOTALL).group(1)
    parsed: dict[str, list[str]] = {}
    for line in body.splitlines():
        m = re.match(r"\s*'?([^':]+?)'?:\s*\[(.*)\],?\s*$", line)
        if m:
            parsed[m.group(1)] = re.findall(r"'([^']*)'", m.group(2))
    assert list(CATEGORIES.items()) == list(parsed.items())
    kinds = re.search(r"TXN_KINDS = \[(.*?)\]", text, re.DOTALL).group(1)
    assert TXN_KINDS == tuple(re.findall(r"'([^']*)'", kinds))


def test_uncategorized_present():
    assert CATEGORIES["Uncategorized"] == []
