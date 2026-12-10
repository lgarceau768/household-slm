# Workstream 1: HRC oracle port

Goal: a Python port of HRC's deterministic categorizer, so synthetic data is labeled exactly the way the app labels it.

- Port `apps/server/src/pipeline/normalize.ts` (`cleanMerchant`, `detectKind`, the patterns, `ISSUER_FALLBACK`) and `pipeline/categorize.ts` (`Categorizer`, without the DB: rules, map and overrides are passed in) to `hrc_slm/oracle/`.
- `hrc_slm/taxonomy.py` mirrors `taxonomy.ts`. A test parses the TS file (path from the `HRC_REPO` env var, skipped if absent) and fails on drift.
- Parity: `scripts/hrc_fixtures.ts` is run with `bun` inside the HRC repo. It runs the TS functions over a fixed list of inputs and writes `tests/fixtures/hrc_parity.json` (committed: synthetic inputs only). Pytest checks that the Python output is identical.
- Keep the order of precedence exactly: rule → builtin → payment/transfer → map → issuer → income; the vape/tobacco CAT-01 fix; overrides last.
