# Workstream 2: synthetic transactions

- `hrc_slm/synth/catalog/*.yaml`: real US merchant brands per HRC category/subcategory (target ≥ 1,500 brands, ≥ 30 per top-level category, with Charlotte NC local flavour plus national chains). Fields: brand, merchant_group (clean name), category, subcategory, descriptor variants (e.g. `HARRIS TEETER #0123`, `HT ONLINE`), typical amount range, issuer category hints per bank.
- `hrc_slm/synth/render.py`: render a brand into a raw descriptor for a given issuer format (Capital One card CSV, Chase, Truist, SoFi, SimpleFIN depository with `counterparty`), with processor prefixes (SQ *, TST*, PY *, PAYPAL *, TOAST*), store numbers, city/state, truncation to 22 to 25 chars like real card networks, and occasional typos.
- Also generate non-merchant rows: card payments, transfers, interest, fees, cash back, payroll, refunds (positive amounts on cards).
- Label = generator truth. Then run the oracle. If a built-in fires (payment/interest/transfer) the oracle label wins, and the two must agree (assert).
- Splits by **brand** (SHA-256 bucket of the brand name, not Python `hash()`): train 80 / dev 10 / test 10. Non-merchant rows are split by template.
- Output JSONL with fields: id, split, input {description, counterparty, issuer_category, amount, account_kind, date}, target {merchant_group, category, subcategory, kind}, meta {brand, issuer_format, template}.
- Deterministic with a seed; `uv run python -m hrc_slm.synth build --n 80000 --seed 7`.
