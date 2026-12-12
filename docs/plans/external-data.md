# External test set from public Hugging Face transaction data

Board item `hf-external-data` (rubric I, model functionality and evaluation). Operator request (2026-12-11): bring in
a public Hugging Face financial dataset to supplement the handcrafted data. Decision-log 39: use it **first as an
independent external test set** for categorization; a disjoint training slice is only a later option. Built
2026-12-12 offline: public files from huggingface.co only, no paid or live model calls. `{{...}}` = not measured yet.

Why it matters: our synthetic test set comes from our own generator and catalog, and the teacher shares those
assumptions. The golden set is real but small and from one household. A dataset nobody on the project wrote,
labelled by someone else, measures generalization to unseen merchants and other banks' statement formats for every
arm on equal terms.

## 1. Datasets reviewed

| Dataset (revision) | License | What | Decision |
|---|---|---|---|
| **misatadata/us-bank-transactions** (free preview), commit `a3d5d6d2ee8c9e4a88e23ed35f82e6fb9d82983b` | **CC BY 4.0** (card and LICENSE.txt) | 148,936 posted transactions from 100 simulated households, Oct 2024 to Sep 2026. Raw statement lines as Chase, Bank of America, Wells Fargo, Citi, Capital One, Amex and Discover print them, with amount, date, account type, clean merchant name and a (category, subcategory) label | **Imported.** Has everything an HRC input row needs (description, signed amount, account kind, date) plus a fine-grained label |
| DoDataThings/us-bank-transaction-categories-v2, commit `3e8d052cb7b362fb1a04b6064d2331982553ea56` | MIT | 68,000 synthetic descriptors, 17 balanced categories, `[debit]/[credit]` prefix | **Not imported.** Only a sign, no amount, date or account; 17 coarse labels, of which at most two (Rent, Fees) map to a single HRC subcategory, so `cat_sub_acc` could not be scored; balanced classes are far from any household's mix |
| mindweave/bank-transactions-us | CC BY-NC 4.0 | small synthetic set | non-commercial: out |
| mitulshah/transaction-categorization | MIT, gated | 1M+ rows, unknown provenance | unknown source: out |

**No real personal data.** The Misata card and license state that every person, account, card and transaction is
simulated. Company names are real (as on real statement lines); person names in ACH and Zelle lines are invented.
Zelle/P2P rows are dropped by the mapping anyway. Required credit: "US Bank and Card Transactions preview, Misata
(misata.studio), CC BY 4.0".

Provenance written by the importer: `data/external/raw/misata/provenance.json` (zip sha256
`47785d36392c627dae0be401d671c51115645582f727f488e42a5b1907aebed8`).

## 2. Pipeline and counts

`scripts/import_hf_transactions.py` (tests: `tests/test_import_hf_transactions.py`, offline fixtures).

| Step | Rows |
|---|---:|
| Source transactions | 148,936 |
| Mapped to an HRC (category, subcategory) | 123,802 (83.1%) |
| Dropped: merchant name seen in our train/dev or SFT data | 70,617 |
| Dropped: non-merchant description template seen in our data | 3,991 |
| After decontamination | 49,194 |
| After dedupe (digit-free description x account kind x sign) | 8,033 |
| **Test set** (`data/external/misata_test.jsonl`) | **2,000** (1,472 merchants, 39 subcategories) |
| Pool (rest, minus test merchants; unused) | 2,229 (3,804 dropped for sharing a merchant with the test set) |

- **Mapping:** `configs/hf_category_map_misata.yaml` lists all 107 source pairs by hand: an HRC target or a drop
  with its reason. Targets are checked against `hrc_slm/taxonomy.py` (the build refuses otherwise). Biggest drops:
  public transit 6,699 (no HRC subcategory), P2P 7,190 (purpose unknown), gas utility 1,554, ATM cash 1,158, gig
  income 1,057, mortgage 910. Refunds on a debit account (444) are dropped because HRC's built-in reads a depository
  inflow as income. Fraud rows (105) are dropped.
- **Decontamination:** a merchant row is dropped when its normalized merchant name equals, or shares a prefix of 6+
  characters with, any brand or `merchant_group` in `data/synth{,_v2}/{train,dev}.jsonl` or
  `data/sft{,_v2}/{train,dev}.jsonl` (agent tool results included): 1,325 names. A non-merchant row (transfer, payroll
  template, fee, interest) is dropped when its digit-free description equals one of 35,339 descriptions in
  the same files. Brands only in our synthetic *test* split are not trained on and are kept. The big national brands
  mostly fall out, so the set is mostly unseen local merchants: every row has `meta.seen_brand = false`.
- **Sampling:** proportional to the decontaminated mix per HRC subcategory, with a floor of 15 rows (or all there
  are), round-robin over merchants inside a subcategory, seed 0.
- **Row format:** identical to `data/synth/test.jsonl`; `counterparty` and `issuer_category` are null (the dataset
  has no issuer category strings, and passing its MCC would leak the label). `meta` adds `source: misata`,
  `source_id` (the dataset's transaction id) and `template` (the source pair).

Subcategories in the test set: Dining & Bars/Bakery 61; Dining & Bars/Bar 97; Dining & Bars/Coffee 128; Dining & Bars/Fast food 237; Dining & Bars/Food delivery 6; Dining & Bars/Liquor store 77; Dining & Bars/Restaurant 238; Fees & Interest/Bank fee 12; Fees & Interest/Interest 1; Gifts/Donation 15; Groceries/Supermarket 152; Groceries/Warehouse club 20; Health & Fitness/Dental 24; Health & Fitness/Gym membership 82; Health & Fitness/Medical 92; Housing/Electric utility 18; Housing/Home improvement 47; Housing/Internet 15; Housing/Phone 5; Housing/Rent 15; Housing/Water & sewer 16; Income & Credits/Interest earned 2; Income & Credits/Paycheck 29; Insurance/Auto insurance 15; Insurance/Renters insurance 4; Personal Care/Haircut 145; Shopping/Clothing 15; Shopping/General merchandise 80; Shopping/Online retail 6; Subscriptions & Software/AI tools 5; Subscriptions & Software/Video streaming 6; Transfers & Payments/Card payment 7; Transfers & Payments/Internal transfer 118; Transportation/Car payment 15; Transportation/Gas 40; Transportation/Gas & convenience 15; Transportation/Maintenance 114; Transportation/Tolls 11; Travel/Lodging 15.

## 3. Cross-check with HRC's rule oracle

HRC's built-in rules (`hrc_slm.oracle.Categorizer()`, no household rules or map) fire on 12,640 of the
123,802 mapped rows. Agreement: category **96.2%**, category + subcategory **100.0%**
where the rule gives a subcategory, kind 96.2%. All 483 disagreements are transfers from savings into
checking ("Online Transfer From Sav ..."), which HRC's built-in reads as income because its depository transfer
pattern does not cover that wording; HRC handles them with a household rule, so the target stays Internal transfer.
One mapping was changed to follow the oracle: foreign transaction fees are Bank fee (HRC's `FEE_PAT`), not the
taxonomy's "Foreign transaction fee".

## 4. Category mix (%)

| Category | External test (n=2,000) | Synthetic test (n=8,000) | Real household (golden v2, aggregate) |
|---|---:|---:|---:|
| Dining & Bars | 42.2 | 20.0 | 39.1 |
| Health & Fitness | 9.9 | 4.9 | 3.6 |
| Transportation | 9.8 | 7.5 | 12.7 |
| Groceries | 8.6 | 12.1 | 10.8 |
| Personal Care | 7.2 | 2.7 | 4.4 |
| Transfers & Payments | 6.3 | 4.2 | 2.3 |
| Housing | 5.8 | 6.1 | 1.4 |
| Shopping | 5.1 | 10.2 | 11.1 |
| Income & Credits | 1.6 | 7.4 | 2.3 |
| Insurance | 0.9 | 1.7 | 0.9 |
| Travel | 0.8 | 3.6 | 3.6 |
| Gifts | 0.8 | 1.7 | 0.1 |
| Fees & Interest | 0.7 | 3.2 | 0.1 |
| Subscriptions & Software | 0.5 | 7.2 | 4.4 |
| Entertainment & Recreation | 0.0 | 4.3 | 2.5 |
| Pets | 0.0 | 2.2 | 0.6 |
| Medicinal plants | 0.0 | 1.1 | 0.1 |
| Loans | 0.0 | 0.0 | 0.2 |
| **Total variation vs external** | - | 0.361 | 0.22 |

The external set is closer to the real household (total variation 0.22) than our synthetic test is to the external
set (0.361); dining dominates both real data sets. The audit measured synthetic vs real at 0.28
(docs/dataset-audit.md). Entertainment, Pets, Loans and Medicinal plants are absent after decontamination and dedupe
(their few source merchants are in our catalog, or the pair was dropped).

## 5. Known label-convention differences

- **merchant_group is the dataset's clean name**, not HRC's household map. Payroll rows carry the 16-character ACH
  company name ("…Servi" style truncation), so `merchant_group_acc` on income rows is strict. Non-merchant lines use
  HRC's fixed groups (Transfer, Card payment, Interest, Card fee, Interest earned); depository fees use "Bank fee",
  for which HRC has no built-in convention. Category and cat_sub are the headline metrics on this set.
- **Mapping choices that follow HRC's catalog, not the dataset:** convenience stores -> Transportation / Gas &
  convenience; supercenters and discount stores -> Shopping / General merchandise; movie theatres -> Entertainment &
  Recreation / Events; gyms, yoga and cycle studios -> Health & Fitness / Gym membership; home improvement -> Housing;
  car wash, auto parts and repair -> Transportation / Maintenance; warehouse clubs -> Groceries / Warehouse club;
  fuel at warehouse clubs and grocers -> Gas; paying a card from checking -> Internal transfer (kind transfer), the
  card side -> Card payment (kind payment); refunds on a card keep the spend category with kind refund.
- **Description formats differ from the household's banks** (this set: Chase, BofA, Wells, Citi, Capital One, Amex,
  Discover wrappers such as `Card Purchase 05/15 … Card 1234`, `CHECKCARD`, `Purchase authorized on`; the
  household: Capital One, Chase, Truist, SoFi, SimpleFIN). That shift is part of what this set measures.
- **Most local merchant names are generated** by Misata ("descriptor_evidence: generated"), so they test reading a
  descriptor (`SQ *HARBOR KETTLE COFFEE`) rather than brand knowledge.
- One alias slips past name matching: ChatGPT (5 rows) is kept although the catalog has OpenAI.

## 6. First measurement ($0, local)

The ModernBERT encoder arm (decision-log encoder work) ran locally on the 2,000 rows:
`results/external/categorize_encoder-modernbert-base-v2_misata1.json` (not committed).

| Arm | category_acc | cat_sub_acc | merchant_group_acc | kind_acc | Same arm on synthetic test |
|---|---:|---:|---:|---:|---|
| encoder:modernbert-base-v2 | 62.1% | 40.9% | 0.0% | 98.4% | 69.0% / 49.6% |

The encoder returns HRC's normalized descriptor as merchant_group, which keeps these banks' wrappers
("CARD PURCHASE 12/26 SQ …"), hence 0%. By category: Transfers & Payments 83%, Dining 71%, Shopping 20%.
Every LLM arm: {{EXT_HAIKU}}, {{EXT_SONNET_JSON}}, {{EXT_V1}}, {{EXT_V2}}, {{EXT_QWEN35}}, {{EXT_QWEN4}}.

## 7. Eval commands (paid; main session)

Rebuild (free, needs network to huggingface.co only for `download`):

```bash
uv run python scripts/import_hf_transactions.py download
uv run python scripts/import_hf_transactions.py build --real data/private/golden_v2.jsonl   # real data: shares only
```

Arms (2,000 rows each; costs from measured $/1k calls in results/categorize_*):

```bash
D=data/external/misata_test.jsonl; O=results/external
uv run python -m hrc_slm.eval categorize --arm bedrock:claude-haiku-5-5        --data $D --out-dir $O --runid misata1 --concurrency 4  # ~$0.29
uv run python -m hrc_slm.eval categorize --arm 'bedrock:claude-haiku-5-5?json'  --data $D --out-dir $O --runid misata1 --concurrency 4  # ~$0.38
uv run python -m hrc_slm.eval categorize --arm bedrock:claude-sonnet-5-5       --data $D --out-dir $O --runid misata1 --concurrency 4  # ~$5.50
uv run python -m hrc_slm.eval categorize --arm 'bedrock:claude-sonnet-5-5?json' --data $D --out-dir $O --runid misata1 --concurrency 4  # ~$7.40
# self-hosted, while the endpoint is up for other evals (ml.g5.2xlarge $1.52/h; ~0.5 $/1k calls measured => ~$1 each)
uv run python -m hrc_slm.eval categorize --arm sagemaker:hrc-slm-tuned-v2     --data $D --out-dir $O --runid misata1
uv run python -m hrc_slm.eval categorize --arm sagemaker:hrc-slm-tuned        --data $D --out-dir $O --runid misata1   # v1, only if deployed
uv run python -m hrc_slm.eval categorize --arm sagemaker:hrc-slm-tuned-qwen35 --data $D --out-dir $O --runid misata1
uv run python -m hrc_slm.eval categorize --arm sagemaker:{{QWEN4_ENDPOINT}}   --data $D --out-dir $O --runid misata1   # p5.4xlarge $7.91/h, ~$2-4
# offline cascade, $0 once both files exist (threshold already chosen on dev)
uv run python -m hrc_slm.encoder cascade --encoder $O/categorize_encoder-modernbert-base-v2_misata1.json \
  --fallback $O/categorize_sagemaker-hrc-slm-tuned-v2_misata1.json --threshold 0.98 --runid misata1
```

Use `--concurrency 1` instead when the latency/cost numbers of a self-hosted arm are to be reported. Claude arms
together: about **$14** (Opus optional, ~$11 more). Self-hosted: about $1 of endpoint time per arm when the endpoint
is already up; a dedicated deploy adds about 20 minutes ($0.50 on g5.2xlarge). Report category and cat_sub with
merchant-clustered CIs (`hrc_slm/eval/stats.py`), paired on the same rows.

## 8. The pool (not used)

`data/external/misata_pool.jsonl` (2,229 rows, `split: pool`) is merchant-disjoint from the test set and from our
training data. It is a candidate training slice only if a later run is planned, and only after the external test
numbers are recorded, so the test set stays independent.
