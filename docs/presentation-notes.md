# Presentation notes (final project)

Running list of moments worth showing in the demo or slides. Aggregate numbers only; real household rows never appear.

## Easter egg: the cheap model beat the expensive one

Categorization baselines through Amazon Bedrock (first run, 2026-12-10, 500 synthetic test rows from brands never seen in training, plus the private real-data set):

| Model | Category accuracy (synthetic test) | Category accuracy (real data) | Cost per 1,000 calls | Invalid output |
|---|---|---|---|---|
| Claude Haiku 5.5 | 97.2% | 97.4% | about $0.14 | 1% / 0% |
| Claude Opus 5.5 | 96.6% | 92.2% | about $5.54 | 2.2% / 6.0% |
| Claude Sonnet 5.5 | 94.2% | 95.7% | about $2.76 | 4.4% / 3.4% |

- Haiku hits about 97% category accuracy on both sets at roughly $0.14 per 1,000 calls.
- Sonnet is a little worse and roughly 20 times pricier. The price gap is simply list price ($2 vs $0.10 per million input tokens; both write about 60 output tokens per call).
- The accuracy gap is a format problem, not intelligence: in 4.4% of calls Sonnet answers with a paragraph of reasoning instead of the JSON object, and those count as invalid. Among valid answers Sonnet is about 98.5% accurate and Haiku about 98.2%, so they are effectively tied.
- Why it matters for the story: the cheapest frontier model is already very good at this task, so the small tuned model has to beat a strong, cheap baseline. The honest question becomes "where does self-hosting win" (privacy, scale, the agent task) rather than "small beats big on price per call".

Open items before this goes on a slide:
- TODO: add the tuned Qwen3-8B row (training job `hrc-slm-qwen3-8b-v1-od`, about 4.3 hours, started 2026-12-10 18:24 UTC).
- Results files: `results/categorize_bedrock-*_base1.json` (synthetic) and `results/private/` (real data, gitignored).

### With JSON enforced (structured outputs), 2026-12-10

| Model | Synthetic test | Real data | Cost per 1,000 calls | Invalid |
|---|---|---|---|---|
| Claude Haiku 5.5 + JSON | 98.4% | 96.6% | about $0.19 | 0% |
| Claude Sonnet 5.5 + JSON | 98.2% | 97.4% | about $3.70 | 0% |

- Confirmed: Sonnet's gap was format, not accuracy. Once the reply schema is enforced, Haiku and Sonnet tie (within one or two rows on 500 and 116), and Haiku is still about 20 times cheaper.
- The schema adds input tokens, so both cost a bit more per call than without it.
- Opus without enforcement is the weakest on real data (92.2%, 6% invalid): the biggest model is not the best categorizer here.
- Run with `--arm 'bedrock:<model>?json'`; results in `results/categorize_bedrock-*-json_json1.json`.

### Real data at scale (1,237 rows from the live HRC database, 708 unseen brands), 2026-12-10

| Model | All | Seen brands | Unseen brands | Invalid | $ / 1k calls |
|---|---|---|---|---|---|
| Sonnet 5.5 + JSON | 97.0% | 99.6% | 95.1% | 0% | 3.68 |
| Haiku 5.5 | 96.4% | 99.1% | 94.4% | 0.2% | 0.15 |
| Haiku 5.5 + JSON | 95.6% | 99.6% | 92.5% | 0% | 0.19 |
| Opus 5.5 | 95.0% | 99.1% | 91.9% | 2.3% | 5.57 |
| Sonnet 5.5 | 89.2% | 97.5% | 83.1% | 8.6% | 2.76 |

- The bar the tuned model has to clear: about 96% overall and 94% on unseen brands, at Haiku's $0.15 per 1,000 calls.
- Best accuracy (Sonnet + JSON) is only 0.6 point above plain Haiku at 25 times the price.
- Opus is the most expensive and not the most accurate. Plain Sonnet loses most of its points to prose answers (8.6% invalid).
- Unseen brands are where models differ; on seen brands everyone is at 97.5-99.6%.
