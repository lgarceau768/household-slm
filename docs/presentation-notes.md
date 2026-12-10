# Presentation notes (final project)

Running list of moments worth showing in the demo or slides. Aggregate numbers only; real household rows never appear.

## Easter egg: the cheap model beat the expensive one

Categorization baselines through Amazon Bedrock (first run, 2026-12-10, 500 synthetic test rows from brands never seen in training, plus the private real-data set):

| Model | Category accuracy (synthetic test) | Category accuracy (real data) | Cost per 1,000 calls | Invalid output |
|---|---|---|---|---|
| Claude Haiku 5.5 | 97.2% | 97.4% | about $0.14 | 1% / 0% |
| Claude Sonnet 5.5 | 94.2% | 95.7% | about $2.76 | 4.4% / 3.4% |

- Haiku hits about 97% category accuracy on both sets at roughly $0.14 per 1,000 calls.
- Sonnet is a little worse and roughly 20 times pricier, and it returns more invalid outputs.
- Why it matters for the story: the cheapest frontier model is already very good at this task, so the small tuned model has to beat a strong, cheap baseline. The honest question becomes "where does self-hosting win" (privacy, scale, the agent task) rather than "small beats big on price per call".

Open items before this goes on a slide:
- TODO: find out why Sonnet is worse and pricier here (suspect thinking tokens at the default effort, and the 512 max_tokens cut-off behind the invalid outputs). Re-run with the cause fixed before claiming "Sonnet is worse".
- TODO: add the Opus 5.5 row and the tuned Qwen3-8B row.
- Results files: `results/categorize_bedrock-*_base1.json` (synthetic) and `results/private/` (real data, gitignored).
