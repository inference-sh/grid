# Index My Site AI Visibility Check: pricing

- source_url: https://indexmysite.app/docs/credits
- checked: 2026-12-09
- Cost basis: Index My Site credits. List price **$0.20 per credit** (20,000,000 microcents); **$0.10 per credit** on plans or bulk purchases of $1,000+ (10,000,000 microcents). Which one applies depends on how the platform key's account buys credits.
- The app does no credit or price math. It reports raw counts read from the vendor response in `output_meta.outputs[0]` (a raw item), under `extra`. The pricing expression on the store version does every multiplication, with `prices.per_credit` in microcents.
- `extra.upstream_credits` (where present) is the vendor's own figure, informational only: **never price on it**.
- Every function not listed below is free and reports `OutputMeta(inputs=[], outputs=[])`.
- Read extra fields as `get_extra(first(outputs,"raw"),"<name>",0.0)`. Valid CEL only, no `??`.

## check_ai_visibility

Vendor rule: 1 credit per question, all three engines (ChatGPT, Google AI Mode, AI Overviews) included; returned if every engine fails.

| extra field | Vendor source |
| --- | --- |
| `questions_answered` | 1 when at least one engine answered, 0 when every engine failed |
| `engines_answered` | engines whose `status` is `cited`, `mentioned`, `not_cited` or `no_answer` (explicit enum; `unavailable` is a failure) |
| `upstream_credits` | `creditsUsed`, informational only |

Fee = `questions_answered` x `prices.per_credit`. CEL source: `get_extra(first(outputs,"raw"),"questions_answered",0.0)`.

Estimate: max 1 credit, min 0 (every engine fails).

`get_ai_visibility_allowance` is free.
