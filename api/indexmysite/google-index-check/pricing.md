# Index My Site Google Index Check: pricing

- source_url: https://indexmysite.app/docs/credits
- checked: 2026-12-09
- Cost basis: Index My Site credits. List price **$0.20 per credit** (20,000,000 microcents); **$0.10 per credit** on plans or bulk purchases of $1,000+ (10,000,000 microcents). Which one applies depends on how the platform key's account buys credits.
- The app does no credit or price math. It reports raw counts read from the vendor response in `output_meta.outputs[0]` (a raw item), under `extra`. The pricing expression on the store version does every multiplication, with `prices.per_credit` in microcents.
- `extra.upstream_credits` (where present) is the vendor's own figure, informational only: **never price on it**.
- Every function not listed below is free and reports `OutputMeta(inputs=[], outputs=[])`.
- Read extra fields as `get_extra(first(outputs,"raw"),"<name>",0.0)`. Valid CEL only, no `??`.

## check_google_index

Vendor rule: 1 credit per URL searched; `unsupported` and `unavailable` URLs use none; credits are not returned whatever the result.

| extra field | Vendor source |
| --- | --- |
| `urls_searched` | results whose `status` is `found` or `not_found` (explicit enum) |
| `urls_unsupported` | results with `status == "unsupported"` |
| `urls_unavailable` | results with `status == "unavailable"` |
| `upstream_credits` | `creditsUsed`, informational only |

Fee = `urls_searched` x `prices.per_credit`. CEL source: `get_extra(first(outputs,"raw"),"urls_searched",0.0)`.

Estimate: max `size(task_inputs.urls)` credits (1 to 10 URLs per request), min 0.

`get_index_check_allowance` is free.
