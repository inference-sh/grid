# Index My Site Google Index Check: pricing

- source_url: https://indexmysite.app/docs/credits
- checked: 2026-12-09
- Unit: Index My Site credits. List price **$0.20 per credit** (20,000,000 microcents); **$0.10 per credit** on plans or bulk purchases of $1,000+ (10,000,000 microcents). Which rate applies depends on how the platform key's account buys credits.
- The app reports what it used as `output_meta.outputs[0]` = `RawMeta(extra={"credits": <n>, ...})`. Price with `prices.per_credit`:
  `int(get_extra(first(outputs,"raw"),"credits",0.0) * double(prices.per_credit))`
- Every function not listed below is free and reports `OutputMeta(inputs=[], outputs=[])`.

| Function | Credits | Source of the number |
| --- | --- | --- |
| `check_google_index` | 1 per URL searched; `unsupported` and `unavailable` URLs use none; not returned whatever the result | `creditsUsed` in the vendor response |
| `get_index_check_allowance` | free | |

Estimate: max `size(task_inputs.urls)` credits (1 to 10 URLs per request), min 0.
