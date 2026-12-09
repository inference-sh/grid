# Index My Site AI Visibility Check: pricing

- source_url: https://indexmysite.app/docs/credits
- checked: 2026-12-09
- Unit: Index My Site credits. List price **$0.20 per credit** (20,000,000 microcents); **$0.10 per credit** on plans or bulk purchases of $1,000+ (10,000,000 microcents). Which rate applies depends on how the platform key's account buys credits.
- The app reports what it used as `output_meta.outputs[0]` = `RawMeta(extra={"credits": <n>, ...})`. Price with `prices.per_credit`:
  `int(get_extra(first(outputs,"raw"),"credits",0.0) * double(prices.per_credit))`
- Every function not listed below is free and reports `OutputMeta(inputs=[], outputs=[])`.

| Function | Credits | Source of the number |
| --- | --- | --- |
| `check_ai_visibility` | 1 per question, all three engines (ChatGPT, Google AI Mode, AI Overviews) included; returned if every engine fails | `creditsUsed` in the vendor response |
| `get_ai_visibility_allowance` | free | |

Estimate: exact 1 credit per task (0 when every engine fails).
