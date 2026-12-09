# Index My Site Indexing: pricing

- source_url: https://indexmysite.app/docs/credits
- checked: 2026-12-09
- Cost basis: Index My Site credits. List price **$0.20 per credit** (20,000,000 microcents); **$0.10 per credit** on plans or bulk purchases of $1,000+ (10,000,000 microcents). Which one applies depends on how the platform key's account buys credits.
- The app does no credit or price math. It reports raw counts read from the vendor response in `output_meta.outputs[0]` (a raw item), under `extra`. The pricing expression on the store version does every multiplication, with `prices.per_credit` in microcents.
- `extra.upstream_credits` (where present) is the vendor's own figure, informational only: **never price on it**.
- Every function not listed below is free and reports `OutputMeta(inputs=[], outputs=[])`.
- Read extra fields as `get_extra(first(outputs,"raw"),"<name>",0.0)`. Valid CEL only, no `??`.

## submit_urls

Vendor rule: 1 credit per sent URL for Google, +1 per URL with `bing`, +1 per URL with `fast` (the job's `creditsPerUrl`, 1 to 3). Skipped and failed URLs are not charged. Bing credits are returned at once if Bing is unavailable.

The app waits (polls `GET /api/indexing/jobs/{id}` every 5 s, up to 300 s) until no URL is `checking_page` or `queued`, then reports from that job:

| extra field | Vendor source (verbatim) |
| --- | --- |
| one field per status in the job's `counts` object, named as the vendor names it (e.g. `funded`, `submitting`, `submitted`, `checking`, `not_indexed`, `indexed`, `refunded`, `skipped`, `failed`, `needs_review`, `awaiting_credits`, `checking_page`, `queued`) | `job.counts.<status>`; only the statuses present in the response appear |
| `credits_per_url` | `job.creditsPerUrl` |
| `bing_credits_returned` | `job.bingCreditsReturned`, 0 when absent |
| `pending_urls` | `counts.checking_page + counts.queued` when the wait ended (not yet decided by the vendor) |
| `upstream_credits` | only if the job response carries a charged/reserved credits figure; the spec has none today, so it is absent |

Fee = (sum of the charged-status counts) x `credits_per_url` - `bing_credits_returned`, all x `prices.per_credit`.
Charged statuses (a credit is reserved): `funded`, `submitting`, `submitted`, `checking`, `not_indexed`, `indexed`, `refunded`.
Not charged: `skipped`, `failed`, `needs_review`, `awaiting_credits`, `checking_page`, `queued`.

CEL source (for the pricing agent to write; each name read with `get_extra(...,0.0)`):
`(funded + submitting + submitted + checking + not_indexed + indexed + refunded) * credits_per_url - bing_credits_returned`, floored at 0, x `prices.per_credit`.

Estimate from `task_inputs`: max `size(task_inputs.urls) * (1 + (fast?1:0) + (bing?1:0))` credits; min 0 (every URL may be skipped).

Known gaps (free in this app, credits used upstream): `approve_job_urls`, `recheck_job_urls`, `submit_job_urls_unchecked` release URLs that are charged when sent; URLs still pending when the wait ends, and `awaiting_credits` URLs, are charged by the vendor after the task. The day-14 refund of 1 credit for a URL confirmed not indexed is not reflected.
