# Index My Site Indexing: pricing

- source_url: https://indexmysite.app/docs/credits
- checked: 2026-12-09
- Unit: Index My Site credits. List price **$0.20 per credit** (20,000,000 microcents); **$0.10 per credit** on plans or bulk purchases of $1,000+ (10,000,000 microcents). Which rate applies depends on how the platform key's account buys credits.
- The app reports what it used as `output_meta.outputs[0]` = `RawMeta(extra={"credits": <n>, ...})`. Price with `prices.per_credit`:
  `int(get_extra(first(outputs,"raw"),"credits",0.0) * double(prices.per_credit))`
- Every function not listed below is free and reports `OutputMeta(inputs=[], outputs=[])`.

| Function | Credits | Source of the number |
| --- | --- | --- |
| `submit_urls` | 1 per sent URL for Google, +1 with `bing`, +1 with `fast` (job `creditsPerUrl` 1-3) | The job the vendor returns, after page checks settle |

How `submit_urls` counts:
- Credits are reserved only after the vendor's page checks. The app polls `GET /api/indexing/jobs/{id}` every 5 s for up to 300 s until no URL is `checking_page` or `queued`.
- `credits = (URLs in funded, submitting, submitted, checking, not_indexed, indexed, refunded) x creditsPerUrl - bingCreditsReturned`.
- Not charged and not reported: `skipped`, `failed`, `needs_review` (until approved), `awaiting_credits`.
- `extra` also carries `charged_urls`, `credits_per_url`, `pending_urls` (URLs still in checks when the wait ended: not billed in this task).
- The 1 standard credit the vendor returns for a URL confirmed not indexed around day 14 is not reflected (it happens after the task ends).

Estimate (from `task_inputs`): max `size(task_inputs.urls) * (1 + fast + bing)` credits; min 0 (every URL may be skipped).

Known gaps, free in this app but use credits upstream: `approve_job_urls`, `recheck_job_urls`, `submit_job_urls_unchecked` (URLs they release are charged at the job's `creditsPerUrl` when sent), and URLs left `awaiting_credits` that the vendor sends later.
