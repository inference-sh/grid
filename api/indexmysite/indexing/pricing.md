# Pricing

What the vendor charges for each function this app exposes, so the app's price can be set from it.

- source_url: <the vendor's pricing page>
- checked: <YYYY-MM-DD>
- confidence: <high | medium | low: how sure the rates below are, and why>

| function | upstream rate | unit | notes |
|----------|---------------|------|-------|
| list_jobs | | request | GET /api/indexing/jobs |
| submit_urls | | request | POST /api/indexing/jobs |
| get_job | | request | GET /api/indexing/jobs/{id} |
| approve_job_urls | | request | POST /api/indexing/jobs/{id}/approve |
| recheck_job_urls | | request | POST /api/indexing/jobs/{id}/recheck |
| submit_job_urls_unchecked | | request | POST /api/indexing/jobs/{id}/submit-unchecked |
| list_projects | | request | GET /api/indexing/projects |
| create_project | | request | POST /api/indexing/projects |
| get_project | | request | GET /api/indexing/projects/{id} |
| rename_project | | request | PATCH /api/indexing/projects/{id} |
| list_project_sitemaps | | request | GET /api/indexing/projects/{id}/sitemaps |
| watch_sitemap | | request | POST /api/indexing/projects/{id}/sitemaps |
| delete_sitemap | | request | DELETE /api/indexing/sitemaps/{id} |
| update_sitemap | | request | PATCH /api/indexing/sitemaps/{id} |
| check_sitemap_now | | request | POST /api/indexing/sitemaps/{id}/check |
| dismiss_sitemap_urls | | request | POST /api/indexing/sitemaps/{id}/dismiss |
| submit_sitemap_urls | | request | POST /api/indexing/sitemaps/{id}/submit |
| list_sitemap_urls | | request | GET /api/indexing/sitemaps/{id}/urls |

A metered function reports what it consumed in `output_meta` (for example
`OutputMeta(outputs=[RawMeta(cost=...)])`), and the app's price is set from that.
A free function reports `OutputMeta(inputs=[], outputs=[])`.
