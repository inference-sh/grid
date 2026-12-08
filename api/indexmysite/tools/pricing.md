# Pricing

What the vendor charges for each function this app exposes, so the app's price can be set from it.

- source_url: <the vendor's pricing page>
- checked: <YYYY-MM-DD>
- confidence: <high | medium | low: how sure the rates below are, and why>

| function | upstream rate | unit | notes |
|----------|---------------|------|-------|
| get_ai_visibility_allowance | | request | GET /api/tools/ai-visibility |
| check_ai_visibility | | request | POST /api/tools/ai-visibility |
| get_index_check_allowance | | request | GET /api/tools/index-check |
| check_google_index | | request | POST /api/tools/index-check |

A metered function reports what it consumed in `output_meta` (for example
`OutputMeta(outputs=[RawMeta(cost=...)])`), and the app's price is set from that.
A free function reports `OutputMeta(inputs=[], outputs=[])`.
