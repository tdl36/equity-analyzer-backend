# Bounded UNH / CP Sonnet validation — December 2, 2026

## Decision

Keep model defaults unchanged. One five-stage Sonnet run per meeting completed; ten received calls, no automatic retries and no additional paid correction loop. The unedited candidates do not meet the publication-ready standard. This is a targeted regression evaluation, not a new matched comparison against Opus or investor acceptance.

## Implementation

New requests use `scope-faithful-editor-v5`. Existing v4 and earlier requests retain their recipe and call identities. The new recipe removes a correction-prompt conflict that encouraged retaining a return expectation even when the original was conditional. It distinguishes calculated starting points from quoted guidance, newer dated investor views from older thesis context, targets from ambiguous achieved language, and existing activity from new flows or prospective projects. Headline scope is explicitly checked alongside body claims. No ticker-specific research or estimates are embedded in the production prompt.

Block references can use stable original-passage IDs or context IDs, resolved to unchanged evidence. Unknown IDs cannot fall back to a model-supplied quote, and model output is not mutated. Exact identity still does not establish semantic support.

The private evaluation has source-hashed, source-anchored review rubrics plus reusable deterministic regression probes in `scripts/check_investor_note_benchmark.py`. Probe passes are explicitly distinct from semantic review and investor acceptance. Probes detect selected known patterns; they do not certify every claim, and semantic review remains necessary.

## Results

| Meeting | Calls | Seconds | Words | Estimated API USD | Decision |
|---|---:|---:|---:|---:|---|
| UNH | 5 | 124.91 | 1091 | 1.048526 | Needs review |
| CP | 5 | 116.72 | 1131 | 0.704436 | Needs review |

Total **$1.752962** estimated API token cost, excluding assistant subscription usage and invoice reconciliation. Both have exact resolved block references. Neither has investor acceptance. Model audits remain allegations, not verified defect counts.

UNH improves conditional-return handling, algorithm versus investor-estimate attribution, year-end leverage status and the investor's cautiously positive stance. The source review still finds a cross-year spending-mix overgeneralization, and the opening/detail structure needs tightening. Four of five targeted probes pass; no general accuracy pass is claimed.

CP still loses a current/prior period distinction, omits existing activity while giving a stronger forward-looking headline, and maps prospective projects to sectors more specifically than the original. Numerical-basis and process-language problems remain. One of three targeted probes passes. This does not establish equal or better overall quality than the prior candidate.

We stopped paid tests on these failures as agreed. The useful result is a narrower diagnosis: better citations and additional review instructions alone do not reliably preserve claim scope during compression. A subsequent change should constrain drafting to adjudicated atomic claims and verify headline/body scope before another model comparison. Do not solve this by repeatedly paying the same writer to rewrite its own mistakes, or by manually editing a candidate and calling it model performance.

## Preservation and validation

All 26 previously hashed source/run snapshots remain unchanged. Original complete Q&A, separate Meeting Assessment, approved context and production notes are untouched. No email, acceptance or production research write occurred. Private candidates, source reviews and comparison are at `~/.codex/private/charlie-investor-v5-2026-12-02/comparison.html`. The candidate text has not been manually rewritten.

31 focused investor-note tests, 1,989 safe broader backend tests, 5 benchmark-checker tests and 307 frontend tests pass. Python compile and required frontend build pass. The benchmark-checker suite was added after the broader test discovery and run separately. No pytest. T419 release verification is recorded in AI_HANDOFF.md after deployment.
