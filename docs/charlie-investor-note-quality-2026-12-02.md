# UNH / CP investor-note quality follow-up — December 2, 2026

## Decision

Keep model defaults unchanged. Sonnet is substantially faster and cheaper on matched four-stage runs, but neither Sonnet nor the current Opus baseline established publication-ready factual reliability. The revised Sonnet notes are review candidates, not accepted notes. No original summary, complete Q&A, Meeting Assessment, thesis or estimate was overwritten or approved.

## Implemented

New requests use `claim-faithful-editor-v4`; existing v2/v3 calls and request identities remain frozen. New requests do not import old drafts that never saw this policy.

1. A separate material-fact framing step records period, scope, status and qualifications before drafting. Stable passage IDs resolve to exact original text; the model does not retype citations for this step. Unknown IDs, missing fields and invalid statuses stop generation before drafting. This proves passage identity, **not** semantic truth or complete meeting coverage.
2. Drafting, evidence review and correction explicitly distinguish pilots from realized savings, spending from return/savings, targets from actuals, old and new business flows, and different years. Investor estimates remain separate from management claims.
3. Reviewer calibration rejects demands for needless attribution and treats critiques as allegations to check, not authority. Explicit “no defect/no real issue” observations are not counted as anchored problems. Even anchored findings are labelled as model allegations, not verified facts.
4. Public-language checks flag approval/source-processing language and filler quotations. Explicit private-review blocks stay private. Evidence-quality diagnostics in thematic bullets are separated into private review. If a diagnostic qualifies a numeric assertion, the whole sentence moves; the renderer never removes only the caveat or silently invents a replacement. Raw structured output and removed sentences are retained.
5. Exact-reference, public-language and audit gates remain visible; there is no automatic investor acceptance. Complete Q&A and Meeting Assessment remain on their original saved companion outputs.

## Live evaluation

41 explicitly authorized model submissions, all with received responses; **$7.235720 estimated API token cost** across successful and unsuccessful experiments. No ambiguous call was retried. Four unchanged, known received drafts were reused after exact prompt-hash checks rather than regenerated. This estimate excludes assistant-plan usage and is not an invoice reconciliation.

The initial matched comparison used the same four-stage recipe and inputs on both models:

| Meeting | Model | Full run seconds | Estimated USD | Result |
|---|---|---:|---:|---|
| UNH | Sonnet 5.5 | 119.97 | .600856 | Needs review |
| UNH | Opus 4.6 | 465.87 | 1.229760 | Needs review |
| CP | Sonnet 5.5 | 103.10 | .365058 | Needs review |
| CP | Opus 4.6 | 383.58 | .744525 | Needs review |

Reviewer calibration was then evaluated on both models using known drafts. It did not eliminate interpretation errors. One CP Opus correction added a private-review group outside the original schema and stopped; no paid call was repeated. The renderer now handles that explicit private group without exposing it in the note.

A quotation-based fact-framing experiment stopped on inaccurate copied passages for both meetings. Replacing copied passages with source IDs removed that specific failure. Final Sonnet candidates used the five-stage indexed-framing recipe, followed by an additional audit of the final shared-note rendering:

| Candidate | Final words | Five stages + final rendering audit, estimated USD |
|---|---:|---:|
| UNH | 941 | 1.193528 |
| CP | 997 | .841790 |

These final totals have more stages than the initial Opus baseline; do not attribute their quality/cost differences solely to model choice. CP has no supplied approved investment stance, so it tests meeting-only synthesis. UNH uses saved approved context. Tests are limited to these two meetings and are not statistical or investor acceptance evidence.

## Observed improvement and unresolved issues

- CP now distinguishes prior/current crop years and existing cold-chain traffic from newly starting dry-goods flows in the body. UNH dates the capex plan, distinguishes pilot control-testing economics from realized savings, and preserves investment/tax/parallel-running offsets.
- Approval/process labels and several awkward evidence-quality caveats have been removed from the shared rendering, with the source text and qualified statements retained privately.
- Remaining substantive review concerns include UNH return-multiple interpretation, target-versus-achieved framing and estimate attribution. CP's heading about growth not yet being a revenue line overstates what its more careful body says; other scope and timing interpretations still need review.
- UNH retains one block with an imperfect exact reference. CP's final block references match exactly, but that does not make all claims correct.
- Model audits still include debatable or weak criticisms. Do not treat the number of audit findings as a count of proven factual errors, or a clean wording check as proof of quality.

Next: resolve the remaining claim/heading discrepancies against source and investor review, then broaden out-of-sample testing before any model promotion. The new source-framing and review controls are useful engineering improvements, not a claim that the quality problem is fully solved.

## Preservation and validation

All 26 tracked original private source/run snapshots retain their hashes. Evaluation scripts never write production research or send messages. Final comparisons are outside the repository at `~/.codex/private/charlie-investor-v4-2026-12-02/comparison.html`.

1,985 safe backend tests, 28 focused investor-note tests, 307 frontend tests, Python compile and production frontend build passed. No pytest, no live email/export test and no investor approval.
