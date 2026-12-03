# Controlled Investor Meeting Notes

New requests use `controlled-claims-v6`. The existing Summary Lab worker, model selection,
call receipts, cost tracking, cancellation and saved-call mechanism remain in use. This is
an extracted bounded recipe, not a new service or scheduler. Existing v2–v5 requests keep
their original recipe and authorization; saved notes, complete Q&A and Meeting Assessment
are not regenerated or accepted by this workflow.

## Four saved stages

1. **Atomic claims.** Extract one proposition per record: subject, metric, value, unit,
   period, status, attribution, qualification, materiality, disclosure restriction, source
   IDs and explicit conflicting claim IDs. Split periods, scopes and actuals/forecasts.
2. **Source check.** Check every claim against original meeting evidence and dated investor
   context across seven dimensions. Also look for important source omissions. No silent
   corrections: ambiguous, unsupported or restricted claims are withheld. Unresolved
   conflicting supported claims are both withheld. An important nonrestricted claim that
   cannot be used, an important omission, or no usable claims stops before paid writing.
3. **Claim-linked writing.** The writer receives only cleared claim records and generic
   editorial rules. It does not receive raw source, source excerpts, older drafts or the
   factual text of a style example. Every heading and sentence/bullet links to claim IDs.
   Original evidence references are assembled by code, not copied by the writer.
4. **Consistency check.** A model checks every heading and assertion for meaning,
   qualifications and attribution against the fixed claim set and delivered note. No
   automatic correction/rewrite cycle follows. Concerns retain the draft for review.

## What code enforces

- IDs, required dimensions, explicit statuses, source/context provenance and source hashes.
- Complete source-check coverage and complete heading/assertion consistency-check coverage.
- Important claim coverage in bodies, not merely references attached to a heading.
- Numbers must occur in the linked claim dimensions; unrequested arithmetic is flagged.
  This token check does not establish unit equivalence or semantic correctness.
- Restricted claims cannot reach the writer, even if the source checker marks them supported.
- Changed frozen inputs cannot resume a run. Unknown paid outcomes are not resubmitted.
- Raw model responses, claim inventory, source evidence, check decisions and claim-set hash
  remain available privately. The UI distinguishes cleared claims from held claims and shows
  original supporting passages. Evidence issues are not inserted into shareable prose.

## Limits and acceptance

Claim extraction and semantic checks still depend on models. Schema validation and exact
passage identity do not prove atomicity, truth, completeness or good judgment. Numeric
checks can flag equivalent formatting or miss a wrong unit with the same number. Missing
claim linkage checks cannot establish that the prose actually conveys its cited claim;
that is part of the model consistency review and investor review.

Custom writing examples remain saved for reference; v6 uses the existing editorial guide rather than automatically converting example text into writer instructions.

A successful run is ready **for review**, never investor-accepted. Blocked writing shows a
clear reason; changing or correcting the source/context creates a different frozen request.
The interface does not silently edit source evidence or approve a claim. No new model
quality result is claimed from synthetic tests alone.

## Controlled model comparison

`scripts/benchmark_investor_note.py --claims-from PATH_TO_SAVED_STATE` can reuse the two
received claim stages from a matching v6 checkpoint. It validates original source/context,
recipe, decisions and allowed-claim hash, and carries no old writer output. Different models
can then receive the same cleared claims and writing task, without purchasing extraction
again. Reusing a model-checked checkpoint is not independent fact validation or investor
approval; inspect it before treating it as a benchmark reference. The benchmark still needs
explicit `--execute`, a budget, and user-authorized paid evaluation.

This implementation was checked with synthetic source/claim fixtures, including incorrect
periods, unknown evidence, conflicting claims, restricted details, omitted important points,
unsupported numbers, incomplete reviews, interrupted calls and changed frozen inputs.
No paid UNH/CP rerun was performed for this release. Model defaults remain unchanged.
