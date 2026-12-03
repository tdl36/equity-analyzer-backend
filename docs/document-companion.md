# Document Companion: implementation and acceptance

## Purpose

A generalist PM should understand unfamiliar company and sector language without losing
sight of what the source actually says. The primary surface is a paired reader, not another
summary: original passages on the left, explanations on the right; stacked on mobile.
Every reading unit has a one-line plain-English explanation. Key claims, jargon, numbers,
qualifications and nonanswers open with background, conditional investment relevance and
limits. Routine units remain collapsed. Headings and fragments are included, not silently
skipped. Importance is model judgment and can be inspected by opening any row.

## Implemented locally

- Explain it to me contains the durable reader ahead of the preserved quick explainer.
- Text/paste, PDF and screenshot intake; originals retained as bytes with a SHA-256 hash.
  Native PDF extraction and bounded local OCR are free of model calls. Extraction review
  is mandatory; corrections create a frozen reading version without changing the original.
- Page/offset-bound reading units, deterministic coverage validation and bounded batches.
  No silent source truncation. Limits: 20 MB, 100 pages, 200,000 characters, 2,500 units.
- A short primer, explicitly reviewed dated Charlie thesis snapshot, complete explanations,
  saved company/source-specific glossary, simpler/follow-up actions, saved source comparison.
- Word export and print-ready PDF view preserve original/explanation pairing, unfinished
  rows, limitations and source identity. Calibri and black text throughout. PDF uses the
  browser print dialog and the device's installed fonts; no licensed fonts are redistributed.
- Cost preview before explicit approval; model choice frozen. Follow-ups require separate
  approval and preserve the explanation. Recorded receipts expose incomplete/unknown costs.
- Existing Summary Lab worker/slots/advisory ownership and usage ledger; no new scheduler.
  Reader runs remain out of Summary Lab listing. Each call has a durable submission intent
  and received response. Identical plans coalesce across browser tabs; no automatic paid retry.
  Explicit dispatch only restarts approved jobs still queued, not uncertain/running calls.

## Deliberate boundaries

- Background is model knowledge, not independently researched current facts. Document
  claims are not independently verified. A saved thesis is a dated user-reviewed snapshot,
  not proof of company facts, consensus or acceptance of the new explanation.
- Initial source comparison shows original passages and import dates without inferring a
  company change. Publication/event dates must not be inferred from import dates.
- Outside research, verified external citations, semantic cross-document change analysis,
  saved glossary editing and multi-photo assembly remain follow-on enhancements. Do not
  claim these shipped. Future comparisons must cite dated source sentences and preserve
  scope/period differences before claiming a new investment implication.
- OCR may miss embedded chart text, misorder columns or misread numbers. Material figures
  need comparison with originals. English OCR is the installed baseline; other languages
  require appropriate language packs or reviewed pasted text.
- A worker interrupted after submitting a call needs reconciliation. Saved partial results
  remain available; the UI must not encourage an identical new paid run as recovery.
- No portfolio mutations, thesis approval, automatic folder processing, collection workers,
  original Summary outputs or model defaults are changed.

## Acceptance evidence required before claiming completion

1. Synthetic tests: source span preservation, complete batch coverage, immutable plan hash,
   omitted/duplicated responses rejected, received/unknown calls never resubmitted, export
   escaping, preserved partial output, authentication before storage.
2. Route tests: duplicate approval across tabs, changed request identity, stale context,
   budget rejection and source review freeze.
3. Desktop/mobile synthetic UI walkthrough with failed/partial jobs and active filters.
4. Safe broader backend/frontend suites and required production build.
5. Separate release after ETN is terminal and T420 has exact-revision verification.
6. An explicitly authorized real unfamiliar-sector document reviewed by the user. No paid
   model QA is implied by implementation authorization. Source truth and usefulness cannot
   be established by schema tests alone.

## Local validation checkpoint — December 2, T421 prepared

20 focused model-free tests pass, including fake-storage approval/idempotency, stale context,
unknown-call dispatch rejection and frozen source checks. The safe broader suite passed
2,027 tests; frontend suite passed 310. Compile and required frontend build passed.
Synthetic browser checks at 1,300px and 390px exercised partial failure, key/routine collapse,
search filtering, escaped source text, and explicit follow-up approval with no provider calls.
Native two-page PDF, scanned PDF and screenshot OCR were checked using synthetic fixtures.
OCR has a 40-second overall allowance and 15-second subprocess bounds to fit the API proxy;
partial extraction limitations remain visible for source review. These are local tests, not
live model quality evidence or production verification. T420 deployment waits for ETN first.

Later batches and follow-ups retain the original opening plus user-supplied company/title
labels as context. They explain only their target units and do not treat labels as facts.

## Production verification — T421

Released after ETN completed successfully and T420 was separately verified. Render health
matched `2133cfdf1dcbcc4fa14737803a7c0a9811415faf`; hosted T421 app and service-worker
bytes matched the main release build. Authenticated reader listing returned 200, including
the offered default model. Source maps are not publicly hosted. No paid generation or
investor acceptance was performed as part of this verification.
