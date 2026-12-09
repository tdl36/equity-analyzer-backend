# Direct-source subscription comparison (opt-in)

This candidate is not the production default. It preserves legacy outputs, complete
concise/detailed/working Q&A, Investor Meeting Note, Quick Take, raw Meeting Notes,
Follow-up Questions, separate Meeting Assessment and private review. No paid provider
path, automatic fallback, acceptance or default promotion is available here.

## Frozen generation and review contract

`meeting_review_contract.py` defines distinct completeness rules before generation.
Detailed Q&A is the comprehensive substantive record. Every exchange remains in
concise and working Q&A, but supporting anecdotes need not be repeated there.
Meaning-changing qualifications, scope and attribution remain required in every view
that uses a claim. Narrative views select messages rather than repeat all exchanges.
A speculative question asked publicly is preserved as a question, not management
endorsement or an automatic private remark. Explicit private boundaries stay private.

1. Reuse a source-hash-bound terminology review, otherwise request one review.
2. Draft one provisional detailed Q&A record from the entire original. Validate IDs,
   anchors, privacy fields and uncertainty metadata before proceeding.
3. Supply that record AND the full original to the view writer. It can add shorter
   answers and narratives, but cannot replace questions, detailed answers, IDs or
   original anchors. Each narrative records its associated exchange IDs. The record
   is provisional, not a verified substitute for the source.
4. Freeze the review contract and question inventory. Audit against each view's
   criteria, with typed, exact-location findings and per-exchange coverage.
5. Independently adjudicate eligible findings against source and existing output.
   Confirmed, rejected and uncertain decisions are retained. An exact quote proves
   provenance, not that a reviewer's interpretation is right. Style and optional
   supporting-detail requests in short views cannot authorize automatic edits.
6. Apply at most one targeted repair, limited to confirmed findings and exact
   locations. No whole-note rewrite or exchange deletion. Required missing exchanges
   may be added with evidence; private uncertainty updates stay exchange-linked.
7. Verify the SAME finding IDs and frozen criteria, plus coverage and regressions.
   New eligible findings block readiness but remain separate; they cannot start
   another automatic correction loop. Unresolved/uncertain findings remain visible.

Maximum seven fresh subscription calls including terminology; fewer when no eligible
or confirmed findings exist. The adapter's overall safety ceiling remains eight.
Review and adjudication are still model judgments, not deterministic factual proof
or investor acceptance. A passing automated result does not authorize default rollout.

## Immutable recovery and saved revisions

Private workspaces retain source/recipe hashes, prompts, received responses, canonical
record, drafts, review contract, adjudication, repairs, verification, usage and results.
Changed frozen inputs stop. Received identical requests replay offline; ambiguous
submissions never retry automatically. Old candidate recipes are not silently resumed
under new instructions. Originals and saved Charlie versions remain intact.

`revise-saved --workspace <new-private-directory> --parent-workspace <completed-run>`
snapshots existing source, package, audit and terminology. The old free-form audit is
historical diagnostic evidence, never edit authority. A fresh contract-bound review,
adjudication, optional repair and verification permit at most four subscription calls.
This command is an explicit experiment, not automatic continuation of a failed run.
The old `final-correct` blind-repair action is disabled before any call or mutation.

Exact evidence binding retains existing narrow case/filler/nonnumeric-comma recovery
with original receipts and diagnostics. It cannot rewrite narrative meaning, original
question/answer anchors or source bytes. Model patches cannot edit generated provenance
or uncertainty appendix prose; structured uncertainty changes rebuild the appendix.
Source/answer navigation windows reconstruct the entire original; they are not inferred
speaker boundaries. Missing answers remain explicit and cannot carry invented claims.

## Validation and rollout

Use saved CVX/CP failures and synthetic adversarial tests first. These can prove edit
scope, preservation and no-loop behavior, not fresh note quality. A future authorized
fresh comparison must judge unedited outputs against originals and the approved human
benchmark, including missed questions, attribution, qualifications, readable compression
and separate Assessment. Count verified errors rather than raw model finding counts.
No paid tests, production routing/default changes or retirement of legacy outputs.
This is not a provider-only A/B test: prompts and orchestration also changed.
