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

## Review v2: source recovery and cross-view consistency

Review locators restore unique original case, nonnumeric commas, and a leading
discourse conjunction only; substantive-word/number/negation changes and ambiguity
remain blocked. A long answer locator may drop an erroneous initial the/they only
when its unchanged suffix uniquely locates the source. This never repairs answer
meaning; the original proposed locator is retained. Normalized review quotations,
question-finding kinds and output-case matches also retain their proposed values.

Audit instructions require all affected exact locations before adjudication, so the
one scoped correction can address each occurrence. Verification now requires an
explicit consistency disposition across related Q&A and narrative views per confirmed
finding. Missing saved checks stay uncertain; they cannot become a retrospective pass.

The verifier receives all prior findings and adjudications. An objection to the same
unchanged field, quoted wording (ignoring a trailing full stop) and source evidence
retains the earlier rejection and reason, rather than acquiring fresh edit authority.
Different source evidence or changed surrounding output remains reviewable. This is
conservative location/evidence reconciliation, not a general semantic duplicate detector.

`python scripts/replay_meeting_review.py --workspace <saved-private-run>` validates
received response hashes and replays review/repair validation with sockets and model
creation blocked. It does not publish or generate missing responses. The saved CVX
final prose is reproduced, both repeated rejected objections are recognized, and eight
other allegations remain. HUM's 38-finding saved audit validates after locator recovery;
its later adjudication/repair/verification responses do not exist. Neither is accepted
as a quality pass. No model calls/default change are needed for these regression checks.

## Simple meeting drafts (T473, opt-in; defaults unchanged)

An explicit `generationMode: simple-draft-v1` selects the same runner's shorter
path: terminology context, full-source detailed Q&A, then full-source reading views.
It uses no source-audit/adjudication/repair loop. Terminology is reused when source-bound;
unsupported proposed corrections remain unresolved without changing the original.

Evidence links and answer status are metadata, not tests of prose phrasing. A unique
verbatim locator links to original character offsets; otherwise the proposed locator
is retained as unresolved/ambiguous. Neither condition proves factual truth. Missing
links and nonanswer synonyms never discard a draft or block writing. Structural missing
views are marked partial; available sections and Q&A are saved, with source issues
kept in private review. Missing privacy classification defaults to private pending review.
Original recordings/transcripts and previous versions are never overwritten.

The existing subscription enqueue endpoint accepts this explicit mode with a new
requestId, preserving versions. The existing Mac lease/worker calls the same runner
and checkpoints available sections, including before narratives complete. Frozen
legacy jobs and automatic folder intake retain their previous recipe. No paid fallback,
new scheduler, automatic approval, default switch, or bulk reprocessing is introduced.
The existing review-import endpoint accepts the simple draft profile, recomputes source
links server-side, and saves it as a nondefault review candidate. It cannot certify
source truth or investor acceptance. This route requires all views for a full import;
the agent can show partial checkpoints when generation is interrupted.

Runtime/parser/recovery tests use saved receipts first. Fresh comparisons must assess
actual content; successful packaging alone is not a quality certificate. Local audio
transcription, English detection and audio-quality checks remain on the existing intake
path and are not reimplemented by this source-to-note change.

T474 keeps the same two writing calls. The reading-view writer can return keyed
qaEdits when the original supports correcting the first detailed draft. All IDs
and privacy classifications remain fixed; concise/working/narrative views are
written from that corrected account in the same response. This is model editing,
not independent verification or investor approval. Unknown correction IDs make a
package partial rather than silently dropping exchanges. Saved QA receipts can be
reused unchanged for a writing-stage comparison; label this as reused QA plus new
views, not a fresh end-to-end run. Original first drafts and receipts stay intact.
