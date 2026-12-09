# Direct-source subscription comparison (opt-in)

This candidate is not the default and does not retire or mutate saved outputs. It
uses the same existing Codex subscription adapter, credential isolation, immutable
receipts and ambiguous-submission protection. No paid provider path is available.

## What stays

Investor Meeting Note, Quick Take, raw Meeting Notes, complete concise/detailed/
working Q&A, Follow-up Questions, separate Meeting Assessment, private review and
terminology diagnostics. English/audio checks remain upstream and unchanged. Saved
versions, explicit API consent, source preservation and alerts remain unchanged.
Candidate imports preserve private Q&A separately and do not become the default
meeting-list version. They remain accessible through Saved versions and direct links.

## Prompt provenance and differences

- `summary_comparison.RULES`, `SECTIONS['brief']`, `SECTIONS['questions']` and
  `SECTIONS['qa']` come from the existing full-source Improved summaries path.
- `meeting_notes.INSTRUCTION` is the existing raw Lab/Meeting Notes contract.
- The original `app_v3.ASSESSMENT_INSTRUCTION` is read as a literal without importing
  the app. Numerical credibility ratings are excluded; the current source-fidelity
  rules remain in force.
- The approved Investor Note writing contract and shared shareable-note policy are
  retained. No transcript/broker labels, invented investor stance or unsupported
  numerical precision are permitted in shareable sections.

This is not an exact provider-only A/B test: approved output consolidation and
writing preferences are retained, and JSON packaging replaces legacy HTML. It tests
whether direct-source drafting can retain useful results without the controlled
inventory/claim/repeated-rewrite chain. It cannot isolate provider-model quality.

## Bounded process

1. Reuse a source-hash-bound terminology review when available; otherwise one call.
2. Draft narrative views and complete Q&A independently from the entire original,
   concurrently, with no intermediate source summary or generated fact inventory.
3. One independent full-source audit checks coverage, attribution, scope, tense,
   privacy and presentation.
4. If needed, one exact source-anchored repair and full-source verification.
5. If findings remain, automatically apply one final targeted correction and perform
   another full-source verification, including prior findings and the applied patches.
   Save all intermediate versions. Stop with remaining findings, never loop to force
   a pass. Maximum eight calls with fresh terminology, seven with reused terminology.

The final audit is bound to the exact output hash and source hash. It is a new
subscription model judgment, not an assistant-authored source-review receipt.
No whole-note rewrite, Q&A deletion, automatic retry or paid fallback is allowed.
Terminal execution failures write failure.json and retain every attempted receipt.

Keep source, recipe hash, prompts, responses, drafts, edits, audits and usage in a
private pilot workspace. Saved received responses replay offline; uncertain calls
stop. A failed audit is retained for review and never promotes the candidate.

## Comparison

Use the same saved CVX English transcript and CP source, with controlled and legacy
versions frozen separately. Do not put benchmark answers/known defects into the
writer prompts. Compare all questions and followups, numerical basis/status,
qualifications/examples/nonanswers, readable working notes, distinct Assessment,
privacy, elapsed time and usage. Exact anchors validate source references, not truth
or completeness by themselves. Investor review remains necessary. No default switch
without evidence; no paid benchmark calls.

## Received-response validation

The pilot can restore a uniquely matching anchor's original capitalization and
recover a literal case-only `.replace` expression in an anchor from saved JSON.
It never evaluates model code or edits narrative prose. Original answer bytes and
hash receipts remain unchanged. Other malformed responses stop without retry.
An explicit nonanswer can retain an empty answer anchor with a visible missing-answer
flag; no evidence quotation is invented. Wall duration spans first submission to
last receipt, including validation pauses; summed model time overlaps concurrent calls.

## Exchange attribution and uncertainty

The candidate now explicitly separates question premises, actual replies and later
exchanges. Writers, audit and repair share the same rules for speaker attribution,
conditional claims, hypothetical transactions, unresolved units and milestone mapping.
Every fresh Q&A entry includes source_uncertainties, empty when unnecessary; each
uncertain fragment is exact-source-bound and retains its unresolved basis. These
records remain on the saved exchange and are assembled in Private Review, never
inserted as diagnostic language into shareable notes. Existing versions remain valid.
The bounded repair can add a source-bound uncertainty record without deleting an
exchange or changing its original evidence anchors. Verification rechecks prior
findings and all outputs; it is still model judgment, not investor acceptance.
Coverage means all substantive questions, followups/re-asks and closing exchanges;
procedural invitations and greetings are not independent investment questions.

## Legacy recovery action

`final-correct` remains for older, explicitly selected candidates only. It rejects
runs that have already completed the automatic final verification; it cannot extend
the new bounded sequence with another correction. Previously saved outputs and
review receipts remain unchanged. Production defaults are not switched by this pilot.

## Private quotation validation recovery

A private uncertainty fragment or audit/repair quotation with an unsupported leading
`it's` / `it is` / `and` / `but` / `well` can
bind only to the unique verbatim remainder, provided it retains at least 90% of the
fragment and 40 characters. The rejected proposal and normalization reason stay in
diagnostics. No fuzzy matching, word/number changes or question/answer-anchor
relaxation occurs. Offline replay validates this mechanical recovery; it is not
fresh generation. Replay lineage explicitly records reused steps and any failed
initial attempt rather than presenting it as an uninterrupted run.

Model patches cannot rewrite machine-generated evidence-binding provenance. Such
proposals are retained as unapplied diagnostics while valid note corrections proceed.
Subsequent source verification evaluates note prose and bound evidence, not diagnostic
labels. This is not permission to suppress substantive attribution/uncertainty findings.

## Claim semantics and explicit saved revision

Drafting and correction share `meeting_fidelity.py`: preserve speaker/premise,
entity/flow, observed versus projected/aspirational status, conditions, time and
causal scope before compressing prose. Detailed and working Q&A retain substantive
comparisons, examples and qualified judgments. Repair passes require an evidenced
`findingChecks` disposition for every finding (including reasoned disagreement).
That checklist is never a quality certificate; independent verification remains required.

`revise-saved --workspace <new-private-directory> --parent-workspace <completed-run>`
is an explicitly requested recovery experiment, not an automatic extension to a
failed run. It snapshots the saved package, bound audit, source and terminology,
reuses them without re-drafting, and permits at most two new subscription calls:
targeted correction, then independent full-source verification. Parent bytes and
receipts remain untouched. Input/output hashes, dispositions and call receipts are
retained; uncertain submissions never retry or use paid fallback. Re-running the
same command can only replay identical received requests; changed inputs stop.

An empty missing-answer anchor may be resolved only by an explicit original-source
excerpt with a reason, retained in evidence history. Nonempty anchors cannot be
replaced. Inconsistent missing-answer prose now fails before verification, matching
import validation. This does not permit inventing an answer from an unclear fragment.
No production routing, provider, scheduling or meeting-list default changes.

### Lossless source/answer alignment

Audit and repair inputs now place each saved Q&A beside the exact contiguous original
window beginning at its question anchor. The preamble plus all windows reconstruct
all original source bytes, including private closing comments; nothing is summarized
or dropped. These are navigation windows, NOT inferred speaker or reply boundaries.
Ambiguous/repeated/out-of-order anchors retain the full unsegmented source instead.
Narratives remain separately identifiable. This reduces the need to match distant
source and output blocks when checking omissions and conditions. It does not certify
semantic correctness or alter the frozen source or question inventory.

Review evidence binding also restores optional nonnumeric commas in a long uniquely
matching quote. All other characters must match (apart from existing case-only and
narrow leading-filler recovery); numeric separators, negation, words and periods stay
strict. The returned evidence is always the original span, and the proposed quote is
retained. This applies only to reviewer excerpts, never original question/answer
anchors. Receipt-only recovery is labelled as intervention/replay, not a new unattended
run. Failed or contradictory model findings are never silently downgraded to pass.
