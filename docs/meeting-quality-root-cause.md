# Meeting quality: structural diagnosis (2026-12-09)

## What the saved evidence establishes

The failure is not adequately explained by changing the provider. The workflow also
changed its instructions, output structure, transcription and correction process, so
there is no matched provider-only comparison establishing a model cause.

Three concrete design defects explain observed regressions:

1. **Conflicting completeness requirements.** Shared instructions required exhaustive
   detail in working notes and every section while view instructions demanded concise,
   selective notes. Audits then treated missing supporting examples in short views as
   factual failures. This incentivized repetition and length rather than useful editing.
2. **Multiple independent factual reconstructions.** Narrative and Q&A drafts were
   generated independently from the original. Shared meaning, attribution and qualifiers
   were not carried through a common detailed record.
3. **Reviewer suggestions had too much authority.** A source quote made a finding
   admissible but did not prove its interpretation. Free-form findings drove repairs;
   the next free-form audit could change the standard. In CP Q08, a public speculative
   question was removed after an earlier review treated it as inappropriate, then a
   later review flagged the missing question. The repair process introduced a regression.

Private saved CP sequence: source 11,206 words; detailed/concise/working Q&A grew from
3,146/701/1,376 words to 3,258/730/1,475, then 3,462/761/1,773. Raw audit findings grew
10 → 22 → 25. These counts are NOT verified error rates. Review drift and optional-detail
demands mean a rising count cannot establish worsening model quality by itself.
Source bodies and private outputs remain outside the repository.

## Structural remedy

The opt-in candidate now drafts one provisional comprehensive Q&A record, then projects
short views using both that record and the full source. Projection cannot rewrite its
questions/evidence/detailed answers. Format-specific criteria are fixed before drafting.

A typed audit has no direct edit authority. Independent source-based adjudication must
confirm an actual error; rejected/uncertain findings cannot authorize changes. Optional
supporting detail in selective views and stylistic preferences remain informational.
Meaning-changing omissions and missing exchanges are still blocking. Exact locations,
source/output hashes and fixed finding IDs constrain one repair and its verification.
New findings remain separate and block readiness instead of causing another rewrite loop.
The separate Meeting Assessment and all Q&A variants are preserved. Legacy blind repair
is disabled. Production defaults are unchanged.

## Evidence limits and next quality gate

Offline regression tests cover public speculative-question preservation, optional-detail
versus qualification rules, rejected/uncertain authority, stale review hashes, restricted
patch scope, projection identity, same-ID verification and new-finding stopping behavior.
They prove structural controls, not that a newly generated meeting meets the quality bar.
No fresh subscription or paid API calls were made for this structural diagnosis/fix.

Ambiguous source, transcription accuracy, model judgment and editorial skill remain
possible contributors. No audio re-transcription or matched model A/B was performed.
Independent adjudication is not an oracle. The next quality gate should be one bounded,
unedited saved-source comparison with manually source-verified errors, format usefulness,
Q&A coverage, runtime and cost reported separately. Do not treat a clean model audit as
investor acceptance or change defaults until that evidence supports it.
