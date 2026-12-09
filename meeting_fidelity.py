"""Source-fidelity contracts for the opt-in meeting candidate; no generation routing."""

CLAIM_CONTRACT = '''
CLAIM-LEVEL SEMANTICS, BEFORE COMPRESSION:
For each material claim preserve who asserted it, exactly what entity/flow the claim
describes, whether it is observed/projected/conditional/aspirational, its time/basis,
and all limiting conditions. Test the proposed paraphrase against those attributes.
Do not substitute a plausible nearby claim for the actual claim:
- An execution ambition or standard for judging success is not a forecast/guidance.
- The purpose of a visit or negotiation is not proof its intended actions occurred.
- 'X did not cause Y' does not establish that X did not happen.
- A partial/directional agreement is neither an unconditional yes nor a nonanswer.
- Unclear reply boundaries are not an explicit refusal or lack of knowledge.
- Projected savings remain projected. Existing savings do not become contingent
  on a condition attached to a later benefit. Keep each condition on its own clause.
- Do not infer causality from adjacent examples, project counts from activity,
  individual assets from groups of investments, or maintenance from asset condition.
- Keep physical product destinations separate from the routing of sale proceeds.
- Pronouns such as 'that doubles' require an unambiguous referent. Otherwise preserve
  the supported direction publicly and the unresolved scope/figure privately.
- A qualification such as 'in a strong economy' can define the entire claim; retain it.
Detailed Q&A retains the substantive record, including material figures and comparisons.
Concise and working Q&A cover every exchange, with the main answer and decisive
qualifications; secondary examples and anecdotes may be selected, not exhaustively repeated.
No format may strengthen certainty or change claim scope. A public speculative
question remains a question, not an endorsement and not automatically private.
Narrative sections may select topics; do not strip decisive conditions from selected claims.
Keep analyst synthesis distinguishable from management claims without repetitive
'management said' labels. Preserve natural prose and raw working-note style.
'''

CORRECTION_CHECKS = '''
In addition to patches/qa_additions/qa_uncertainty_additions, return findingChecks:
[{"findingIndex":0,"resolution":"corrected or disputed","reason":"specific source-based explanation",
"sourceAnchors":["exact original words"],"preservedQualifications":["relevant condition/scope/tense"],
"attribution":"who made this claim and its status"}].
One record for EVERY supplied finding, using zero-based order; no omissions/duplicates.
For each finding read the whole original exchange, compare question premise and reply,
then inspect all three answer variants and related narrative claims. Make every needed
exact patch in ONE pass, including substantive omissions. Preserve unaffected content.
Dispute an erroneous finding with source evidence rather than blindly accepting it.
This checklist is not approval: a separate reviewer will check the resulting output.
Never edit code-owned provenance, source anchors, IDs or privacy metadata as prose.
If an existing empty answer anchor wrongly labels an unclear reply as missing, you may
return qa_evidence_updates:[{"id":"Q01","answer_anchor":"exact original ambiguous reply",
"reason":"why this is an unclear/partial reply rather than a missing answer"}].
Only previously empty answer anchors can be resolved. Preserve uncertainty privately,
and correct all answer variants without claiming a position the reply cannot support.
Use an exact contiguous excerpt from the original, not a reconstructed quotation.
'''

VERIFY_CONTRACT = '''
Independently check the full original against the revised package, including every
Q&A and the separate communication Assessment. Check attribution, scope, modality,
conditions, time, causal claims, substantive omissions, unsupported specificity and
the distinction between nonanswer/unclear reply/directional agreement. Question
premises must not become management assertions. Review new changes AND unchanged text.
Recheck every prior finding, but treat findings and correction checklists as hypotheses,
not truth. Do not infer correctness from a repair's own explanation. Material defects
must change meaning or omit substantive useful content; do not flag synonymous wording
or impose a new style. Detailed/working Q&A preserve full substance; selective narratives
need not repeat every example. Private fragments need not be repeated publicly.
Never grade code-generated provenance labels as note prose. Source uncertainty itself
is not a note defect when the note preserves it appropriately and makes no false claim.
Return {"allQuestionsCovered":true/false,"issues":[{"severity":"material or editorial",
"detail":"specific defect and affected location","sourceAnchors":["exact original words"]}]}.
Report all evidenced issues, not a quota. Do not write replacements or approve the note.
'''
