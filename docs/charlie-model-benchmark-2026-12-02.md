# Model safety fixes and UNH/CP benchmark — December 2, 2026

## Decision

Keep the existing research, Summary Lab writer, fast and checker defaults. No candidate established a release-quality win across both meetings. Explicitly replace retired Gemini identifiers with their documented successor/redirect targets; this is lifecycle repair, not a claim of improved audio or image quality. Retired GPT Image 1 is unavailable, with no automatic replacement selection.

## Scope and method

User authorized controlled UNH/CP evaluations. Eighteen new, separately identified submissions used frozen inputs and saved receipts. No submitted task was retried, no production note was overwritten, and no original Q&A, Meeting Assessment or approved thesis was changed. Known token-cost estimate: **$1.553185**, not a reconciled provider invoice. All 18 responses were received; one was unusable because its output limit was exhausted.

Writer comparison used the current production Investor Meeting Note first-draft prompt, the same 14,000-token limit and registry request options. UNH used saved approved context. CP had no supplied approved stance/estimates, so it tested meeting-only synthesis. This is one sample per model/meeting, not a full four-stage corrected-note run or investor acceptance. Exact-source checks do not prove every claim is supported.

| Draft | Model | Seconds | Estimated USD | Words | Blocks lacking fully exact references |
|---|---|---:|---:|---:|---:|
| UNH | Opus 4.6 | 78.84 | .253205 | 984 | 6/12 |
| UNH | Opus 5.5 | 123.16 | .479612 | No usable text; token limit | Not assessable |
| UNH | Sonnet 5.5 | 30.37 | .139774 | 1,142 | 1/15 |
| CP | Opus 4.6 | 64.58 | .147660 | 961 | 8/13 |
| CP | Opus 5.5 | 104.28 | .331264 | 1,077 | 1/14 |
| CP | Sonnet 5.5 | 21.59 | .074390 | 947 | 5/13 |

### Editorial and factual review

- UNH Opus 4.6 again presented pilot SOX savings as costs already fallen and converted the AI-return description into a gross-savings figure. It also overstated the absence of headwinds. It is not a quality pass.
- UNH Sonnet more carefully preserved the pilot/parallel-running distinction, but its public note used process language such as “my approved view” and “my proposed interpretation.” Its wider factual accuracy still needs semantic review.
- CP Opus 4.6 retained prohibited broker attribution. Sonnet removed that attribution, but inserted a parenthetical about ambiguous phrasing in the public note and had five blocks with imperfect references.
- CP Opus 5.5 had the strongest reference compliance of the CP candidates, and handled competitor allegations as allegations. It still exposed missing-approved-context mechanics in the public note, had one imperfect reference block, and cost 2.24 times the Opus 4.6 draft.
- Lower published token prices did not guarantee lower total cost. UNH Opus 5.5 consumed its allowance without a usable note. Do not automatically enlarge the allowance or rerun it.

### Extraction and numerical checks

| Extraction sample | Model | Facts returned / requested | Exact source passages | Estimated USD |
|---|---|---:|---:|---:|
| UNH | Haiku 4.5 | 12/12 | 10/12 | .029728 |
| UNH | Haiku 5.5 | 13/12 | 13/13 | .005159 |
| CP | Haiku 4.5 | 12/12 | 11/12 | .019475 |
| CP | Haiku 5.5 | 12/12 | 11/12 | .003887 |

Haiku 5.5 is a promising cheaper extraction candidate, but violated the requested count on UNH and exact quotation on CP. This sample does not measure full Q&A coverage or classification fidelity. Keep its default unchanged.

Initial percentage-only checks produced too few cases (UNH one, CP three). Added eight fixed numerical cases per meeting, evenly mixing unchanged and altered numbers, for each checker. Opus 4.6 and Sonnet 5.5 both scored 16/16 on that added set. Sonnet cost .018116 combined versus Opus .032245. These are simple seeded numerical mutations, not evidence that either can detect subtle factual omissions, scope errors or conditionality across a full note. The current separate Lab checker is already Sonnet; consolidated/investor stages remain pinned to their existing writer until fuller evidence-review testing.

Private inputs, raw responses, receipts, rendered drafts and evaluation JSON are outside the repository at `~/.codex/private/charlie-model-benchmark-2026-12-02`. No private research is included in this report.

## Implemented safety changes

- Registry-based supported Gemini audio/text, advanced and image routing; retired picker entries blocked. Account model metadata confirms successor availability, not generation quality.
- Shared/pinned calls and legacy summary helpers stop after a submitted failure. SDK retries disabled in touched server and local-agent adapters. Poster aspect-ratio fallback and image retry loops no longer resubmit.
- Unknown picker choices fail instead of silently becoming the default; selected-model credential failures cannot trigger a substitute.
- Usage receipts preserve requested/effective identity, known token usage, registry identity, failure outcome and per-stage labels. Unknown usage is NULL, visibly unpriced, not free. Gemini thinking tokens count as output; cached input is not double counted. Sonnet cache pricing corrected; announced Gemini 3.8 January rates are scheduled.
- Settings exposes stage-level costs and unknown outcomes. Lab checkpoints also retain call receipts. Media transcription uses actual usage estimates instead of duration-based invented spend.

## Remaining limits and next work

This is not a claim that every provider call across Charlie is now fully metered. Standalone Mac recap/provenance calls, image-specific billing, search/tool charges, invoice reconciliation and durable pre-submission receipts for every legacy endpoint need follow-up. Global budget admission is still an estimate, not an atomic reservation across all concurrent jobs. Unknown billed outcomes can understate known spend until reconciled; the UI now exposes them. No new audio/image paid quality run was performed.

Next: add a fixed claim-level semantic review set from the known UNH/CP defects, then test candidate reviewer stages against the full preserved question/fact inventory. Keep public-note prose separate from private provenance/approval diagnostics. Do not trade away complete Q&A or separate Meeting Assessment for a cheaper headline note.

Official references: [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing), [Google lifecycle](https://aistudio.google.com/docs/deprecations), [Google pricing](https://aistudio.google.com/docs/pricing), [OpenAI retirements](https://developers.openai.com/api/docs/deprecations).
