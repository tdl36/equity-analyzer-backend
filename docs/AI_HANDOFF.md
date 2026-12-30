## T487 — Charlie savings tracker

Settings → API usage reads existing receipts on demand. No schema, write, cap,
model, prompt, quality check, scheduler or provider changes. Rollback is T486
eb5793a for both services. Older clients ignore optional trend data.

- All APIs, Anthropic and Summary Lab show recorded estimated spend in adjacent
  rolling windows of 7, 30 or 90 days. Categories overlap. A missing window,
  unknown model, unresolved outcome or unknown pricing suppresses the change.
  Partial history and changes in workload can affect these totals.
- Each current review-ready section job is compared to at least three earlier
  review-ready section jobs from the 90 days preceding the selected window.
  Match version, mode, language setting, document flag, profile, actual model set,
  part count and source characters within 20%. Earlier jobs with later calls
  are excluded. Require priced tracked receipts and at least three current
  matches. Earlier jobs can contribute to multiple means. Count unique earlier
  jobs separately. No fixed historical benchmark or automatic model experiment.
- Expected minus recorded cost is descriptive. It includes cache effects and
  can be negative. This comparison cannot isolate a particular deployment's
  impact. Historical receipts before section tracing are ineligible. The
  separate existing cost per ready note includes unfinished and failed work.
  Only aggregate values leave the trend queries. No private content is copied.
- Test using disposable PostgreSQL, unittest and offline browser fixtures.
  Never generate fresh research to populate the tracker.
## T486 — Charlie 2.0 Phases 1E.3–1E.6

- Media acquisition, digest and materiality work use exclusive Postgres claims.
  Two additive nullable fields on media_episodes track work_id and claimed_at.
  Interrupted claims older than two hours go to review. Inspect provider receipts
  and saved points before manual reconciliation. The kick action leaves held and
  active work alone. Old transcribing rows have no reliable start timestamp.
  Never automatically replay them. A completed empty digest can be re-extracted
  from saved text without another speech call.
- The digest now receives the full available text in one request. Very long
  episodes may cost more or exceed the model context. Malformed results and
  unknown materiality verdicts need review. Preserve original transcriptions.
  The same terminology model proposes changes for comparison on browser uploads.
  Suggestions are temporary and the original feeds downstream processing.
- Studio handles all seven signatures and logs the actual feature. Reject unknown
  tiers. Deep Dive names the previously implicit standard default explicitly.
- Fresh Summary Lab runs compact JSON for reviewed passages and issues. Preserve
  reduction and cache boundaries, source strings, original research models and
  checks. CHARLIE_DISABLE_COMPACT_RECORDS=1 selects legacy for new jobs.
  Preserve the selected encoding on resume. No change to monthly cap settings.
- Whisper and multilingual classification trials are external offline experiments
  with synthetic data only. No experimental provider or production route added.
- Rollback point T485 d2d5e9f. Drain active jobs before reverting both services.
  Leave additive fields in place. Inspect held and interrupted work individually
  before any recovery. Avoid resuming compact runs with an older serializer.
  Offline tests cannot establish provider output quality or actual savings.

## 2026-12-29 — T485 Charlie 2.0 Phase 1E.1

Settings → API usage shows Summary Lab cost intelligence. T484 (1771ffa) is
the rollback point. No schema migration, scheduling, model, cap, provider,
prompt, check, cache-policy or decision-workflow changes. Older versions ignore
the additional JSON fields. Revert the release together if required.

- Existing reservations store per-job and model scoped digests of the system,
  marked leading evidence block with system, and full message payload. No new
  source text is saved. These digests stay in the private ledger and follow its
  retention. Repetition counts compare starts, including failed attempts, within
  the selected window. Five minutes is a timing proxy and never proves a hit.
- Settlement adds estimated input and output dollars and the price difference
  against ordinary input at the same context size. A negative difference means
  the cache cost more. The calculation excludes operational overhead. Historical
  rows contribute recorded costs, not reconstructed telemetry.
- Per-ready cost uses all recorded costs of fully instrumented section jobs begun
  inside the window, including failed and open work, divided by completed jobs
  with the integrity review cleared. Resolved findings are shown separately.
  A ready result is not verified truth. Missing outcomes/prices hold this ratio
  pending. Other workflows, unmatched jobs and partial history stay in Lab totals.
  Unknown stage names are grouped as Other. Do not infer savings from token count.
- Verify with disposable PostgreSQL via unittest discovery for test_cost_control.py,
  the broader unit suite, npm run test:frontend and npm run build. Do not run
  paid generations to populate the dashboard. Watch the first routine jobs.

## 2026-12-29 — T484 Charlie 2.0 Phase 1D.1

Summary Lab section workflow only (including Working Q&A). No model, token limit,
monthly cap, subscription routing, cron or five-agent changes. No schema migration.
T483 is the pre-release checkpoint at 7088747. Do not downgrade a running or
unresolved T484 job to a worker unaware of sectionReceipts or integrity.

- The existing part checks and final reviewer now use NO_FINDINGS only when clear.
  Free-text findings stay open, including drafts that may already have been corrected.
  Numeric comparisons flag unmatched figures, units, currencies and fiscal periods.
  Presence anywhere in the original text cannot establish attribution, visual accuracy
  or semantic correctness. Image-only sources require manual review.
- New section runs with findings enter needs_review. Resolve groups in Summary Lab
  with an investor explanation and optional text corrections. Preserve originals in
  private history. No automatic regeneration or factual certification. Finished
  experiments from older releases are unchanged. Private JSON downloads still contain
  research and review history. Do not share them as finished notes.
- Source review, repair, reduction, draft, check, revision and final review now have
  distinct stages. The paid section worker persists intent and response in the existing
  private state. Recovery reuses receipts only for matching inputs. Unknown submissions
  must be reconciled against the provider and usage ledger. Never delete an ambiguous
  intent to retry. Older interrupted stages have no retroactive receipt protection.
- UI estimates count the seven English sections and all part checks, excluding
  optional reduction and repair calls. No charge for the estimate.
- Offline regression covered synthetic 15% versus 50% through Flask and disposable
  PostgreSQL, interrupted delivery, stale resolutions, sharing and call previews on
  desktop and phone. Live verification is limited to public health, assets and
  authentication boundaries. No paid provider validation.

## 2026-12-29 — T483 Charlie 2.0 Phase 1B.1

T482 was deployed at 6afb9a7. Tony wants generation available with no monthly cap.
T483 makes no settings writes, model changes, schedule changes or schema migrations.

- Summary Lab's section workflow places long reviewed records or original text before
  the changing task in separate user content blocks. At 16,000 evidence characters
  it requests Anthropic's ephemeral cache (default five minutes). The provider
  decides eligibility. Writes cost extra and slow stages can miss the cache.
  No output reuse. Full part checks, revision, visual review and final audit remain.
  Set CHARLIE_DISABLE_LAB_CACHE=1 on the backend to restore prior prompt order.
- Manual text and saved-summary starts use a pending UUID per input digest, kept
  locally until acknowledgement. Same-ID submissions serialize in PostgreSQL and
  return the original experiment. A changed payload under that ID gets HTTP 409.
  After acknowledgement, intentional repeats are allowed. Old clients without IDs,
  devices with separate storage and cleared storage can still submit duplicates.
  Existing document and transcription intent handling is unchanged.
- Settings → API usage lists the 25 highest known Summary Lab job costs for
  the chosen window when an experiment ID is available. No historical backfill.
  Show a notice there if rolling 24h spend reaches both USD 5 and twice the previous
  seven-day daily average. Independent of the window, no blocking or notifications.
- Offline verification uses synthetic source, disposable PostgreSQL, mocked SDK
  streams and isolated browser fixtures. Actual cache savings and generated quality
  require observations from normal runs. No paid QA calls.

## 2026-12-29 — T482 Charlie 2.0 Phase 1A release candidate

See docs/cost-control-1a.md for coverage, settlement and rollback. Server reservations use
the existing usage table and cap setting. No schema migration, cap change, new schedule,
subscription fallback, or automatic retry. Confirm the live revision and Worker marker before
calling this deployed. The Cloudflare CLI had no authenticated account at staging.
Do not treat the dashboard as an invoice or a strict account-wide ceiling.

Offline checks included single-admission contention against a disposable PostgreSQL 16 cluster,
interrupted streams and split events, budget rejection and clearing, the production frontend build,
a Wrangler dry run, and an isolated phone/desktop panel fixture. No paid validation.

## 2026-12-10 — T481 SUMMARIES Telegram lifecycle restored

The automatic subscription intake previously created Charlie alerts only; /api/alerts does not send Telegram. New local_summary_notifications connects start, ready-with-review-link and attention events to the existing acknowledged SQLite notification outbox, isolated at private charlie-folder-intake/telegram.sqlite3. Plain text safely handles filename punctuation. Confirmed sends deduplicate across polling/restarts; failed delivery retries without generation retry. Telegram transport can still duplicate if a successful send loses its acknowledgement. Historical completed/failed rows are not backfilled. Notification failures never block processing; cloud alert failure does not suppress the Telegram start event. Existing Mac-agent children load this code without restart.

HUM CEO CFO - 121026.m4a was automatically observed, then hit an OSError reading the original before any hash/model submission. Original subsequently read successfully (44,473,422 bytes). Preserved pre-recovery receipt privately and reset only this pre-submission row; existing watcher began local transcription, hash 541bd9c0ec28660cc199dfd2612ba2ff152fb8b47ec8bdf00d5c46205a7b64be. Telegram acknowledged actual start and attention notices. No paid API calls, source changes, duplicate models or legacy reprocessing. Validation: 2,271 broader backend tests, 20 focused intake/lifecycle tests (including the additional cloud-failure check), 4 existing outbox tests, 318 frontend tests, build and compilation passed. Next: finish release verification and monitor automatic completion delivery for this live meeting.

## 2026-12-09 — T480 automatic improved meeting recipe

New SUMMARIES arrivals now explicitly select simple-draft-v1, as authorized by the user. Previously submitted dispatchMode (including legacy None) remains frozen; saved outputs and originals are not reprocessed. Existing Mac agent launches fresh isolated intake/subscription children from this checkout, so the new instructions load without restarting active jobs. Server capability reports the new automatic default, with paid fallback disabled.

The real simple writer requests 3–5 takeaway bullets, a genuinely shortened briefQuestion per exchange (typically 5–18 words), short answers (normally 1–3 sentences), full separate Detailed Q&A, raw thematic Meeting Notes, exchange Q&A Working Notes and separate Meeting Assessment. First-pass detailed extraction now explicitly preserves figures with unstated units/bases, alternatives, conditions and participant attribution; no additional model stages or brittle word-count gates. Local transcription and contextual terminology review remain in place. Mac awake/online, iCloud sync and subscription authentication/capacity are still dependencies; no silent paid API fallback.

Validation: 2,269 backend and 318 frontend tests passed; production build and Python compilation passed. Focused synthetic tests verify the actual generation prompts/output contract and frozen old routing; saved DHR (26 public) and Healthcare (24 public) outputs replay through validation. No fresh audio/model generation or paid API calls for this release. These tests establish routing and preservation, not universal factual/editorial perfection. Next live new-file run provides end-to-end output-quality evidence; do not mass reprocess old files.

## 2026-12-09 — T479 scoped meeting-section refresh

- User authorized DHR and Healthcare Brief, Detailed Q&A, raw Meeting Notes, Q&A Working Notes and separate Meeting Assessment refresh, preserving all other sections and old versions, no paid APIs. Two bounded one-call subscription writes use exact saved sources/baselines; pending in ~/.codex/private/meeting-sections-20261209/{dhr,healthcare}. No transcription rerun/default switch.
- Review importer supports preserveOtherSections: reads parent experiment under DB transaction, verifies source equality, copies unrequested sections from server baseline, fingerprints preserved text, and rejects changed investor note/follow-ups. Client cannot supply preserved content; source checks stay metadata. New version only, originals untouched. Focused 13 draft/preservation tests pass; 2,267 backend tests, 318 frontend tests and build pass; exact release pending.
- Next: inspect generated shortened questions and full-answer fidelity; verify T479 exact revision; publish separate versions and compare every protected section byte-for-byte. No retry of ambiguous subscription calls.

## 2026-12-09 — T478 Brief and distinct meeting formats

- Meetings now present Brief (key takeaways plus every public short Q&A), Investor Meeting Note, raw-style thematic Meeting Notes, Detailed Q&A and exchange-style Q&A Working Notes separately. Section headers explain purpose. Quick Take and Concise Q&A are composed read-only into Brief; saved source sections and legacy outputs remain unchanged.
- Simple subscription writer adds briefQuestion per exchange and 3–5 takeaway bullets, while preserving full canonical questions and separate raw notes/Assessment. Brief question survives normalization/import. Existing versions use saved questions when no short question exists and disclose this; no silent truncation or paid backfill.
- Copy/email use the composed Brief; iCloud export composes the same saved fields server-side. Private exchanges excluded; original full questions untouched. Focused draft/export tests and 318 frontend tests pass; 2,265 broader backend tests and production build pass; exact release verification pending. No live model calls or defaults changed for this implementation.

## 2026-12-09 — T477 meeting readability and substantive Details

- Meeting reader explicitly restores visible unordered/ordered list markers, including nested bullets. Consolidated notes expose an unchanged full-transcript/source accordion with copy and jump controls above outputs, rather than requiring the technical coverage panel. Legacy Summary Lab buttons use the application navigation callback and remain visible even without a current package.
- Simple drafting now requires Investor Meeting Note Details to represent substantive topic answers, especially opening leadership priorities, mechanisms, timing and success measures. Complete Q&A and separate Assessment remain unchanged requirements. DHR writing-only revision reuses saved original, terminology and QA receipts; one new subscription writing call, no paid API or transcription rerun. Prior versions preserved; publication/verification pending.
- Frontend 315 tests pass; production build passes. Broad backend suite passed: 2,262 tests. Exact release verification pending. No global workflow default switch or investor acceptance.

## 2026-12-09 — T476 DHR live-test writing refinement

- DHR local audio extraction completed with English policy checks and no issues; original audio retained. The old intake dispatcher was stopped only after extraction finished; the existing Mac agent then completed explicit simple-draft-v1 terminology, Q&A and writing in three received subscription calls. Folder receipt complete; saved job needs_review with Investor Note, Q&A, Assessment and terminology Corrections Log. No paid APIs or default switch.
- Source review found excessive numerical compression: clearly stated respiratory and leverage figures remained only in private uncertainty. Simple-mode writing instructions now distinguish a clear number from an unknown basis: retain values/alternatives in detailed answers without inventing units or denominators. Guidance deferrals must not become affirmative inclusion claims. Writer may restrict pre-meeting material to private, never widen private material to public; all entries remain preserved.
- One targeted writing-only subscription comparison running at ~/.codex/private/dhr-live-20261209/refined, reusing exact original/terminology/QA receipts. No manual prose edits or retranscription. Original Mac-generated draft remains saved. This is a refinement of the live run, not a claim the first draft passed every content check.
- T475 exact backend a8c0b121a8cbe3af86f386411ccb89261093f500 and hosted T475 bytes verified. New focused draft tests pass (9); production build passed; broader safe suite pending. Next: verify T476 release, inspect regenerated numbers/attribution, import separate review version, verify original/default preservation and return direct review link.

## 2026-12-09 — DHR live audio test, explicit simplified intake (T475)

- User saved DHR CEO Meeting - 120926.m4a. Existing watcher detected it and started local transcription; no paid API. File-specific hash-bound workflow selection now passes simple-draft-v1 through the existing atomic intake route, with capability check before submission. Automatic defaults remain controlled. Existing requests reject mode changes; ambiguous submission cannot switch recipes or duplicate work.
- Private workflow override selects only this DHR original. An already-started older intake parent was paused before dispatch while its transcription child continues, to preserve local work and prevent the old recipe from submitting. Resume checkpoint: ~/.codex/private/charlie-folder-intake/062fb54324305f6d907cab1286c7d2b79ba3ac7eb54a6e857bf1e8493838bc04/workflow-handoff.json. After extracted.json is saved, stop only the paused old parent and let the existing agent reload the new handler; do not retranscribe or submit twice.
- Focused intake 16 and subscription 26 tests pass; frontend/build pass; broader backend suite running. Release and DHR delivery not yet verified. Next: deploy T475, finish local extraction handoff, verify frozen simple mode on actual queued job, observe Mac generation, review saved Q&A and Assessment, preserve source/audio and defaults.

## 2026-12-09 — T474 coherent editing inside the existing writing step

- Fresh T473 CVX/HUM generation completed unattended in 450/459 seconds, two subscription calls each, all six sections plus 32/44 detailed/concise/working Q&A exchanges. No paid API, manual prose edits, default switch or legacy mutation. Successful packaging is not factual acceptance; review found an omitted directional response and excessive withholding of a useful drug-trend figure.
- The existing second writer can now correct the first detailed Q&A by stable ID and write all reading views from the same corrected account. Privacy/IDs remain fixed. No new model stage or audit/rewrite loop. General instruction retains directional replies and context-qualified numerical facts rather than treating every unstated denominator as grounds to omit them.
- Bounded comparison at private simple-meetings-20261209/{cvx,hum}-coherent reuses the exact saved QA receipts and source; one new subscription writing call each. Criteria unchanged; outputs pending review. This is not a fresh audio or Mac-agent test. Previous fresh runs and all legacy versions remain preserved.
- T473 final broader suite 2,259 passed; T474 focused draft 8, direct 26, importer 7, subscription 26 passed; frontend build passed. Next: verify T474 backend/frontend exact revision, finish comparison, save separate nondefault drafts and preservation receipts. Automatic folder defaults remain unchanged.

## 2026-12-09 — T473 simpler meeting drafts (release preparation)

- Reused the existing subscription runner and Mac job handler for an explicit simple-draft-v1 mode: terminology context, full-source detailed Q&A, then reading views. No audit/adjudication/rewrite loop, new worker, paid fallback or default switch.
- Nonverbatim/ambiguous source locators and natural nonanswer wording are private review metadata, not generation failures. Partial sections and full detailed Q&A are checkpointed; unknown privacy stays private. Server import recomputes evidence links and never certifies factual accuracy or investor acceptance. Exchange uncertainty remains visible in private review.
- Safe backend suite: 2,256 passed; frontend: 315 passed; focused subscription tests: 26 passed; production build passed. Latest metadata/display tests run separately. Existing frozen CVX replay now retains all 32 exchanges and Assessment without prose edits. Fresh CVX/HUM source-to-note subscription tests in private simple-meetings-20261209 remain under review; no claim of live audio/agent proof or investor acceptance. Originals, legacy and default versions preserved.
- Release source and exact deployment verification to be recorded after completion. Automatic folder intake remains unchanged pending content proof. Next: finish fresh outputs, review against originals, publish separate review versions, verify preservation; do not confuse structural completion with output quality.

## 2026-12-09 — T472 source binding and review consistency (release pending)

- Opt-in review v2 restores unique source locator/quotation formatting with originals retained, normalizes question-target review kinds without weakening adjudication, and preserves exact output-case locations. Numbers, negation, unsupported substantive changes and ambiguous recovery stay blocked.
- Initial audit must identify each affected view before scoped adjudication/repair. Verification requires explicit cross-view checks for every confirmed finding; old saved responses without those checks stay uncertain. Verifier receives all decisions; unchanged same-field/same-quote/same-evidence rejected objections retain the previous decision rather than becoming new edit authority. Changed context/evidence remains reviewable. No new rewrite loop.
- Network/model-blocked replay: CVX saved final prose reproduced; 31 Q&A and separate Assessment retained; two duplicate rejected objections recognized, eight other allegations remain, 17 cross-view checks unavailable in old responses. HUM saved 38-finding audit now validates including two recovered reviewer quotes and initial answer locator; 43 grouped Q&A and separate Assessment retained. Later HUM responses do not exist. Neither is a quality pass, fresh generation or manual prose correction.
- Validation: 2,249 safe backend tests, 315 frontend tests, 39 final focused tests, compile and frontend build passed. Offline replay only; no fresh-generation quality claim.
- No new subscription/API calls, production note writes, default switch or legacy retirement. Replays: ~/.codex/private/frozen-contract-cvx-hum-20261209/offline-v2-validation. Next: use these surviving findings and explicit cross-view obligations for a bounded authorized subscription continuation; do not claim missing checks passed.

## 2026-12-09 — T471 structural meeting-quality controls

- Saved CVX/CP investigation identifies conflicting exhaustive/concise contracts, independent factual reconstructions, and free-form reviewer suggestions becoming edit authority. CP Q08 lost a public speculative question during correction and a later review flagged its omission. Raw finding counts are not validated error rates; provider-only cause is not established. See docs/meeting-quality-root-cause.md.
- Opt-in candidate now validates one provisional detailed Q&A record before projecting shorter views with full original evidence. Projection cannot rewrite questions, detailed answers, IDs or anchors. Frozen view-specific criteria distinguish optional supporting detail from meaning-changing qualification. Complete Q&A and separate Assessment retained.
- Typed source audit requires independent adjudication before exact scoped edits. Only confirmed findings authorize one repair; fixed finding IDs/criteria govern verification. New eligible findings remain separate and block readiness, never another automatic rewrite. Old blind final-correct action disabled. Saved revision allows at most four calls under a new immutable workspace; old receipts/versions untouched.
- Validation: 2,243 safe backend tests, 315 frontend tests, compile/build pass; final focused suite 35 tests passes, including additional projection/authority checks. Offline only: no new subscription or paid API calls; no new notes imported or default switch. These controls are not proof of fresh-generation quality. Next: one bounded unedited comparison with source-adjudicated errors, readable compression, complete Q&A and Assessment; do not promote based solely on a model audit.
- Release T471 prepared for scoped main push and exact backend/frontend verification. Mac agent unchanged; no restart.

## 2026-12-09 — T470 verification outcome; quality acceptance still open

- User-requested attribution/qualification changes are implemented in the opt-in candidate process (claim semantics, evidenced finding dispositions, lossless source/answer alignment, missing-answer resolution/history). Two bounded saved revisions per company used four new subscription calls each; one small seven-case subscription check also ran. No paid model calls, initial re-generation, manual prose edits or default switch. Do not describe this as a fresh end-to-end run or accepted quality.
- Second full-source checks still failed: CVX reports 22 material/1 editorial; CP 24 material/1 editorial, both report question coverage. Counts are unstable model judgments, NOT comparable error-rate measurements. Successive audits conflict (CP speculative question removal versus omission), and continually raise new detailed/working-Q&A omissions. Genuine remaining attribution/qualification claims also remain. Do not override passed=false, claim all issues fixed, or add more blind rewrite loops.
- CVX verifier inserted two conversational commas in one evidence quote. Narrow nonnumeric-comma restoration now binds only a long unique otherwise-identical original span, retaining proposed quotation; words/numbers/negation/periods and actual Q&A anchors remain strict. Received correction+verification were replayed offline with socket/model access blocked into cvx-aligned-replay. No repeated model calls. Replay/intervention is explicit; CP second revision completed without intervention.
- Review-only saved candidates: CVX ac85d2c6-fa9f-5723-8d6f-6f88ad16b276; CP 19bd1c88-ae64-5999-950d-cc50925b5f29. Both carry failed-audit warnings, exact remote state checked, original parent unchanged. Local source/audit hash bindings verified; 31 CVX/18 CP original Q&A IDs, three answer formats and separate Meeting Assessment retained. Private comparison and receipts: attribution-qualification-20261209. All prior outputs remain.
- 23 focused tests, 2,232 safe backend tests and compile/build pass; prior 315 frontend tests passed. All 537 prior summary IDs retained; both production meeting-list defaults verified unchanged. T469 backend/frontend exact revision 6f24e2b91b03a08798d3220178c2fbf4e0d6ddb7 verified. T470 verification follows. Remaining work: stable source-grounded coverage/claim standard and adjudication of conflicting audits before further generation/default decisions; no automatic legacy retirement or new paid tests.

## 2026-12-09 — T469 lossless source/answer verification alignment

- T468 saved-package corrections completed automatically (two subscription calls each, no prose edits) but independent checks found additional inherited Q&A omissions/meaning changes: CVX 12 material/2 editorial; CP 20 material/2 editorial. These are model findings, not a comparable quality score or acceptance. No candidates promoted. Original targeted corrections and all versions preserved.
- Audit and repair now receive every saved answer beside its exact contiguous source window. Original preamble plus windows reconstruct the entire original byte-for-byte, including private closing. Windows are navigation, not speaker attribution; ambiguous/repeated anchors fall back to full-source input. This addresses distant-block matching without adding another worker or orchestrator. Shared claim constraints and evidenced finding dispositions remain enforced.
- One further bounded saved revision per company launched at private attribution-qualification-20261209/{cvx-aligned,cp-aligned}, reusing completed T468 packages/audits. Two new subscription calls maximum each; no full regeneration, paid calls, defaults or source changes. Outcome pending. This is targeted saved-output verification, not proof of future fresh-generation parity.
- 22 focused tests, 2,231 safe backend tests, compilation and production build pass, including lossless reconstruction and ambiguous-anchor fallback. The 315 frontend checks passed with no frontend behavior change. Next: final outcome/preservation/import checks and exact release verification; do not override any failed model audit.

## 2026-12-09 — T468 claim semantics and saved-package revision

- User requested fixes to attribution/qualification with saved responses, no paid API/default switch. Shared meeting_fidelity.py contract now distinguishes aspirations versus forecasts, purposes versus completed actions, causal versus absolute statements, directional agreement/nonanswer, projected/existing benefits, clause-local conditions, entity/flow scope and ambiguous referents. Applies to candidate drafting and all correction calls. Detailed/working Q&A retain substantive comparisons/examples and qualified judgments; separate Assessment retained.
- Every correction requires an evidenced disposition for each finding, including disputed findings. This is not approval; independent full-source verification remains separate. Missing-answer validation now matches import constraints. Explicit source-bound resolution may replace only an empty answer anchor, retaining history and reason; nonempty anchors remain immutable.
- New explicit revise-saved CLI snapshots a completed package, bound audit, original input and terminology into a separate private workspace. Two new subscription calls maximum: targeted correction and independent full-source verification. No initial regeneration, automatic loop, uncertain-call retry, paid fallback or parent mutation. Changed snapshots/recipes stop. Existing versions/default/agent unaffected.
- Offline CP correction replay reproduced saved output exactly; CVX former missing-answer inconsistency now stops earlier. Seven-case small subscription semantic test preserved targeted distinctions. 21 focused tests, 2,230 safe backend tests, 315 frontend tests, compile/build passed. CVX/CP saved-package revisions running at private attribution-qualification-20261209/{cvx,cp}; outcomes pending, not acceptance or fresh end-to-end proof. Previous T467 backend/frontend exact revision verified at 6ea9cd3cc94430049aa380b2fe28c111de95bf96.

## 2026-12-09 — T467 strict evidence recovery and protected provenance

- Automatic final correction/full-source verification remains opt-in; no production default/provider/agent switch or paid API calls. Narrow review-quotation binding can remove one unsupported leading filler only when the long remainder occurs verbatim exactly once; substantive words, numbers and negation remain strict. Question/answer anchors are unchanged. Rejected quotations remain recorded. Model edits to machine-generated provenance are ignored with explicit diagnostics, while valid note edits proceed; subsequent verifiers evaluate actual notes/evidence.
- CVX completed its fresh seven-call automatic sequence without intervention (~10.8 minutes). Final model audit reports all questions covered but 15 material and 3 editorial findings. It did NOT pass. Import safety check additionally rejects inconsistent missing-answer phrasing; no CVX candidate was published or manually repaired. All outputs and automated audit remain private at direct-source-auto-final-20261209/cvx.
- CP original run required mechanical recovery (private quote prefix, review quote prefix, attempted diagnostic edit). Saved narratives/QA/audit/repair responses are reused without repeated model calls or manual prose/review edits in cp-automatic-recovery. Do NOT describe CP as an uninterrupted fresh run. Its final automatic verification completed: coverage true, eight material and two editorial findings; failed, with seven unique subscription calls. No manual prose or audit override. Private comparison.html includes both candidates and prior versions. Earlier failed attempts/receipts and all saved versions preserved. Final comparison/result checkpoint follows.
- Validation: 17 focused candidate tests, 2,226 safe backend tests, 315 frontend tests, compilation and frontend build passed. No human pass overrides or extra correction loops. Persistent model findings remain visible rather than promoting either candidate. Next: record final CP outcome and exact release verification; keep legacy/defaults.

## 2026-12-09 — T466 automatic final correction and full-source verification

- User requested unattended CVX/CP reruns without paid API calls or a default switch. The existing opt-in Pilot.run now automatically performs a second, final targeted correction if first verification leaves findings, followed by a NEW full-source subscription verification. No assistant-authored review receipt or manual resume is needed. Two repair passes maximum; persistent findings remain visible and stop the sequence. Eight-call absolute cap including fresh terminology, seven when terminology is reused.
- All intermediate drafts/audits/patches retained. Final audit binds exact output and source hashes. Publisher enforces the bound hash; automatically reviewed versions use a distinct title. Legacy final-correct refuses already automatically verified runs, preventing an extra loop. Execution exceptions retain failure.json/receipts with no retry or paid fallback. Existing Q&A variants, uncertainty records, separate Assessment and saved/default versions remain intact.
- Tests: 14 focused candidate/recovery tests including final failure/no-loop and call-cap cases; 2,223 broader backend tests; 315 frontend tests; compile/build passed. Fresh runs launched once per source under private direct-source-auto-final-20261209/{cvx,cp}, with only source-bound terminology reused and older outputs kept outside prompts. No manual edits, review overrides or recovery interventions allowed in this experiment. Outcome/quality acceptance pending automated completion. Production default and Mac agent unchanged.

## 2026-12-09 — T465 bounded final correction and source review

- Fresh T464 CVX/CP runs retained substantive Q&A but verification surfaced further source-fidelity defects. Used an explicit sixth subscription call per meeting to correct recorded findings from saved source/output, without a full regeneration or manual prose editing. Standard run still stops after one repair/verification; final-correct is an explicit recovery action, not a loop/default. It preserves the completed parent and writes a separate child package. Publication requires an independent review bound to the exact output hash. No paid calls or seventh call.
- Independently inspected all 20 CVX and 25 CP exact patches against source passages and affected context, covering all 15/17 final recorded findings. No remaining material defect found in those corrections. Full substantive Q&A structure retained: CVX 32 total/31 public, CP 18 public; all three variants and separate Meeting Assessment remain. Shareable sections have no recording/transcript/placeholder-speaker terms. This targeted final source review is NOT a new automated full-package audit after call six, investor approval, or proof of unattended parity.
- Corrected packages, immutable receipts and bound source-review records at private direct-source-attribution-20261209/{cvx,cp}/final-correction. Original first-run packages remain unchanged. Final elapsed receipt spans 723.2s CVX/746.2s CP including inspection pauses; six subscription calls each plus one small synthetic test for the shared rules. No paid API calls/default switch.
- Validation: 2,221 backend tests, focused recovery test, prior 315 frontend tests, compile/build passed. T464 backend/frontend verified; T465 verification/publication follows. Next: review new saved versions and evaluate an untouched new meeting before any default change. Remaining limitation is final targeted reviewer involvement, not manual editing of prose.

## 2026-12-09 — T464 exchange-local attribution candidate

- User authorized fresh CVX/CP subscription reruns, no paid API calls, no default switch. Candidate writing/audit/repair now preserve question premise versus reply, nearby exchange boundaries, conditional/opinion status, uncertain speaker identity, financial basis and ambiguous milestone mapping. Each fresh Q&A has source-bound uncertainty records preserved on the exchange and assembled privately; shareable prose keeps supported meaning without recording diagnostics. Complete substantive Q&A, three answer variants, separate Assessment and all old versions retained.
- One bounded repair may append uncertainty records without deleting exchanges or replacing their source anchors. Verification revisits prior findings; coverage excludes procedural invitations/greetings, not substantive followups. No production worker/provider/default changes.
- Offline prior-package validation and 11 focused candidate tests passed; a six-case fresh subscription synthetic check preserved the targeted attribution/uncertainty distinctions. Broader 2,220 backend and 315 frontend tests, compilation and build passed. No paid API calls. Fresh full-source CVX/CP reruns underway privately at direct-source-attribution-20261209, using unchanged originals and reusable terminology. Do not claim factual acceptance until actual outputs/audits are reviewed. T464 release verification and final candidate publication follow.

## 2026-12-09 — T463 verified publication checkpoint

- Backend /health verified source revision 8b9189b2867277edb837a418a00f919163a544f9; hosted /version T463 and /dist/app.js + service-worker byte hashes matched local release. No Mac agent/default change.
- Both failed-audit comparison candidates published through review-import, with exact imported state and unchanged parent verified: CVX dd4f71f7-a5c5-53f6-9fdd-bdda7e37b9e9; CP b0c42d83-e7ef-5825-84aa-3333cf8eda53. Private audit warnings are also surfaced in candidate issues. These are NOT approved replacements.
- Private comparison.html, comparison-metrics.json, review-findings.json and release-verification.json under direct-source-comparison-20261209. Preserve no-paid-call policy. Next work is exchange-local attribution/qualification, not more broad orchestration or another unbounded regeneration loop.

## 2026-12-09 — T463 bounded direct-source comparison validation

- Follow-up to T462. Opt-in direct-source subscription pilot preserves all narrative views, three Q&A variants, private exchanges and separate Meeting Assessment; production default/worker unchanged. Saved-response anchor capitalization and narrowly literal case-replacement syntax can recover offline without modifying original receipts or prose. Explicit nonanswers keep a missing-answer flag rather than fabricated evidence. Candidate import surfaces failed independent audits.
- Live subscription-only candidates on frozen saved sources completed: CVX five calls, 554.8 seconds wall including validation pauses; CP six calls, 398.3 seconds. No paid API calls or manual editorial cleanup. Both failed final independent factual audits; do not promote. CVX has 34 total Q&A (31 public), CP 19. Counts differ through splits/chatter and are not coverage proof. CP audit reports complete questions; CVX coverage flags concern additional private/procedural questions. Remaining substantive issues include ambiguous attribution/scope and strengthened qualifications.
- Source/receipts/drafts/audits under private direct-source-comparison-20261209/{cvx,cp}. CVX prior controlled comparison took 25 calls/42.6 minutes. CP controlled baseline lacks Investor Note despite completion flag; legacy and prior edited versions remain separate comparators. No claim of a pure provider-only comparison.
- Validation: 2,217 broader backend tests, nine candidate tests and seven importer tests, 315 frontend tests, Python compilation and build passed. T463 source/frontend release verification and candidate publication follow this commit. Next: inspect review links/private comparison; improve exchange attribution and uncertain-source handling without adding another rewrite loop; keep defaults and all originals until quality evidence warrants change.

## December 9 — T462 opt-in direct-source comparison (verification in progress)

User authorized a parallel simpler subscription candidate, not a rollback/default switch.
New direct_meeting_candidate.py reuses legacy source-first writing, raw Meeting Notes,
original communication Assessment, shared shareable-note policy and Investor Note
contract. Full-source narrative and complete-Q&A drafts run concurrently, followed by
one audit and at most one exact source-bound repair/verification. Six-call cap including
terminology; source-bound existing terminology can replay. Existing Codex adapter only,
immutable receipts, no paid provider or uncertain-call retry. No new watcher/service.
Candidate import preserves private Q&A and separate Assessment; candidate versions remain
in Saved versions without replacing the current list default. No production generation
routing changed. New scripts/run_direct_meeting_candidate.py handles explicit run/import.
Validation: 2213 backend tests, 315 frontend tests, compile/build pass. CVX/CP matched
source comparison running privately at ~/.codex/private/direct-source-comparison-20261209/.
Do not claim quality parity, accept notes, retire legacy or promote default before results.
This is a simpler approved-output recipe, not a pure provider-only A/B. See
docs/direct-source-candidate.md for prompt provenance, gates and known comparison limits.

## December 9 — T461 English transcription quality gate (release in progress)

English is now explicit for local folder audio. Local repeated-token/phrase loops,
language mismatch, excessive repeated sentences and sustained low-confidence speech
block generation, including cached audio extractions. Rejected extraction remains
private with its diagnostic report; originals are unchanged. Errors surface as needs
attention, with no paid fallback. These are conservative checks, not acoustic proof.
Explicitly approved transcription revisions use a distinct, idempotent source/job
linked to the original meeting; no prior versions are updated. CVX English extraction
and subscription rerun authorized; private work: ~/.codex/private/cvx-english-review-20261209/.
Validation: 2205 backend tests, 314 frontend tests, final 15 focused intake tests,
Python compile and frontend build pass. No paid API calls. Next verify T461 release,
inspect English extraction, submit one preserved CVX rerun, review unedited outputs.

## December 8 — T460 unified Meetings update (deployment verification pending)

New meetings-v2 requests add source-bound terminology review and a separate reading
copy/corrections log; originals/evidence anchors remain unchanged. Contextual review
is not acoustic/external verification. Meeting Notes reuses the raw Lab shorthand
instructions; investor-note formatting is explicitly excluded from working notes.
Full-source inventory review returns bounded deltas; supporting views draft together.
Private Q&A routes separately without deleting any exchange; Assessment stays private.
Mac generation has two independently leased slots; transcription stays serial.
Meetings groups review versions with originals and retains legacy Lab links/outputs.
Explicit per-meeting API quote/limit/approval uses the existing worker, blocks uncertain
or active duplicates, and never automatically falls back. Direct server audio upload
has a separate no-model quote/paid approval and capped transcription calls; it saves
only the transcript, then user chooses generation. Old manual API routes remain.
Offline: 2201 backend tests, 314 frontend tests; focused approval/coverage/slot tests,
compile/build and desktop/mobile mocked rendering/approval gating pass. No paid API
or fresh subscription QA calls. Speed/unedited quality not live-benchmarked after this
change; no COR/ELV rerun or legacy retirement. Next verify exact release and restart
idle Mac agent, then observe a newly authorized meeting. See docs/meetings-workflow.md.

## December 8 — T459 deployed; local-audio/subscription folder journey verified

Verified backend eecd109f7e09a0dfa68d5b72a8dd8de8a79185f7, frontend T459 and hosted
app/service-worker byte equality. Mac agent restarted with automatic local intake.
Synthetic WAV was dropped into SUMMARIES, detected by normal polling, transcribed
locally (MLX Whisper large-v3), and queued/generated through subscription worker.
Initial 15-call attempt preserved all Q&A/Assessment but withheld Investor Note;
T459 qualitative repair then completed from saved responses with 11 new subscription
calls. This is a repaired synthetic live-path proof, not a fresh post-fix real-audio
quality acceptance. No paid API calls, no manual prose edits, no legacy retirement.
Final job 43d8d9f0-78f8-5e1a-b8ea-bc33438e0e09; review summary
 d20b63fb-4cac-51ad-b464-27842046b4ae. Investor Note 791 words; all 8 exchanges in
3 Q&A forms; separate Assessment 480 words. Supporting views reused unchanged.
Production state exactly matches local; full extracted source and original bytes
preserved; all 522 prior summary rows unchanged. Identical intake returns same job,
reused=true. Existing synthetic withheld version remains for audit. Editorial issues
remain (thematic placement and a Meeting Notes wording warning); no perfect-quality
claim. Complete Q&A is retained. Test state/proofs are private in
~/.codex/private/local-folder-e2e-20261208/. Synthetic file remains clearly named.
2185 backend tests, 312 frontend tests, compile/build pass. Future new SUMMARIES files
use local extraction and ChatGPT subscription automatically; failed quality gates
stay visible without paid fallback. Mac awake/online + agent + ChatGPT sign-in needed.
Next: investor review/real new recording under this route; do not trigger more QA runs
or retire legacy automatically. See docs/local-summary-intake.md for operation limits.

## December 8 — T459 qualitative claim fallback after live local-folder test

T458 verified at 71c9e7f507ef1d0f6125b07aeecc9b62db0eda10 (backend + hosted bytes).
Existing Mac agent detected synthetic WAV in SUMMARIES, transcribed locally with all
8 questions and key qualifiers preserved, and generated supporting views automatically.
522 existing summary records unchanged; original WAV unchanged; paid folder route 409.
First live job 97886ad0-0c0d-5f52-b317-7a7753a24e75 withheld Investor Note because F7
qualitative repair repeated a number with an unspecified comparison period. All Q&A
and separate Assessment saved. Do not call that first attempt a full end-to-end pass.
T459 directs qualitative fallback to remove rejected figures from statement/value/
qualification while retaining the missing dimension; original evidence/Q&A remain.
Scoped prompt identity versioned; independent checks and frozen coverage stay required.
Continuation 43d8d9f0-78f8-5e1a-b8ea-bc33438e0e09 uses 15 saved responses through the
existing Mac agent, no paid API. Final proof and T459 verification still pending.
Private evidence: ~/.codex/private/local-folder-e2e-20261208/. No legacy retirement.

## December 8 — T458 local SUMMARIES intake (release/live proof pending)

New folder dispatch uses local_summary_intake.py: local MLX Whisper large-v3 audio
or local text extraction, then atomic subscription-intake storage/queueing. No legacy
summary/Improved/Lab paid fan-out. Server rejects old summaries-folder audio uploads
before credentials/generation. Existing files held by persistent first-run baseline;
originals remain in place. Content-addressed receipts and server transaction deduplicate
restart/transport recovery. No ambiguous model retry or paid fallback. Existing
subscription worker retains full Q&A, Assessment and Investor Note quality gates.
Isolated local runtime/model installed. Earlier fast/conditioned decoding lost text;
final independent-window decoding preserved 8 synthetic questions and material figures,
including renewal fraction and unsigned transaction. Repetitive output stops locally.
Broad 2183 tests and 312 frontend tests pass; 10 focused intake/transcription/routing
tests pass after final guard additions; compile/build pass. Live folder-drop test and
exact-revision verification pending. Private test: ~/.codex/private/local-folder-e2e-20261208/.
No paid API calls. 522 existing summary rows snapshotted for preservation verification.
See docs/local-summary-intake.md; setup uses scripts/setup_local_audio.py. The Mac must
be awake/online with agent and ChatGPT sign-in. This changes new SUMMARIES intake,
not unrelated paid features or existing jobs. No legacy retirement or investor acceptance.

## December 7 — T457 deployed; CP completed package saved and verified

Code revision a740af852557680f2780caf5ce463d506b699a98 verified on backend /health.
Hosted /version is T457; app.js and service-worker.js bytes match the local build.
CP review summary ec9fa3f9-5da8-5fba-b864-dcd090861468, experiment
3cc5d01b-9599-5de9-b544-b139195350d2, saved through the existing review importer.
Remote note/Q&A equal the prepared package. Original Summaries, previous controlled,
both legacy Lab versions and failed fresh-test state all verified unchanged.
Investor Note 942 words; editorial preservation accepted. Meeting Notes remains
1888 words because compression lost qualifications; rejected candidate remains private.
All 18 exchanges in three Q&A views and separate Assessment unchanged. No manual prose
cleanup, no paid model API calls, no legacy retirement or investor acceptance.
12 new subscription calls reused 16 prior responses. Source-only synthesis, not an
approved-thesis/estimate update. Final proof/publication details in
~/.codex/private/cp-turn-context-20261207/{publication,final-verification,release-proof}.json.
Next user step is review of the saved note; no automatic rerun. Remaining refinement
is optional Notes compression and existing supporting-view warnings, not a missing
Investor Note. Future fresh claim checks retain exact preceding source-turn labels.

## December 7 — T457 exact source-turn context; CP Investor Note completed locally

Claim excerpts now carry the exact preceding source label and offset, scoped only to
that turn. Passage bytes/IDs remain unchanged; generic labels stay unidentified.
Scoped repair/check identity includes this context. Named attribution and frozen
coverage still require affirmative checks; no approval or factual gate was bypassed.
CP continuation reused 16 received upstream responses and needed 12 new subscription
calls, zero paid APIs. F101 and its frozen routing-options requirement pass with the
original Keith label. The 942-word Investor Note passes source consistency, required
coverage, numerical/public-language checks and editorial preservation, without manual
prose edits. Meeting Notes compression was rejected for lost qualifications; the
1888-word prior text was retained. All 18 Q&A entries/variants and separate 469-word
Meeting Assessment remain unchanged. Legacy and prior CP versions are preserved.
2175 backend tests, 312 frontend tests, focused context tests, compile and build pass.
Private continuation/proof: ~/.codex/private/cp-turn-context-20261207/.
Release/publication verification is pending; record exact revision and review link
once verified. This is an unaccepted source-only draft, not approved thesis/estimates.
Remaining refinement: fuller Meeting Notes, existing supporting-view attribution and
ambiguous-figure warnings, and runtime/token efficiency. No new full rerun is needed.

## December 7 — Fresh CP subscription test: partial result, legacy retained

User requested fresh CP CEO generation from saved transcript, unedited comparison,
complete Q&A and separate Meeting Assessment, no paid APIs and no legacy retirement.
Job 0855eefb-6c36-5c63-a5e1-cf60bebe0fcf; review summary
54f197f7-ca28-5f15-b1d9-c080902e98a9. Fresh run (no prior answer replay):
16 received subscription calls, 30.7 minutes, zero paid API calls/fallback.
Source hash matches; 18 exchange groups in all three Q&A variants. Notes 1888 words
(prior controlled 3188), Assessment 469 (prior 3107); separate Assessment retained.
Investor Note was WITHHELD: required F101 industrial-routing-options claim was
rejected for named-speaker attribution in S9/S10, while the omission check still
required the same point. 90 claims allowed; do not call this an end-to-end pass.
No manual prose edits. Some genuinely ambiguous figures remain withheld. Supporting
outputs retain tariff-amount ambiguity, a missing period qualifier in concise Q01,
and generic CSX wording instead of the zero-to-zero example. Notes exceed 1700 target;
Assessment should clarify Greg Abel versus CPKC attribution. No legacy retirement.
Production sections/Q&A equal local state; original Summaries, prior controlled and
both legacy Lab states/baselines verified unchanged. No code/deployment this turn.
Private report: ~/.codex/private/cp-fresh-comparison-20261207/CP-CEO-comparison.html.
Next: repair source-turn attribution context and required-omission reconciliation,
then resume using saved responses. Do not blindly rerun fresh, weaken factual gates,
or authorize paid APIs. Investigate repeated-context cost/latency before broader tests.

## December 7 — HUM editorial version saved and verified

T456 code deployed and verified at 2f1ea26 (backend revision and hosted asset equality).
2,173 backend tests and 312 frontend tests passed; compile/build passed.
HUM review summary f67ee8a0-f2aa-594c-8749-4732724d8702, job
db40b811-375d-53b5-8ddc-6c96ef3a6eef, is saved in production. Remote state equals
local saved output. Investor Note is 983 words (1176 before; edited benchmark 988).
Meeting Notes is 1680 (1920 before; benchmark 1167). Complete 60-exchange Q&A in
all variants and separate Meeting Assessment are byte-identical to prior version.
Prior baseline, edited benchmark, candidates and repair/fallback versions verified unchanged.
Five new subscription calls across editorial evaluation, zero paid API calls; final save
replayed all 37 received responses with zero new model calls. No manual prose edits.
Private comparison/proof: ~/.codex/private/hum-editorial-20261207/.

Both sections pass the frozen editorial preservation gate using changed-coverage checks
and retained unchanged judgments. This is not factual truth certification or investor
acceptance. Private review retains funding-attribution ambiguity and model disagreements;
the raw fallback review predates heading restoration and contains an unchanged-P15 advisory.
Meeting Notes is still fuller than the edited benchmark. Legacy output remains available.
New controlled requests include bounded editing, independent coverage review, targeted
repair and exact-original fallback. Existing legacy requests are not mass regenerated.

## December 7 — T456 stable editorial coverage, zero-call replay

The fallback review reopened unchanged P15 after it had passed the preceding check.
T456 merges judgments only for original paragraphs affected by restored output IDs;
unchanged coverage retains its prior exact-source decision. Raw new review, changed IDs
and reused IDs remain in audit. New-claim and editorial-improvement booleans still must
pass; a failed changed coverage judgment cannot be promoted. Restoration preserves a
previously checked heading when the original body has no heading.
Offline replay of all 37 received HUM responses now accepts both sections without any
new model call: Investor Note 983 words (was 1176), Meeting Notes 1680 (was 1920).
Changed fallback coverage is P2/P3/P8/P9; P15 remains on its prior unchanged-text check.
Warnings and source ambiguities stay visible; no claim of investor acceptance or factual
truth certification. Next: deploy, save zero-call continuation and verify remote equality,
all 60 Q&A, separate Assessment and prior-version preservation. Private artifacts under
~/.codex/private/hum-editorial-20261207/. Five subscription calls total for editorial test;
no paid API calls. Future refinement should prove the bounded pipeline locally using saved
responses before release, avoiding deployment between each model-evaluation iteration.

## December 7 — T455 exact-text fallback for failed editorial passages

T454 HUM repair accepted the 983-word Investor Note with all paragraph coverage preserved.
Meeting Notes remained withheld: one funding/regulation paragraph added an unsupported
above-headline outcome and overstated demonstration scope. Original output remains intact.
T455 restores directly addressable failed passages from the original text, preserving all
other compressed paragraphs, then checks only the changed section. No further generative
repair or repeated review of the accepted Investor Note. Multi-paragraph ambiguous mappings
remain withheld. Original editorial input survives saved continuation, so all four received
editorial responses replay without new generation. Offline HUM reaches one final check,
restoring only meeting_notes:M5. Pending request is fallback-request.json under private
hum-editorial-20261207. No paid API calls. Complete Q&A/Assessment remain unchanged.
T454 run encountered one checkpoint HTTP500 before any model submission; verified zero
new receipts, used the owning Mac resume endpoint and existing handler under agent lock.
No ambiguous model call was retried. Prior versions preserved.

## December 7 — T454 bounded editorial repairs

T453 HUM candidate improved length (Investor Note 964 vs 1176 words; Meeting Notes
1619 vs 1920), but independent review found lost conditions and overstated headings.
Both candidates were correctly withheld; prior outputs remain. No acceptance claim.
T454 adds one bounded repair of paragraph IDs mapped to failed coverage checks or new
numerical tokens, preserving every unflagged paragraph and coverage link. A separate
review checks the repaired candidate; failure retains old text. No repeated full rewrite.
Offline HUM replay reuses both recorded editorial calls and reaches only targeted repair.
Resume request: ~/.codex/private/hum-editorial-20261207/repair-request.json. Deploy and
run the saved-response continuation. Planned two additional subscription calls; no paid
API calls. Q&A and separate Assessment remain outside editing scope.

## December 7 — T453 bounded editorial compression

Adds meeting_editorial.py to the controlled workflow for new requests. It edits only
Investor Note and Meeting Notes, targets concise investor prose and natural thematic
bullets, and removes repeated caution without removing material conditions/nonanswers.
Every original paragraph needs explicit before/after coverage; a separate review checks
every paragraph and each section independently. New numerical tokens are rejected even
with positive model judgments. Failed sections retain their previous text. Complete Q&A,
Meeting Assessment, legacy outputs and originals are outside the edit scope.
Two journaled subscription stages, no open-ended editorial retry. Accepted prose records
its output hashes, before text and independent preservation review; earlier claim checks
are explicitly labeled as applying to pre-editorial text. Existing factual warnings remain.
An editorialOnly preserved continuation skips all completed generation and earlier repairs.
Offline HUM replay reaches Editorial compression directly; QA/Assessment unchanged.
Private run/checkpoints: ~/.codex/private/hum-editorial-20261207/. No paid API calls.
Deploy and run one bounded HUM editorial continuation; inspect actual reduction and
preservation decisions before claiming improvement. Prior edited reference is comparison
only, never fed as factual source to the editor.

## December 7 — HUM saved and verified after source adjudication

Production T452 is verified at a79ccc7 (backend revision and hosted asset equality).
2,165 safe backend tests, 312 frontend tests, compile and build passed. HUM job
ab508a10-ad3e-5fb1-bc55-4e32ce344bac / review summary
b208bdfe-cfe1-568c-a3f2-7e9c3c48d087 is terminal and saved in production.
The unedited 1,176-word Investor Note passes required coverage, numeric links, model
source/consistency and public-language checks. This is NOT investor acceptance or a
claim of independently proven truth. All 60 Q&A retain concise/detailed/working answers;
separate Meeting Assessment is preserved. Remote output equals local saved state.
Adjudication did not change note prose, Q&A or Assessment. Prior benchmark and run
states were verified unchanged. Final continuation reused 30 saved responses and made
2 subscription-only calls with no API fallback; no paid API calls or manual prose edits.
Private comparison/proofs: ~/.codex/private/hum-independent-resume-20261207/.

Remaining: note has a long opening headline and two >100-word blocks; supporting notes
remain verbose and have unresolved source/attribution warnings. Do not retire legacy or
claim benchmark-level editorial quality. Avoid more full reruns. Next efficiency fix:
length-only findings currently re-enter no-op correction and can repeat numeric source
adjudication for unchanged text; reuse that exact adjudication or skip non-addressable
findings. Preserve the evidence discrepancy audit when correcting extracted claims.

## December 7 — T452 source adjudication after targeted HUM corrections

T451 deployed exactly at f17d1f25269fb39809cb52230b4a980876f48033. Two preserved
continuations reused 26 then 28 responses and used two subscription calls each. Latest
9760066a-2182-5f5b-81ae-b4b0cec6bdca saved a 1176-word Investor Note, all 60 Q&A and
separate Assessment. Original versions are unchanged. Final checks exposed a validator
conflict: correct source-based attribution failed because extracted F50 was wrong;
source-supported 40% cost detail was absent from F53. T452 adds a separate source
adjudication of flagged assertions, preserving prior judgments and extraction discrepancy
in audit. Numeric reconciliation requires both a complete positive source judgment and
exact digits in linked original evidence; it cannot clear unsupported figures. Scope
cannot expand to unrelated adjacent facts. No prose editing, investor acceptance or paid
API calls. Resume request prepared privately as adjudicated-request.json. Verify deployment
and final saved model checks; do not claim full package editorial acceptance.

## December 7 — T451 targeted note correction, final HUM checkpoint

HUM219ddd05-63ce-52f9-94f7-8181c569e33e now has an unedited1107-word Investor Note,
all60Q&A and separate Assessment. Source scope passed; frozen note plan selected45claims
across9themes instead of122mandatory record claims. Automatic whole-note rewriting
introduced new wording issues; final review flagged7assertions plus a block length advisory.
T451replaces v3whole-note correction with assertion-targeted edits preserving every
unflagged word and claim link, then checks only changed assertions and reuses exact
unchanged decisions (including false ones). Existing complete drafts/checks can seed a
preserved continuation with matching source/claim selection. No full-note rewrite needed.
2163backend tests, compile/build pass;312frontend passedT449. Offline HUM replay reaches
Targeted note edits directly, reusing26received responses. Request saved privately at
hum-independent-resume-20261207/targeted-request.json. Deploy then let Mac agent perform
targeted edit/check. Do not report clean factual review until those results are inspected.
Allprior versions preserved; no paid API calls or manual prose edits.

## December 7 — bounded HUM residual continuation (T450)

First preserved continuation83879209-31b7-5ad2-90bb-5368aeaceb46 reused14responses and
made3subscription calls. Independent review retained18of21groups; all60Q&A preserved.
Both frozen coverage gaps are now supported. F169still failed atomicity because repair
added an unrelated earnings qualification. No Investor Note yet. No paid calls/prose edits.
T450keeps coverageContract across preserved continuations, keys scoped repairs/checks by
frozen inputs, instructs dimension-specific repair, and permits one bounded residual
supporting pass with independent group checks. No open-ended retry loop. Good initial
edits and receipts are reused; remaining source defects stay visible.2161backend tests,
compile/build pass;312frontend passedT449. New preserved request and offline boundary
proof are private under hum-independent-resume-20261207/final-request.json. Deploy then
continue via Mac agent. Do not report successful writing until final checks complete.

## December 7 — T449 independent checks and fixed concise coverage

New policy source-correction-v3 checks correction groups independently, grouping all
answer variants for an exchange and preserving IDs/assessment. Valid source-bound edits
can survive unrelated rejected groups. Cached v2 proposals are reusable without redrafting.
Frozen source coverage precedes scoped repair; only failed required claims and known
omissions are repaired/rechecked, while byte-identical source decisions are reused.
Every fixed requirement needs supported claim links; new suggestions remain advisory,
not silently expanding requirements. Factual checks still reject unsupported claims.
A separate frozen concise-note plan (6–12 themes, <=45 supported claims) prevents the
complete record's122required claims from becoming a mandatory short-note checklist.
The full evidence inventory and Q&A remain intact. Mandatory repaired coverage must
survive selection. Explicit resumeFromJobId creates a new idempotent subscription draft
from a terminal same-source result, retaining old versions and received call journals.
2161safe backend tests,312frontend tests, compile/build pass. HUM continuation request
is frozen privately under ~/.codex/private/hum-independent-resume-20261207; deploy then
submit via Mac agent. Reuses14responses, no paid calls or manual output edits. Old result
and edited benchmark stay intact. Do not claim successful note generation until verified.

## December 7 — HUM v2 fresh comparison complete; no quality acceptance

Job4a3954ab-1e30-56e3-aa0a-b81b24be8b6b finished needs_review through Mac agent.
14subscription responses received, zero paid API calls, no seeded responses or manual
prose edits. All60extracted exchanges retain concise/detailed/working variants; separate
Assessment469words and Followups246vs1098/1703previous and416/151edited. Q02unintended
growth, Q28qualified assent, Q35M&A scope and Q60ambiguous referent improved. Notes1880
vs2768previous/1167edited remain long. Supporting corrections were withheld on coverage
recheck; funding-sign and TBC-condition issues remain visible in unchanged generated drafts.
Investor Note withheld: F169adds unsupported unusually-aggressive historical baseline;
review also flags omitted inference-model uncertainty and local medical-trend initiative
upside. Do not report a completed Investor Note or replace edited/legacy versions.
Remote sections equal local output; edited benchmark and prior test reread unchanged;
all13pre-recovery answer hashes unchanged. New review summary:
c2eb0786-1ce8-5afd-9689-2d7f65fff4d1. Full side-by-side HTML and semantic Q&A mapping:
~/.codex/private/hum-mac-agent-quality-v2-20261207/.
Next: independently accept source-checked patch groups without discarding good edits due
to an unrelated failed group; freeze prioritized coverage requirements before downstream
checks to avoid shifting omissions. Keep gates and all versions. No automatic extra run.
T448 is ready for deployment after terminal generation;2157backend tests,312frontend
(T447), compile and build passed. Verify backend revision and hosted bytes after push.

## December 7 — HUM v2 bounded split recovery, T448 pending release

Fresh request a7acce5e-4fa2-4136-96dc-4e950f581775 created job
4a3954ab-1e30-56e3-aa0a-b81b24be8b6b and review c2eb0786-1ce8-5afd-9689-2d7f65fff4d1
through the existing Mac agent after T447 exact-revision deployment. No prior responses
seeded. 60 extracted Q&A entries in all three views; Assessment469words and Followups246
vs1098/1703 previously. Targeted Q02/Q28/Q35/Q60 meanings improved, but the supporting
correction batch failed its preservation recheck and was withheld. Do not claim quality pass.
Atomic splitting expanded100claims to175; the120limit rejected the complete saved result.
T448 permits up to240 atomic claims (bounded, no truncation), and private nonrequired,
restricted source_review observations may remain unclear as well as opinion. Neither
form can enter allowed writing. All13saved responses replayed without a model call; hashes
frozen privately. Explicit safe agent resume now checks corrected claims. No prose edits,
paid APIs, automatic retries or investor acceptance.2157backend tests and build pass;
312frontend tests passed for T447. Hold T448 push/deploy until generation terminates.
Private artifacts: ~/.codex/private/hum-mac-agent-quality-v2-20261207.

## December 7 — T447 automatic meeting quality fixes

New controlled jobs use source-correction-v2. Question corrections now have frozen
exchange-ID/exact-text targets and exact source anchors, update all three headings,
preserve every answer/ID, and pass the existing coverage/source recheck before publication.
Generation explicitly guards compound-question assent, unresolved referents, logical
scope and qualification retention across concise/detailed/working Q&A. Meeting Notes,
Follow-ups and separate Meeting Assessment have distinct concise targets and visible
length findings, never truncation. Atomic extraction/correction now requires splitting
adjacent independent propositions and covering distinct downside periods and constraints.
Existing records are untouched. Explicit subscription requestId creates a separate,
idempotent rerun; omitted requestId retains existing behavior. No provider fallback.
2155 safe backend tests,312 frontend tests, compile and build pass; completed HUM replay
uses zero calls and preserves sections. Fresh HUM v2 request is frozen privately under
~/.codex/private/hum-mac-agent-quality-v2-20261207, but not yet submitted. Deploy first,
then enqueue through the existing Mac agent; compare untouched outputs to held-out
edited reference and prior failed-quality run. No paid calls or investor acceptance.

## December 7 — fresh HUM Mac-agent test completed, quality not accepted

Job e3cf4959-aa29-5e1f-a34e-9aa90e44c6c5 finished needs_review through the existing Mac
agent. Fresh summary 802305fd-dbb9-5cd5-8b12-3d41c1254dc9 has 50 extracted exchanges in
all three Q&A views plus separate Meeting Assessment. All 15 submitted subscription
calls received; no paid API calls, seeded prior responses, manual prose edits or approval.
Investor Note was withheld after the bounded correction/recheck: bundled claims and
material coverage omissions remain. Do not weaken the gate or report a completed note.
Edited reference and earlier manual experiment were reread unchanged. Source hash is
unchanged. Supporting comparison shows Quick Take comparable, but Meeting Notes 2768
vs1167 words, Follow-ups1703vs151, Assessment1098vs416. Specific regressions include Q25
questioner-premise promotion, Q49 invented referent and Q32 narrowed M&A scope. 50 vs44
entries reflects grouping, not proof of completeness; concise/working Q02 omit a detail
retained in detailed Q&A. Supporting automatic corrections were withheld by preservation
checks. Full private comparison: ~/.codex/private/hum-mac-agent-fresh-20261207/HUM-comparison.html.
Next: question-level source correction without losing exchanges; qualification preservation
across concise views; split bundled claims and check material coverage before writing;
shorten supporting views. Keep legacy and edited outputs. Do not rerun paid models.
T446 runtime/schema fixes passed 2150 backend tests,312 frontend tests and build.
Deployment verification follows separately; no generation-default or watcher cutover.

## December 7 — HUM secondhand-attribution validation fix (T446)

Fourteen fresh subscription responses replay without another model call after preserving
an explicitly named, source-supported secondhand opinion. The schema normalizes its
attribution enum while retaining the original attribution, statement and qualification;
unsupported names, non-opinions and absent secondhand disclosure still fail validation.
The correction prompt now explicitly specifies the allowed attribution values. The Mac
agent resumed its bounded source recheck with all previous receipts preserved. No paid
API calls or manual prose edits. 2,150 safe backend tests, 312 frontend tests, compile and
production build pass. Deployment held until the active run ends. Final comparison and
release verification remain pending; do not treat this as a quality acceptance.

## December 7 — HUM unanswered-question replay fix

The fresh coverage review added missing questions but deliberately left no answer
anchor for a genuine nonanswer. The validator previously rejected that representation.
An unanswered exchange now requires an exact question anchor, explicitly empty answer
anchor and answer points, and a nonempty nonanswer explanation. Partial answers still
require evidence; missing question evidence is never accepted. No answer is invented.
Four saved subscription responses replay unchanged, retaining all 50 reviewed exchanges,
and the existing Mac agent has resumed at drafting. No manual output prose edits.
2,148 backend tests, focused subscription checks, compile and frontend build pass.
Release remains local until the active HUM generation finishes to protect checkpoints.
Final unedited comparison is pending in hum-mac-agent-fresh-20261207.

## December 7 — fresh HUM Mac-agent subscription test underway

Fresh HUM uses original saved summary 828f832b-f0e6-4cad-a372-0401fa32a53d;
new draft 802305fd-dbb9-5cd5-8b12-3d41c1254dc9, job e3cf4959-aa29-5e1f-a34e-9aa90e44c6c5.
Source and latest edited reference are frozen privately. No prior response was seeded.
The first startup stopped before any model call because launchd omitted Homebrew's
Node runtime from PATH. The subscription adapter now includes its installed runtime
path while continuing to exclude API keys and provider/config overrides. Restricted
PATH auth reproduction and 21 focused subscription tests pass. Explicit recovery
preserved the zero-call failed state; fresh Source inventory generation has started.
Do not edit output prose for this benchmark. Preserve all Q&A and Meeting Assessment;
compare against the latest edited review plus manual baseline. No paid API calls.
Private checkpoint: /Users/tonydlee/.codex/private/hum-mac-agent-fresh-20261207.
Wait for generation before deploying the PATH-only release to avoid interrupting
agent checkpoints. No automatic audio intake or provider default cutover.

## December 7 — live Mac worker runtime recovery

The CP live connection test found launchd inherited Python 3.9 library paths leaking
into the workflow virtualenv. The child now ignores Python environment overrides and
user-site packages. Reproduced the conflicting environment and verified clean imports.
Explicit owner-only resume preserves the lease and rejects unreconciled submissions;
no automatic retry or paid fallback. The failed startup made no model call.

## December 7 — preserve conditional debate detail

Investor Note debates allow up to 80 words instead of 65; the overall concise-note
budget and source checks remain unchanged. This avoids dropping material conditions
to satisfy an overly tight per-block limit. Boundary and bullet-count tests pass.

## December 7 — subscription agent connection and CP saved-response continuation

Adds an explicit Generate a subscription draft action for saved meeting transcripts.
A separate Summary and existing Lab experiment preserve the parent and its versions.
The existing Mac agent claims one subscription job at a time, uses the local Codex
adapter, publishes checkpoints, and saves a needs-review package. No new scheduler,
API-key model path, paid fallback, retranscription or automatic audio-folder cutover.
Mac awake/online/ChatGPT sign-in dependencies are visible. Existing audio transcription
and legacy audio generation remain separate; this action starts neither.

Job ownership is frozen to a Mac identity/token. Same-owner recovery retains the lease;
local process locking prevents competing workers. Received responses replay; uncertain
submissions stop. Cancel/checkpoint failures prevent the next model call. Terminal
acknowledgments reconcile without regeneration. Paid Lab workers and retry/revision
paths reject subscription jobs. The user still approves every output.

CP continuation uses the existing source, extraction, checks and immutable receipts.
Only source-check failures/missing points and supporting-note defects receive new
subscription work. Original pilot and earlier research remain preserved. Private
workspace: /Users/tonydlee/.codex/private/cp-subscription-finish-20261207.
Final quality, publication and release verification checkpoint will be recorded there.
No paid model API calls. No research approval or legacy retirement.

Numeric validation now recognizes figures followed by sentence punctuation without
weakening precision checks. Investor Note word limits exclude Markdown bullet markers.
Offline regression coverage includes both defects and agent ownership/runtime recovery.

# Charlie AI engineering handoff

## December 7 — T439 subscription pilot result: source gate withheld CP note

Fresh CP used 13 completed Codex subscription calls, zero paid model API calls,
620,135 input tokens (121,984 cached) and 103,315 output tokens. These are subscription
usage receipts, not dollar savings or unlimited capacity. All 18 Q&A exchanges have
three saved views; Meeting Assessment remains separate. No output prose was manually
edited. Source inventory, coverage, drafts and automatic checks ran end to end until
the existing evidence gate correctly withheld the Investor Meeting Note.

Supporting correction proposed 19 patches, but the independent coverage check found
lost detail and withheld the patch set. Claim recheck still flags ambiguous quantitative
scope, unsupported deployment-status labels, and three material coverage omissions.
Detailed source-specific findings remain only in the private pilot workspace.
Do not bypass these gates, label the package complete or switch production defaults.
No review was imported; all originals and previously saved reviews remain untouched.
The next generation-quality task is targeted correction and coverage preservation,
using these saved receipts before any fresh full run. Do not loop or use paid fallback.

Two compatibility issues were fixed using replay, without new calls for those stages:
T438 keeps unsolicited packet views only in receipts. T439 recognizes source_review
process observations only when private, nonmaterial, opinion, and nonconflicting;
these can never reach the shareable writer. No management attribution is invented.
The runner now reports withheld (exit code 2), not generated, for a blocked Investor
Note; publication refuses incomplete packages. Private journal includes explicit
implementation migrations and pre-migration snapshots; generated output is unedited.

Validation: 2,131 backend tests plus an additional withheld-status regression, focused
subscription/claim tests, compile and frontend build pass (312 frontend checks passed
for this work). T438 exact backend 42995084cfb275b41013590942d0961faf8839bb and hosted
assets verified. T439 deployment verification follows. Automatic audio generation
still uses existing production providers; this release provides the local pilot route,
not an automatic production cutover. Existing Mac-agent queue integration and fresh
quality parity remain outstanding. See docs/subscription-meeting-pilot.md.

## December 7 — T438 packet compatibility and CP pilot continuation

The fresh subscription pilot returned the requested Quick Take plus unsolicited
views. Required packet validation now projects only requested keys, preserving the
entire original response and extra-key audit in the call journal. Missing/empty
required views still fail; unsolicited Q&A never bypasses canonical coverage checks.
Prompts explicitly constrain each packet to requested keys. The CP saved response
was replayed without a new call after a documented implementation-hash migration;
no output prose was edited. CP remains in progress, not accepted or published yet.

Validation: 2,130 backend tests and compile pass; frontend build passes. T437 exact
backend revision 9918dd516111869375b550ccea28b184b905ca19 and hosted app/service-worker
bytes were verified before this follow-up. Subscription journal and status remain in
the private CP workspace noted below. No paid model API calls. Automatic production
audio routing remains unchanged pending the fresh full-package quality comparison.

## December 7 — T437 subscription generation pilot infrastructure

Added an explicit local Codex/ChatGPT-subscription adapter to the existing controlled
meeting workflow. It freezes source and implementation, journals every stage and
usage, recovers received output without resubmission, bounds calls, and stops on
uncertain outcomes. API credentials/config overrides are excluded; ChatGPT login is
required and there is no paid API fallback. Complete Q&A and separate assessment
use the existing quality gates. No automatic folder/provider cutover yet.

The prepare/run/publish helper freezes a saved meeting, generates privately, and
imports a separate unaccepted review only when the Investor Note exists. Publication
verifies exact saved state and preservation of originals. Review UI distinguishes
reported subscription usage from API costs and unknown imported generation usage.
See docs/subscription-meeting-pilot.md. CP pilot workspace:
`/Users/tonydlee/.codex/private/cp-subscription-production-20261207`.
At this checkpoint the fresh CP run is in progress; no complete package or semantic
parity claim yet. No paid model API test or retranscription. Remaining: finish and
inspect the unedited CP result, publish/verify it, then design the existing Mac-agent
queue integration before changing automatic production routing.

## December 6 — T436 automatic meeting wording and anchor safeguards

New controlled meetings (including the automatic audio branch) use expanded shared
writer/corrector rules: direct Q&A voice, no generic respondent/financial-view/speaker
labels, supported attribution, named disagreements, conditional tense, and unresolved
mixed-unit endpoints kept private. Deterministic checks now trigger the existing bounded
supporting correction even if the model audit misses generic wording. Investor Note
checks use the same detector. Residual issues remain visible; no research is accepted.

Invalid source-inventory anchors get one journaled exact-span repair per inventory
stage. Only the listed invalid fields may change; every replacement must be a unique
verbatim source span. IDs, questions, points and facts are preserved. Invalid repairs
stop generation. Ambiguous calls never resubmit; receipts replay without new calls.
No speech/fact matching tolerance was widened, and saved originals are untouched.

Validation: 2,118 safe backend tests, 312 frontend tests, focused regressions, compile
and build pass. Network-blocked HUM receipt replay completes with zero model calls
and preserves the earlier blocked-writing gate (old output, not fresh quality proof).
Pro-only fresh five-excerpt test returned all ten exact anchors and no original generic
labels, but exposed omitted dissent/conditional tense changes; a subsequent test exposed
speaker labels and an unsupported mixed-unit endpoint. Shared rules/checks were tightened.
Actual automatic-correction prompts and exact patch application/recheck are tested
privately, including a coverage guard withholding an incomplete excerpt fixture.
No output prose is manually cleaned during these tests. Evidence and all failed candidates:
`/Users/tonydlee/.codex/private/hum-automatic-quality-20261206`.
These are targeted subscription tests, not a fresh full production-provider run or
proof that every future note will match the approved benchmark. No paid API tests,
production model switch, HUM replacement or legacy retirement.

Final follow-up: 2,119 backend tests pass. Unresolved correction findings are now
appended automatically to the distinct private-review section before source recheck.
A correctly bounded Group MA test applied two Pro-generated corrections without
manual prose edits, preserving Q&A and separate assessment. Recheck still flags the
conditional break-even comparison scope; this is a remaining review issue, not a
clean semantic quality pass. The earlier mixed excerpt guard correctly withheld
changes for missing question coverage. Fresh-generation inputs excluded edited answers;
targeted correction tests used known findings and a synthetic assessment fixture,
so they do not prove end-to-end autonomous detection of every semantic error.
See private verification.json and complete-case/final-result.json. Frontend T436
exact app/service-worker bytes verified. Final backend revision
4aead34eb767fac12253bde3cccf79e7c6b615f8 verified live. No production research
outputs were changed. Remaining work: a broader fresh controlled-workflow quality
comparison via subscription access; semantic parity with the production provider
remains unproven, and no paid test is authorized.

## December 4 — T435 separate saved review import for HUM

A no-generation import endpoint validates the frozen original hash, all required
sections, unique Q&A IDs, three answer views and exact question/answer anchors.
It atomically creates a new saved Summary and controlled review package; never
updates originals, enqueues generation, or enables recovery. Content-derived IDs
make repeated identical submissions idempotent. Imported drafts remain needs_review
and unaccepted. Summaries cache invalidates after commit. A reviewSummary link opens
the saved review directly; imported entries default to their prepared outputs and
link back to the original meeting and all its versions.

HUM publication candidate removes generic respondent/financial-view language,
retains all 44 questions and separate assessment, and repairs Q38's exact source
anchor. Two short answers received longer exact context anchors. All 88 anchors
match the unchanged original. 71 sentence edits were subscription-assisted, with
six explicit assistant editorial refinements; no claim that this edited version is
an untouched model run. Every previous local version and saved Charlie version is
preserved. No paid API tests or research acceptance. Private ledger/package under
`/Users/tonydlee/.codex/private/hum-pro-quality-20261204/publication-*`.

Release T435 verified: 2,110 backend tests, 312 frontend tests and production build
passed. Backend revision 059cfdcadba4c454c1e6bb7aab9aea5126c2e20d and exact hosted
app/service-worker bytes verified. Published HUM as separate summary
ff8ed90b-d66c-5a17-bed6-170f5db2560c (experiment 3317d158-a4eb-589c-8dad-37cb70cc3dbe).
Production GET matches the prepared state; original manual, Legacy Original and
Legacy Improved compare unchanged to before-import snapshots. Hosted review link
visibly opens all prepared sections, 44 Q&A entries and separate Meeting Assessment.
No paid API calls; no investor acceptance. Private publication-verification.json
records the checks. First import response was non-JSON; read-only reconciliation
confirmed no saved row before one idempotent retry successfully imported the package.

## December 4 — T434 word-preserving Quick Take; HUM comparison complete

Quick Take bullet formatting is now deterministic and asserts normalized word
preservation. Existing bullets/headings are retained; list markers do not count
against the word limit. This prevents a formatting-only model rewrite weakening
"expects" to "may", which the subscription benchmark source recheck caught.
27 focused consolidation tests, 16 controlled-workflow tests, compile and build
pass; 2,106 broader backend tests and 312 frontend tests pass. Backend revision
2a0f2ed05a730a8b6418d3d88a972eeab74e9689 and exact hosted app/service-worker
bytes verified. No paid API test was run.

Private HUM comparison contains a 992-word Investor Note, five-bullet Quick Take,
44 Q&A entries mapped to all 30 edited reference groups, and separate 416-word
Meeting Assessment. No manual prose edits: a fresh source-only subscription run,
five generated enrollment corrections with exact-source guards and successful
source/coverage recheck, plus word-preserving formatting. The failed formatting
rewrite remains saved. No paid API tests, source mutations, investor acceptance,
legacy retirement or production research writes. All saved local reference hashes
unchanged. This is NOT a full production Claude pipeline rerun or parity proof.

Residuals: generic respondent phrasing in Q&A, one non-substantive Q38 answer
anchor mismatch, and ambiguous drug figures surfaced privately rather than given
invented scope publicly. Exact exchange mapping is not exhaustive semantic proof.
Review report: `/Users/tonydlee/.codex/private/hum-pro-quality-20261204/HUM-quality-comparison.html`.
Preserve manual and legacy packages. Next: validate these improvements in the
production provider only if an explicit paid-test budget is authorized; otherwise
continue offline/subscription evaluation with unchanged source and references.

## December 4 — T433 uncertain enrollment labels stay unexpanded

Subscription-backed HUM candidate exposed plausible but unsupported decoding of
unclear product/program names. Shared generation and correction rules now prohibit
phonetic or industry-plausibility expansion: retain supported broad observations and
keep exact unclear phrases private. Prefer direct statements to generic respondent
labels. No model or billing route changed. T432 exact backend/frontend verified;
2,105 backend and 312 frontend tests passed. T433 prompt-only follow-up passes 22
focused tests and compile/build. No additional paid API call.

Fresh full-source subscription candidate produced a 996-word note, 44 Q&A entries
and separate 416-word assessment without manual/legacy inputs. Eight targeted model
corrections address unclear enrollment expansions and Quick Take bullets, applied
using the production exact-target/source guards to a separate private copy. Source
recheck and final comparison pending; no candidate is investor-approved or published
over saved notes. This is not a production Claude rerun. Keep legacy/manual outputs.
Private artifacts: `/Users/tonydlee/.codex/private/hum-pro-quality-20261204`.

## December 4 — T432 HUM quality corrections; subscription-only benchmark

Stable content-bound paragraph/answer IDs now address automatic supporting edits,
so the model no longer needs to reproduce Markdown spans. Unknown, ambiguous,
conflicting or stale targets cannot authorize edits; source binding, canonical Q&A
protection and the independent recheck remain. Legacy exact-span receipts replay
unchanged. Draft generation no longer receives legacy prose; prior notes remain
available only to the final comparison. Inventory review explicitly checks short
clarifiers and closing substantive exchanges. Claim prompts distinguish attributed
disagreement from factual contradiction and permit source-supported qualitative
restatements of ambiguous required metrics, retaining IDs/materiality and uncertainty.
No adjudication gates were relaxed; no production model was switched.

47 focused tests and offline HUM replay pass with zero API calls. Replay correctly
retains the old blocked result: it is not fresh quality evidence. Full safe suites and production build pass; deployment verification follows release. A separate full-source Codex
ChatGPT-authenticated candidate is being generated privately, with no edited/manual
or legacy prose supplied to the generator. This is subscription-backed comparative
quality evidence, not an end-to-end run of the production Claude pipeline. Complete
Q&A and separate Meeting Assessment are required; legacy/manual outputs stay intact.
Private comparison: `/Users/tonydlee/.codex/private/hum-pro-quality-20261204`.
No paid API tests authorized or performed.

## December 4 — T431 bounded recovery for malformed claim checks

HUM's source checker returned all 50 claim IDs plus an unsupported F41_revisit ID.
Strict adjudication rejected the response; no claim was silently mapped or accepted.
New automatic-policy runs now route malformed full source checks through the existing
single claim correction/source-recheck pair. A malformed recheck permits zero claims,
keeps writing blocked with visible schema findings, and buys no further repair/writer.
Old frozen policy paths retain strict exception behavior. Original model receipts stay
immutable. Supporting complete Q&A and separate Meeting Assessment are untouched.

19 focused quality tests pass, including unknown/missing/duplicate check IDs,
correction recovery, failed recheck withholding, unchanged receipts and resume cost.
2,101 backend and 312 frontend tests and production build pass. Exact deployment
verification pending. Continue the authorized
private HUM benchmark from received source-check response, without manual note edits.
T430 backend 2f75b8c6f92df19af2076a1e82cbaabeaf25dad0 and hosted assets verified.
Legacy outputs and saved manual HUM package preserved; no quality parity claimed.

## December 4 — T430 quarantine invalid automatic edits

HUM passed T429 source-inventory validation, then exposed a separate failure:
several automatic correction targets omitted Markdown/quotes or referenced the
wrong view. Exact patch guards correctly rejected them, but aborted the package.
Automatic supporting correction now quarantines invalid patches individually,
records each reason/proposed patch, applies only valid exact source-bound edits to
a private candidate, and requires the existing coverage/assessment source recheck.
Rejected edits remain visible needs-review findings. No fuzzy target repair, no
manual wording substitutions, no paid retry, no weakening of question/answer guards.
Provider receipts remain unchanged; valid edits and rejected edits are separately
recorded. Legacy outputs, original source and manual HUM package remain untouched.

17 focused automatic-quality tests pass, including mixed valid/invalid batches,
question-ID protection, source rejection, recheck refusal and no duplicate calls.
2,099 backend and 312 frontend tests and production build pass. Deployment and HUM
saved-checkpoint continuation pending.
T429 exact backend revision 4aed67320c9901fea953866a1ebd0640a0a9ee18 and hosted
app/service-worker bytes verified. HUM comparison remains private and unedited;
no automatic quality parity claimed. Resume from received correction response,
not from new extraction. Keep complete saved Q&A and separate Meeting Assessment.

## December 4 — T429 source inventory span binding

Long source anchors can now resolve an added leading article or collapsed repeated
speech fillers back to one exact original span. All remaining tokens, punctuation,
numbers and qualifiers must match; short or ambiguous candidates stay blocked.
Bindings record proposed text, exact text, source offsets and method. Provider
inventory/coverage receipts remain unchanged (binding operates on deep copies).
No Q&A IDs, answer content, separate Meeting Assessment or legacy output changed.

24 focused inventory tests and 312 frontend tests pass; production build passes.
2,097 safe backend tests pass. Exact deployment verification pending at commit time.
HUM's prior received extraction passes the corrected validator without manual edits.
Next: resume that saved extraction in a separate private benchmark, run automatic
correction end to end, compare untouched output with the manual package. Do not
retire legacy or claim automatic quality parity before real source review.

## December 3 — T428 automatic meeting quality correction

New controlled audio packages and newly requested Investor Meeting Notes freeze
`automaticQualityPolicy=source-correction-v1`. Existing saved/queued states without
that policy keep their prior path and provider receipts. No saved HUM/legacy output
was reprocessed for this release.

Generation now carries explicit source-fidelity rules for questioner versus management
attribution, economic-return requirements versus guaranteed floors, partial periods,
unknown denominators/units, illustrations versus actuals, conditional regulatory/legal
claims, nonanswers and private source diagnostics. The final assertion review now sees
original evidence, not only the extracted claims. Deterministic required-claim, numeric,
length and wording findings trigger one correction plus fresh source recheck. No open
repair loop: at most one inventory correction/check pair, one supporting exact-patch/check
pair, and one Investor Note correction/check pair; clean stages do not buy rewrites.
All calls use the existing durable saved-call journal/usage ledger. Ambiguous calls never
retry automatically. New note candidates stay private until correction/recheck completes;
residual concerns remain visible and investor acceptance is always false.

Supporting corrections bind exact old text and original source anchors, keep every Q&A
ID/question and all three answers, and require a coverage/separate-assessment recheck
before application. Originals and model responses remain in private history. UI labels
automatic checks distinctly and exposes before/correction/recheck records. Explicit later
revisions reset automatic checkpoints while preserving history.

Validation: 2,091 safe backend tests passed; 15 focused quality regressions passed
(including two added after the broad suite loaded); 312 frontend tests passed; compile
and production build passed. Synthetic fixtures exercise omitted required facts,
attribution, long blocks, unchanged Q&A/assessment, failed coverage, changed source,
malformed correction protections and interruption/resume without duplicate spending.
No paid QA rerun, no emails, original changes, investor approval or model-default change.
T428 push/deployment verification follows this checkpoint. Next quality proof is a new
user-authorized meeting, not a claim that synthetic checks guarantee factual correctness.

## December 3 — T427 verified; HUM Investor Meeting Note saved

Verified backend revision `da6241a1d489543aed16338051648e4ae3b6f5d5`, frontend T427,
and exact hosted app/service-worker bytes. Explicit final HUM correction resumed once;
3 changed claims checked and 55 unchanged judgments reused. Claim-linked writer and
final consistency check completed. Job `4969002f-fb8f-5583-b2ae-4eea277bb1fe` is
`needs_review`, with Investor Meeting Note saved (1,166 words), all 30 canonical Q&A
entries unchanged from the revised supporting package, and separate Meeting Assessment
(561 words). Meeting Notes 1,304 words; Quick Take 170; Concise Q&A 2,331.

Direct final source review applied 10 recorded editorial patches: restore missing
encounter-model point; compress top takeaways; remove source-process label; distinguish
3% economic requirement from guaranteed floor; attribute regulatory/legal expectations;
restore partial-December run-out; improve unresolved-question wording. Original model
receipts retained. Supporting views already include earlier recorded source-review edits.
This is generation plus assistant editorial review, not unedited model quality proof.
Earlier model observations are pre-edit, not evidence of revalidation. No investor
acceptance, thesis change or email. GET verified original source and every legacy field
byte-identical. Final model cost $8.762755 across original controlled run and revisions;
$4.421465 incremental from prior comparison, final resume $0.645360.

Private comparison: `/Users/tonydlee/.codex/private/hum-review-20261203/HUM-revised-package-comparison.html`.
Saved final snapshot `final-saved.json`; comparison maps all 24 legacy Brief questions to
30 exchanges. Remaining uncertainty: Group MA units/bridge, unclear enrollment terms,
drug-trend scope and CMS memo detail. Preserve privately; do not silently resolve.
Next: investor review of this saved note. No rerun authorized solely to chase cosmetic
perfection. Continue improving default omission/wording checks using these failures as
fixtures; do not claim automated quality gate eliminates need for editorial review.

## December 3 — T427 exact-claim check reuse and observed nonanswers

T426 verified at `39b4b3332e104621ea3cc7cbbd4bdf88b9c72def`; assets byte-matched.
HUM supporting editorial corrections saved with provenance, no acceptance or new
model call. All 30 Q&A entries and separate assessment preserved. Source-reviewed
claim correction f798e3e... completed a full check: no failed dimensions or omissions.
Writing was still blocked because the extractor marked two supported nonanswer
observations (F50/F52) `unclear`, which the deterministic gate excludes. These are
actual observations about missing answers, not uncertain numerical assertions.

Default extraction now explains that distinction. Explicit three-claim correction
also removes stale expanded-indication metadata from F46; source/required materiality
remain unchanged. Recheck only changed claims when the previous completed package's
full checked inventory hash matches, retaining exact unchanged judgments against the
same frozen source/context. Prior false judgments remain false. Unknown, omitted or
duplicate IDs stop; fresh judgments on additionally checked unchanged IDs are accepted
only through the full schema/coverage validation. No invented provider receipts.

2078 safe backend tests, 312 frontend tests and build passed; focused integration
proves extraction/Q&A are reused while only changed checking/writing/final checks are
purchased. T427 deployment and next HUM resume pending. Saved request:
`/Users/tonydlee/.codex/private/hum-review-20261203/claim-status-corrections-request.json`.
Cost through the preceding full source check: $8.117395 across all controlled stages.
After exact deployment, submit once, follow to saved Investor Note and compare the
actual final text. Do not deploy while generating. Private comparison and editorial
history must distinguish raw generated output from recorded assistant source edits.

## December 3 — T426 recorded editorial and claim corrections

T425 verified live at `6f4ca60b346ae6b68fb4eb3897ae540dba2e8f7d`, hosted assets
byte-matched. Explicit HUM revision `d1fb08c1ab8ebf54e637` completed supporting
views/all 30 Q&A exchanges and corrected participant attribution. It stopped
`needs_review` before writing: checker requested a standalone phase-in condition
already present in F13. Its all-supported verdict also missed factual claim errors.
Do not treat model checks as truth. Cost through this checkpoint $7.52296 total,
including the prior run. Receipts/source/legacy and first-draft history unchanged.

T426 adds explicit source-anchored editorial corrections with stale-draft guards,
immutable pre-edit snapshots and canonical Q&A synchronization. No model call or
acceptance occurs for these edits. UI labels editorial intervention and identifies
model observations as pre-edit; revised audits replace obsolete baseline-mixed audit
in the reader. Explicit claim corrections preserve extraction receipts, source/context
and required materiality; added source-backed claims undergo the same schema checks.
Only source checking/writing/final consistency get fresh call identities. No full
supporting rerun or ambiguous paid-call retry. Participant disclosure restrictions
cannot be removed. Checker instructions no longer demand standalone duplicates of
conditions already present in qualifications.

2075 safe backend tests, 312 frontend tests and build passed; focused claim/revision
checks cover the additional source-bound claim path. Deployment pending while HUM is
stopped. Then apply the private source-reviewed section corrections and submit the
private claim correction request once, follow note writing to completion and compare.
Private inputs: `/Users/tonydlee/.codex/private/hum-review-20261203/`:
`editorial-corrections-request.json`, `claim-corrections-request.json`.
Final quality report must distinguish raw generated improvements from assistant edits.
No originals, legacy outputs, approved views or acceptance records are modified.

## December 3 — T425 explicit controlled revision and participant attribution

Adds a source-bound `revise-controlled` action to the existing Lab worker. Explicit
review findings/confirmed meeting metadata are frozen under a revision identity;
duplicate requests reuse it, live/ambiguous jobs cannot start a revision. Original
sections/Q&A are snapshotted and original provider receipts remain immutable. Separate
saved calls revise reader/assessment sections and every Q&A exchange in bounded batches,
then audit only new section keys. Missing exchanges prevent publication. No original,
legacy Summary or approved thesis write. Prior investor note remains only in history
until a new one is produced, preventing a stale note from masquerading as revised.

Claim schema distinguishes meeting_participant from owner-approved investor context.
Participant claims require meeting evidence and are excluded from the shareable writer;
C1/C2/C3 approval rules remain enforced. Revised extraction uses original evidence and
saved claims as a correction target, never as authority. Instructions now reject
invented denominators, hypothetical company facts, guaranteed annual margin framing,
wrong comparison years and unqualified political timing. New automatic supporting
prompts also retain explicit nonanswers and genuinely shortened Q&A.

Deployment and authorized HUM revision pending. Private frozen request:
`/Users/tonydlee/.codex/private/hum-review-20261203/revision-request.json`.
After deployment, submit once, preserve receipts/source/legacy, follow to terminal and
compare against both old and first controlled outputs. No investor acceptance inferred
from tests or model audits. Do not deploy while that run is active.

## December 3 — T424 verified; HUM comparison completed, investor note blocked

T424 frontend assets and backend source revision
`bbc723d51f8421ba1b0690221bc9d1f3a83a99c3` verified in production. The authorized
HUM job `4969002f-fb8f-5583-b2ae-4eea277bb1fe` resumed once after the parser fix,
reusing both saved initial responses. Terminal state is **failed**, not waiting:
nine supporting views saved, including all 30 exchanges in three Q&A variants and
separate Meeting Assessment. Investor Meeting Note not produced. Recorded model
cost across saved stages: $4.34129; no ambiguous call repeated. Full 187,898-character
source and frozen legacy baseline verified unchanged. Tests before release: 2,053
safe backend unit tests, 312 frontend tests, build; synthetic missing-section UI
checked desktop/mobile. No paid generation was used for implementation QA.

Investor atomic claims response is received/saved (50 claims). Four claims use
`attribution=investor` with meeting evidence, but `inventory()` reserves that category
for approved C1/C2/C3 context. It stops with `Investor claim lacks confirmed context
evidence.` This automatic profile is source-only. Do not blindly retry: can_resume
is true because responses are received, but unchanged validation will fail again.
Next fix must distinguish meeting participant assertions/post-meeting speculation
from the owner's approved context, preserve attribution and private restrictions,
and never convert those claims into personal estimates or waive evidence checks.
Reuse the saved response only after tested semantics; do not overwrite it.

Source/legacy/new review is complete for available outputs; final Investor Note could
not be compared. All 24 legacy Brief questions map to the 30-exchange inventory.
New Concise Q&A is 4,186 words versus the entire 2,433-word old Brief; Meeting Notes
is 2,071 versus 2,582 words; Quick Take is 326, above its 200-word instruction.
Material defects remain: wrong comparison year in all Q02 variants; invented 20%
admin-ratio denominator; hypothetical six systems treated as a company claim; mixed
Group MA units; unresolved party/parity terms; overstrong 3% floor; M&A timing;
broker/logistics clutter and private commentary in shareable notes. Automated audit
mixes baseline/current sections, includes nonissues and rationalizes ambiguity.
Do not retire legacy workflows or call these outputs fact-clean/accepted. Source-only
metadata must also honor user-confirmed meeting identity, without inventing titles.

Private unedited snapshots, source reading index, coverage map and comparison report:
`/Users/tonydlee/.codex/private/hum-review-20261203/HUM-side-by-side-review.html`.
No originals changed, new transcription, note acceptance, thesis change or email.
The earlier pending T423/T424 entries below are superseded by this checkpoint.

## December 3 — T424 saved-response format recovery for HUM

T423 was verified live at `607e0d2515e3f0d11690be29c850c88ab77962d2`, with
matching frontend T423 assets. User-authorized HUM restart submitted once (202).
Full original and legacy baseline verified unchanged. Source inventory and coverage
review completed ($1.072965 recorded), then strict JSON parsing rejected the coverage
response's prose preamble. Both full responses were received and saved; none ambiguous.

Parser now permits a complete unfenced object after a preamble, decoding only the
first opening brace and requiring an empty suffix. Multiple objects, malformed outer
objects, trailing commentary and ambiguous responses stay rejected. Saved HUM response
validates without editing: 30 exchanges, 33 facts, valid source anchors. Resume must
reuse both received responses and purchase only unsubmitted stages. No hand-edited
model output, source truncation, changed source or replacement legacy note.

T424 deployment and explicit HUM checkpoint resume pending. Keep following this same
job through generation and complete the source/legacy/new comparison. Initial inventory
still contains factual risks (parity wording, mixed Group MA units); do not equate model
review with correctness or close acceptance. Private snapshots and response hashes are
in `/Users/tonydlee/.codex/private/hum-review-20261203`. Do not deploy while it runs.


## December 3 — T423 HUM full-source recovery

HUM CFO December 3 controlled job `4969002f-fb8f-5583-b2ae-4eea277bb1fe`
stopped before model submission because its 187,898-character source exceeded the old
180,000 limit. New full-source limit is 300,000 in generation and intake. No source
truncation or edits. Exact repeated long passages are flagged privately, not treated
as independent evidence. Source has two closing passages repeated about 190 times.

Explicit retry now permits only this known old length preflight failure with no calls,
usage, sections or completed supporting phase, within the new limit. Ambiguous paid
calls remain blocked. Missing views on failed/cancelled/terminal runs never say waiting;
the failure is visible even on the existing-output screen.

Validation: 2,049 broader backend tests, 312 frontend tests, focused long-source and
route recovery checks, build, synthetic desktop/mobile failure-state check. Release
verification and the user-authorized HUM restart/comparison are pending. Preserve the
original Summary and all source bytes. Private review inputs are outside the repo in
`/Users/tonydlee/.codex/private/hum-review-20261203`. Do not deploy another revision
while HUM is actively generating. No paid call was made during implementation QA.


## December 3 — T422 parallel automatic controlled meeting package

Implemented for new SUMMARIES-folder audio only: original Summary and controlled
intent commit together, dispatched on the existing Lab worker with the same durable
call journal. Leading `**` still additionally requests old Summary Lab. No historical
backfill, accepted-view mutation, new scheduler or model default change.

Summaries now offers Controlled workflow and Compare old & new (desktop columns,
mobile stack). The streamlined package retains Investor Meeting Note, Quick Take,
Meeting Notes, all three complete Q&A views, Follow-up Questions, separate private
Meeting Assessment and source/correction records. Automatic context is source-only;
confirmed dated investor context can create a separate personalized version. Cost,
progress, private claim checks and failures remain visible. Existing outputs preserved.

Validation: 2,044 safe backend tests; 310 frontend tests; 16 focused automatic-package
checks and 87 Lab tests; required build; synthetic desktop/mobile comparison and
collapse/expand/no-overflow checks. No paid run or generated-content quality acceptance.
VERIFIED LIVE: backend health reported `fd02067fa4d72acb833cec0d0765cf90e5f21b2a`;
hosted frontend reports T422 and app/service-worker bytes match the required build.
Authenticated saved-meeting comparison API returned 200. Mac agent remained running;
no restart required. An additional 64 investor-note tests passed after enforcing the
source-only policy across all four model stages. Next: user reviews a genuinely new
audio package side by side before any legacy retirement. No paid validation run started.
See docs/controlled-meeting-rollout.md for behavior and limits.


## December 2 — T421 Document Companion verified live

Document Companion is VERIFIED LIVE in Explain it to me, ahead of the preserved legacy
quick explainer. Render health reported exact revision
`2133cfdf1dcbcc4fa14737803a7c0a9811415faf`; hosted `/version` reported T421 and hosted
`dist/app.js` / `service-worker.js` matched the main checkout's required build byte for
byte. The authenticated reader API returned HTTP 200, with 10 offered models and its
default present in that list. Original main build normalized the committed source map;
source maps are not a published Worker asset. No local-agent restart was required.

ETN completed successfully before either release. T420 controlled claim generation was
separately verified before T421. Existing Summary/Research Pipeline outputs and approval
states were not regenerated or changed. No paid reader or controlled-note QA was run.

Core reader, source review, dated Charlie context, saved glossary, explicit follow-ups,
source comparison and Word/browser-PDF export are implemented. Validation: 20 focused
reader tests; 2,027 broader safe backend and 310 frontend tests; required builds; synthetic
mobile/desktop, native PDF, scanned PDF and screenshot checks. This is implementation and
deployment proof, not evidence of live model quality or investor acceptance. Next: use an
explicitly approved real-document run to assess explanatory usefulness and factual fidelity.
Verified outside research and automated semantic cross-document change analysis remain
follow-on work, as described in `docs/document-companion.md`.


## December 2 — ETN complete; T420 verified; T421 prepared

ETN job `7e8be474-0ac6-413d-be99-c9e2b536f794` completed at
`2026-12-03T02:25:52Z`, status complete / Ready for review, with a saved note result
and no error. It was not interrupted, retried or duplicated. Subsequent read-only checks
showed no running Research Pipeline or audio job; queued collection and stale unfinished
Lab records were preserved, not treated as permission to retry.

T420 is VERIFIED LIVE: Render health reported exact revision
`b71c03b30d52674b732081bced93166cc1bd1d7d`; frontend `/version` reported T420 and
hosted app/service-worker bytes matched the built originals. No local-agent restart.
No paid controlled-note quality evaluation or investor acceptance is claimed.

Document Companion source is now on main (`8118e5c`, `3ebae79`), T421 prepared for
separate deployment. 20 focused tests pass; broader 2,027 backend / 310 frontend tests,
build and synthetic desktop/mobile and PDF/image extraction checks passed as recorded in
`docs/document-companion.md`. Real model usefulness remains unvalidated; no paid reader
QA was launched. Verify the exact backend revision and hosted T421 assets after release.


## December 2 — Document Companion queued behind ETN / T420

Document Companion T421 is implemented and committed locally as `f5258b9` on
`codex/document-companion`, in the managed worktree
`/Users/tonydlee/.codex/worktrees/document-companion/equity-analyzer-backend`.
It is NOT pushed or deployed. Preserve the separate T420 release first: ETN job
`7e8be474-0ac6-413d-be99-c9e2b536f794` last reported merging batch 14/15, running,
without an error. Do not interrupt or duplicate paid work.

The reader includes reviewed PDF/image/paste intake, immutable originals, exact source
spans, full batch coverage, key/routine paired views, a dated Charlie primer, glossary,
explicitly approved follow-ups, saved-source comparison and Word/print-ready PDF export.
It reuses the Lab worker and call ledger; no model defaults or original workflows changed.
19 focused tests, 2,027 broader safe backend tests, 310 frontend tests, build and synthetic
mobile/desktop + native/scanned PDF/image checks passed. No paid reader validation ran.
See the feature worktree's `docs/document-companion.md` for limitations and acceptance.

Next: finish ETN monitoring, push/deploy/verify T420 from main, then cherry-pick `f5258b9`
onto main and release T421 separately. Preserve unrelated dirty handoff/runtime files.


## December 2 — T420 release deferred for active ETN research

Implementation source commit `46b8c9d` is LOCAL ONLY, not pushed or deployed. The
production backend/frontend remain T419. ETN research job
`7e8be474-0ac6-413d-be99-c9e2b536f794` progressed from generation to merging batch 2 of 15
while release was being prepared. Do not interrupt, retry or duplicate this paid work.
No local-agent restart or frontend deployment occurred.

Release next action: read job status and check for other active backend generation.
When safe, push the already tested local commits to main, deploy frontend with Wrangler,
and verify exact Render revision plus hosted T420 version/app/service-worker bytes.
Do not claim T420 shipped until those checks pass. All source/tests/build are committed;
unrelated dirty runtime files and handoff additions remain preserved. No paid controlled
UNH/CP run was launched. Live quality validation remains outstanding after deployment.

## December 2 — T420 controlled claim workflow

New Investor Meeting Notes use `controlled-claims-v6`: atomic extraction, source check,
claim-only writing, and heading/assertion consistency check. Same Lab worker and saved-call
receipts; no new scheduler, model change or automatic rewrite loop. Material evidence gaps
stop before paid writing. Restricted/conflicting claims are withheld; numeric links and
important body coverage are checked. Source/model judgments are not investor acceptance.

Writer receives only the cleared structured claims and generic editorial guide, not the
original meeting, old drafts or factual writing-example text. Examples remain saved for
reference; UI explains this limit. Private claim cards show status, dimensions, reasons and
original passages. Old v2–v5 requests, original notes, complete Q&A and Meeting Assessment
remain unchanged. Comparison helper can reuse the same matching received claim checkpoint
across writers without re-purchasing extraction; changed/unknown checkpoints are rejected.

64 focused investor tests, 2009 safe backend tests, 310 frontend tests, compile and build
pass. Validation is synthetic only: no paid model runs, live quality improvement, investor
acceptance or model promotion claimed. See `docs/investor-note-claims.md` for contracts and
limits. T420 prepared; exact production verification follows. Next: inspect the claim
inventory on a bounded authorized meeting run before comparing writers on that same packet.

## December 2 — T419 production verification

Render health verified at exact source revision `d6d283f3246ac21c049045360fcf7e123f04efbb`.
Hosted `/version` reports T419; hosted app and service-worker bytes match local build.
No local-agent change/restart. Comparison files retain unchanged generated note text;
model defaults and production research remain unchanged. Neither candidate passes the
publication-ready standard; do not treat source identity checks as factual acceptance.

## December 2 — T419 bounded Sonnet validation and claim consistency

New v5 requests remove a conditional-return/forecast prompt conflict, distinguish
calculated investor values from guidance and strengthen headline/body scope rules.
Block passage IDs resolve to untouched originals; old v4 requests stay frozen. Added
source-bound private regression probes; a probe pass is not semantic or investor acceptance.

One five-stage Sonnet run each for UNH/CP: ten received calls, no retries, $1.752962
estimated API cost. UNH improves several targeted claims but retains a cross-year scope
error; CP loses material distinctions and remains below the quality bar. Defaults unchanged.
Stopped paid reruns as agreed. Original notes, all 26 hashed snapshots, complete Q&A and
separate Meeting Assessment preserved. Report: `docs/charlie-investor-note-validation-2026-12-02.md`.
Private comparison: `~/.codex/private/charlie-investor-v5-2026-12-02/comparison.html`.

31 focused investor-note tests, 1989 safe broader backend tests, 5 benchmark-checker tests,
307 frontend tests, compile and build pass. T419 prepared; exact deployment verification
follows. Next: atomic claim scope/period preservation before another paid comparison;
do not promote Sonnet, manually rewrite a candidate and call it a model pass, or retry loops.

## December 2 — T418 production verification

Render health verified at exact source revision `6ace83c2ada27ec7094800e642fae2bcb2569408`.
Hosted `/version` reports `2026-12-02T418`; hosted app and service-worker bytes match
built local artifacts. Frontend Worker version `d0705acd-5671-4831-871d-250f9d1ebc5d`.
No local-agent code changed or restart needed. Model defaults unchanged; UNH/CP
comparison candidates remain private and require review. Remaining claim issues are
listed in the quality report below; no investor acceptance is implied.

## December 2 — T418 investor-note factual framing and Sonnet follow-up

New v4 requests add material-fact framing with stable original-passage IDs before writing;
period/scope/status/qualification fields are required. Existing v2/v3 saved requests remain
frozen. Reviewer calibration and public-language gates added; explicit review-only blocks
and evidence-quality diagnostics remain private without silently stripping numeric caveats.
Raw responses, removed sentences, complete Q&A and separate Meeting Assessment preserved.

41 authorized submissions, $7.235720 estimated API tokens, all received; unsuccessful
experiments included. No ambiguous calls retried. Final Sonnet UNH/CP candidates improve
several known errors but still need substantive review; defaults unchanged. Do not claim
all factual issues fixed or count model audit allegations as verified defects. Report:
`docs/charlie-investor-note-quality-2026-12-02.md`; private comparison at
`~/.codex/private/charlie-investor-v4-2026-12-02/comparison.html`.

1985 backend, 28 focused note and 307 frontend tests pass; compile/build pass.
Release prepared; exact hosted verification follows deployment. Next: remaining claim and
headline scope discrepancies, investor review, then broader quality testing before promotion.

## December 2 — T417 production verification

Render healthy at exact source revision `acd706c752e0207d7c75b4ff6aeeb94e3ca61585`.
Hosted frontend version T417 and app/service-worker bytes match the tested local build.
Cloudflare deployment `70c7602c-e301-4da8-a48a-815dc2d47957`.
Authenticated live usage endpoint returns stage costs and unknown outcomes; poster
models offers supported Gemini GA, blocks retired OpenAI image, and selects no default.
Mac agent restarted with the updated guards; heartbeat healthy. During backend rolling
restart its inventory/sync reads deferred rather than reading or acknowledging originals.
No paid audio/image QA, emails, note approval, original replacement or default promotion.
Private comparison HTML and full report are saved; next work remains semantic quality
benchmarks and the billing coverage gaps recorded in the benchmark report.

## December 2 — T417 frozen-model retirement guard

Final review also blocks retired Gemini models before client construction and before
Mac recap source processing. Saved requests retain their original authorization; they
are stopped rather than silently redirected. 11 focused safety tests, Python compile
and production build pass. T416 benchmark/default decisions remain unchanged.
Exact hosted verification pending this release.

## December 2 — T416 model safety fixes and controlled UNH/CP evaluation

Implemented explicit supported Gemini routing, retired-image selection blocking,
single-submission shared/pinned adapters and disabled SDK retries in touched server
and Mac paths. Unknown billed outcomes remain unpriced; actual/effective models,
Gemini thinking/cache usage and Lab stage receipts are visible. Settings adds stage
costs and unknown outcomes. Poster aspect-ratio fallback cannot resubmit a failed call.
No research/writer/fast defaults changed after the authorized benchmark.

18 matched UNH/CP submissions returned, estimated $1.553185 total. UNH Opus 5.5
exhausted the matched output allowance without usable text. Sonnet was cheaper/faster
but still failed some editorial/reference requirements. Haiku 5.5 promising but not
fully compliant; simple seeded number checks are not full semantic verification.
See `docs/charlie-model-benchmark-2026-12-02.md` for evidence and limitations. Private
raw results and comparison: `~/.codex/private/charlie-model-benchmark-2026-12-02`.
No original outputs, complete Q&A, Meeting Assessment or approved thesis overwritten.

1974 safe backend tests, 10 focused safety tests, 24 model tests and 307 frontend
tests pass; Python compile and frontend production build pass. Release T416 prepared;
exact hosted revision/asset verification follows deployment. Read-only preflight found
no active transcription or running pipeline jobs; four Lab rows still marked running
were last updated September–November, not new benchmark work. Do not retry those.
Remaining: full semantic reviewer benchmarks, source-reference/voice defects, standalone
Mac/image/search billing coverage, invoice reconciliation and atomic budget reservations.

## December 2 — T415 final reader contrast and model-audit checks

Follow-up keeps inline email editors and raw source panes readable on the new paper
surface. Frontend release markers bumped together to T415 so clients refresh after
T414. Production authenticated model read confirmed Opus 4.6 research picker default,
Sonnet 5.5 recap and direct analysis; other runtime overrides remain unverified.
307 frontend and 24 model-policy/registry tests pass; production build passed.
No paid evaluation, generated-content change or model-default migration. Exact hosted
asset/backend verification to follow deployment. See December 2 model-routing review
for the prioritized lifecycle, retry, per-stage usage and quality-evaluation backlog.

## December 2 — T414 meeting reader and model-routing audit

Unified meeting-output cards across Summaries, Summary Lab and consolidated preview;
black Calibri note text, neutral headers, readable spacing/tables, labeled shared
header actions and responsive wrapping. Added section navigation in Lab/consolidated
that opens/focuses a section without changing the route. Existing outputs, private
review, complete Q&A and separate Meeting Assessment retained. No model generation,
email or acceptance performed. Model-routing audit:
`docs/charlie-model-routing-review-2026-12-02.md`. Highest-priority follow-up: obsolete
Gemini validation/audio routing and image default, legacy ambiguous retry exposure,
per-stage model/usage identity, then benchmark premium synthesis vs cheaper bounded
checks. No model defaults changed; production overrides unverified (unauthenticated
models endpoint returned 401). 307 frontend tests and production build passed;
synthetic rendered Lab/consolidated checks at desktop/mobile verified navigation,
collapse, header controls and overflow. These are not live generation or export proof.
Release pending exact-revision verification; record verification after push/deploy.

## December 2 — T413 retain corrected drafts with omitted evidence references

Known received UNH correction omitted some reference lists. Empty lists now preserve
that draft with explicit unverified claim status and needs-review issues; no invented
anchors, inherited proof or raw-response mutation. Malformed lists still fail. Resume
the saved job only after deployment to run the not-yet-submitted final audit, never
repeat the correction. 27 investor, 30 consolidated, 87 Lab and 307 frontend tests,
compile and production build passed. No investor acceptance or thesis mutation.

## December 2 — T412 audit-led correction before final review

UNH T411 live trial shortened the note but retained overconfident pilot-savings and
no-headwinds claims. Do not call it a quality pass. New recipe audit-led-editor-v3 runs
draft -> evidence review -> correction using the actual findings -> final evidence
review, bounded to four saved calls. No silent retries or acceptance. Completed matching
v2 checkpoints may be copied into the new run only when source and approved context
hashes match and every carried response is received; original run unchanged. UNH can
therefore continue with correction/final-review calls only. New recipe freezes identity.
No-issue/withdrawn audit statements remain private, not verified defects. Limits and
checks remain visible; final semantic accuracy still requires investor review.
26 investor tests, 30 consolidated tests, 87 Lab tests, 307 frontend tests, compile and
build passed. Next: verify deployment, generate the authorized UNH correction from
known saved stages and inspect actual final output. Preserve all older versions.

## December 2 — T411 concise investor-note generation and factual editing

New requests freeze recipe concise-evidence-editor-v2 into state and deterministic
identity; existing versions remain available and old jobs keep their two saved stages.
New recipe adds a saved factual/editorial revision before final evidence review. Three
bounded model calls, no automatic retries or repeated unknown submissions. Tighter
900–1,200-word target / 1,400 ceiling, short ranked opening, three short quotes maximum,
source/context checks for spending scope, conditional returns, pilot versus realized
savings, reinvestment, tax and customer-value wording. Checks remain visible without
truncating output. Final audit rejects explicit no-issue allegations as verified defects.
Companion Q&A, Meeting Assessment, approved context and company thesis remain unchanged.
24 investor tests, 30 consolidated tests, 87 Lab tests, 307 frontend tests, compile and
production build passed. Next: verify exact deployment, submit the explicitly authorized
new UNH version once with unchanged frozen context, inspect final note and audit.

## December 2 — T410 preserve investor-note drafts with unverified references

Non-exact supporting quotations now retain the unedited draft with explicit unverified
reference checks and needs-review issues, instead of losing access to the whole note.
Structural validation remains required. Original model responses remain unchanged.
19 investor-note, 30 consolidated, 87 Lab and 307 frontend tests passed; compile and
production build passed. UNH authorized draft response is saved; after exact deployment,
resume its existing job to run only the not-yet-submitted evidence audit. Do not repeat
the drafting call. No acceptance, thesis changes, or external messages.

## December 2 — T409 note-first review presentation

Investor Meeting Note now precedes supporting-note status. Replaced repeated issue
counts/model label with a short draft-review status. The automatic audit is collapsed
below the notes and grouped under readable section names; structured observations
render as prose, not Python dictionaries. No claim that 50 observations are verified
errors. Raw checks remain in the private source record; no source/output edits or paid
calls. Existing Q&A and Meeting Assessment remain available.

307 frontend tests and production build passed. Synthetic browser verified note-first
order, collapsed audit and per-section disclosure. Next verify T409 hosted assets.

## December 2 — T408 investor meeting note with frozen approved context

Adds investor_meeting_note.py and the Investor Meeting Note panel inside the existing
consolidated preview. Uses the existing Lab worker, separate mode/identity and two
saved model calls (note plus source/context audit). Source, context hash and parent
preview are frozen. Duplicate submissions reuse the saved run; unknown model outcomes
cannot be repeated. No automatic recovery or folder-default change. Saved Q&A and
Meeting Assessment stay on the original preview unchanged, including review findings.

Investor context is explicitly confirmed per note: ticker, as-of date, estimates,
conclusion, optional live thesis snapshot and private style example. Live canonical
thesis is server-loaded and hash-checked; pending proposals are not read. Context
updates are optimistic/idempotent; old runs retain their frozen context. No writes to
company thesis or estimates. All saved versions remain available. UNH live thesis
has October 10 external-draft approval metadata, predating the lunch; private prepared
receipt is available for exact-hash binding after deployment. User-approved lunch-note
estimates are historical October 26 context, not current forecasts. Example passages
adapted from supplied images remain private, never in repository code.

Note structure: exactly three ranked conclusions, conclusion/what changed, thematic
bullets, unresolved investment debates. Every block requires exact source/context
references and meeting-evidence/investor-context/new-interpretation classification.
New interpretation requires review. Audit allegations require real output and evidence
spans; unbound allegations remain privately visible, not verified defects. These checks
validate locations/structure, NOT semantic accuracy or investor acceptance. The UNH
editorial benchmark is generic in code; no private research is committed.

Validation: 19 new focused tests, 30 existing consolidated tests, 87 Lab tests;
full safe backend 1,957 passed, frontend 307 passed, compile and production build passed.
Synthetic browser checked context selection/confirmation, note generation, unchanged
Q&A/Assessment and 390px width without overflow. No live model run or email for QA.
Next: verify exact T408 deployment, save authorized UNH dated context using the approved
thesis fingerprint, verify live panel. Do not claim the new live note has been generated
or passed quality validation. Previous UNH/CP trial limitations remain unchanged.

## December 2 — T407 verified; unedited UNH trial completed, NOT accepted

Production code verified at 6617a469e923cd5e56cc99e07ff8849cd8c236d7 (Render
health); Cloudflare 515b4c48-ffb9-41f0-bc8e-38e6d35a21b2, hosted app/service-worker
bytes match local T407. Latest validation: 30 focused, 87 Summary Lab and 307
frontend tests passed; required build passed. Fixed route-test Thread fixture prevents
background worker exceptions/interpreter shutdown. Full 1,927 backend pass preceded
the later recovery changes; it was not rerun after T407.

UNH preview d04a7042-6e0c-511e-8363-7fc687a612e1 finished 19:56:53 UTC,
status needs_review, all 12 views and 33 ordered Q&A groups saved, 42 inventory facts.
Seven stages have saved responses; completed responses reused during recovery with
no repeated calls. 50 automated review entries are NOT 50 verified defects: audit
includes positive observations, numeric false positives, and hallucinated allegations
that all three Q&A views contain an off-record headcount figure. Actual Q32 in all
three styles omits that figure. Follow-up Questions and Meeting Assessment DO leak it.

Independent inspection confirms: unsupported CEO title, inferred membership units,
ambiguous Medicaid/peer figures resolved as precise numbers, invented three-year
CapEx total, incorrect AI/non-AI allocation in Meeting Notes, excessive quotes,
overlong Expanded Brief (960 vs 400–650 words) without requested bullet structure,
and assessment duplication in Investor Takeaways. Quick Take omits Insight from
the segments not ahead of plan. Original source, old notes and unedited drafts preserved.
Concise/detailed/working Q&A are 4,842/7,478/3,702 words; IDs/order match inventory,
not proof that inventory segmented every independently re-asked followup correctly.
Q27 retains both specialty and distribution asks in one grouped exchange.
Final audit reports all facts covered but is not independent verification.

Live UI verified: Summaries > UNH CFO Lunch 102626 > Consolidated Notes — Preview;
all 12 headers collapse and retain actions. Existing Outputs remains the default.
CP first call 8207cfb2-63d3-50f4-b8d5-f168eed3805d remains ambiguous with no saved
response: DO NOT retry. CP unattended validation is still absent. No additional paid
runs authorized by this checkpoint. No automatic folder-workflow switch.

Next: tighten evidence checks to require matching claim/unit/period/attribution,
enforce format and off-record isolation, and verify audit allegations against actual
output spans. Do not blindly bump VERSION and lose access to current preview.
Keep shared coverage views and objective Meeting Assessment; do not promote defaults
until unedited validation passes. Private evidence and independent findings:
~/.codex/private/cp-consolidation-pilot/live-unh.json and UNH-unedited-review.txt.
No investor acceptance, no thesis changes, no emails sent.

## December 2 — T407 saved JSON recovery, no repeated model call

T406 verified at Render 25a91aac78cbd090b69580b1ab41baf09f47b7f9 and Cloudflare
4004b2b0-d8ba-4b30-8c31-6731e392f759 (hosted bytes match). UNH safely resumed
from its saved first response. Coverage review then completed and was saved, but
parser rejected explanatory prose before its JSON fence. No paid call repeated.
The saved review has 33 questions/42 facts, valid exact anchors after one case binding,
and no removed question anchors. It corrected peer-vs-UNH cash-flow attribution,
flagged an off-record headcount caveat and refined the AI investment interpretation.
Manual inspection also found an unsupported CEO title in its inventory; source only
says "in the seat". Do not mistake the inventory for verified notes.

Parser now accepts exactly one valid fenced JSON object with a preamble, rejects
multiple blocks, and can resume from known received raw responses by parsing them
without another model request. Server exposes safe-resume status; uncertain/unparseable
or archived jobs remain blocked. Writing instructions explicitly forbid inferred roles
and keep off-record specifics only in the private source-review appendix. No generated
note text has been manually edited. UNH is paused at saved review; no output views yet.

Validation: 30 focused tests, relevant Lab suite, frontend suite/build. Next verify
T407, resume UNH once from saved responses, compare actual drafts with source/baseline.
CP still has uncertain first-call outcome and must not be repeated. Existing defaults
remain unchanged. Private snapshots: cp-consolidation-pilot/live-unh.json and
unh-reviewed-inventory.json. Exact-revision/byte checks are required before resuming.

## December 2 — UNH saved inventory; T406 exact anchor binding and safe resume

T405 verified: Render afd8aa5ee75427159e7e17752890365344329e49; Cloudflare
000e5bdd-35e9-4956-9fb3-495b1713369d; hosted bytes match. Authorized UNH run
submitted once: d04a7042-6e0c-511e-8363-7fc687a612e1. Its complete first response
is saved (33 question groups, 39 facts). Guard stopped generation because Q32 used
uppercase "Can" where original says lowercase "can". No draft output yet.

T406 binds ONLY unique case/whitespace variants to exact original source bytes and
records both anchors; no fuzzy matching, numerical correction or source mutation.
Replay of saved UNH inventory yields one binding and zero invalid anchors. Resume
is enabled only for failed previews with every submitted response parsed and saved;
completed calls are reused, only never-submitted stages can spend. CP's ambiguous
first call remains blocked. No automatic resume or paid retries. Meeting Assessment
also obeys no-broker/no-process editorial checks despite being private for sharing.

Validation: 27 focused tests, 87 Lab tests, frontend suite/build. Lab route test fixtures
emit harmless background-worker missing-lock-row exceptions; assertions pass. Next:
verify T406, resume UNH saved stages once, inspect unedited output. CP live quality
still unproven; never relaunch its ambiguous call. Automatic defaults unchanged.

## December 2 — CP live trial failed; T405 response preservation fix

CP preview 8207cfb2-63d3-50f4-b8d5-f168eed3805d failed in Source inventory with
OperationalError. Durable intent exists but no response was saved. Outcome/spend
is uncertain: DO NOT retry this paid call. No CP output quality was validated.
UNH has not yet been submitted. Existing summaries remain untouched.

Found two database failure paths that could discard an in-flight/received model
response: progress checkpoint and usage recording. Preview now retries only identical
idempotent checkpoint writes (three bounded attempts); heartbeat DB errors do not
abort the stream; ambiguous usage writes are not retried, receipts are retained for
reconciliation with the response. Core submission/final checkpoints remain mandatory.
No provider retry added. Exact cause within the old run is not recoverable from its
saved generic error; these protections are synthetic-tested, not proven by that run.

Validation: 23 focused tests, 87 Summary Lab tests, compile and required build.
Next: verify T405 deployment, then submit authorized UNH pilot once. Do not claim
complete CP/UNH validation, switch defaults or silently regenerate the failed CP call.

## December 2 — T404 deployment verified; live validation underway

Render health reports ef7733a4160be6d6df936fd73ba8e67e76b121d8, database OK.
Cloudflare b168cb86-96d8-49e0-a3eb-6c7902c66173; hosted app/service-worker
bytes match local artifacts. Final backend suite: 1,927 passing; Summary Lab worker
suite: 87 passing; frontend suite: 307 passing. Live CP preview and collapse controls
verified in Charlie. No real email or iCloud export test.

Authorized unedited CP run submitted once: 8207cfb2-63d3-50f4-b8d5-f168eed3805d,
summary 03bd779e-1375-4bbf-8bf6-de5e85bfd43b, claude-opus-4-6. Source inventory
in progress. Private snapshots in cp-consolidation-pilot/live-cp.json. Next: inspect
CP inventory and finished views against original, then UNH CFO Lunch summary
3cbe2790-4992-4792-a41a-d22177bb5a84. No default switch or acceptance. GET status
before any action; never resubmit ambiguous paid calls. These are quality trials,
not evidence of investor acceptance or complete unattended reliability.

## December 2 — T404 consolidated meeting preview

Added Summaries → saved meeting → Consolidated Notes — Preview alongside Existing
Outputs. All twelve views are generated together; complete concise/detailed/working
Q&A share exact inventory IDs. Meeting Assessment remains a distinct private debrief;
source issues/corrections are separately private. Header copy/email/options/iCloud
work without expansion. Existing summaries, Summary Lab and folder defaults unchanged.

Reuses Summary Lab worker/storage with frozen source and baseline. Seven checkpointed
stages: inventory, coverage review, three writing packets, complete Q&A, final source
and baseline audit. Exact anchors, retained questions, missing views/Q&A, numerical
novelty, broker/process language and unrepresented facts are checked. Findings remain
visible as needs_review; automated audit is not independent verification. No ambiguous
paid retry or preview auto-recovery. Same source/version submission is idempotent.

Validation: 19 focused synthetic tests; broader safe suite and frontend build/tests.
Synthetic browser verified existing default, explicit generation, all twelve disclosures,
header recipient options while collapsed, private sharing confirmation and 390px layout.
No real emails. Release verification and unedited CP/UNH quality results are pending.
Next: verify exact deployment, then one authorized CP and UNH run; compare original
questions/facts/qualifications/nonanswers before switching any default. Preserve prior
pilot as edited comparison only, not proof of unattended quality.

## December 2 — T403 Header Email with Options

Added Email with Options beside quick Email in every Summary Lab output header,
including Q&A. Opens recipient/subject editing with focus and scroll to recipient,
without expanding the section or sending anything. Q&A options retain its own text
and label. Switching experiments clears the options. Custom recipients work without
a saved default recipient; existing sending configuration is reused. Removed duplicate
body action. Source-marker description now reflects the current sharing setting.

Validation: 307 frontend tests and build passed. Synthetic browser intercepted sends
verified custom recipient/subject, correct regular and Q&A content, collapsed state,
Cancel, recipient focus and 390px layout. No real emails or paid calls. Deployment
verification pending; unrelated dirty files preserved.

## December 2 — T402 Summary Lab header actions

Copy, quick Email and Save to iCloud now live in each output header, including the
separate Q&A branch, and remain accessible while collapsed. Buttons have descriptive
accessible labels, busy/empty guards and mobile touch targets. Actions do not toggle
disclosures. Existing email options and Q&A Word download remain in section bodies.
Q&A email reuses the Lab email path with its own text; save targets its own experiment.
Q&A feedback stays visible outside the collapsed body. No generation or output edits.

Validation: 307 frontend tests and build passed. Local browser with actual components
and synthetic intercepted requests verified copy, correct email content, section-bound
save, Q&A email/save, keyboard activation, collapsed state and mobile layout. No real
email/save or paid run was triggered. Production had no active transcription/pipeline
jobs; four Lab running rows remain stale. Deployment verification pending.

## December 2 — T401 Summary Lab section headers

Summary Lab output sections now use tinted header bars, section icons, UI-font titles,
and rotating chevrons matching Summaries. Ready/Draft/Waiting remains visible; long
labels wrap on narrow screens. Q&A branch participates in Expand all / Collapse all.
Nested disclosure events cannot change a parent output section. No saved output or
generation changes. 307 frontend tests and production build passed. No active paid
jobs observed (four running Lab rows have stale timestamps). Deployment verification
pending; use an existing completed experiment to verify without generation.

## December 2 — T400 Summary presentation fixes

Q&A Working Notes now matches the tinted Summary section header with icon, chevron,
spacing and full-width disclosure; global and individual collapse controls retained.
HTML output normalization removes outer backtick/apostrophe html fences before the
existing sanitizer. Confirmed CP CEO saved Follow-up Questions has this wrapper.
Stored notes are unchanged; no regeneration. Frontend suite, focused formatter tests
and build passed. No active transcription/pipeline jobs; Lab running rows remain stale.
Deploy and exact revision verification pending.

## December 2 — T399 Summary Collapse All includes Q&A Working Notes

User reproduced on CP CEO meeting: Meeting Notes itself toggled, but the separate
Q&A Working Notes remained open after Collapse All. Added controlled disclosure
state to WorkingQA and included it in the Summary global toggle and label. Individual
toggles synchronize; nested private-appendix events cannot change the outer state.
The source-only Meeting Notes placeholder now also follows the global control.
No generation/storage changes. Existing saved outputs untouched.

Validation: frontend suite and production build passed. Synthetic browser check using
the actual global toggle JSX and WorkingQA component verified collapse, expand and
individual-toggle synchronization. No active transcription or processing pipeline jobs;
remaining running Lab rows have stale November/October/September timestamps. Exact
release verification follows. No paid generation was used for testing.

## November 6 — T398 prepared: Summary consistency and automatic Q&A

User requested consistent Meeting Notes UI and automatic Q&A Working Notes alongside
new Summaries. Meeting Notes now uses the existing tinted header, chevron and icon
controls; all Summary reading panels share white/black Calibri document styling.
Q&A generation reuses the source-bound Lab branch via a request-independent enqueue
helper. Existing new-summary fan-out covers manual saves, text, audio and podcasts;
reads/ordinary edits do not launch it, and old saved notes are not backfilled. Failed
or previously queued branches are not retried on duplicate submissions. Queue failures
create a visible alert without losing the original Summary. No new worker/scheduler.

Validation: 1,908 safe backend tests, 306 frontend tests, compile and production build
passed. Synthetic desktop/mobile layout checks recorded separately; no paid QA run.
Release is HELD locally: CVS IR Group Call post 3Q26 110626 Lab job
2ed44885-204f-5b4a-80cf-f991821ecb32 was actively checking takeaways on November 6.
Do not push main/deploy while this paid run is active. Next: check it and other live
jobs, then push/deploy the prepared T398 release and verify exact backend revision
and hosted bytes. Original jobs/outputs preserved. This is not a shipped release yet.

## October 27 — T397 full Executive Brief also uses bullets

User clarified that the full Lab Executive Brief should also be easier to scan.
It now requests a short central takeaway, descriptive topic headings and substantive
complete-sentence bullets carrying evidence, mechanism and conditions (400–650 words
when justified). The separate 120–200-word bullet brief remains the quick-read option;
Meeting Notes remains detailed shorthand. No existing outputs or sources rewritten.

T396 validation: 1,906 backend tests ran; only the stale v6 version expectation failed.
Updated that expectation and all 30 affected tests passed; 306 frontend tests and
build passed. T397 reruns focused Lab tests and build for the wording-only follow-up.
Exact final deployment verification follows. No paid generation used for QA.

## October 27 — T396 distinct Lab Meeting Notes and bullet brief

Corrected the polished Lab override that made Meeting Notes resemble Meeting Summary.
Meeting Notes now requires comprehensive topic-based shorthand bullets/fragments,
preserving material questions, answers, details and qualifications. Meeting Summary
remains narrative; Q&A Working Notes remains the separate compressed Q&A option.
Summaries generation is unchanged.

New v7 Lab runs add Executive Brief · Bullets (120–200 words, 5–7 bullets) alongside
the original brief, using the same source checks, revision and final audit. Wired
reader/copy/email/iCloud/Word paths; exports preserve bullet lists. v5/v6 runs remain
resumable without adding paid sections; saved outputs are not rewritten. Korean-only
and standalone Q&A modes retain their existing section sets. No paid generation for QA.

Validation and exact deployment checkpoint to follow. Next: inspect a user-authorized
new run for actual editorial quality; synthetic checks do not prove writing quality.

## October 27 — T395 preserve Transcript Corrections Log

User clarified that Transcript Corrections Log is not shareable narrative. Restored
its original heading and purpose; the shared editorial rule explicitly exempts it
from renaming, suppression and sanitization. Raw source and separate unresolved
items/private review remain exempt. Finished narrative and both Q&A forms retain
the professional voice rule. Existing saved notes/logs are unchanged; no paid run.

Validation: 50 focused backend tests, 306 frontend tests and production build pass.
The preceding T394 full safe backend suite passed all 1,903 tests. Deployment
verification follows this commit; do not claim live generated quality from tests.

## October 27 — T394 reader-facing voice and explicit review exception

User clarified: no recording/transcription provenance or placeholder identities in
finished Summary/Summary Lab prose; supported CEO/CFO/IR/name attribution is fine.
Explicit exception: raw source stays verbatim; source ambiguities/corrections may
appear under a separate Key Unresolved Items / Next Checks section or private appendix.
Never erase business uncertainty, guess a role, or hide an unsupported numerical claim.

One shared JSON policy feeds 20 backend Summary writing call sites (manual, audio,
text, podcast, Korean), both standard webhook input paths, Lab drafting/revision
including legacy resumes, and comparison-note output stages. Source-reading records
are not rewritten. Lab reviewer diagnostics now flag placeholder identities as well
as process commentary. Removed conflicting inline segment-unclear instruction and
renamed the old corrections-log output heading to the distinct unresolved section.
Existing saved outputs are not rewritten and no paid generation is started by upgrade.

T393 additive Working Notes release verified at backend c2848243c960e77e73eb9b2bdfd433d83f8fb4c0;
Cloudflare 99537da0-277c-4baf-ba69-76c8c2fd4cfe; hosted bundle/SW bytes matched.
T394 markers synchronized and build passed. Focused policy/generation tests passed;
full safe suite and deployment evidence recorded in the subsequent local checkpoint.
Next: evaluate a real user-authorized generation, including its separately labeled
review material. Never treat prompt-routing tests as evidence of perfect output quality.

## October 27 — T393 additive Q&A Working Notes

Added Q&A · Working Notes to saved Summary and Summary Lab detail screens. User
explicitly requested a separate shorthand Q&A presentation alongside complete notes.
Generate button is an explicit paid opt-in; no existing output is rewritten or
backfilled. Style preserves question order, substantive answers/figures/hedges,
uses shortened questions and compact answer bullets, and avoids fabricated Q&A,
slang, gratuitous quotations and transcript commentary. Private review remains apart.

Implementation reuses the Lab worker, original-source checks, checkpoint store,
usage ledger and existing recovery controls. Dedicated working_qa output mode emits
one section plus private review. Deterministic source-bound branch identity plus
transaction advisory lock make duplicate clicks/lost responses reopen one run.
Original documents and Korean-only setting carry over. Active parent Lab runs cannot
start an additional branch. Failed/stopped branches are retained; no automatic retry
is launched by the new controls. Existing v5/v6 standard sections are unchanged.
Copy, Word download and iCloud queue are available after completion. Word uses black
Calibri. Section available on historical saved sources via the same opt-in button.

Validation: 25 focused tests, 1,899 full safe backend tests, 306 frontend tests,
Python compile and production build passed. Synthetic browser rendering at 1280 and
390 pixels passed without overflow or browser errors; no real generation for QA.
No new paid runs, no investor approvals and no email sends. ABT refreshed Lab 6dd918e7
completed. UNH a3754530 still reports running but has no progress since Oct27 01:32 UTC;
likely interrupted, not restarted. Other old stale Lab rows preserved. Audio and
Research Pipeline had no active jobs before release. Release markers T393 synchronized;
exact deployment verification follows. Next: user generates Q&A for selected source,
then assess compression/fidelity against their examples; do not overwrite full notes.

## October 26 — T392 Summary Lab investor-note editorial contract

New experiments use source-reviewed-lab-v6 and investor-notes-v1. Drafting and
revision use a dedicated shareable-note contract: selective exact quotations,
natural investor prose, economic implications, restrained punctuation and attribution.
Source-process commentary, proposed repairs, uncertain dates/units and publication
restrictions belong in the separate private review appendix. Unresolved specifics
must be omitted from shared notes rather than promoted to fact by removing caveats.
Original source checks remain; review now checks editorial problems as well as facts.
Deterministic diagnostics flag residual quotation/process/attribution/dash problems
without rewriting facts or implying semantic validation. Appendix is excluded from
existing copy/email/export paths. No extra model calls added.

Existing v5 jobs retain their original prompts on resume; saved UNH/ABT outputs
are unchanged. No paid generation was launched for QA. Real output quality still
requires a new authorized run and investor review; synthetic checks are not proof.
UNH Lab 98b13d23 completed; ABT 936e3bab remains interrupted with checkpoints.
Audio and Pipeline had no active jobs before release. Two unrelated running Lab
rows (3a1337dd, 86a98b12) were unchanged since Oct23/Sep21 with recovery disabled;
these appear stale. Their states were not changed or restarted.

Release prepared locally with synchronized T392 markers and rebuilt artifacts.
Frontend: 306 tests passed. Full backend validation and exact deployment evidence
are recorded in the follow-up release checkpoint. Next: assess a genuinely generated
note against source fidelity and these editorial standards; preserve originals.
Separate post-audio Summary Lab failure notifications remain an outstanding gap.

## October 26 — live Mac audio issue notifications

Added audio_issue_notifications.py: durable local Telegram outbox, separate from
cloud alert reservation, acknowledged sends, five-minute retry lease and confirmed-
delivery deduplication. Plain text prevents Markdown failures on filenames.
Folder intake queues issue notices for failed/interrupted/missing jobs, uncertain
uploads, exhausted polling, unreadable originals after five attempts, and failed
Processed moves. Existing in-app alerts remain. Old already-alerted attention rows
are not backfilled on upgrade; pending outbox delivery resumes after agent restart.
Telegram cannot guarantee exactly-once delivery after an ambiguous network outcome.

User-authorized audio retries: UNH 072ba438 and AlphaSummit 29d2b8c8 were linked
to their existing local intake rows after byte-hash checks; prior receipts archived
privately in ~/.charlie-workspaces/audio-restart-20261026. No duplicate uploads.
AlphaSummit completed with summary e414c961-a12b-43f5-93d3-be05aa5208a7; UNH
still generating sections at validation. Joanna/ABT completed work not repeated.

Validation: 23 focused and 1,889 full safe backend tests passed; 306 frontend
tests and unchanged frontend build passed. Agent compiled, restarted via launchctl,
and a clearly labeled Telegram test was acknowledged. Local-agent change is active.
Source commit held locally: do NOT push/deploy Render while UNH audio generation
is active. No backend/frontend behavior changed and release markers remain T391.
Next release: after all active paid jobs safely finish, follow synchronized markers,
build, push/deploy and exact revision verification. Preserve unrelated dirty files.


## T391 — Anthropic financial-services methodology integration

Downloaded the complete public repository to ~/Projects/charlie-vendor/financial-services-20261020.
Pinned revision 574ed3624aebd0418c7e96cd101262f30210ab26; selected upstream
instructions, Apache-2.0 license and hashes are vendored. New synthesis-v3 Stock
Analysis and package rewrites use Charlie-adapted estimate reconciliation, thesis
tracking, financial-driver, expectations and cross-document checks. Stock Analysis's
existing evidence-review call now also examines superseded estimates and unsupported
valuation inference. No extra calls, external connectors, orchestrator or approvals.
v1/v2 prompt text remains byte-identical. Existing ABT content remains unchanged.
See financial-services-integration.md for scope and limits. This is method integration,
not demonstrated analytical acceptance, a financial model or an independent verifier.
Next: evaluate with an explicitly authorized real revision; do not claim that prompt
instructions alone close ABT's observed estimate-reconciliation/quality failures.
Validation: 1,885 safe backend tests, 306 frontend tests, focused real-dispatch
synthetic checks, compile and production build pass. No active audio or processing
pipeline jobs observed before release. Exact deployment verification follows.


## T389 — Evidence fidelity and investment-judgment repair

October 19: traced ABT quality loss to clipped source text and a fragmented drafting
contract. New synthesis-v2 research keeps complete returned extraction within a
480,000-byte pack bound or stops before paid work. New v2 rewrites re-extract the
same verified originals, bind that evidence to the quote/start fingerprint and
freeze it separately; old reports and pending requests retain their representations.
Whole-package revision supports 120 fields and short deterministic model-facing IDs.
New analytical requirements address earnings/cash bridges, supported expectations,
scenario rationale and the invalid base-upside/bear-downside expected-return inference.

See research-quality-benchmark.md for the observed ABT failures, pipeline comparison,
acceptance rubric and remaining proof. User rejected October 17 output quality;
manual delivery and synthetic checks do not certify any acceptance priority.
Next: verify deployment and prepare a real ABT revision with restored text; assess
actual evidence and output before claiming quality improvement. No investor approval.


Updated: October 14, 2026

## T388 — Context-aware revisions and unsaved package preview

Package section rewrites now freeze the rest of the package as read-only context.
Context participates in the cost estimate, authorization fingerprint and server
replay identity. Only requested field IDs can be returned. The client blocks stale
quotes/Keep if either requested wording or related context changed; legacy stored
requests without context retain their original recovery behavior.

The editor now has a consolidated unsaved wording preview of thesis/summary and
one-pager, changed-section markers, saved-wording comparison and attached brief
evidence. It makes no API/model calls and explicitly does not establish acceptance,
evidence revalidation or final print layout. Existing separate save/decision steps
and original preservation remain.

Rewrite cost review exposes source-by-source omitted text, returned extraction and
unknown coverage, including textExtraction limitations even without a freeform
coverage warning. Returned extraction is not full PDF/chart/visual review.

Validation: focused context/fingerprint/return-scope tests, frontend model tests,
synthetic 390/1280 preview and interrupted-rewrite recovery checks. All 1875 safe backend tests and 306 frontend tests pass; build and
390/1280 preview/recovery/stale-context browser checks pass. Exact deployment
verification follows. No paid research, source
reprocessing, ABT text changes or investor decisions. Priorities advanced: output
quality, coherent review workspace and interrupted-work recovery. Live generation
quality, source-complete analysis, permitted historical valuation, investor acceptance
and genuine unattended collection-to-approved-output proof remain open.

## T387 — Connected investment writing and whole-package revision

New Stock Analysis requests freeze `writingPolicy=synthesis-v1`. Existing requests
retain their prior stage order and drafting contract. New requests run the existing
supporting-section stages before summary/business/industry, passing prior report
sections and unresolved review flags as untrusted working context. Stage IDs,
receipts, authorization, six drafting calls and six review opportunities remain.
Developed multi-source interpretations replace the 180-character/one-passage
writing constraint; exact passage matching and independent field review remain.

Package Revise with AI now defaults to the whole thesis/stock summary plus one-pager.
The one call is instructed to develop the thesis and derive the brief consistently;
all alternatives are compared before deliberate Keep and a separate version save.
Existing per-tab rewrite recovery keys are retained. A versioned writing policy is
frozen in new rewrite specs and cost fingerprints; legacy pending specs retain their
old prompt. One-pager editable paragraphs may use 1600 characters rather than 300,
with no renderer truncation; the prompt targets 500–650 words across the brief.
Saved excerpt omissions are shown before paid rewrite authorization.

Validation: focused offline generation/restart/edition tests, 304 frontend tests,
production build, and synthetic 390/1280 editing/recovery/rewrite checks passed.
The full safe backend suite passes (1872 tests). Deployment verification follows.
No paid generation, ABT content changes, investor acceptance or source reprocessing.
This is an implementation improvement, not proof of investment-output quality.
Remaining: compare a genuinely authorized ABT whole-package alternative against the
source documents and investor standard. Frozen excerpt gaps and PDF extraction
limitations are not repaired by a rewrite; source-complete processing remains distinct.

## T386 — Direct authenticated research reads on deployed Charlie

Research and thesis-import GETs on the exact deployed frontend origin now use
Charlie's existing Render backend directly, with the existing authentication header
and backend CORS allowlist. Writes, local development, other origins and unrelated
reads retain their transport. This avoids the additional frontend proxy hop for
saved packages and large editor/preview responses; it does not bypass authorization
or add paid retries. The preceding live checks still saw proxy/body stalls after
company/package navigation succeeded. 303 frontend tests and build pass, including
origin/method boundaries. Next: verify the exact release and live ABT editor.

## T385 — Do not block startup on optional external assets

Google font CSS is nonblocking; the sanitizer CDN script is asynchronous (existing
renderers fail closed to escaped text until it is available). Removed the duplicate
blocking PDF module tag; the existing bounded dynamic import remains. The shell
shows Loading Charlie rather than an empty page while the application downloads.
The browser fixture deliberately leaves all external requests pending and proves
the application entrypoint still executes. 302 frontend tests and build pass.
T384 exact JS/service-worker bytes and Render 22afc14841c039039db8843cdb1e80daba3b84d1
were verified; Cloudflare 7625535a-5ed3-40ff-b5cf-de6acceb1f96. Slow asset transfers
and blank browser startup were observed separately from the corrected request queue.
Next: verify T385 and actual ABT ordinary navigation/package/editor without paid calls.

T385 release verified: Render be58864713ba95bd81a4b3f7635e540acdded4a0 and
Cloudflare 706a001e-6708-4b43-afeb-2224f65a6df9, exact JS/service-worker bytes.
The live ordinary ABT page displayed its saved package; following Open package
loaded Ready for your review with all three deliverable tabs. The earlier T383
live check also rendered the full pending one-pager. Some browser API/body and
asset transfers still stalled or reset while direct backend reads returned quickly;
do not claim all intermittent connectivity is resolved. No paid generation or
investor decisions occurred. Next: finish latest-release live preview/editor checks
and investigate persistent transfer failures if they recur outside deployment.

## T384 — Retain completed package without background polling errors

Focused terminal assignments stop polling after their confirmed saved read. This
prevents later background timeouts from obscuring a successfully opened package.
A failed assignment read has a visible retry; interrupted editor JSON bodies now
produce a recoverable message instead of an undefined-field exception. 302 frontend
tests, build, and 390/1280 browser fixtures pass, including a synthetic timer tick
that makes no additional assignment request after terminal completion. Backend
unchanged. T383 was verified on Render 69413e8c19cebaf389e3b85aab1e99fdb6a07040
and Cloudflare cf4d8785-3f32-4812-8921-ffc06fa56773 with exact asset bytes.
The real ABT package and one-pager opened in the existing browser; slow asset/body
transfers also occurred. Next: verify T384 and finish live editor/navigation checks.

## T383 — Prevent background reads starving Stock Analysis

Research-page GETs now have a separate bounded two-request lane from the four
background slots. Their timeout no longer expires waiting behind an unrelated
startup burst. Hidden evidence/review workspaces no longer mount and load data;
focused package views skip stock inventory, collection-control and creation-default
reads. Company-load errors expose a plain explanation and a visible retry button.
No write retry, generation or approval behavior changed.

Validation: 302 frontend tests and production build pass. Synthetic browser checks
at 390/1280 deliberately stall eight background reads and verify that normal company
entry and focused package review still open; hidden/background requests are absent.
The live ABT investment-case read returned 200 in 0.92 seconds before the fix,
consistent with frontend queue starvation. Backend unchanged. Next: verify T383
exact hosted assets/revision and open the actual ABT package in the browser.

## T382 — Revise package wording with AI before saving

The package editor now offers section or whole-document rewrites with investor
instructions. It prepares a model/source/preference-bound cost estimate, then
requires explicit generation authorization. One bounded call reuses the existing
stock-analysis worker, frozen source excerpts, original-byte checks and durable
response receipts. The alternative is compared with original wording; Keep only
changes the local editable draft. Package save and investor decisions remain separate.
Summary/thesis share fields; the one-pager remains separately reviewed. Existing
references are retained, not independently revalidated by the rewrite. No new
collection or freshness claim. Explicit writing preferences guide the new call.

Exact request IDs survive interrupted submission in tab storage. Recovery reads
saved jobs; repeating the identical submission cannot enqueue a second job.
Ambiguous/failed rewrites have no paid resume action. Returned invalid output is
retained, and original drafts are unchanged. Editorial runs cannot become the
implicit prior full stock report. Current scope is delivered recovery-package
editors; other legacy document screens do not gain this action.

Validation: 1866 backend tests passed before one additional route authorization/
replay test; all five focused rewrite tests and 14 company-research tests pass.
301 frontend tests pass. Production build and Python compile pass. Synthetic
390/1280 browser checks prove explicit cost authorization, interrupted submission
recovery by GET, before/after comparison and deliberate Keep. Existing package
editor synthetic checks also pass. No paid QA, live generation or investor decision.
Next: verify T382 exact deployment and the ABT editor/estimate without generating;
then investor-directed generation and review remain live acceptance evidence.

T382 deployment verified: Render `23639b046acf69ed24e871d416f476f6897dd9e9`,
Cloudflare `3dac7524-9bc0-4791-b5fe-8adcc7f6efc8`; hosted T382 version,
JavaScript and service-worker bytes match. Live ABT read-only estimate preparation
returns one call and eight sources; saved assignment read through the frontend
proxy returns 200. No generation was authorized. The existing in-app browser tab
still times out loading the package despite successful direct/proxied API checks;
live browser control verification remains incomplete. Synthetic editor/rewrite
interaction checks passed. Next: resolve that browser loading issue and observe
an investor-authorized alternative; do not claim live generation acceptance.

## T381 — Edit delivered research and retain explicit writing preferences

Delivered recovery packages now expose an in-place editor for the shared stock
summary/thesis sections and the one-pager's saved claims. Edits retain references
and item identities, remain pending, and save through existing thesis import,
correction, edition and package-revision APIs. Exact submission bodies/receipts
are retained in browser-tab storage for interrupted saves. Unfinished edits are
recoverable with an unsaved indicator and explicit discard; original documents
and prior package versions are unchanged. One-pager decisions are available beside
the editor with investor authentication and acknowledgment; thesis approval remains
in the existing comparison screen. No unified or automatic approval.

Explicit writing rules can be saved/removed in the editor. They are included in
future thesis preparation instructions and frozen into newly created stock-analysis
inputs, then supplied as style-only guidance. They are not model training, automatic
inferences from company judgments, retroactive changes, or universal coverage of
all legacy generators. Existing jobs remain frozen. Users must review one-pager
wording separately from the shared summary/thesis; no silent model rewrite occurs.
Accepted thesis/edition summaries remain readable with accurate decision labels.

Validation: 1862 backend and 301 frontend tests pass; focused storage/conflict and
accepted-summary checks pass, Python compiles, frontend builds. Synthetic browser
checks at 390/1280 cover edits, recovery, rule save/removal, interrupted exact-retry
without duplicate corrections, and no approval on save. No paid QA or live approval.
Next: verify T381 deployment and read-only ABT editor, then investor usability review.

## T380 — Refresh a delivered review package without losing prior drafts

An explicit previousRequestId now permits revision of a delivered recovery package.
The assignment lock fences competing refreshes; replay of any saved request returns
its original receipt without reverting the current package. Every revision rechecks
the pending thesis, live baseline, exact original pack and pending edition. Prior
packages remain in reviewPackageHistory; original outputs and approval state remain
unchanged. The brief keeps source filenames in its expandable evidence register,
and summaries disclose proposed monitoring thresholds once.

Validation: 1860 backend tests, 298 frontend tests, focused revision/concurrency
checks, Python compilation and frontend build pass. ABT's revised pending edition
was rendered at 390/1280 pixels without horizontal overflow. No paid research or
investor acceptance. Next: verify T380 deployment, then link the refreshed ABT
thesis and edition and read back all three review items. Private content stays
outside the repository.

T380 verified on Render `cb90f41472d02283695835b5777ac9fad1ef8543` and
Cloudflare `d0efc7e8-ace2-4363-8c92-759faa6d1b0e`; hosted version and exact
frontend/service-worker bytes match. ABT's existing assignment now links pending
thesis `ad7e3586-bf4e-4877-ae04-6800994444b8` and pending one-pager
`947dc199-e8be-4ef9-bb5f-54d8810ca508`. All three live review endpoints were
read back: matching refreshed IDs, current pending thesis, revised narrative,
no named brokers or drafting prefixes outside evidence metadata. Earlier package
and original artifacts are preserved. This is an editorial refresh of existing
evidence, not new research, current-price refresh or investor acceptance.
Next: investor review of the connected ABT package; do not claim the eight
acceptance priorities or a new automated end-to-end journey are complete.

## T379 — Make saved research packages visible on the normal company route

Stock Analysis now opens the existing read-only assignment archive above the
research controls, headed COMPANY saved research packages. Each row links directly
to its exact package with Open package; older pages remain accessible. Package
review has an explicit All saved packages for COMPANY return action. The company
picker now says Open company research in this workspace. Collection-only and
unfinished requests are described separately from available research outputs.
No new inventory service, worker or generation action was introduced.

Validation: all 298 frontend tests and production build pass. New synthetic browser
checks at 390/1280 verify initially visible packages, exact package links, older
pagination, company isolation and failed-read recovery using GET fixtures only.
Backend code is unchanged; no paid QA or investor approval performed. This addresses
the user's demonstrated navigation failure, not analytical/investor acceptance.
Next: verify hosted T379 and the ordinary ABT company entry; finish review of the
existing recovered ABT package. CVS collection and the newer explicitly approved
processing journey remain open. The recurring improvement automation stays deleted.

T379 production verified: Render `164909767a7fd3dcc14ace91e6047e97afb2324e`,
Cloudflare `47273c76-b0a2-4ae7-825b-a52b055611a7`. Hosted HTML and JS/service-worker
bytes match. The production read-only ABT history first page includes the actual
recovered package. Normal company entry visibly shows the expanded saved-package
section; an initial read during deployment failed visibly and exposes retry.

## T378 — Preserve saved assignment outcomes after coordinator interruption

The coordinator's outer error handler could demote a completed or failed assignment
to attention when connection/ownership cleanup failed after a successful save. It
could also replace a specific attention reason and rewrite an old result snapshot.
Interruption recording now reacquires existing worker ownership and atomically marks
only queued/running assignments as attention, without rewriting saved results. If
recording itself fails, the tick can still inspect its remaining selected jobs.
Logs retain exception class only, not potentially private exception details.

Validation: 3 focused disposable-database regressions, all 1858 safe backend and
298 frontend tests, Python compilation and production build pass. Tests reproduce
post-save state corruption, preserve terminal/attention outcomes, respect another
worker's ownership, retain saved progress and continue after unavailable interruption
bookkeeping without leaking exception contents. This is synthetic recovery proof.
No live job was resumed, processing approved or paid call retried.

Next: verify hosted T378. This does not establish the root cause of the live CVS
OperationalError or resume its collection-only request. Reconcile that interruption
and continue through the existing Operations collector, exact-byte source receipts,
selected processing proposal, explicit authorization and saved drafts. Shared
approval expansion and all eight acceptance certifications remain open.

T378 production verified: Render `77f62f5e27fdb03127764a473ab184f943f80b83`,
Cloudflare `19f9c309-abd4-4c85-904e-6d2768cc3d06`. Hosted JS/service-worker
bytes and HTML match. Exact assignment authentication/identity and preparation/
readiness guards pass. These are read-only deployment checks; interruption handling
is validated with synthetic tests, not a deliberately induced production failure.
CVS remains attention, collection queued, zero verified originals; saved Mac report
is 2026-10-16T09:55:40.191385+00:00. No resume, new collector, proposal approval or
paid generation was invoked. Next: reconcile the existing CVS coordinator/Operations
interruption and continue the authorized collection into a selected processing
proposal. Real processing requires request-specific approval; live journey and
investor acceptance remain open.

## T377 — Retain unfinished assignment intent across company navigation

The direct assignment form previously kept purpose, dates, output choices and focus
only in component state. Opening another company or leaving/reopening the Lab could
silently lose those unfinished choices. Browser-tab recovery now retains the form,
scoped to API/company, entry mode, frozen Lab selection revision/digest or one-pager
origin version. A changed source context cannot inherit another version's draft.
Recovered intent takes precedence over newly loaded defaults and is explicitly
labelled unsubmitted; source validation and authorization still occur at submission.

Only form fields are stored. No request identity, retry acknowledgment, processing
approval or worker action is restored. The existing exact-submission recovery stays
separate. Successful submission/reconciliation clears the form copy only if its
current choices match that submitted intent, preserving other unfinished forms.
Malformed or mismatched recovery is retained with an explicit reset action; silent
storage write/removal failure is detected. While storage is unavailable, current
choices remain on screen and closing/reloading warns. This is browser-tab recovery,
not server autosave or cross-device storage. Original Research Pipeline is unchanged.

Validation: 3 focused form-storage tests, all 1852 safe backend and 298 frontend
tests, Python compilation and production build pass. Synthetic 390/1280 browser
checks cover company navigation, unmount/reload, source-version isolation, retained
purpose/window/collection limit/instructions, corrupt and silent-write recovery,
reconciliation of another source-version request and matching submission cleanup.
These use intercepted GETs plus one explicit fixture submission per viewport; no
live assignment was created. Existing retry-acknowledgment and full-app processing-
proposal browser checks also pass. Synthetic evidence is not investor acceptance.

Next: verify hosted T377. Continue the real Operations collection into exact-byte
receipts, selected processing proposal, request-specific approval and saved drafts.
Broader shared-dashboard work and all eight acceptance certifications remain open.

T377 production verified: Render `dc95405f0a5d8b9d7c465d9ad2fadc191a2c71fc`,
Cloudflare `9361c173-0695-41be-b82a-56cf240d7bc1`. Hosted JS/service-worker
bytes and HTML match; exact assignment/authentication/readiness scope guards pass.
Form recovery and submission cleanup have synthetic browser proof; production
verification used only deployment checks and existing saved-state reads.
Focused read-only CVS assignment: attention collection: queued verified sources: 0
Saved stage: Waiting for browser collection worker reported issue present: True Mac report: 2026-10-16T09:55:40.191385+00:00
A separate exact read reports Coordinator interrupted / OperationalError. Saved
stages remain; no resume was requested. Reconcile coordinator/service health before
continuing this existing collection-only assignment through Operations.
Next: the existing Operations worker supplies completed verified originals, followed
by source selection, an explicitly authorized processing proposal and saved-output
review. No new collector, live assignment, processing approval or paid retry was
started. The connected journey and investor acceptance remain open.

## T376 — Bind paid-retry acknowledgment to one saved assignment state

A synthetic reproduction found that the assignment list shared one acknowledgment
checkbox across every job and retained it after a resume attempt. Checking one job
therefore also authorized the retry checkbox on another job. Each assignment now
owns its acknowledgment, bound to an opaque receipt for its saved state. It clears
after an attempt, a changed receipt or unavailable status. Resume is unavailable
without a current receipt or after a failed status read; retained outputs stay visible.

The existing coordinator exposes a receipt derived from assignment identity, status
and the full-precision saved update timestamp. Under its existing execution lock,
resume checks a supplied receipt before any child inspection/action or worker wake.
An explicit paid-retry acknowledgment now requires that receipt, so old clients must
refresh before acknowledging an uncertain retry. Ordinary legacy resume without an
acknowledgment keeps existing child safety checks. Stop and frozen original plans
are unchanged. This adds no orchestrator, automatic retry or processing approval.

Validation: 2 focused disposable-database tests, all 1852 safe backend and 295
frontend tests, Python compilation and production build pass. Tracked synthetic
browser checks at 390/1280 reproduce the original shared-checkbox failure and verify
job isolation, exact request receipt, clearing after a failed attempt/changed state,
failed-read recovery and absent-receipt blocking. Backend tests verify missing/stale
receipt rejection before child work, sub-second and identity distinction, accepted
current receipts and rejection of a replay after state advancement. All retry calls
were fixtures; no genuine uncertain paid call was retried.

Next: verify hosted T376 and continue the genuine collection → selected proposal →
explicit processing authorization → saved drafts journey when Operations supplies
verified receipts. Shared-dashboard expansion and eight-priority acceptance remain
open. This increment advances recovery authorization, not live collection proof.

T376 production verified: Render `2e9884a8c991d865c6723311b4ec96b97afc210c`,
Cloudflare `562c404f-9bab-456c-b4d4-26d6f12c07c7`. Hosted JS/service-worker
bytes and HTML match; exact assignment/authentication/readiness scope guards pass.
The live assignment read includes its saved-state retry receipt. Retry behavior is
proved by synthetic tests only; no production resume or approval was invoked.
Focused read-only CVS assignment: running collection: queued verified sources: 0
Saved stage: Waiting for browser collection worker reported issue present: True Mac report: 2026-10-16T09:37:49.163919+00:00
Next: existing Operations completes collection, then verify actual originals and
review a selected processing proposal before request-specific authorization. The
connected journey and investor acceptance remain open. No uncertain paid call was
replayed, no new collector started, and no shared dashboard expansion was made.

## T375 — Keep assignment-to-Operations navigation scoped to the requested company

CollectionCloud retained its initial company filter when the existing mounted view
received a new company/request route. Following another assignment's exact Operations
link could therefore hide that request under the previous company's filter. Route
changes now update the filter without remounting the editor, clearing unfinished
policy settings or losing pending-command recovery. Clearing focus and manually
filtering remain independent; opening a same-company exact link resets the filter.

Collection retry/cancel buttons also previously stayed enabled after status refresh
failed or the Mac snapshot became stale. Retained requests remain visible with an
unverified-state notice, but those request actions wait for a successful fresh read.
This does not change the existing ability to queue policy commands for an offline
Mac, create a new worker or send commands while navigating.

Validation: all 1850 safe backend and 295 frontend tests, Python compilation and
production build pass. New tracked synthetic component-browser checks at 390/1280
cover CVS→ABT→CVS routing, same-company links after manual filters, preserved policy
edits, failed/stale reads and restored controls, with only fixture GETs. Existing
command recovery browser checks pass for lost responses, reload, 503 retention,
exact recovery outside the recent list and corrupt local storage. These checks do
not certify live collection or research delivery; no real command was sent.

Next: verify hosted T375. The genuine completed collection, frozen source selection,
request-specific processing authorization and saved-output/investor-review chain
remains open. Use the existing Operations worker and preserve its pending export;
no duplicate collector or shared-dashboard expansion was introduced.

T375 production verified: Render `b780dd9fc1997e83912d315a724b5947eadf5ed6`,
Cloudflare `ebef0e6a-0aa4-4b2f-a1c9-3a83d27c9ec9`. Hosted JS/service-worker
bytes and HTML match; exact assignment/authentication/readiness scope guards pass.
Focused read-only CVS assignment: running collection: queued verified sources: 0
Saved stage: Waiting for browser collection worker reported issue present: True Mac report: 2026-10-16T09:18:39.795496+00:00
Company/request navigation and stale-action controls have synthetic browser proof;
production verification performed only reads and deployment checks. No collection
command, worker wake, paid processing or investor acceptance was invoked.
Next: follow genuine Operations completion into verified source receipts and a
selected proposal, then request-specific processing authorization and saved-output
review. The operational collection dependency and eight-priority acceptance remain
open; deployed navigation/recovery does not close that evidence gap.

## T374 — Show real collection blockers in the originating assignment

A read-only CVS inspection found a genuine visibility defect: the Mac reported
queued/unstarted because a prior company's original export occupied the browser,
but the coordinator labelled every unfinished collection Collecting and verifying
originals and the assignment view omitted collection.issue/sourceProgress entirely.
No Operations worker or pending export was changed by this engineering task.

Queued snapshots now retain Waiting for browser collection worker; collecting and
running snapshots keep the active collection label; unknown states do not imply
progress. The originating assignment displays the reported state/issue, report time
and stale/unavailable-time warning, reported search tasks/handoff counts, separately
recorded verified originals and an exact company/request Operations link. Staged,
iCloud handed-off and duplicate-copy counts explicitly do not certify cloud imports,
coverage, completed research or evidence incorporated in the accepted thesis.
Frozen Lab selections/processing proposals do not acquire a browser-collection panel.
Mac/agent/Codex/browser/authentication dependencies remain visible; no new worker,
retry, paid processing, backfill synthesis or approval action was added.

Validation: 2 focused disposable-DB tests, 3 focused frontend tests, all 1850 safe
backend and 295 frontend tests, Python compilation and production build pass.
Synthetic full-app 390/1280 checks show the queued blocker, stale report, separate
handoff/verified counts and exact Operations destination without additional writes;
existing source/proposal/recovery checks pass. Phone screenshot inspected for layout.
This fixes actual status visibility but does not prove collection or research delivery.

Next: verify hosted T374 and read the current CVS snapshot. Existing Operations
must finish its pending original export before this request can collect. Genuine
completed receipts → selected proposal → explicit processing authorization → saved
drafts → investor review remains open, as do the eight acceptance certifications.

T374 production verified: Render `6690af2b70d62962743f6bf7574469ec3ccc27f9`,
Cloudflare `86bf86f8-aa21-4c0c-8862-3cd6b5c1fd8e`. Hosted JS/service-worker
bytes and HTML match; exact assignment/authentication/readiness scope guards pass.
One transient read-only 502 recovered. CVS remains running / collection queued /
zero verified originals, with a reported collection issue. Its stored step at the
verification read predates deployment and still says Collecting and verifying
originals; the new waiting label applies on the coordinator's next natural update.
No worker was forced awake to rewrite it. The UI panel derives queued directly from
the reported collection state, including existing saved records. Positive UI behavior
is synthetic; hosted source/state reads and deployment identity are live evidence.
The earlier active/collecting report did not establish a verified search or download.
Next: Operations completes the blocking original export, then actual CVS receipts
can be reviewed. No live processing or investor decision was made; the connected
collection-to-approved-output milestone and acceptance ledger remain open.

## T373 — Verify proposal recovery before submission and after receipt

Processing-proposal submission previously trusted sessionStorage writes/removals
without reading them back. A silently dropped recovery write followed by a lost
response could forget the submitted identity; a silently failed cleanup could
present an editable form while retaining an unresolved recovery record.

Submission now validates and reads back its exact payload before any network write,
refuses to overwrite another unresolved payload, and checks the expected identity
before clearing recovery. Cleanup is read back too. Failed cleanup retains the
pending request and frozen form; refreshing can reconcile the saved server proposal
without resubmitting. Restore storage and refresh to clear the verified receipt.
The same helper protects successful responses, rejection cleanup and reload recovery.
No processing authorization, collection worker or original source behavior changes.

Validation: 10 focused frontend tests, all 292 frontend and 1848 safe backend tests,
and production build pass. Synthetic full-app checks at 390/1280 inject silent
request-storage failure (zero submissions), silent receipt-cleanup failure (one
saved proposal, frozen editing), recovery after storage is restored, lost-response
reconciliation, separate-purpose drafts and explicit mock approval. No production
proposal, processing approval, model work or investor acceptance was performed.

Next: verify hosted T373 and record the actual collection state. Genuine collection
receipts, request-specific processing authorization, saved outputs and investor
review remain the critical-path proof; all eight acceptance certifications remain
open. Continue demonstrated delivery/recovery repairs while Operations collects.

T373 production verified: Render `9fb9ffb1f75052fc7df88595634c401f363205a8`,
Cloudflare `1fbf63e6-c2c4-4246-b4d6-d46d7a598560`. Hosted JS/service-worker
bytes and HTML match; exact assignment/authentication/readiness scope guards pass.
Silent-storage and cleanup interactions are synthetic browser evidence, not a
production submission. Read-only CVS now reports running / collection collecting
(previously queued), still zero verified sources. This is progress in the existing
Operations worker, not completed collection or ready processing. Preparation remains
correctly blocked. No worker wake, approval, research or investor decision invoked.
Next: inspect completed receipts when available, then selected proposal readiness,
request-specific authorization and saved drafts; preserve the separate acceptance
step. Shared approval expansion and all eight certifications remain open.

## T372 — Revise a blocked proposal without rebuilding its intent

Saved proposal cards now offer Revise as a new proposal. This copies editable
choices only: explicitly classified collected/supplemental selections, the same
research purpose, event identity, outputs, instructions, full-note/PDF choices,
meeting settings, horizon and public-financial-data choice. It copies no request
identity, approval, hashes, baseline, provider plan or frozen model instructions.
Unknown settings or unmappable source roles stop the copy instead of guessing.

The other purpose's unfinished draft is retained. Replacing an unfinished draft
for the same purpose requires confirmation. An unresolved submission or unavailable
saved-proposal read blocks copying. The new draft is verified in browser recovery
before it is displayed; copying itself makes no server write. Saving uses a new
request identity and rechecks evidence/baselines/current full-note configuration;
processing still needs the separate readiness check and investor approval. The
original proposal, sources, jobs and authorization remain unchanged.

The form now exposes horizon and optional public financial data so these existing
server choices are not silently dropped during revision. Older local drafts migrate
to their previous defaults, and unresolved submitted requests retain exact payloads.
Blank unfinished horizons can be retained locally but cannot be submitted.

Validation: all 1848 backend and 291 frontend tests, 9 focused frontend tests and
production build pass. Synthetic full-app checks at 390/1280 cover source roles,
local copy without writes, other-purpose preservation, cancel/confirm replacement,
new pending identity versus original dispatched identity, and lost-save recovery.
Phone rendering inspected; no horizontal overflow. Tests use intercepted synthetic
API responses; no production proposal, approval, research or acceptance was created.

Next: verify hosted T372. The real collection → selected proposal → explicit
processing approval → saved research milestone remains open. When genuine receipts
arrive, inspect readiness and use a new proposal for changed intent/baselines rather
than altering the frozen request. Operations owns collection; shared dashboard
expansion and all eight acceptance certifications remain deferred.

T372 production verified: Render `b8a6f9e90d2d5073a520c14924a700c9e21d42a1`,
Cloudflare `b758e031-b992-4c4d-8123-96afccade5e6`. Hosted JS/service-worker
bytes and HTML match. Read-only assignment identity/authentication and readiness
scope guards pass. One transient 502 recovered on a read-only retry. Proposal
revision interactions remain synthetically verified; no live proposal or paid
processing was submitted for QA. CVS remains running / collection queued / zero
verified sources. Collection-to-processing preparation correctly remains blocked.
Next: inspect genuine collection receipts when available, then a selected proposal
and request-specific processing authorization through saved outputs and review.
Continue independent demonstrated workflow repairs; shared-dashboard expansion
and investor acceptance remain open. Originals and unrelated local edits preserved.

## T371 — Inspect saved processing blockers before approval

Pending proposal cards previously revealed changed source/baseline blockers only
when the investor attempted processing approval. An explicit, company/collection-
scoped readiness read now reuses the exact dispatch checks for accepted-thesis
identity, stored original identities/bytes/permissions and frozen full-note source
representations. It also checks the current case revision, model-key presence,
unfinished assignments and required full-note integration. It reads no mutable
note defaults, wakes no worker and creates no reservation, proposal or paid call.

The proposal card requires a matching successful check before enabling its separate
processing approval button. Failed/mismatched reads retain a warning and disable
approval. Refreshing saved proposals clears the old check. Approval still performs
its atomic validations and may discover a later change; a successful inspection is
not a provider-availability guarantee or investor acceptance. Cancelled/dispatched
proposals report their decided state without re-reading original bodies. There is
no polling of potentially large source packs and no shared dashboard expansion.

Validation: 1846 backend tests and 288 frontend tests pass, plus all 7 focused
readiness tests after adding explicit case-revision/full-note checks; the shared
proposal regression suite, compilation and production build pass. Disposable-DB
checks preserve proposal/parent state, retain changed-evidence blockers, avoid model
calls/default refresh, scope reads and sanitize unexpected failures. Synthetic
390/1280 browser checks cover blocked/matched/mismatched/failed reads and separate
mock approval. The full-app source selection, lost-save reconciliation and approval
journey passes at both widths. Phone rendering inspected. Positive readiness and
approval evidence remains synthetic; no production processing was authorized.

Next: verify T371 hosting and read-only guards. Genuine completed collection receipts,
selected proposal, investor processing authorization and saved draft outputs remain
the critical milestone. Operations owns browser collection; all eight acceptance
certifications and the deferred shared approval dashboard remain open.

T371 production verified: Render `56c2c6f0f76582d537c66d1441d30373e3d36ccc`,
Cloudflare `d2c35cf8-71d6-4dff-90bd-55f414aed557`. Hosted JS/service-worker
bytes and HTML match. New readiness missing-proposal, invalid-identity/filter and
authentication guards pass. Positive saved-proposal readiness remains synthetic
because no production proposal was created or approved for QA. Read-only CVS is
still running / collection queued / zero verified sources, with processing
preparation guarded. No collection worker, model call or investor decision invoked.
Next: inspect genuine collection completion and selected proposal readiness when
available; retain explicit processing authorization and subsequent investor review.
Continue independent demonstrated workflow repairs without widening to a shared
approval dashboard before the connected journey is proven.

## T370 — Saved original one-pagers stay reachable during render outages

A visual preview previously depended on reading and re-rendering its saved report,
even when the original HTML remained available. Raw-output review now explicitly
opens the original saved output or returns to the report-based render. The displayed
mode and original-download filename identify the choice; no automatic substitution
occurs. Originals exclude later layout changes, financial supplements and investor
editions. Versioned investor-edition review retains its exact identity/status checks
and has no fallback that could conceal a rejected or unavailable edition.

History preview/export now actually fetch the original visual bytes and label them
accordingly. Report or renderer failure returns a bounded actionable error without
private exception details. Original reads bypass those dependencies and never
mutate saved outputs, dispatch research or accept an investor decision.

Validation: 58 focused backend and 9 focused frontend tests; all 1841 backend
and 286 frontend tests, compilation and production build pass. Disposable-DB tests
cover unavailable/throwing report reads and renderer failure, exact original bytes,
unchanged assignment and no duplicate research. Synthetic Chrome checks at 390/1280
cover explicit original access/download, return to rendering, assignment changes,
rejected-edition isolation and no overflow, page errors or writes. Phone render
inspected. These are delivery checks, not real-source quality or investor acceptance.

Next: verify T370 hosting and read-only existing-output access. Genuine collection
receipts → selected proposal → explicit processing approval → saved drafts remains
the main milestone. Operations owns browser coverage reconciliation. Continue only
demonstrated delivery repairs while that evidence is unavailable; shared approval
expansion, historical-security reference evidence and all eight certifications remain open.

T370 production verified: Render `29ab12c27a817a00c9fc81d0719fac2ea0a4c45b`,
Cloudflare `1771c262-3324-4ef6-9768-1b2e5d5642f7`. Hosted JS/service-worker
bytes and HTML match. Existing ABT original and illustrated-render reads succeed;
repeated original bytes match, the assignment remains unchanged, and authentication
is enforced. The probe was corrected to expect ABT's existing infographic renderer
when a financial snapshot is present, rather than the plain renderer. Outage and
rejected-edition behavior remains synthetic/disposable-DB evidence, not a live outage.
CVS remains running / collection queued / zero verified sources; processing
preparation stays guarded. No new research, source mutation or investor decision.
Next: genuine source receipts and selected processing authorization remain the
critical milestone. Continue demonstrated delivery gaps independently; do not expand
the shared approval dashboard or close acceptance before the connected journey proof.

## T369 — Exact note-job progress is accessible beyond the recent list

Direct full-note links previously opened only the draft reader, while progress and
recovery controls came from the newest 30 jobs. An older interrupted job without
a draft therefore had no usable focused recovery view. Direct links now also open
an exact company-checked progress panel; archive entries can inspect the same panel
without leaving unsaved edits. It exposes frozen batch count/model, recorded batch
outcomes, latest saved revision and separate accepted revision, without source
bodies, prompts, replies, credentials or worker leases.

Inspection is read-only. Dispatch recorded, reply saved, uncertain outcome and no
record are distinct; none claims investor acceptance or establishes billing. Failed
or mismatched reads retain a warning and disable recovery actions. Explicit
reconciliation uses the existing endpoint/worker rules: stopped parents remain
stopped, uncertain calls are never repeated, and safe unfinished batches may resume
under the original authorization. No new execution layer or automatic retry added.

Validation: 12 focused backend and 4 focused frontend tests, all 1839 backend
and 285 frontend tests, Python compilation and build pass. Synthetic browser checks
at 390/1280 pixels cover an old direct link without a draft/recent row, saved versus
uncertain batches, wrong-company/503 guards, exact explicit mocked recovery and
parent-stop controls. No page errors/overflow; phone render inspected. Disposable-DB
reads preserve job rows and call counts and exclude private request/reply data.
No production recovery, processing approval or paid research was performed.

Next: verify T369 hosting and inspection guards. The genuine collection → selected
proposal → explicit processing approval → saved research milestone is still open.
Operations owns browser coverage reconciliation. Continue source-to-output repairs;
shared approval expansion and all eight acceptance certifications remain open.

T369 production verified: Render `438bf860c1633fabb5ccd27fe7475196dd1478f6`,
Cloudflare `78355183-3949-40c4-b74d-d0a8ae266327`. Hosted JS/service-worker
bytes and HTML match. New inspection checks for absent jobs, invalid IDs,
missing/duplicate ticker and authentication pass in production. Positive saved-call
and recovery UI behavior is synthetic evidence; no live job recovery was invoked.
Read-only CVS remains running / collection queued with zero verified sources;
unfinished-parent processing reads remain guarded. No paid call or investor decision.
Next critical milestone remains genuine source receipts, explicit processing approval
and saved outputs. Operations owns collection reconciliation; engineering readiness
must not be described as a completed live journey or investor acceptance.

## T368 — Older full Lab notes remain discoverable

The full-note job list stopped at the newest 30 creations, leaving older notes
accessible only through an already-known identity. Lab now has Find older full
notes: a separate read-only archive with stable created-time/ID pages, saved titles,
current job state, latest saved revision and exact accepted-revision links. Existing
recent-job polling and the original Research Pipeline remain unchanged. Archive
status is explicitly last-read; it does not infer investor acceptance or resume work.

Company-bound cursors reject malformed, duplicate or mismatched filters. Timestamp
ties and concurrent new arrivals do not skip older rows. Failed pages retain loaded
entries. Opening an archive revision uses the existing exact-note reader, pending-
edit lock and unsaved-edit/session-recovery guard. No generation or acceptance is
triggered by browsing. Old interrupted jobs without a draft remain visible as such;
this release does not reconcile uncertain provider outcomes.

Validation: 6 focused backend and 2 focused frontend tests, all 1836 backend and
283 frontend tests, Python compilation and production build pass. Disposable-DB
checks traverse 65 notes with tied timestamps and a later insertion, preserve older
acceptance/newer edits, and verify no new provider journal calls. Synthetic Chrome
checks at 390/1280 pixels cover page failure/retry, exact draft/accepted opening,
unsaved-edit cancel/confirm/recovery and no writes, errors or horizontal overflow.
The phone archive render was inspected. No production notes were changed.

Next: verify hosted T368. Genuine collection receipts → explicitly approved selected
proposal → saved research remains the main live acceptance milestone. Operations
owns collection reconciliation. Continue substantive saved-output reconciliation;
shared approval expansion and all eight acceptance certifications remain open.

T368 production verified: Render `a536e1e4495080f3b5123d400743baf2a68c9342`,
Cloudflare `135f9c49-d1af-4bbb-b1b9-c3d1556d4739`. Hosted JS/service-worker
bytes and HTML match. The authenticated ABT archive read and invalid/duplicate
cursor/authentication guards pass. Positive multi-page and exact revision behavior
is synthetic/disposable-DB evidence; no production note was created or accepted.
Read-only CVS remains running / collection queued with zero verified sources;
unfinished-parent processing reads remain guarded. No coordinator wake or paid
operation was used. The live collection → approved processing → saved draft
milestone and all eight acceptance certifications remain open.

## T367 — Assignment review retains the delivered meeting-question version

Coordinated assignments already retained meetingId and meetingQuestionSetId, but
saved-output review navigated to the current meeting, which can contain later
questions. The assignment review now reads its exact delivered question set with
its context, source references, saved passages, report link and follow-up angle.
A separate explicitly labeled current-workspace link remains available for answers
and follow-through. The history link is also labeled as the current workspace.

The read-only endpoint checks assignment stage, report handoff, exact question-set
and meeting identities, and company. Missing or unlinked receipts/content remain
explicitly unavailable; no latest-version fallback, source reread, coordinator wake,
research call or acceptance occurs. Legacy records without an exact receipt retain
an explicit gap and can still open their current meeting. Original Pipeline and
existing legacy command-meeting version inspection are unchanged.

Validation: 60 focused backend and 8 focused frontend tests; all 1834 backend
and 281 frontend tests, Python compilation and production build pass. Synthetic
Chrome checks at 390/1280 pixels cover long evidence, later-version substitution,
503/retry recovery, separate workspace navigation, no writes/errors/overflow. The
phone render was visually inspected. This validates saved-output fidelity, not real
source quality or investor acceptance. No production meeting was changed.

Next: verify hosted T367. The main acceptance milestone still requires genuine
collection receipts, an explicitly approved selected processing proposal and saved
drafts. Operations owns collection reconciliation. Shared approval expansion stays
deferred; all eight acceptance certifications remain open.

T367 production verified: Render `1fb1b2bdbf4e745a9b51d5384cb3c90e566f9b79`,
Cloudflare `5e72d882-7bbc-4432-9b67-6681ef96af37`. Hosted JS/service-worker
bytes and HTML match. The new read-only meeting endpoint verifies authentication,
invalid/missing assignment and absent exact-receipt guards in production. No live
meeting content or investor decision was changed. Positive exact-version behavior
was tested with disposable PostgreSQL and synthetic browser fixtures, not a newly
generated production meeting. CVS remains running / collection queued with zero
verified sources; unfinished-parent processing preparation remains blocked.
Next: genuine collected originals → investor-approved selected proposal → saved
drafts and review. Continue independent saved-output reconciliation while Operations
resolves collection coverage. No eight-priority acceptance is closed by this release.

## T366 — Saved-response recovery retains full-note research scope

Normal full-note execution passed frozen researchProvenance into draft storage,
but explicit recovery of a completed final response omitted it. Recovered notes
therefore lost the structured distinction between event debrief and longitudinal
thesis review, plus frozen source roles/dates/register references. Recovery now
passes the same plan provenance as normal execution. It makes no provider call
and does not infer scope from generated prose or live thesis state.

A synthetic regression reproduced missing provenance for both purposes. Tests now
verify exact frozen context, exported scope/caveats, source limitations, unapproved
draft status, one provider-journal record and one saved revision after repeated
recovery. Legacy plans without provenance remain unchanged. Existing saved versions
are not retroactively rewritten; any previously missing scope remains a review gap.

Validation: 22 focused recovery/job/service tests, all 1831 backend and 280
frontend tests, Python compilation and build pass. The first export assertion was
adjusted for the existing Markdown escaping of dates; final tests pass. No real
job was recovered, no original or proposal was changed, and no paid research ran.

Next: verify hosted T366, then continue connected delivery and genuine acceptance.
Collection evidence and request-specific processing approval remain open; Operations
owns browser collection reconciliation. All eight acceptance certifications remain
open, independently of this recovery repair.

T366 production verified: Render `5ae6cba15a220fcc5a2b5938402686eeb80755d6`,
Cloudflare `aeb4c73a-d912-449a-b178-f5bf7679ea95`. Hosted JS/service-worker
bytes and HTML match. Read-only CVS remains running / queued with zero verified
sources; invalid-ID/authentication and unfinished-parent processing guards pass.
One transient 502 recovered on a bounded read-only retry.
No live recovery, proposal approval or paid call was used for verification.
Next: genuine collected evidence → explicitly approved selected proposal → saved
drafts. Scope-preserving recovery is shipped; live/investor acceptance stays open.

## T365 — Exact processing-proposal cancellation retries recover their receipt

A successful cancellation followed by a lost response returned 409 on exact retry,
leaving recovery dependent on a separate history refresh. The same proposal revision
and digest now return the saved cancellation receipt with replayed=true. Its timestamp
and frozen contents are not rewritten. Already-dispatched proposals remain 409;
this endpoint never stops an approved assignment or reverses its authorization.

A regression reproduced the old conflict. Synthetic tests cover exact retry,
unchanged saved decision, wrong digest, concurrent cancellations and approval/cancel
races. The winning decision is retained; cancelled proposals cannot dispatch and
approved work cannot be cancelled through this proposal endpoint. All 91 focused,
1830 backend and 280 frontend tests, Python compilation and production build pass.
No production proposal was cancelled/approved and no paid research was run.

Next: verify hosted T365, then continue delivery/recovery engineering on the existing
collection-to-processing path. Genuine collection receipts, request-specific paid
processing approval and investor-reviewed outputs remain required. Operations owns
browser collection reconciliation. No eight-priority acceptance is closed here.

T365 production verified: Render `66e8be5c381f7030e4b279b23a0b4fefea2a96a6`,
Cloudflare `983c8d28-a69d-41e5-8401-c6b3633fee7d`. Hosted JS/service-worker
bytes and HTML match. Focused read-only CVS remains running / queued with zero
verified sources. Invalid-ID/authentication and unfinished-parent processing guards
pass. No production cancellation, approval or paid operation was used to verify it.
Next: genuine receipt → selected proposal → explicit processing approval → saved
drafts. Operations collection evidence and investor acceptance remain open.

## T364 — Full-note creation retains selected original identities

Before a note plan existed, assignment_note checked filenames/hashes but not the
storage IDs frozen by Lab selections. An identical-byte replacement could acquire
a different ID, especially in older selections without sourcePreparation or frozen
source context. The new-note path now verifies every supplied documentId against
stored originals before extraction/enqueue. Partial identity packs fail closed;
hash-only legacy collection receipts retain their contract. Existing frozen note
plans still return their saved status without rebuilding or reselecting sources.

A synthetic regression reproduced the identity substitution and now proves no
plan/job is created. Other tests cover partial manifests, valid selected sources
through synthetic generation and saved draft, and frozen receipt replay after
storage changes. Eleven focused tests, all 1827 backend and 280 frontend tests,
Python compilation and production build pass. No production source, note, approval
or collection was changed; no paid generation ran. Original Pipeline is unchanged.

Next: verify hosted T364, then continue the connected source-to-output journey.
Real collection receipts and request-specific processing authorization remain open;
Operations owns browser coverage reconciliation. Engineering and synthetic proof
do not close the eight-priority investor/live acceptance ledger.

T364 production verified: Render `0a03c0945d7fa506c62959d060fc924e4088f1f0`,
Cloudflare `d0648601-ba2e-4851-b756-40d0a4c98fa9`. Hosted JS/service-worker
bytes and HTML match. Read-only CVS remains running / queued with zero verified
sources. Invalid-ID/authentication and all three unfinished-parent preparation
guards pass; two transient 502 read responses recovered on bounded read-only
retry. No coordinator wake, production write, approval or paid call was used.
Next checkpoint remains genuine collection receipts → explicitly approved selected
proposal → saved drafts. All eight live/investor acceptance certifications stay open.

## T363 — Supplemental source ambiguity is detected before proposal approval

A source selected by supplemental document ID could save in a processing proposal
while another unselected stored original shared its filename. Approval subsequently
resolved the frozen pack by filename and failed. New proposal preparation now checks
all same-company identities for each selected filename, before byte validation,
and returns an explicit blocker instead of saving an unapprovable proposal.
Duplicate original bodies are withheld. Other-company namesakes remain valid.
The existing coordinator and workers, collection breadth and generation limits
are unchanged; no original is renamed, removed or automatically repaired.

A regression reproduced the prior HTTP 201 for this ambiguous selection. It now
returns 409 without creating a proposal or changing the parent collection. Tests
also cover valid other-company namesakes, a collision introduced after saving,
unchanged exact replay of that frozen proposal, and blocked dispatch. Existing
proposal records remain readable/replayable; this is earlier readiness validation,
not a new identity-repair workflow or research approval.

Validation: 88 focused tests, all 1824 safe backend tests, 280 frontend tests,
Python compilation and production build pass. No production proposal was saved or
approved, no collection was retried and no paid generation ran. UI behavior is
unchanged; no new visual or investor acceptance is claimed.

Next: verify the exact hosted release and scoped unfinished-collection guards.
The critical-path live milestone remains a genuine completed collection, selected
frozen proposal, explicit investor processing approval and saved drafts. Operations
owns AlphaSense coverage reconciliation. All eight acceptance certifications remain
open; broader approval-dashboard expansion waits for the connected journey proof.

T363 production verified: Render `68be01d9d8426eb13b2311ba38507f97b6a26c0e`,
Cloudflare `a21b11b3-9f36-4915-bc3f-208ece93e42d`. Hosted JS/service-worker
bytes and HTML release match. Focused read-only CVS remains running / collection
queued with zero verified sources and collection-only authorization. Invalid-ID
and authentication guards return 400/401. All three processing preparation reads
reject the unfinished parent with 409. No coordinator wake, proposal creation,
approval, original mutation or paid research was used for verification.
Next: continue source-to-output delivery engineering while waiting for Operations
collection evidence; preserve the genuine selected-proposal/approved-processing/
saved-draft acceptance gap. This release is not live end-to-end proof.

## T362 — Collection-only completion rejects ambiguous original identities

The coordinator previously used the first document row matching a collection
receipt filename. Multiple stored originals with that filename could therefore
be reported as verified even though later processing selection was ambiguous.
Collection-only completion now requires exactly one ticker/filename identity,
checks receipt structure, unique filenames and SHA-256 syntax, and retains an
explicit attention state for invalid or ambiguous evidence. Duplicate original
bodies are not returned or hashed. Each library original is still checked
individually; larger collection breadth is not reduced to a generation limit.
Distinct filenames with identical bytes remain a library concern; the existing
processing-proposal deduplication still applies to selected evidence.

New collection-only verification failures no longer acquire a nonexistent research
report ID. Synthetic recovery resolves a duplicate fixture, resumes the same
assignment from its frozen collection after snapshot rotation, and completes
without any research invocation. Originals and frozen receipts are never repaired,
deleted or rewritten by this change. Completed legacy assignments are untouched.
Malformed frozen receipts remain explicit reconciliation cases, not auto-retries
or silently rewritten authorizations. Original Research Pipeline is unchanged.

Validation: 57 focused assignment tests, all 1,821 safe backend and 280 frontend
tests, Python compilation and production build pass. Four new regressions cover
ambiguous different/same-byte records, malformed/repeated receipts, safe resume
and completed legacy replay. The initial multi-case fixture hit the existing
same-company unfinished-job guard; isolated companies corrected the fixture.
No production original, collection request, processing approval or synthesis was
changed. No UI behavior changed; no new visual acceptance is claimed.

Next: verify hosted T362 and exact read-only saved assignment state, then continue
the genuine collection receipt → selected processing proposal → investor-approved
processing → saved draft journey. Operations still owns AlphaSense reconciliation;
request-specific approval and investor acceptance remain open. All eight priority
certifications remain open; shared-dashboard expansion waits for connected proof.

T362 production verified: Render `83695bb566c9f9476a615995f1f6e99d6d45c873`,
Cloudflare `a7a8b2ca-a8a4-4306-8a08-c7abdbc6eaad`. Hosted JS/service-worker
bytes match the deployed assets and HTML reports T362. Focused read-only CVS
assignment remains running / collection queued with zero verified source receipts;
collection-only authorization is retained. Invalid-ID and unauthenticated reads
return 400/401. No coordinator wake or production write was used for verification.
Next checkpoint: genuine verified collection receipts and an explicitly authorized
processing proposal; Operations coverage reconciliation and investor review remain
external gates. Independent engineering continues without claiming live acceptance.

## T361 — Collection commands survive reload and lost responses

CollectionCloud kept unresolved command identity only in a React ref. Reloading or
leaving the view could lose recovery and allow a fresh request ID after an unknown
response. It now persists the exact command in session storage before transmission,
verifies storage, restores it on remount and disables new commands while unresolved.
Retry is explicit and reuses the saved identity/payload. HTTP 5xx, auth/network errors
and unverified receipts retain recovery; definitive 400/409 rejection releases it.
Corrupt/unavailable storage fails closed. Successful clearing is checked, and
API identity changes remount the view so old responses cannot affect another host.

GET /api/collection/control?requestId=UUID provides a scoped, read-only exact command
receipt outside the latest-50 window. Ambiguous/unknown filters are rejected;
non-collection/missing IDs return no command. Existing snapshot and command queue
semantics remain unchanged. Restored commands use this lookup, never automatically
repost or claim browser completion. Failed receipts remain visible as failures.
No collection worker, processing approval, policy mutation or synthesis was run.

Validation: eight focused backend and three recovery-model tests pass. Synthetic
browser checks at 390/1280px exercise lost response, reload, 503 preservation,
exact receipt recovery outside the recent list, corrupt storage and no automatic
POST; screenshots inspected without horizontal overflow. All 1,813 backend and
280 frontend safe tests, Python compilation and production build pass. Initial fixture lacked
CatalystWatch config and was corrected; final checks pass. Full suites/build and
release verification are recorded in /tmp/charlie-T361-* logs.

Read-only collection snapshot at 05:42 UTC: 28 queued, one collecting (COR holds
slot), 21 attention requests. CVS is waiting at default position 24 of 28; this is
not an ETA or proof of search progress. Several attention requests retain exact-byte
partial originals but report AlphaSense result-count/card mismatches; these need
Operations browser reconciliation, not fabricated completion or another worker.
No request status or source was changed by this audit. No new complete linked
collection-to-processing/investor proof is established.

Next: verify hosted T361 and exact read against a retained command, then resume the
genuine receipt → selected evidence → explicit processing approval → saved draft
journey. Collection recovery is engineering progress, not eight-priority completion.
Shared dashboard expansion and historical schema/acceptance gaps remain open.

T361 production verified: Render `c8974e82eb3c267811708610672f8977d8867457`,
Cloudflare `8c966031-a689-4977-a792-ce875285d9e2`. Hosted JS/service-worker exact
bytes and HTML match. Authenticated exact read recovered retained applied command
`869964b0-5875-5521-8618-308ec3375881`; a research-assignment ID returns no command,
malformed identity is rejected and unauthenticated access is rejected. No command
was posted, retried or approved. Browser recovery remains synthetic verification.
Release checkpoint complete; logs /tmp/charlie-T361-{deploy,verify}.log.

Attention audit follow-up: 16 of the 21 sampled attention requests describe
reported-result versus accessible-row discrepancies; other retained issues concern
source verification, event novelty/duplication/relevance and company identity.
Treat these separately. Operations owns live browser reconciliation and must retain
partial original receipts. Do not generically retry, bypass coverage/identity checks
or claim all attention items fixed. Next engineering investigation should address a
demonstrated handoff gap without replaying collections or repeating shipped repairs.

## T360 — Disclose truncated full-note evidence across approval and review

Full-note preparation previously described extracted text as losing images/layout
without disclosing its 120,000-character file-text cap or unread later spreadsheet
sheets. PDF extraction also shortened oversized text without carrying omission
counts into saved readiness warnings. Extraction now records retained/omitted
character counts and skipped-sheet presence, without changing extracted text,
source originals, batching, model limits or original Research Pipeline behavior.

New processing full-note configurations and new standalone Lab note plans freeze
sourceDisclosureVersion=1. Their source warnings include known truncation and
unread spreadsheet sheets. Existing proposal UI shows the frozen warnings before
processing approval; assignment enqueueing and execution reproduce them, and saved
draft quality issues retain them for review. Counts describe extracted characters,
not total original content; unread sheets can contain additional uncounted content.
No claim of exhaustive interpretation is made. This does not expand generation
limits or automatically process the larger collected library.

Legacy frozen proposals/plans without the version keep prior warnings and exact
representations/replay behavior. No migration or reprocessing occurs. New version
validation rejects unsupported versions. No paid run, production proposal or
investor acceptance was performed.

Validation: 109 focused tests pass, including long Unicode text, full-text control,
spreadsheet omission, mocked PDF extraction, unchanged legacy representation and
a disposable-database assignment → frozen plan → synthetic execution → saved draft
roundtrip/replay with retained warnings. All 1,811 backend and 277 frontend tests,
Python compilation and the production build pass. Logs are recorded in
/tmp/charlie-T360-{focused,backend,frontend,build}.log. These are synthetic tests.

Next: verify exact hosted T360 revision/assets and read-only guards, then continue
the genuine collection → selected evidence → investor processing approval → saved
review journey. CVS remains at the last focused 05:19 UTC checkpoint: queued with
zero receipts; Operations owns browser collection. Do not substitute more hardening
releases for this missing live proof. Shared approval expansion, historical schema
and all eight acceptance certifications remain open.

T360 production verified: Render `bfe00b0d57dcdd157b3df62fbf3603c74773f938`,
Cloudflare `2063532d-340e-421a-9221-77d21b4eb160`. Hosted JS/service-worker exact
bytes and HTML marker match. Authenticated unfinished-collection library/source/
proposal reads remain blocked; unauthenticated library access is rejected. Activity
read passed. Truncation disclosure, assignment execution and frozen legacy replay
are synthetically tested; no production note/proposal was generated or approved.
Release checkpoint complete. Next remains genuine collection receipts, investor
source selection/processing authorization, saved outputs and research review.
Verification logs: /tmp/charlie-T360-{deploy,verify}.log.

## T359 — Reject duplicate original bytes in every new processing proposal

The new-proposal save path checked duplicate SHA-256 values only when the optional
supplementalIds field was present. A collection-only selection could therefore
freeze identical original bytes under different filenames. The regression test
reproduced a 201 response instead of the required 409. The same duplicate-byte
check now applies to every new proposal after exact receipt/byte validation.
Distinct originals remain eligible. Existing frozen proposals and exact replay
return unchanged through the existing idempotency checks; no legacy migration,
file deletion, source rewrite, dispatch or approval was added.

Validation: 81 focused proposal tests, 1,806 backend and 277 frontend safe tests,
Python compilation and production frontend build pass. New synthetic tests cover rejection
without optional fields, preservation of original files and parent collection,
distinct-source success, and exact replay of an existing frozen duplicate pack.
No production proposal was created or approved and no model work was launched.
Logs: /tmp/charlie-T359-{reproduction,focused,backend,frontend,build,journey}.log.

Next checkpoint: verify T359 exact hosted revision and unfinished-collection
read guards. Then resume the genuine collection receipt → chosen frozen evidence
→ investor processing approval → saved draft/review journey. A focused read at
05:19 UTC found CVS still queued with zero receipts, retained issue, collectionOnly
true and existing worker reporting awake. Operations owns collection; do not
start another worker. Shared dashboard expansion waits for the connected journey;
historical reference schema and all eight acceptance certifications remain open.
Do not repeat T350–T359 output/source-recovery repairs as new completion evidence.

T359 production verified: Render `0e6c9ba11aa2d1015efa020216227d4b1b8fe0a8`,
Cloudflare `3d312260-ada2-4e21-bbb4-7d134c0b95fd`. Hosted JS/service-worker bytes
and HTML release marker match. Authenticated reads confirm unfinished CVS cannot
expose processing library/sources/proposals; unauthenticated library read is
rejected. Activity read passed. Positive duplicate/replay behavior remains
synthetically validated; no production proposal, approval or generation occurred.
Release checkpoint complete; next action is the genuine collection-to-processing
journey above, with collection receipts and investor authorization still absent.
Verification: /tmp/charlie-T359-{deploy,verify}.log.

## T358 — Preserve source provenance during explicit metadata repair

The original-import endpoint's explicit restoreEmptyMetadata path previously
omitted sourceKind, author, authorEvidence and topic, although ordinary imports
retained those validated fields. A regression fixture reproduced the missing
sourceKind. New imports and empty-record repair now share the same metadata
construction, preserving recorded classification and event/author context for
subsequent Lab evidence selection. This does not infer metadata from filenames.

Exact original-byte checks, eligibility and agent authentication remain required.
Only empty metadata can be repaired. Identical replay is read-only; a different
nonempty record, changed provenance, restricted record, missing original or changed
bytes are not overwritten. Invalid type/topic or an author without observed byline
evidence is rejected before storage. No automatic repair/backfill was added and
no existing production source was modified or reprocessed.

Validation: regression reproduced before fix; 15 focused original-import tests,
1,803 full backend and 277 frontend safe tests, Python compilation and production
build pass. Synthetic endpoint tests compare new/repair metadata exactly and cover
identical replay, changed provenance and rejected input. Existing temporary-local
queue tests cover duplicate originals, timeout/restart and exact receipts. These
are synthetic tests, not proof of a production metadata repair or completed run.
Logs: /tmp/charlie-T358-{reproduction,focused,backend,frontend,build}.log.

Next: verify hosted release and import authentication, then continue genuine
collection receipt → frozen selection → investor-authorized processing proof.
CVS's last verified state remains queued with zero receipts and retained interrupted
browser-turn issue; Operations owns collection. Do not duplicate its worker or
repair existing nonempty provenance under this release. The shared approval
expansion, historical reference schema and eight acceptance certifications remain
open. Do not repeat T350–T358 saved-output/source-recovery repairs.

T358 production verified: Render `ae781040f7ff40effbb290ec54dca3ab55f2d955`,
Cloudflare `f2e0a474-1dbf-4734-80ad-aeb77ac24774`. Hosted JS/service-worker exact
bytes and T358 HTML match. Original-import route rejects GET with 405 and an
unauthenticated empty POST with 401 before import. Lab ABT configuration GET passes.
Positive metadata repair remains synthetic; no production metadata/original changes,
research calls, approvals or agent restart occurred. Log: /tmp/charlie-T358-verify.log.

## T357 — Verify assignment meeting destinations before exposing outputs

Command assignment inspection previously trusted preparation.input.meetingId and
picked an arbitrary linked preparation row. It now requires one linked preparation,
matching preparation/command company and a saved meeting belonging to that company
before returning its source names, version inventory or meeting link. Missing,
malformed, foreign-company and ambiguous references retain the assignment and
explain the withheld destination. Requested meeting delivery becomes attention;
the saved preparation status remains unchanged. Exact version reads also reject
wrong-company or ambiguous preparation links. All reads remain private/no-store.

The inspector binds responses to the exact command ID, remounts on API/assignment
change, aborts obsolete requests and serializes polling. Failed reads retain prior
information with a warning and manual retry; late responses cannot fill another
assignment. No worker, collection, generation, source mutation or approval added.

Validation: 21 focused backend tests; 1,801 backend and 277 frontend safe tests;
Python compilation and build pass. Disposable PostgreSQL verifies exact retained
versions/sources, invalid/missing/foreign identities, duplicate preparations and
unchanged job status. Synthetic 390/1280px inspector checks verify blocked links,
retry retention, wrong response identity, nonoverlapping reads and late-response
protection after changing assignments. No overflow/page errors/API writes; phone
screenshot inspected. Logs: /tmp/charlie-T357-{focused,backend,frontend,build,ui}.log.

Next: verify exact release and read the three retained MDT/ABT command assignments
and their four meeting versions. These existing outputs are not the new genuine
collection-only-to-processing journey. Its critical path still needs existing
Operations collection receipts, frozen source selection and explicit investor
processing approval. Preserve the backfill pause; no duplicate collection worker.
Do not repeat T350–T357 output access/recovery fixes. Historical reference schema,
provider-outcome reconciliation and all eight acceptance certifications remain open.

T357 production verified: Render `330e52ee2e9f4e8c922482e5ba378bf764ad36da`,
Cloudflare `5c663834-aade-4b95-9e1b-da7e7970c66b`. Exact hosted JS/service-worker
bytes and T357 HTML match. Read-only retained assignments verified MDT meeting 25
(one version/eight originals), ABT 26 (one/nine) and ABT 24 (two/12), with exact
company/version identity and private/no-store headers. Unauthenticated inspection
returns 401. Wrong-company/ambiguous records remain synthetic evidence. CVS at
04:47 UTC remains queued with zero receipts. No approvals, generation, collection
worker changes or agent restart. Logs: /tmp/charlie-T357-{verify,journey}.log.

## T356 — One reliable meeting agenda on Home and Activity

Home previously used the separate mpMeetings cache, including cancelled/completed
meetings and a false empty state after failed initial loading. Home now shares the
existing read-only Activity agenda: seven New York calendar dates, exact saved
meeting/company links, ready question-pack status, and excluded terminal meetings.
Home shows the first three and links to Activity for the remaining bounded list.
Both surfaces show the date range, limits and independent manual refresh. Missing,
malformed or unavailable agenda reads are explicit; failed refresh retains the
previous snapshot with its existing warning. A missing meeting table is now an
unavailable inventory rather than a verified empty list. No calendar sync implied.

Validation: 25 focused backend tests; 1,797 backend and 277 frontend safe tests;
Python compilation and production build pass. Synthetic actual Home/Activity
components at 390/1280px verify exact links, shared data rather than the stale Home
cache, bounded expansion, failed-refresh retention, unavailable/missing/empty states
and retry. No overflow/page errors/API writes; phone screenshot inspected. Existing
disposable PostgreSQL tests verify date window, cancelled exclusion and 50-item
limit. Logs: /tmp/charlie-T356-{focused,backend,frontend,build,ui}.log.

Next: verify exact hosted release and reconcile live agenda against saved meeting
inventory. The 04:33 UTC focused CVS read still shows collection queued, zero source
receipts and an awake existing worker. Its retained issue explicitly says the prior
browser turn was interrupted, its lease released and all four searches pending;
this is not a missing processing API or permission to duplicate Operations work.
The critical-path next action remains an existing-worker collection receipt, then
frozen selection and request-specific investor processing approval. Continue
independent demonstrated output-access defects; do not repeat T350–T356 fixes or
expand the shared approval dashboard before the real connected-journey proof.
Historical schema and all eight acceptance certifications remain open.

T356 release verified: code revision `3d87f784581a1a3fa932e26d4fd594485f8eb1e7`,
Cloudflare `238c6da9-986c-42c4-8a86-56e29fd8e56c`. Exact Render revision,
hosted JS/service-worker bytes and T356 HTML verified. Read-only live reconciliation
found zero eligible dated meetings in October 16–22 among 30 saved meetings;
this verifies the current empty agenda, not positive live navigation. Positive
links, failed reads and recovery remain synthetic checks. Unfinished CVS processing
reads still return 409 and unauthenticated reads 401. No research, approvals,
collection dispatch, agent changes or restart. Log: /tmp/charlie-T356-verify.log.

## T355 — Restore selected historical sources without paging

Processing proposals now re-read previously selected supplemental metadata by exact
stored IDs, automatically when the saved browser draft opens or its selection
changes. The existing library endpoint supports a scoped metadata-only selected
read, capped at 100 IDs per request; the UI reads larger selections in bounded
batches. The read excludes other companies and collected originals and explicitly
accounts for missing IDs. Restricted metadata stays visible but ineligible. No
source is selected automatically, and metadata does not certify original bytes.

Selected metadata and browsing have independent state. Reopening a draft no longer
requires paging the library to recover older selections. A refresh also rechecks
selected IDs outside the first page. Missing/restricted/read-failure states block
saving; retry retains choices. Changed selections immediately invalidate metadata
readiness, and late responses cannot confirm another selection or purpose. The
existing frozen save/approval byte checks and investor decisions are unchanged.

Validation: 78 focused backend tests, 1,797 full backend / 275 frontend safe tests,
Python compilation and production build pass. Disposable PostgreSQL verifies exact
company/collection exclusion, missing/restricted IDs, query bounds, unchanged stored
rows and no dispatch. Synthetic component checks restore 201 selected originals
in three reads, preserve missing/restricted blockers, recover on retry and ignore
late prior-selection responses. Full-app checks at 390/1280px verify restored draft
readiness without browsing, plus existing selection, download, scope failures,
lost submission and mock approval behavior. Phone recovery screenshot inspected;
no overflow. All browser API writes are intercepted fixtures, not live approvals.
Logs: /tmp/charlie-T355-{focused,backend,frontend,build,selected,ui}.log.

Next: verify hosted release and unfinished-collection/authorization guards, then
resume the real collection-to-proposal handoff when receipts arrive. A genuine
completed collection-only parent and request-specific investor processing approval
are still absent; do not claim the synthetic 201-source recovery as live end-to-end
proof. Preserve Operations collection ownership and paused synthesis. Do not repeat
T354/T355 metadata identity/recovery work or T350–T353 meeting fixes. Historical
schema and all eight acceptance certifications remain open.

T355 production verified: Render 411b05edaa3371ca96d400d4727ca49109264711;
Cloudflare 36ddf0b6-4bdb-47d0-8f84-f13f78ead369. Hosted JS/service-worker exact
bytes and HTML T355 match. Live unfinished CVS collection rejects library/source/
proposal reads with 409, including the new selected-ID query; unauthenticated
selected-ID read returns 401. Hosted Activity read passes. Positive selected-source
recovery remains synthetic, pending a genuine completed collection-only parent.
Logs: /tmp/charlie-T355-{deploy,verify,journey}.log. No live writes/approvals or
agent change/restart. Inherited handoff/runtime dirt is preserved.

CVS at 04:19 UTC remains collection-only, queued, zero source receipts; snapshot
04:18:34 is fresh but does not establish browser completion. Next critical-path
action is a genuine completed receipt -> scoped source inventory -> explicitly
selected saved processing proposal. Do not approve processing merely to close QA.
While that external evidence is absent, use the acceptance ledger to identify an
independent remaining delivery/quality gap; do not re-implement completed metadata
recovery or meeting navigation. Real end-to-end proof, historical valuation schema
and all eight investor acceptance certifications remain open.

## T354 — Company/collection-bound supplemental evidence pages

The processing proposal's wider library previously returned no company/collection
identity, and the picker accepted pages without checking their scope or ordering.
It now requires the exact requested company, completed collection and page cursor,
strict descending stored IDs within PostgreSQL bounds, at most 200 rows and a
next cursor matching the final row of a full page. Wrong, repeated or incomplete
pages cannot replace usable metadata or enable saving a selected pack. Previously
selected originals remain checked; successful retry restores readiness. Original
byte/eligibility verification at save/approval remains the existing server gate.
No collection, frozen request, generation limits or investor decision is changed.

Validation: 77 focused backend tests, 1,796 full backend / 274 frontend safe tests,
Python compilation and production build pass. Full-app synthetic 390/1280px tests
use a 201-document supplemental library, reject wrong-company/collection/page
responses, retain selections, block save during failure and recover on retry.
Existing collected-source selection, original download, frozen proposal, local
draft recovery and mock approval checks also pass. Phone error screenshot inspected;
no overflow. Browser API traffic is intercepted; no production generation/approval.
The older full-app script's discard label and empty-purpose-draft expectations were
updated to the already-shipped behavior before the successful rerun. Logs:
/tmp/charlie-T354-{focused,backend,frontend,build,ui}.log.

Next: verify exact hosted release and unfinished-collection guards. Genuine CVS
source receipts still determine when a real source-to-proposal handoff can be
observed; explicit processing approval remains required. This release advances
safe source selection, not live collection or end-to-end certification. Continue
source-to-proposal recovery work; do not repeat completed meeting fixes or expand
the shared dashboard before the connected proof. Historical schema and all eight
acceptance certifications remain open.

T354 production verified: Render aad51a2dec472808e8bdd3fa5b17d1aab6f3609e;
Cloudflare 60ecf424-d4e4-4d7a-aeda-53f6efe3b0c9. Hosted JS/service-worker exact
bytes and HTML T354 match. Live unfinished CVS collection correctly returns 409
for processing-library, processing-sources and processing-proposals; unauthenticated
library read returns 401. Hosted Activity read succeeds. Successful library paging
and mismatch recovery remain synthetic evidence because no genuine completed
collection-only parent is available for that proof. No production writes/approval.
Logs: /tmp/charlie-T354-{deploy,verify,journey}.log. Agent unchanged, no restart.

CVS at 04:05 UTC remains queued/collection-only, zero source receipts, with a fresh
04:04:49 collection snapshot. Do not treat that heartbeat as browser completion.
Concrete next engineering: restore selected supplemental metadata by exact scoped
IDs when reopening a draft, so older selections do not require manually paging an
entire larger library before readiness is restored. Current library refresh resets
to its first 200 rows; processingSelection marks selected IDs outside loaded rows
missing, and the UI asks the investor to load more or remove unseen selections.
Reuse the current metadata endpoint/model, retain explicit missing/restricted
states, never auto-select files or relax byte verification. Keep the genuine
receipt -> selected proposal -> investor-authorized processing -> saved draft proof
separate and open; all eight acceptance certifications remain open.

## T353 — Verified saved-meeting destinations in Home and Activity

Activity's mp_jobs inventory now resolves pipeline/command_meeting meeting IDs
against the saved meeting and its company before exposing a destination. Home and
Activity open that exact meeting; malformed, deleted, mismatched or unavailable
identities retain the job with a visible explanation and a workflow fallback.
Lookup failure marks Meeting destinations unavailable without hiding job inventory.
Other document pipelines retain their own routes. No status, source, worker or
investor decision is changed, and no private job inputs are returned.

Validation: 22 focused tests, 1,796 backend / 272 frontend safe tests, Python
compilation and production build pass. Disposable PostgreSQL covers exact company
identity, missing/malformed IDs, lookup outage and unchanged saved jobs. Synthetic
actual-component Home/Activity checks at 390/1280px verify exact/fallback navigation,
visible reasons and GET-only behavior with no overflow/browser errors; phone
screenshot inspected. The initial UI harness lacked production CSS ordering;
rerunning with the actual built stylesheet passed. No production meeting edits.
Logs: /tmp/charlie-T353-{focused,backend,frontend,build,ui}.log.

Next: verify exact production revision and hosted inventory. The previous live
Activity had no meeting-work entries; synthetic fixture coverage must not be
represented as an observed new live workflow. Recheck the existing CVS collection
receipt before the next critical-path step. Once genuine sources arrive, verify
selection-to-proposal readiness without approving processing. Until then continue
independent saved-output reconciliation, not another meeting-context audit or
shared-dashboard expansion. Historical reference schema, genuine approved journey
and all eight acceptance certifications remain open. Collection worker ownership
and paused automatic synthesis remain unchanged.

T353 production verified: Render e9fb4610103f2e9943ece543bcd6de3083a5b8b5;
Cloudflare f6fd69dd-746b-42d2-a735-e13713454d29. Hosted JS/service-worker exact
bytes and HTML T353 match. Activity has no unavailable sections and zero current
meeting-work rows; auth guard passes. Read-only destinations for retained meetings
24/25/26 match ABT/MDT/ABT. Exact new routing remains synthetic proof because no
live meeting-work row is present. No generation, writes or decisions were performed.
Render health briefly returned 502 during rollout, then exact-revision verification
and all hosted reads passed. Agent unchanged, no restart. Logs:
/tmp/charlie-T353-{deploy,verify,journey}.log.

CVS at 03:50:57 UTC is still queued/collection-only with zero source receipts;
snapshot 03:50:43 is fresh. Receipt and explicit processing authorization remain
the next genuine-journey gates. Preserve this gap and Operations worker ownership.
Do not repeat T350–T353 completed meeting context, answer-save or navigation work.
Next independent engineering should return to source-to-proposal readiness and
saved-output reconciliation outside these completed meeting fixes. All eight
acceptance certifications and permitted historical schema remain open.

## T352 — Independent saved meeting context recovery

MeetingSession no longer couples answer, version-history and quality reads through
one Promise.all. Each section loads independently, reports its own failure and
retries only its own read. Successfully loaded context remains visible on refresh
failure; answer editors and local drafts remain mounted during auxiliary retries.
Meeting/pack scope keys and request sequencing discard late old reads; confirmed
answer saves invalidate older in-flight answer reads. These are read-only context
changes, preserving T351's exact answer-save and investor approval gates.

Read responses now disclose meeting identity; versions disclose meeting IDs and
30-item truncation. Quality can select an exact saved question-set ID rather than
silently following latest; the frontend validates the exact meeting/pack. Source
counts explicitly refer to currently attached meeting documents, not an invented
historical inventory. Existing latest-quality reads remain supported. Private
no-store applies throughout meeting context. No originals, jobs or decisions changed.

Validation: 7 focused disposable PostgreSQL tests, 1,792 backend / 271 frontend
safe tests, touched Python compilation and production build pass. Actual-component
synthetic browser checks at 390/1280px: history/quality outage with available answers,
per-section retries without extra answer reads, retained draft after answer refresh
failure, mismatched quality rejection, late old-meeting answer isolation and GET-only
behavior. No overflow/browser errors; phone screenshot inspected. Logs:
/tmp/charlie-T352-{focused,backend,frontend,build,ui}.log. No production answer edits.

Next: verify exact release and hosted meeting/pack-scoped reads, then reconcile Home
and company meeting-work destinations against saved jobs/outputs. T350 version
inspection, T351 answer-save recovery and T352 auxiliary read recovery should not
be repeated. Genuine collection-to-approved-processing proof still needs source
receipts and request-specific investor approval. Historical schema and all eight
acceptance certifications remain open; defer shared-dashboard expansion.

T352 production verified: Render 2e9bc875c26ee231b71ba67ce12ae152d75cd1e7;
Cloudflare d5e00a39-65f3-40bb-a70a-7386ee12622d. Hosted JS/service-worker bytes
and HTML T352 match. Live read-only scoped answers/history for meetings 24/25/26
returned matching meeting identities and private no-store headers. Exact quality
reads matched both retained meeting-24 versions (14 questions each), meeting-25 v1
(11) and meeting-26 v1 (12), with current-inventory limitations disclosed. Wrong
meeting, missing pack, invalid selector and unauthenticated reads refused as expected.
No POST, generation or investor decision. Final verifier exited successfully; an
initial local verifier variable-shadowing error was corrected before rerunning.
Logs: /tmp/charlie-T352-{deploy,verify-final,journey,next-links}.log.

CVS at 03:33 UTC remains queued/collection-only with zero source receipts; collector
snapshot is fresh but is not browser-completion evidence. Read-only Activity contains
zero current mp_jobs meeting-work entries and no unavailable inventory sections.
Code inspection identifies a specific next audit: activity_snapshot's mp_jobs
projection omits input.meetingId; activityDestination sends command_meeting to the
general command workspace and pipeline to its generic view. Trace those saved-job
identities and implement exact safe destinations where available, retaining honest
fallbacks. There is no current live Activity row proving this navigation gap, so
use synthetic route checks plus retained exact meeting records and state that limit.
Do not repeat the completed T350–T352 meeting content/recovery audits. All eight
acceptance certifications, historical valuation schema and the genuine approved
collection-to-processing journey remain open.

## T351 — Exact recorded-answer capture and conflict recovery

Follow-through audit found that the old answer POST reported success for missing
records, overwrote concurrent edits and returned no exact saved receipt. Meeting
mode also silently chose the newest text-matching record when repeated questions
had multiple saved records. The answer save now checks exact meeting/question/ID,
locks the stored record and compares the original text/status before editing.
Changed baselines return 409 with the current answer; identical saved content is
an idempotent no-op. Missing/wrong meeting/company/question returns 404. Legacy
unscoped payloads, empty/overlong text and unsupported status writes return 400.
No generation, thesis acceptance or answer migration occurs.

Meeting mode retains drafts and frozen uncertain save requests in browser-session
recovery, verifies exact returned identity/text/status, and can reconcile a lost
response through a scoped read before retry. A concurrent answer is displayed
alongside the unchanged draft; the investor explicitly selects the reviewed
baseline before another save. Duplicate question records require explicit record
selection and disclose that legacy records have no question-pack version link.
No automatic or inferred legacy version association is added. Current saved state
updates the parent list after confirmed saves; unload warnings protect local edits.

Validation: 16 focused tests including isolated PostgreSQL competing writes,
exact reads/replay, missing and cross-meeting identity and malformed/legacy bodies;
1,789 backend / 268 frontend safe tests pass, Python compilation/build pass.
Actual-component synthetic 390/1280px checks cover draft remount, lost-response
read recovery with one POST, concurrent conflict/reviewed-baseline save, wrong
receipt, duplicate-record choice and no overflow/browser errors. Phone conflict
screenshot inspected. No production answer was written. Logs:
/tmp/charlie-T351-{focused,backend,frontend,build,ui}.log.

CVS at 03:19 UTC remains queued, zero source receipts, collection-only. Next verify
release and read existing answer identities through the hosted scoped endpoint.
Then continue exact saved-object Home/company reconciliation; do not re-audit T350
version delivery or repeat this completed answer-save recovery work. A genuine
collection-to-approved-processing journey still requires source receipts and
request-specific investor authorization. Historical schema and all eight acceptance
certifications remain open. Operations collector and synthesis pause are unchanged.

T351 production verified: Render 8e1592e5ac9f0e9caf8240d6754963c1e9e0f610;
Cloudflare 86a05b29-4a1c-4dca-9eaa-3d4f1a2ac384. Hosted JS/service-worker exact
bytes and HTML T351 match. Existing answer inventories for meetings 24/25/26
contain 28/11/12 records respectively, no duplicate question-text groups in these
three samples. One exact answer per meeting matched its existing inventory text,
identity and status in memory; private no-store, unauthenticated 401, wrong meeting
and missing answer 404 verified. No private text was logged and no POST was sent.
The first live verification read for meeting 25 returned 500; the subsequent bounded
read-only verification passed all three without another error. Logs:
/tmp/charlie-T351-{deploy,verify,verify-retry,journey}.log. Write/concurrency/lost-
response behavior remains synthetic validation, not live investor answer capture.

Durable next: isolate MeetingSession's answers/versions/quality reads. Its current
Promise.all makes an auxiliary quality/history failure hide otherwise available
answers, with no per-section retry. Preserve correctly scoped saved content and
local answer recovery; reject stale cross-meeting responses. Then reconcile exact
Home/company meeting destinations. Do not repeat T350/T351 completed audits. CVS
still needs genuine receipts and investor-approved processing before shared approval
dashboard expansion or end-to-end certification.

## T350 — Inspect exact saved meeting versions from assignments

Read-only live checks confirmed the three recovered historical command links open
the correct MDT/ABT meetings and latest saved pack (one, one and two versions).
Existing MeetingSession history compares question text; assignment version rows
were metadata only and the main link opens latest. Each assignment row now opens
its exact retained version with context, source references, supporting passages,
follow-up and saved research-origin link. Missing passages are explicitly labelled.
No generation, answer capture or investor acceptance occurs in this inspector.

The read endpoint joins exact command, linked preparation, meeting, ticker and
question-set identity; missing/wrong IDs never fall back to latest. Private no-store
responses retain old content unchanged. Frontend verifies all identities, permits
same-version read retry and ignores late reads after closure. No worker changes.

Validation: 17 focused tests including disposable PostgreSQL exact older-version,
wrong assignment/company, missing and corrupt content; 1,785 backend / 265 frontend
safe tests pass. Python compilation and production build pass. Actual-component
synthetic browser checks at 390/1280px cover passages/absent passages, identity
mismatch, failed read retry, late closure, GET-only behavior and no overflow/errors;
phone screenshot inspected. Logs /tmp/charlie-T350-{focused,backend,frontend,build,ui}.log.

Next: verify exact release and read all four retained versions through their
hosted assignment links. Then audit saved meeting follow-through identity across
versions and Home/company delivery links, addressing demonstrated defects only.
CVS at 02:58 UTC remains collection-only, queued, zero source receipts; actual
collection-to-processing proof still needs receipts and investor processing approval.
Historical valuation schema and all eight acceptance certifications remain open.

T350 production verified: Render 2beef03b68604d2b7a03f9608706451638b7696e;
Cloudflare 8adc9a68-c998-4621-b0fa-886bb9367fd2. Hosted JS/service-worker exact
bytes and HTML T350 match. Authenticated read-only checks opened all four exact
retained versions and compared their topics to existing saved history in memory:
MDT meeting 25 v1 has 11 questions/27 passages; ABT meeting 26 v1 has 12/38;
ABT meeting 24 v2 and v1 each have 14 questions/zero saved passages. No private
source text was logged. Unauthenticated reads return 401; wrong assignment and
missing version return 404; successful reads are private/no-store. No generation,
source, active job, answer or research decision changed. Logs:
/tmp/charlie-T350-{deploy,verify,meetings}.log. A separate health read saw a transient
502 during deployment; final exact-revision and content verification succeeded.
An optional compact Operations status read did not return promptly and was abandoned;
no fresh Operations progress claim is made and no message/worker was dispatched.

Durable next: T350 exact saved-version delivery checks are complete; do not repeat
them. Audit saved meeting-answer/follow-through identity across versions and exact
Home/company destinations while genuine collection receipts are pending. Keep the
single-stock collection-to-processing journey ahead of shared-dashboard expansion.

## T349 — Durable display-only collection history

Repairs the four historical command delivery gaps identified in T348. Existing
agent collection sync now retains minimal immutable terminal receipts in app_settings
by exact refresh request ID, with ticker, status and request-created timestamp.
No source bodies/configuration/results or processing authorization are copied.
Current snapshots take precedence; command/meeting inspection and command lists
fall back only to a matching ticker/ID receipt. Historical status is explicitly
labelled and cannot stand in for source-byte verification or investor approval.
The coordinated assignment worker's processing gates are not changed.

Existing sync GET requests up to 50 linked command histories lacking a terminal
receipt. The same agent loop performs exact local SQLite reads and returns only
complete/cancelled metadata. Missing/active rows return unavailable; check timestamps
rotate them behind unchecked rows without inventing completion or starving history.
The backend accepts backfill only for exact retained command links. Repeated syncs
preserve the first terminal receipt. No new worker, collection attempt, generation,
original import, queue command, frozen authorization or research decision is added.

An acknowledged command with neither current nor retained collection evidence is
now explicitly unknown / Status needs verification, not waiting or delivered.
Existing draft outputs remain available. Original Pipeline and synthesis pause stay.

Validation: 31 focused tests cover >50 eviction, immutable replay, request/ticker
isolation, read-only lookup, bounded exact local reads, unknown-history rotation,
agent authentication, batch bounds and unchanged jobs. Full safe suites: 1,781
backend and 265 frontend pass. Touched Python compilation passes. Actual-component
fixtures at 390/1280px use backend-generated complete/cancelled/unknown receipts,
label historical limitations, preserve outputs and have no overflow/browser errors.
Screenshots inspected. These are synthetic receipts, not new collection proof.
Logs: /tmp/charlie-T349-{focused,backend,frontend,build,ui}.log.

Next: deploy and verify exact revision, safely restart the changed agent, observe
existing sync backfill and confirm the four exact historical workspace reads.
Do not infer acceptance or current original availability from terminal status.
CVS still requires genuine collected source receipts and request-specific investor
processing approval; all eight certifications and historical reference-schema gap
remain open.

T349 production and live repair verified: Render
7b73223daa26d3bd2d620633b16d17b2fcad3206; Cloudflare
b3f78cb3-8b8b-4f21-b8b0-7d4cc140aed0. Hosted JS/service-worker bytes and
HTML T349 marker match. Read-only original/library/proposal/note/command workspace
authentication and missing-identity checks pass. Activity unavailable [], unchanged
research/audio truncation and zero full-note inventory. Logs:
/tmp/charlie-T349-{deploy,verify}.log.

Fresh pre-restart pipeline read found zero running jobs (including agent research).
Changed agent restarted with launchctl; PID 12085, last exit 0. New stderr had no
warnings/errors/tracebacks; post-restart health ok, heartbeat age 77.3s. The existing
serial collection sync, without a manual sync dispatch or new worker, backfilled
all four exact historical command links: MDT 0678a3f3-085e-54cd-a04d-fc61a9a161f8
cancelled -> overall attention; MDT 674d1597-fd47-55fe-87b5-cdf7f12f254d and ABT
85b20347-e848-55d8-902b-5ea5324a36a0 / b2714bc9-8cd0-5ae9-b3f6-f28b37b0499e
complete -> overall delivered. Their retained meeting version counts are 0/1/1/2.
Each hosted receipt matched the command's refresh ID and ticker, was marked
historical/display-only, contained no source/config/result payload, and retained
private no-store reads. Log: /tmp/charlie-T349-history-live.log.

This is live historical-status recovery, not a new collection, exact-byte source
import, processing run or investor decision. At 02:54 UTC CVS remained queued,
zero source receipts, collection-only true and browser worker awake. Log:
/tmp/charlie-T349-journey.log. Original research and synthesis pause unchanged.

Next: continue the genuine CVS collection-to-selected-processing handoff when
receipts exist; no generation without request-specific approval. Historical status
repair is complete; do not repeat it. While that live evidence is pending, reconcile
the three now-visible historical command outputs' meeting destinations and saved
versions using exact read-only links, preserving their source context and existing
research. Wider live workspace/output quality and all eight acceptance certifications
remain open; do not treat historical status repair as end-to-end acceptance.

## T348 — Current assignment delivery cannot hide behind older outputs

Existing command/meeting assignment workspace delivery omitted the collector's
actual `attention` and `needs_auth` states, showing these blockers as ordinary
progress. The read-only delivery contract now recognizes these plus stopped/
needs-attention states, retains collector or command errors and supplies explicit
AlphaSense sign-in guidance when no issue text exists. No worker or queue mutation.

The same contract formerly counted any older saved analyst recap or ready question
version as current delivery. It now uses the newest-first report/version rows for
the current attempt. A newer unfinished recap remains pending with an explicit
older-report availability message. A newer failed question version needs attention;
earlier saved versions remain available. Current saved outputs still count, source
reuse retains its existing scope, and no output is regenerated, removed or accepted.
This applies to the existing command/meeting/My Work assignment inspector, not a
new Lab dashboard or changed coordinated-assignment authorization.

Validation: 12 focused contract tests, 1,773 full safe backend and 265 frontend
tests pass; Python compilation and production build pass. Actual workspace browser
fixtures use backend-generated synthetic statuses at 390/1280px, covering auth,
new recap pending, latest question failure and complete delivery with retained
history. GET-only, no overflow or browser errors; screenshots inspected. No paid
calls, original changes, active-job mutations or investor decisions.
Logs: /tmp/charlie-T348-{focused,backend,frontend,build,ui}.log.

Read-only live audit: four command inventory entries, three workspaces inspected
(two MDT, one ABT); their collection snapshots are absent, while some saved recap/
question outputs exist. Existing in-progress state remains; do not infer historical
collection completion from those outputs or synthetic scenarios. No inspected live
workspace exercised the new auth/latest-failure branch. Log:
/tmp/charlie-T348-live-before.log. Focused CVS at 02:27 UTC remains queued with zero
source receipts, collection-only true; no end-to-end proof or processing approval.

Next verify exact deployed revision and read-only workspace contracts, preserving
collection evidence and request-specific processing approval gates. Reconcile
actual source receipts when they arrive. Missing historical collection snapshots
must remain explicit rather than inferred complete. All eight acceptance items and
historical valuation reference-schema gap stay open; original Pipeline and backfill
synthesis pause unchanged.

T348 verified production receipt: Render 33c60320924dde74c5c26c1e812d8184073d0d20;
Cloudflare 1c80e868-43e2-46dd-be7b-84ece71d7d09. Hosted JS/service-worker bytes
and HTML T348 marker match. Agent healthy (111.8s heartbeat age), unchanged and not
restarted. Authentication/missing-identity checks include the command workspace;
existing original/library/proposal/note checks pass. Activity unavailable [], same
research/audio truncation and zero full-note inventory. Read-only live workspace
checks after rollout match expected status; no real failure scenario or acceptance
was exercised. Logs: /tmp/charlie-T348-{deploy,verify,live-after}.log. A transient
502 during rollout cleared; no write or paid retry occurred.

Concrete next delivery defect found: all four retained research command rows have
an exact refreshRequestId but no collection entry in the current cloud snapshot.
Read-only local SQLite exact-ID lookups find MDT 0678a3f3-085e-54cd-a04d-fc61a9a161f8
cancelled; MDT 674d1597-fd47-55fe-87b5-cdf7f12f254d, ABT
85b20347-e848-55d8-902b-5ea5324a36a0 and ABT b2714bc9-8cd0-5ae9-b3f6-f28b37b0499e
complete. These are command IDs; their linked refresh IDs were used for lookup.
No source bodies were logged and no Collector instantiated. Current workspace
reports collection pending for missing snapshots, even for these terminal records.
collection_refresh.status retains unresolved work but only the latest 50 terminal
requests; assignment_workspace reads only that rolling snapshot. Log:
/tmp/charlie-T348-snapshot-audit.log.

Next independent engineering: inspect/implement durable exact-request terminal
collection receipts through the existing sync and scoped read path, so rolling
snapshot eviction cannot turn saved historical delivery into waiting work. Preserve
unknown status when no receipt exists; never infer completion from a report or
same-ticker record. Reconcile the four exact local terminal records via the existing
sync only if supported; do not change frozen authorization, create a duplicate
worker, or re-collect originals. Test retention beyond 50, restart/replay and exact
identity separation. Current CVS collection-to-processing proof still waits for
genuine source receipts and request-specific investor processing approval.

## T347 — Edit recovery opens the confirmed immutable revision

Critical-path saved-output repair: full-note edit saves formerly ignored the write
receipt, removed both browser recovery copies and opened the latest revision. A
lost-response replay after another edit could therefore display someone else's
later revision; a follow-up read failure could remove the only local recovery copy.
The existing save now verifies note identity, expected successor revision, draft
status and replay flag, then reads that exact revision and verifies its title/text
before clearing local recovery. Read or receipt failures preserve the frozen edit
identity and text. No alternate revision is selected; supplementary history stays
independent. Navigation while confirmation is outstanding retains the submission.

A definitive write rejection preserves the original baseline in local recovery
before releasing the frozen submission. Recovering an older edit while viewing a
newer note cannot silently turn it into an edit against that newer baseline.
Investor explicitly opens the original revision to compare/copy/correct it; normal
server conflict protection remains. A read failure after a successful write is not
classified as a rejected write. Existing generation/acceptance endpoints and original
Pipeline are unchanged; automatic synthesis remains paused. No backend runtime or
agent change, no paid calls, no live edits or investor acceptance.

Validation: 11 focused frontend tests, 265 full frontend and 1,768 safe backend
tests pass. Actual-component synthetic browser fixtures at 390/1280px verify wrong
receipts/text, failed exact read (including HTTP 409), same-body replay despite a
newer revision, original conflict baseline and navigation during confirmation.
Previous T346 history/read/edit-buffer regression fixtures also pass. No overflow
or browser errors; screenshots inspected. Fixture saves are simulated, never live.
Logs: /tmp/charlie-T347-{focused,frontend,backend,ui,regression,build}.log.

Latest focused live read at 02:13 UTC: CVS running, linked collection queued,
zero source receipts, collection-only true, existing browser worker awake. This is
not a collection/import or approved processing completion. Next verify exact
release and hosted read-only contracts. Then trace genuine collected receipts into
a selected processing proposal when available; processing waits for investor
request-specific authorization. All eight acceptance certifications and historical
reference-schema gap remain open. Do not repeat completed edit/history audits or
expand the dashboard before the connected-journey proof.

T347 verified production receipt: Render ed1044a0886909314c160dafc23278f2c72c1559;
Cloudflare 0000ea10-8f6a-4b80-a039-bf3caa34a4a3. Hosted JS/service-worker bytes
and HTML T347 marker match. Agent healthy (84.4s heartbeat age), unchanged and not
restarted. Read-only original/library/collection/proposal/history/note identity and
authentication checks pass. Activity unavailable [], unchanged research/audio
truncation, zero full-note inventory. Logs: /tmp/charlie-T347-{deploy,verify}.log.
Additional synthetic lost-response/reload test confirms identical edit replay after
newer revisions exist and opens the original revision 2, not latest revision 5;
no live edits, generation or acceptance. Log: /tmp/charlie-T347-lost.log.

Operations compact read reports active collection for Norfolk Southern; this is
worker activity, not a completed CVS receipt. No worker was duplicated or message
sent. Next resume actual collection-to-proposal readiness when receipts arrive.
Full-note exact-read/history/edit recovery audits are complete; do not repeat them.
If awaiting live evidence, assess remaining source-to-output failure presentation
against the existing ledger rather than broadening dashboards. The export path
already receives authentication through app.jsx global fetch; do not misdiagnose
its local fetch call as unauthenticated. All acceptance and historical-schema gaps
remain as documented above.

## T346 — Exact Lab notes remain readable during history outages

Critical-path saved-output repair from the T345 reproduction: the focused full-note
reader formerly withheld an otherwise successful note until its history request
succeeded, and only checked the returned ticker. It now validates exact noteId,
ticker, positive revision, explicitly requested revision and acceptance revision
before displaying content. Missing acceptance is shown as unavailable and cannot
enable acceptance. Mismatched reads retain an explicit error and exact read retry;
no replacement note or revision is selected.

The saved note publishes before supplementary version history. History has its own
loading/error/retry state; retries do not replace the draft or touch local edits.
History pages validate note/company identity, descending revisions and the exact
continuation; failed pages retain their cursor. Scoped component identity plus
request generations prevent late note/history replies from entering another
company/focused note. Read actions are disabled during an exact-note change. Local
unsaved buffers, frozen uncertain-edit requests and their explicit reconcile action
remain intact. No processing, acceptance, mutation endpoint, worker, source policy
or original Pipeline changes; synthesis remains paused.

Validation: seven focused frontend model/buffer tests; actual component fixtures at
390/1280px reproduce and verify history failure/retry, wrong note identity, wrong
requested revision, late note and late history across company changes, local edits
surviving history retry and frozen uncertain-save text remaining read-only. All
fixture requests are GET-only; no overflow or browser errors; screenshots inspected.
Acceptance was never performed. No live full-note rows exist for live saved-note
acceptance; this validation is synthetic and must remain labeled as such.
Full suites: 1,768 backend and 261 frontend tests pass; production build passes.
No Python runtime code changed.
Logs: /tmp/charlie-T346-{focused,frontend,backend,build,ui}.log.

CVS read-only check at 02:02 UTC: linked collection queued, zero source receipts,
collection-only true, existing worker awake. This is not collection or processing
proof. Next: verify exact deployed revision and read-only note/history endpoint
contracts, then continue the genuine collection/import-to-approved-processing
journey when evidence and investor authorization exist. Inspect remaining note
history paging/recovery boundaries with concrete fixtures if live evidence remains
unavailable. All eight live/investor certifications and the historical schema gap
remain open; defer broad dashboard/cosmetic expansion.

T346 verified production receipt: Render 8e52324530236e7892f4316fee41e82f3e06c65a;
Cloudflare 90cb48c4-4c4f-4023-b697-5fce2d69fbe2. Hosted JS/service-worker bytes
and HTML T346 marker match. Agent healthy (3.5s heartbeat age); agent unchanged,
no restart. Read-only authentication, missing-original, collection, proposal and
saved-history guards pass. Exact missing-note refusal and empty-history identity
contract verified without creating a draft. Activity unavailable [], unchanged
research/audio truncation, zero full-note inventory. Log: /tmp/charlie-T346-verify.log.

Additional GET-only component paging fixture passes: an older-history page failure
keeps the note visible; retry requests the same cursor and appends revisions once.
Log: /tmp/charlie-T346-paging.log. This is synthetic proof, not investor acceptance.

Next checkpoint: genuine CVS collection/import and explicit processing approval
remain the critical-path evidence gap (latest read-only snapshot: queued, zero
receipts). Do not repeat completed history paging work or expand the dashboard.
If collection evidence is still unavailable, inspect saved-edit receipt reconciliation
and revision lifecycle for a concrete recoverability defect; preserve uncertain paid
outcomes and investor decisions. All eight acceptance certifications remain open.

## T345 — Saved one-pager links survive an investor edition decision

Critical-path delivery audit found that AssignmentReview always called the pending
preview endpoint for a recovered edition. That endpoint correctly refuses decided
editions, so an eventual investor acceptance would break the saved-output link even
after T344 repaired accepted recovery rendering. A new exact-edition read-only /view
route resolves that edition's retained decision under the existing shared locks:
pending stays pending, accepted uses validated accepted evidence, rejected is refused
with an explicit reason. It never selects a newer edition or changes the accepted
head. Existing pending-preview and accepted-export restrictions remain intact;
source bytes, usage policy, report/baseline and decision integrity are rechecked.

AssignmentReview uses the stable route, validates edition/assignment/report/ticker/
layout/status before showing or downloading HTML, and shows pending vs accepted
status. Refresh saved version is read-only. Response state is keyed to its exact
request; an old page cannot be shown/downloaded after company or tab changes, and
late responses cannot overwrite the next selection. Read failures/rejections remain
visible with retry. No processing, acceptance, schema migration, collector, paid
call or thesis change is added. Original Pipeline and backfill pause unchanged.

Validation: 33 focused backend edition tests and 7 focused frontend tests. Disposable
PostgreSQL tests cover pending-to-accepted reads, historical accepted editions after
a successor, rejected versions, scoped identity, no read commits/schema creation,
source/decision drift, complete recovery-layout transitions and unchanged research.
Synthetic component checks at 390/1280px cover pending/accepted refresh, rejected and
mismatched replies, delayed company switches, tab switching, disabled stale download
and GET-only/no-overflow behavior. Screenshots inspected. All acceptance transitions
are synthetic; no live decision was recorded.
Full safe suite: 1,768 backend and 256 frontend tests pass; Python compilation
and production build pass.
Logs: /tmp/charlie-T345-{focused,frontend-focused,backend,frontend,build,ui}.log.

Next: verify the exact deployment and existing ABT pending edition through the new
stable route. CVS at 01:43 UTC remains queued, zero source receipts; this is not
live collection-to-processing proof. After genuine collection/import and explicit
processing authorization, trace that assignment into saved review outputs. While
waiting, inspect full Lab note exact-read versus history availability and revision
identity handling with failure fixtures before changing it. No live full-note rows
are present to claim acceptance. Historical reference schema and all eight acceptance
certifications remain open; broad dashboard work stays deferred.

T345 verified production receipt: Render c2076cdc4ec420ba430fa29a40d8c3833b202cc4;
Cloudflare 3d34748b-7547-4216-bdef-1d1ee177c382. Hosted JS/service-worker bytes and
HTML release marker match. Agent healthy with 87.5s heartbeat age; no agent source
change/restart. Read-only authentication/source/proposal/history guards pass. Activity
unavailable [], unchanged research/audio truncation and zero full-note inventory.
Logs: /tmp/charlie-T345-{deploy,verify}.log.

Live ABT saved edition 6a8c989e-4ca2-45e8-8b57-273480bb31bd opens through /view
with HTTP 200, exact assignment/report/ticker identity, pending status and private
no-store caching. HTML is byte-identical to the T344 saved pending preview; no
research wording or decision changed. Unauthenticated view is refused. Log:
/tmp/charlie-T345-live.log. Accepted transitions remain synthetic-only; no live
investor or full end-to-end acceptance occurred.

Next actionable engineering defect reproduced during rollout, not yet fixed:
`src/pipeline-lab-note.jsx` focused-read effect waits for version history before
showing a successful exact note. A history outage hides the saved note. It also
checks ticker but not returned noteId; a synthetic different note from the same
company is displayed. Reproduction uses actual component with GET-only isolated
fixtures: /tmp/charlie-note-followup-entry.jsx, /tmp/charlie-note-followup.py and
/tmp/charlie-note-followup.log. Fix exact note/revision identity validation and
independent history availability; retain local unsaved/uncertain-edit buffers, block
late selection responses and never infer acceptance. No live notes exist to claim
this failure occurred in production. Do not repeat discovery; use these fixtures.
Continue checking genuine collection/import readiness without duplicating Operations.
All eight live/investor acceptance certifications and permitted historical-reference
schema remain open. Docs-only receipt uses [skip render]; inherited dirt preserved.

## T344 — Recovery edition exports retain the actual review decision

Saved-output audit found that the recovery layout was available on the accepted
export route but required every claim to remain pending_editorial. A validated
accepted edition therefore failed rendering. Recovery now requires the existing
validated typed edition context, matches the claim origin to pending vs accepted,
and renders the shared print-visible status/decision notice. No acceptance is
created, inferred or applied; thesis approval remains separate. Original research,
selected correction statements and exact-byte/policy gates are unchanged.

Removed fixed template assertions of end-2027 scenarios, eight reviewed originals,
six monitoring tests and a dividend convention. The source count is from the saved
report; scenario statements retain their own periods and qualifications. Discovery
window is explicitly separate from longitudinal analytical scope. The expanded
source register uses the existing frozen byte-matched provenance/coverage helper;
legacy unknown metadata stays unknown and current library metadata is not substituted.
This repairs output fidelity and eventual accepted delivery, not the live processing
approval gap. No broad dashboard or collector changes; synthesis remains paused.

Validation: 24 focused edition/render tests; 1,763 safe backend tests; 254 frontend
tests; Python compile and production build. Replaced shallow mocked recovery tests
with six real synthetic edition-adapter tests covering pending/accepted rendering,
unchanged originals, missing or tampered contexts, restricted/changed bytes,
scenario order, escaping, missing corrections and frozen extraction limits. Isolated
390/1280px pending and accepted renders pass overflow and print-visible black Calibri
status checks; screenshots inspected. Accepted decisions exist only in synthetic
fixtures. Live read-only ABT pending recovery preview returns 200 and confirms old
hardcoded wording/no provenance before release; no approval or generation performed.
Logs: /tmp/charlie-T344-{focused,backend,frontend,build,ui,live-before}.log.

Next: verify exact deployment and re-read the same ABT pending preview; inspect
current CVS collection receipts without waking the coordinator. Continue the selected
processing journey when genuine collection and investor authorization exist. Do not
mark any of the eight acceptance certifications complete. Historical valuation still
requires the documented permitted schema/security/currency evidence.

T344 production verified: Render 8d22fa3a3fa610bdd5f5444a4aa32749f5289337;
Cloudflare f78f27da-b52b-4927-99ac-8aabb832018d. Hosted JS/service-worker bytes
and HTML marker match. Agent healthy, 10.3s heartbeat age; agent unchanged and not
restarted. Read-only authentication, original/proposal scope and saved-history guards
pass. Activity unavailable [], retained research/audio truncation, full-note count 0.
Verification: /tmp/charlie-T344-verify.log. Backend briefly returned 502 during rollout,
then exact revision and authenticated reads passed; no paid call was attempted.

Live ABT same pending edition 6a8c989e-4ca2-45e8-8b57-273480bb31bd returns 200
with correct pending label and eight source-provenance entries. Browser checks at
390/1280px confirm no horizontal overflow, expanded register, print-visible status
and identical main/scenario claim text to the pre-release preview. Accepted export
is synthetic-tested only; no real edition decision was made. Private HTML/screenshots
remain outside repo in /tmp/charlie-T344-private. Safe logs:
/tmp/charlie-T344-live-{before,after,ui}.log.

CVS read-only check at 01:36 UTC: assignment running, linked collection queued,
zero source receipts, collection-only true, snapshot two seconds old; existing worker
reports awake. This is not completed collection or processing evidence. All eight
acceptance certifications remain open. Next critical-path action: inspect exact
collection/import receipts and readiness of the existing selected processing proposal
when available, then trace the genuinely investor-authorized generation to saved
review outputs. While that external dependency remains, audit existing saved draft
review/version links against immutable source/edition identities; repair only demonstrated
defects. Keep broader dashboard expansion deferred and automatic synthesis paused.
Docs-only checkpoint uses [skip render]; unrelated files and inherited handoff edits
remain untouched.

## T343 — One-pager data and rendering failures retain independent outputs

Critical-path partial delivery: optional one-pager public fundamentals retrieval
and local HTML rendering previously stopped all later outputs. After the common
original/source/report gates succeed, retrieval failure now records a visual-only
error and does not render a data-less substitute one-pager. Other explicitly
requested drafts can proceed. A local rendering exception similarly records an
output-specific safe error and allows later derivatives to finish. Private exception
bodies are not exposed. Database/store failures remain outside the rendering catch.

Explicit resume retries missing outputs and reuses saved report/note identities;
saved artifacts and thesis drafts are not recreated. A saved visual artifact does
not cause another public-data fetch. The parent remains attention while any output
fails; thesis errors retain first position for the bounded quality-repair gate.
Collection-only, source-hash, shared-research, stop and provider-ambiguity gates
are unchanged. No additional generation is authorized and no automatic synthesis
setting or accepted research is changed. Original Pipeline and Mac agent unchanged.

Validation: 53 focused assignment tests, 1,759 full safe backend tests, 254 frontend tests,
Python compilation and production build. Isolated tests cover no visual fallback,
retained independent drafts, public-data retry, missing-only rendering, frozen
note replay, mixed thesis/visual errors, private-error redaction and shared-report
attention blocking all output work. Actual component fixtures at 390/1280px show
partial saved outputs, per-output errors, retained full-note destination and no
false one-pager preview or overflow. Screenshots inspected. Synthetic providers
and isolated PostgreSQL only; no paid QA or investor approval.
Logs: /tmp/charlie-T343-{focused,backend,frontend,build,ui,deploy,verify}.log.

Next: verify exact deployment and inspect genuine collection/import receipts. While
live evidence is pending, inspect source-only completion's filename-only lookup for
ambiguous same-name records: verify exact source identity/hash and prevent false
availability claims without modifying originals. Prove any defect with isolated
fixtures before changing behavior. Continue the existing selected-processing
handoff; no wider dashboard or second collector. Historical schema, real approved
processing and all eight investor/live acceptance certifications remain open.

T343 production verified: Render 26507e09c179198f1d55b7503c9195c84084c04a;
Cloudflare 39b585dc-f619-4dcf-9fe2-2638d1b24d79. Exact hosted JS/service-worker
bytes and HTML marker match. Agent healthy at 0.4s; unchanged source, no restart.
Read-only source/proposal authentication and scope guards pass. Activity has no
unavailable dependencies, unchanged research/audio truncation and zero full-note
rows. Verification: /tmp/charlie-T343-verify.log. No live paid generation or investor
acceptance was performed. Operations is active and reports 3M browser source
screening; that message is not a completed download/import receipt.

Follow-up inspection resolves the speculative duplicate-filename concern: production
schema app_v3.py defines UNIQUE(ticker,filename), whereas the small assignment test
fixture omits that constraint. No demonstrated live ambiguity or schema drift was
found; do not spend another release “fixing” fixture-only duplicate rows. Collection
completion already consolidates receipts by filename, and proposal inventory also
fails closed on ambiguous identities. No production schema/data changes made.

Next: inspect genuine existing collection receipts and selected processing readiness,
then trace saved output links/review once request-specific processing is authorized.
While waiting for external evidence, continue bounded real saved-output quality and
source-provenance audits against the established one-pager acceptance checklist;
repair demonstrated delivery defects rather than inventing another orchestration
layer or cosmetic milestone. Historical reference-schema and all eight live/investor
acceptance certifications remain open. Docs-only receipt uses [skip render]; unrelated
runtime files and inherited handoff changes preserved.

## T342 — Independently requested full notes survive derivative failures

Critical-path source-to-output repair: a meeting-prep or thesis-derivative ValueError
previously stopped the coordinator before an explicitly requested full Lab note was
enqueued. The note uses the verified originals and frozen note plan independently;
it now reaches the existing deterministic note service even when those derivatives
need attention. No additional output is selected or authorized. Collection-only,
original-hash/source-preparation checks and shared-report completion still gate
processing. Event/thesis scope and accepted research are unchanged.

Meeting, thesis and full-note errors remain separate in outputErrors. Thesis errors
remain first for the existing bounded repair path. A queued note with another failed
output leaves the parent in attention and points to its exact saved job for current
status; it does not auto-retry failed derivatives. Explicit resume reconciles the
same note identity/plan and retains completed outputs. Full-note service failures
without a child receipt are visible in delivery/recovery UI, never shown as saved.
Existing deterministic enqueue and ambiguous-provider fences remain in force.
No live generation, approval or backfill-synthesis setting was changed for QA.

Validation: 47 focused assignment tests, 1,747 full safe backend tests, 254 frontend
tests, Python compilation and production build pass. New fixtures cover independent
note delivery, queued-note/parent-attention behavior, explicit recovery with frozen
inputs, combined failures, thesis repair ordering, unavailable note service and
original-hash rejection before dispatch. Actual component fixtures at 390/1280px
verify saved-note links, missing-receipt errors and no overflow; screenshots checked.
The first browser assertion used “Meeting prep” instead of the existing “Meeting
questions” label; corrected the fixture and all four final cases pass. Synthetic
providers/isolated PostgreSQL only; no live approval or end-to-end proof.
Logs: /tmp/charlie-T342-{focused,backend,frontend,build,ui,deploy,verify}.log.

Next: verify exact deployment, inspect genuine collection/import and processing
readiness without creating a second collector or approving generation. Further
independent delivery audit: visual-fundamentals retrieval and HTML derivative errors
still precede other outputs; distinguish shared-input failures from output-local
failures before changing their recovery. Preserve existing saved drafts and explicit
retry. Historical-reference schema and all eight acceptance certifications remain
open. Agent unchanged; no restart required. Original Pipeline remains unchanged.

T342 production verified: Render d8970eeb6c1847b52d55b5be6cebc9c59a01fe3d;
Cloudflare ad240e92-c611-4602-b408-f50a7a1fcc61. Exact hosted JS/service-worker
bytes and HTML marker match. Agent healthy at 2.8s; unchanged source, no restart.
Read-only source/proposal authentication and scope guards pass. Activity has no
unavailable dependencies, unchanged research/audio truncation and zero full-note
rows. Log: /tmp/charlie-T342-verify.log. No production note was generated or approved
for validation. Existing Operations reports active McKesson browser collection;
that progress message is not proof of completed download/import, and no message
or second collector was dispatched from this engineering chat.

Next substantive repair to investigate: isolate output-local one-pager public-data
failures from other approved outputs while retaining a blocked visual result and
explicit retries. Confirm with isolated regressions before changing recovery;
shared source/report failures must still block all generation. Continue observing
CVS original/import receipts and actual T340 worker adoption. Live connected-journey,
investor acceptance and historical-schema gaps remain open. Docs-only checkpoint
uses [skip render]; inherited dirty handoff content and runtime files preserved.

## T341 — Collection controls stay responsive during slow file and job work

Critical-path collection reliability: the existing Mac collection-control sync ran
inside the manifest loop, after original uploads, and could be delayed by startup
inventory, iCloud reads or synchronous jobs despite a healthy heartbeat. It now
has one serial daemon lane in the existing agent, started before startup inventory.
The manifest-loop call is removed. Sync waits 60 seconds after each attempt,
never overlaps itself, retries failures and responds promptly to shutdown waits.
Existing command receipts, ledger locks, source policy and cloud snapshot behavior
remain unchanged. Each attempt owns its SQLite connection; exception logs expose
only the error type. This is not a second browser collector or orchestrator.
No downloads, claims, paid processing, approvals or auto-synthesis settings changed.
Network/ledger failures still produce stale reporting; no uninterrupted-service
claim is made. In-flight HTTP calls retain their existing bounded timeouts.

Validation: 25 focused tests, 1,735 full safe backend tests, 252 frontend tests,
Python compilation and production build pass. Isolated scheduling fixtures prove
control delivery while a file lane is blocked, single-attempt execution, shutdown,
retry cadence and private-error redaction. Structural coverage verifies one sync
call site and startup ordering. No production command was created for QA.
Logs: /tmp/charlie-T341-{focused,backend,frontend,build,deploy,verify}.log.

Before release the collection snapshot was fresh again, CVS remained queued,
and the local ledger had zero attempt receipts. T340 worker adoption and genuine
CVS collection/import still need evidence. Next: verify deployment/agent restart
and fresh control snapshots, then inspect actual originals and selected processing
readiness. No live journey, investor acceptance or eight-priority completion is
claimed. Historical-reference schema remains open; backfill synthesis stays paused.

T341 production verified: Render aa8f00631422d0cd85065df72d79b9b927b98217;
Cloudflare c6b448dd-7082-45bf-af28-8e8a92942b54. Exact hosted JS/service-worker
bytes and HTML marker match. Agent restarted with the prescribed launchctl command
after read-only checks found zero running pipeline jobs and zero live transcription
jobs; stderr confirms the new control lane and later heartbeat startup. A fresh
snapshot at 00:49:21 UTC arrived during startup before the 00:50:13 UTC heartbeat
thread. Deployment temporarily returned HTTP errors; sync retained retry behavior.
Agent health verified at 22.8s. Activity unavailable=[], unchanged truncation, zero
full-note inventory. Verification log: /tmp/charlie-T341-verify.log. The verifier's
initial local import-path error was corrected with PYTHONPATH=. before this run.

CVS remains queued with no assignment source receipts; local attempt-receipt count
is still zero, so Operations adoption of T340 is not demonstrated. No browser claim,
queue reorder, research dispatch or investor decision was made here. Next inspect
fresh collection reporting and actual worker receipts. While live collection is
pending, audit the existing assignment output-failure path: meeting/thesis derivative
errors currently precede full-note enqueueing. Determine whether independently
approved full-note delivery is unnecessarily blocked; preserve saved partial outputs,
provider ambiguity fences and explicit approval. Do not widen the shared dashboard
or claim live acceptance. Docs-only receipt uses [skip render].

## T340 — Recover an interrupted collector claim without taking another turn

Critical-path collection recovery: a repeated bare claim returns null while an
existing lease is active, even when that lease belongs to the caller's interrupted
attempt. Operations' recent record includes claim/context-compaction/repeated-claim
turns with no browser collection; it does not establish the original interruption
cause. CVS's released legacy lease and fair queue position are not altered here.

Added optional stable --attempt-id to the existing collection_refresh claim command.
The local receipt, original lease and fair turn commit atomically. Repeating the
same attempt/target returns only its still-active, still-authorized lease and current
progress. Recovery does not enqueue due work, renew expiry, consume another turn,
change frozen source scope or dispatch research. Null receipts remain null. Changed
targets, expired/released/cancelled/reassigned leases and paused scheduled policies
are refused; the existing explicit manual-policy exception remains. Concurrent
processes cannot create two claims for one attempt. A receipt-write failure rolls
back claim/turn mutations. Owner tokens stay private and out of cloud snapshots.

The existing Operations runbook now directs the collector to use the automation ID,
heartbeat timestamp and attempt number, retaining that identity through response loss
or compaction. No duplicate worker, scheduled task, API entitlement or orchestrator.
No automation schedule or existing live request was changed. Old claims lack receipts
and cannot be retroactively adopted. Real worker adoption/recovery still needs
observation; this change is not proof that browser collection is now uninterrupted.

Validation: 51 focused tests, 1,730 full safe backend tests, 252 frontend tests,
Python compilation and production build pass. Temporary-ledger tests include real
CLI replay, independent concurrent processes, restart/lost-response recovery, fair
queue order, null receipts, token privacy and atomic rollback. No production claim,
lease renewal, queue reorder, source download, generation or approval was used for QA.
Logs: /tmp/charlie-T340-{focused,backend,frontend,build,deploy,verify}.log.

Next: verify exact release, then observe Operations using the receipt protocol and
inspect genuine CVS original/import progress. No live end-to-end or investor
acceptance is claimed; historical schema and all eight acceptance certifications
remain open. Backfill synthesis remains paused. Agent source and original Pipeline
unchanged; no restart required. Local CLI loads the updated module on invocation.

T340 production verified: Render f5c5ee64c43c84832f00d397bbe1528f14ac4aac;
Cloudflare 9b25e355-7105-4d56-8d9c-21c2e99867d1. Exact hosted JS/service-worker
bytes and HTML marker match. Agent healthy (1.2s), no restart required. Read-only
source/proposal authentication and scope checks pass. Activity has no unavailable
dependencies, unchanged research/audio truncation and zero full-note rows.
Verification: /tmp/charlie-T340-verify.log. Local claim recovery is proven only
with isolated CLI/concurrency fixtures; no live claim was made for validation.

Post-release read-only local ledger has the new table but zero attempt receipts:
Operations adoption is not yet demonstrated. Latest cloud snapshot reports CVS
queued at position 51 with four pending searches and zero source receipts, but is
199 seconds old and therefore stale under the 180-second collection threshold.
Do not present that position as current or treat healthy agent heartbeat as fresh
collection delivery. Next: verify fresh collection sync and receipt-protocol use by
the existing worker, then follow genuine CVS original/import receipts into selected
processing approval. No live queue, owner, source or approval was changed here.
Live journey, investor acceptance and historical schema remain open. Docs-only
receipt uses [skip render]; unrelated dirty files preserved.

## T339 — Event debriefs retain event-specific evidence from the saved report

Critical-path purpose separation: event summary-note derivatives previously reused
whole-stock summary sections, dropping saved earnings/results, expectations and
follow-up questions. New event debriefs organize supported frozen-report claims
into developments/context, results/expectations, potential implications, risks/
uncertainties and follow-up/monitoring. Existing citation identity, passage-match
and review checks remain required. No estimates, comparisons, model calls or thesis
changes are added. Historical context is not mislabeled as occurring on event day.

Event headings distinguish the identified event date from collection/context dates
and omit the stock-wide investment horizon. Thesis-like source fields are labeled
potential implications requiring a separate proposal and investor approval. Report
field order keeps result labels/values together independent of citation arrival
order. Missing supported coverage stays explicit; a bounded 40-field section
reports omissions and directs the investor to the saved full report. This is an
output-display bound, not a collection or processing-source limit. Full original
hashes, frozen source roles/dates and extraction limitations remain available.
Legacy/longitudinal layouts and already stored artifacts are not rewritten.

Validation: 54 focused tests, 1,716 full safe backend tests, 252 frontend tests,
Python compilation and production build pass. Before-change synthetic regressions
reproduced omitted event evidence. Final tests cover missing/mismatched/rejected
claims, no inferred consensus, citation order, disclosed display omissions, escaping,
legacy compatibility and immutable inputs. Phone/desktop synthetic HTML checks at
390/1280px cover populated/empty event notes, source appendix and readable black
Calibri text with no overflow; screenshots inspected. One new ordering assertion
initially matched CSS 1100px instead of a claim value; corrected to rendered claim
markup and reran focused/full suites. No live research or investor approval.
Logs: /tmp/charlie-T339-{before,focused,backend,frontend,build,ui,deploy,verify}.log.

Next: verify exact hosted release, then inspect CVS's existing collection/import
receipts. Latest read moved from queued to collecting; all four search tasks still
pending, no completed originals or processing readiness claimed. Continue the
selected-source proposal handoff when real receipts arrive. Shared dashboard
expansion waits for connected-journey proof. Historical-reference schema and all
eight live/investor acceptance certifications remain open. Backfill synthesis
remains paused. Agent and original Pipeline unchanged; no restart required.

T339 production verified: Render 3416776232b865a46af11dda08e41957a2ab5e45;
Cloudflare 827a3aa7-a549-490a-851b-67fd053836a9. Exact hosted JS/service-worker
bytes and HTML marker match. Agent healthy (4.0s), no restart required. Read-only
source/proposal authentication and scope guards pass; Activity has no unavailable
dependencies, unchanged research/audio truncation and zero full-note rows. Event
note content/layout is synthetic proof; no live note was generated or accepted.
Verification: /tmp/charlie-T339-verify.log.

Material collection checkpoint: CVS briefly reported collecting, then returned to
queued at position 53 of 53 (snapshot age 2s), all four searches pending and zero
saved assignment-source receipts. Its saved issue reports that the prior worker
turn was interrupted before browser collection and its lease released for the next
scheduled wake. This explains requeueing, not the underlying interruption cause.
Read-only code inspection confirms fair-turn order advances when a lease is claimed,
so this unstarted claim moved behind unclaimed work; no collection progress occurred.
No claims, retries, cancellations or Operations messages were sent here.

Next critical action: inspect evidence for the interrupted collection turn and
consider bounded recovery for unstarted attempts without removing fair-queue or
single-worker safeguards. Do not launch a second collector or silently reorder
live work. When existing Operations produces original/import receipts, complete the
selected evidence proposal handoff without approving paid processing. Keep live
journey/investor acceptance and historical schema gaps explicit. Docs-only receipt
uses [skip render]; unrelated dirty files preserved.

## T338 — Durable stop intent and verified child-stop receipts

Critical-path job recovery: assignment Stop previously ignored a rejected child
research stop and could report success while the child kept running. Stop now
persists an attention-state intent before contacting children, fencing future
coordinator dispatch and explicit Resume even across a lost response or restart.
The parent is cancelled only after a valid child stop acknowledgement, or a scoped
read confirms the report already complete/missing. Error text is not evidence.
Malformed receipts, unavailable services and exceptions retain an unresolved stop;
retry reconciles the same child identities without submitting or resuming research.
Full-note fencing and durable collection cancellation still run when report-stop
confirmation fails. In-flight provider calls may finish; no refund/cancellation of
an already running call is claimed. Saved artifacts and originals are preserved.

The existing assignment controls hide Resume for unresolved stop intent and offer
Retry Stop confirmation. No new orchestration, approval or dashboard is introduced.
Validation: 41 focused assignment tests, 1,709 full safe backend tests, 252 frontend
tests, Python compilation and production build pass. Isolated phone/desktop checks
(390/1280px) cover failed stop, retry, confirmed state, retained output links and no
resume option or overflow. Screenshot inspected. Backend fixtures cover lost and
malformed receipts, scoped complete/missing child reads, unavailable note integration,
child exceptions and saved-output retention. No live stop or paid run was used.
Logs: /tmp/charlie-T338-{focused,backend,frontend,build,ui,deploy,verify}.log.

Next: verify exact production revision, then continue the existing CVS source-to-
processing handoff when genuine receipts arrive. Latest read remains queued at
position 2 with four searches pending; this is not evidence of collection or live
end-to-end completion. Investor acceptance, historical-reference schema and the
live authorized processing journey remain open. Pre-release audio inventory empty;
Activity has no unavailable dependencies but retains research/audio truncation.
Agent code unchanged; no restart needed. Backfill synthesis remains paused.

T338 production verified: Render b70921c723b6967b1792f0059eed799fdace62ac;
Cloudflare 3cba5fc0-d1ef-423b-8b74-87839a491195. Exact hosted JS/service-worker
bytes and HTML marker match. Agent healthy (110.4s), no restart required. Read-only
source/proposal authentication and scope guards pass; Activity has no unavailable
dependencies, unchanged research/audio truncation and zero full-note rows. A transient
backend 502 during deployment cleared before exact-revision/read-only checks passed.
No live stop was sent: cancellation recovery is isolated synthetic proof, not a
real provider outcome. Verification: /tmp/charlie-T338-verify.log.

Latest read-only CVS snapshot (age 4s when read) is queued at default position 1;
all four searches remain pending. Queue movement is not source evidence. Next:
inspect existing collection original/import receipts when available, then connect
the selected evidence to a proposal without approving processing. Continue substantive
recovery/delivery work while external evidence is pending; shared dashboard expansion
still waits for connected-journey proof. All eight acceptance certifications remain
open. This docs-only receipt uses [skip render]; unrelated dirty files preserved.

## T337 — Keep older processing proposals and uncertain save receipts reachable

Critical-path handoff recovery: the proposal list previously returned only the
latest 50 records without exposing truncation. Older pending/dispatched proposals
and an unresolved save receipt could disappear from the existing approval screen.
Added scoped, read-only cursor pages with deterministic timestamp/identity ordering,
explicit older-history controls and exact request-ID lookup for submission recovery.
Foreign/malformed cursors are rejected; exact reads cannot cross company/collection
or job stage. Bounded pages and exact lookup spend no credits and never dispatch.

The existing review screen retains loaded proposals on page failure, retries the
same cursor, merges duplicate receipt identities and preserves saved-output links.
Exact receipt failure keeps server rows visible and the unresolved local submission
intact while blocking unsafe actions. Late refresh responses cannot clear newer
choices. Existing purpose separation, source/baseline rechecks and explicit
processing/investor approval remain unchanged; no broad dashboard expansion.

Validation: 59 focused backend tests, 1,697 full safe backend tests, 252 frontend
tests, Python compilation and production build pass. Synthetic actual-component
checks at 390/1280px cover 56-record paging, retained failed-page retry, older exact
save recovery, exact-read failure, deduplication, saved output links and late reads
preserving newer drafts. GET-only fixtures; phone screenshot inspected, no overflow
or browser errors. Pre-deploy audio inventory empty. No live proposal, approval,
collection, original import or paid generation was performed for QA.
Logs: /tmp/charlie-T337-{focused,backend,frontend,build,ui,deploy,verify}.log.

Next: verify production, then inspect the existing CVS collection for genuine
original/import receipts. Latest pre-work snapshot still queued, default position 3,
all four searches pending; no collection completion is claimed. Move completed
collection into the selected processing proposal without approving generation.
Keep live/investor acceptance and historical-reference schema gaps open; continue
independent engineering when external evidence is pending. Agent code unchanged;
no agent restart required. Original Pipeline and backfill synthesis pause preserved.

T337 production verified: Render 85c5777cd4ae489efe107bfbefd642bc84e28ca7;
Cloudflare 3d4b3e40-d111-4385-a5a5-e3ba29b7daa1. Exact hosted JS/service-worker
bytes and HTML marker match. Agent healthy (12.7s), no restart needed. Read-only
authentication and completed-collection prerequisite checks pass for exact proposal
lookup. Successful multi-page/exact proposal history is proven with isolated
synthetic records, not a live completed source-only assignment. Activity reports no
unavailable dependencies, unchanged research/audio truncation and no full-note rows.
Verification: /tmp/charlie-T337-verify.log. No processing/acceptance was authorized.

Post-release collection snapshot is 121 seconds old: CVS remains queued, default
position 2 of 54 eligible requests with one occupied slot; four searches pending.
No completed source pack or processing readiness is claimed. Next: inspect CVS's
existing preserved-original and import receipts when Operations finishes; use the
linked proposal handoff without generation authorization. Until then, continue
independent demonstrated delivery/recovery repairs, preserving the live/investor
acceptance and historical schema gaps. This documentation-only receipt uses
[skip render] to avoid another backend restart; unrelated dirty files preserved.

## T336 — Fence uncertain automatic audio/text uploads across restarts

Priority-1 job recovery: the SUMMARIES watcher previously removed failed/missing
jobs and transport failures from its in-memory seen set, allowing paid re-uploads.
A durable local SQLite receipt now reserves endpoint/content hash before POST,
records a valid returned job ID, and resumes only read-only status polling after
restart. Lost/malformed responses, HTTP errors, failed/missing jobs and poll timeout
hold for review. Concurrent same-byte reservations permit only one upload; late
errors cannot overwrite completion or change a saved job identity. Receipts contain
hashes/identities/status only, not source bodies or credentials; file mode is 0600.

Legacy safety: files already present when the agent starts without a reliable
receipt are held for review, even if saved history is empty (older text jobs could
have spent credits without a persisted row). Files newly observed during normal
operation also require a successful bounded exact-filename history read; any prior
job or truncated/unavailable history blocks automatic dispatch. Existing submitted
receipts resume read-only polling. Text intake now mirrors its starting job before
launching the worker. This does not establish a provider outcome or global
idempotency for manual uploads; no ambiguous attempt is automatically retried.

Original preservation: matching Processed filenames are no longer deleted during
scans. Completion checks the exact current file hash and refuses to overwrite an
existing destination. Recovery alerts show the hold reason, original-preservation
instructions, known job identity and a read-only link to saved summaries. Alert
notification is attempted at most once per receipt; a lost cloud alert remains in
the local recovery ledger/log, not evidence of successful delivery. No retry button
or processing authorization is added. Source-change reload waits for active upload
threads as well as synthesis; persisted submitted jobs can resume after reload.

Validation: 19 focused synthetic tests, 1,695 full safe backend tests, 250 frontend
tests, touched Python compilation and production build passed. Tests cover lost
responses/restarts, concurrency, malformed receipts, old/unavailable history,
legacy startup holds, failed/missing saved jobs and changed/colliding originals.
Actual recovery-alert fragment at 390/1280px: readable guidance, saved identity,
summary navigation only, no network/mutation or overflow; phone screenshot checked.
Pre-deploy read-only audio inventory contains one completed job and no active jobs.
No real file was processed for QA, no investor action or paid retry was performed.
Logs: /tmp/charlie-T336-{focused,backend,frontend,build,ui,deploy,verify}.log.

Next: verify exact production release, restart/reconcile the existing Mac agent at
an idle boundary, and verify the read-only history contract. Then return to the
existing CVS collection receipt -> selected processing proposal -> explicit user
processing -> saved output/review critical path. Operations owns collection; do
not duplicate its worker. Live processing/investor acceptance, historical reference
schema and eight-priority acceptance remain open. Original Pipeline and backfill
synthesis pause are unchanged.

T336 production verified: Render 249f8eb16aa55b54a0d9d752f46695beb45ee995;
Cloudflare 86b12dfc-5214-4ed1-aa5a-e029bbbed7cc. Exact hosted JS/service-worker
bytes and HTML marker match. Read-only history endpoint authentication, no-store
response, empty inventory and existing persisted completed-job/summary receipt
passed after backend restart. No model call, upload, approval or source body read.
Activity has no unavailable dependencies; its existing research/audio truncation
remains and full-note rows remain zero. Initial rollout 502s cleared. Initial agent
health check was stale; it is not treated as successful validation.

After confirming no current audio jobs or agent synthesis/upload dispatch since
startup, performed the prescribed local-agent kickstart. The new process completed
its startup inventory, started its heartbeat and reported healthy at 4.5 seconds.
Restart log contained no traceback, paid upload start or synthesis dispatch.
Verification: /tmp/charlie-T336-verify-confirmed.log and
/tmp/charlie-T336-agent-verify.log; UI fixture and preflight evidence remain above.
Documentation receipt uses [skip render] to avoid another backend restart.

Fresh post-restart collection snapshot (32 seconds old) has CVS queued at default
position 3 of 55 eligible requests with one occupied slot; all four saved searches
remain pending. Queue movement is not source collection or end-to-end evidence.
Next action: inspect the existing CVS request for genuine preserved-original/import
receipts when Operations completes it, then exercise the linked source-selection/
processing-proposal handoff without authorizing generation. Keep the live investor
approval/accepted-output gap open; continue demonstrated independent engineering
repairs while waiting. Do not repeat T336 or duplicate collection work.

## T335 — Explain collection queue eligibility and occupied slots

Critical-path diagnosis used a read-only SQLite connection, not a collector claim:
CVS request 9f7ced1d-7b7a-42d1-9747-6e51f0cfff4d (assignment
6cdf8f71-0e5c-49c4-838a-525c0731a105) is manual, enabled, eligible and
unclaimed (fair turn 0). At 23:06 UTC it ranked 7 of 56 in the default eligible
order; HUM held an unexpired collecting lease. CVS's four searches remain pending.
This explains the occupied slot and queue position, not why earlier targeted
worker turns selected other requests. No scheduling defect or import failure was
established. Do not disrupt HUM or duplicate the Operations browser worker.

Added a read-only queue diagnostic projection to existing Mac collection snapshots:
eligible/default position, occupied slot (bounded public request/ticker/lease metadata),
paused policy, missing policy, attention, and unexpired/expired lease distinctions.
It uses the existing claim query's ordering/eligibility without claiming, changing
fair turns, renewing leases or exposing owner tokens/config/source bodies. Explicit
worker targets may differ; no ETA or exhaustive collection-progress claim.
Charlie Collection requests shows these explanations with snapshot time, stale/
missing/inconsistent fallback and a warning when reported leases have since expired.
Existing old agent snapshots remain usable with an explicit diagnostic-unavailable
message. Scheduling, original Pipeline, automatic synthesis and approval rules unchanged.

Validation: 37 focused collection tests, 1,676 full safe backend tests, 250 frontend
tests, Python compilation and production build pass. Synthetic actual-component
390/1280px checks cover eligible/paused/missing-policy/active/stale/legacy states,
company filtering and saved task visibility, with no network or mutations. Phone
screenshot inspected; no overflow/browser errors. Read-only live diagnostic query
matched CVS's default position and active HUM lease with zero DB changes.
Logs: /tmp/charlie-T335-{focused,backend,frontend,build,ui,deploy,verify}.log.

Release preflight found historical audio-orphan warnings after prior backend
restarts; the current read-only /api/transcription-jobs check returned no in-memory
audio jobs. Do not infer those prior paid outcomes or retry them. Reload the existing
Mac agent dependency at an idle boundary and verify new queue fields reach the cloud;
never restart the browser collector or alter its lease to exercise diagnostics.

Next: verify production and the fresh Mac diagnostic snapshot. Then inspect the
Operations worker's retained claim/task metadata to determine whether explicit
request targeting explains CVS's prolonged wait; no external messaging, new worker,
claims or retries here. Preserve the live authorized processing/investor proof gap.

T335 production verified: Render 5f7ff7c9128de5b31c9684aa4f647effbb80d50e;
Cloudflare c35290e3-bf42-4356-961d-1d8e79489c09. Exact hosted JS/service-worker
bytes and HTML marker match; auth/identity guards pass. Agent health ok (1.3s).
Activity has no unavailable dependencies, unchanged research/audio truncation,
CVS running and zero full-note rows. Existing agent picked up the dependency via
its idle source-change reload at 19:08:59 Eastern; only agent file mtime was touched,
its contents are unchanged. No forced kickstart or browser collector restart.

Fresh hosted snapshot at 23:11:41 UTC confirms queueState reached Charlie: CVS
remains queued, now default position 6 of 56 eligible requests while IQV holds the
slot. Prior HUM lease was left intact. Read-only inspection of Charlie Operations
confirmed real HUM collection work and an ordinary default claim, not evidence of
explicit targeting. The current wait is explained; earlier unclaimed duration is
not fully explained. No new CVS source receipt or processing readiness is claimed.
Queue verification log: /tmp/charlie-T335-queue-verify.log.

Next high-priority engineering: prevent ambiguous audio replay during deployments.
Observed historical agent warnings reported jobs orphaned after backend restart.
Current code audit: app_v3._cleanup_orphaned_transcription_jobs marks stale jobs
failed; the agent waiting/upload paths can clear known-file state and re-upload,
including after a lost transport response. This does not prove provider outcome.
Inspect the exact wait/retry branches and existing orphan tests, then implement
bounded durable recovery/idempotency or an explicit unknown-outcome hold without
retrying existing live files or making paid QA calls. Preserve originals, current
jobs and prior receipts. No live outcome has been adjudicated. Keep collection
with Operations and synthesis paused; do not use another release merely to poll.

## T334 — Compare unfinished work with newer saved revisions

Existing/restored work drafts now offer a read-only comparison with the latest
saved row from the existing workbench API. Exact work identity, kind, non-regressing
revision and bounded editable fields are checked. Differences include reasoning,
original/answer identities and hashes, model inputs and reconsideration conditions;
server-owned snapshots/calculations are not copied into the editor. Work/case
baselines and read time stay explicit. Reading never rebases, merges or saves work.

Unavailable, missing, duplicate or malformed saved rows remain errors. Refresh
clears stale comparison actions; close/company changes invalidate late responses.
Opening the exact compared saved revision uses the existing draft-replacement
confirmation, and is blocked during uncertain saves or browser recovery failure.
The ordinary saved-work list may be older; the comparison action carries the exact
revision actually inspected. Subsequent saves still face existing server guards.

Validation: 247 frontend tests, 16 focused safe backend lifecycle/meeting-answer
checks, production build and actual-component synthetic checks at 390/1280px pass.
UI checks cover unchanged recovery bytes/baseline, changed answer hashes, failed/
missing/late reads, pending-save replacement blocking, cancellation and confirmed
replacement, and company isolation. One simulated lost work save per width; no
live writes or generation. T333 draft/retry/quota/conflict regression also passes
at both widths. Phone screenshot inspected; no overflow or browser errors. Full
backend last passed 1,672 in T327; this increment changes frontend only.
Logs: /tmp/charlie-T334-{frontend,backend,build,ui,recovery-regression,deploy,verify}.log.

Next: verify exact hosted release, then reconcile the critical-path finish ledger
against current implementation before further workspace polish. Prioritize any
remaining collection-to-processing/output gap. Genuine collection-only completion,
request-specific processing authorization and investor acceptance remain necessary
for live proof; historical valuation still needs permitted schema/security semantics.
No paid QA, automatic synthesis, investor action or duplicate collection worker.

T334 production verified: Render a217fb4ab04a440ffc3c81e3c9079d941e8f5fe8;
Cloudflare f4b9a4da-152d-4ec5-a735-22c51b9e3cc6. Exact hosted JavaScript,
service-worker bytes and HTML marker match. Read-only auth/identity guards pass;
agent health ok (19 seconds). Activity has no unavailable dependencies, unchanged
research/audio truncation, CVS running and zero full-note rows. No live work save,
processing approval or investor acceptance occurred.

Critical-path read at 22:56 UTC: CVS collection-only assignment
6cdf8f71-0e5c-49c4-838a-525c0731a105 remains running with its linked collection
queued and zero source receipts. The retained cloud command is applied; the Mac
snapshot includes the exact linked request, no issue and a recent worker-awake
report. This narrows the wait beyond cloud delivery; it does not prove browser
collection progress or identify its cause. Focused assignment/control GETs did not
wake, claim, retry or dispatch collection. Metadata log: /tmp/charlie-T334-journey.log.

Next concrete action: inspect existing collector queue eligibility, fair-claim order
and active lease metadata for this acknowledged request. Determine whether it is
legitimately waiting behind work or blocked; preserve active leases and frozen
requests. Do not duplicate Operations, restart/claim work or infer an import failure
from zero receipts. If a code defect is demonstrated, repair/test it; otherwise
record the exact dependency and continue substantive authorized engineering.
The acceptance ledger's obsolete workspace-first next-step list now follows the
agreed critical-path sequence. All eight certifications and live proof stay open.

## T333 — Recoverable unfinished research-workbench edits

The existing workbench now retains a bounded company/API-scoped browser-session
copy of unfinished analyst work, its selected work revision and case baseline.
New work, Review/update and historical-version replacement ask before discarding
unfinished edits. Reload/company remount restores them; leaving the page warns
while work is unsaved. Historical versions load as unsaved drafts. Server-owned
calculations, source/answer snapshots and acceptance fields are excluded from the
editable recovery projection; explicit source/answer identities and hashes remain.

A save writes and verifies its original request before POST. An uncertain response
freezes editing/replacement and persists the same request/work/case revision across
reload. Only an explicit retry reuses it through existing backend idempotency; no
automatic submission. Exact receipt identity/revision is checked before cleanup.
Definitive 400/409 rejections retain the draft for correction. Storage failure and
malformed recovery remain visible; quota recovery preserves current edits. Changed
case baselines block fresh saves until explicitly reviewed/rebased. No backend,
model dispatch, investor approval or original Pipeline behavior changed.

Validation: 244 frontend tests, 16 focused safe backend lifecycle/meeting-answer
checks and production build pass. Actual-component fixtures at 390/1280px cover
replacement cancellation, reload, company isolation, case rebase, lost-save reload
with no dispatch, identical explicit retry, historical drafts and quota recovery.
Two mocked non-generating work-save POSTs per width; no real saves or approvals.
Existing full-app follow-up navigation/recovery suite also passes at both widths
with intercepted APIs. Phone screenshot inspected. Full backend last passed 1,672
in T327; this is a frontend increment. Private/live research was not copied to fixtures.

Next: verify exact deployment, then examine stale saved-work revision recovery:
preserve local edits while comparing the newer saved version before explicit
replacement/rebase. Do not automatically merge or advance a work revision. Keep
live collection-only processing/investor proof and historical-reference schema gaps
open. Synthesis remains paused; no duplicate collector or orchestrator.
Logs: /tmp/charlie-T333-{frontend,backend,build,ui,navigation,deploy,verify}.log.

T333 production verified: Render 37464151f3801032da89254a53a5ece083d20c34;
Cloudflare 171d2576-e0eb-4fe5-a797-7c4e5662c22c. Exact hosted JavaScript,
service-worker bytes and HTML marker match. Read-only auth/identity checks passed;
agent health ok (19 seconds). Activity has no unavailable dependencies, unchanged
research/audio truncation, CVS running and zero full-note rows. Local fixture
server stopped; no live work save, generation, original change or investor action.

Additional browser test after the initial two-save recovery scenario sends one
mocked definitive 409 per width: pending state clears while edits remain retained
and editable. Final UI log therefore includes three mocked work POSTs per width,
not live saves. No extra source changes were needed. All intentional files committed.

Next concrete action: give restored/conflicted work drafts a read-only comparison
against the latest saved work revision, so investors can preserve and reconcile
edits before choosing a newer baseline. Current 409 handling retains the draft;
never silently advance record.revision or overwrite newer saved work. Use existing
workbench/history API; no duplicate workflow or automatic save. Preserve external
live journey/investor proof and historical-schema gaps; synthesis remains paused.

## T332 — Saved meeting-follow-up links survive local recovery failure

The follow-up-to-thesis handoff previously read browser submission recovery before
requesting its saved server proposals. Damaged/denied storage therefore hid saved
links. Server status now loads independently; a separate recovery warning blocks
new/replayed generation until local recovery succeeds. Checking both states keeps
submission disabled, including the interval after server links arrive but before
an exact pending receipt is reconciled. Server-read errors still block submission.

An exact saved receipt is shown even if clearing the local recovery record fails;
the pending request remains retained and blocked. Once storage is restored, a
read reconciles the same request without dispatch. Sequence ownership prevents
older reads replacing newer status. No backend or investor-acceptance logic changed.

Validation: 240 frontend tests, 19 focused safe backend meeting-answer/proposal/
exact-amendment tests and production build pass. Full-app synthetic checks at
390/1280px cover exact older-proposal links, reload/back/forward, changed follow-up
revision, lost response, identity mismatch, corrupt/denied storage with saved links,
and failed cleanup followed by read-only recovery. All API traffic is intercepted;
three mocked submission attempts per width preserve replay identity; no real paid
research or investor action. Browser script compiles and phone screenshot inspected.
Full safe backend last passed 1,672 in T327; this increment changes frontend only.

Read-only live due-work inventory returned zero items and no extra issue-review
page. It supplies no real saved follow-up journey for acceptance; synthetic tests
are not live proof. No records, answers, approvals or research were created.

Next: verify exact hosted release, then continue company-workspace unsaved-work
recovery around the existing research workbench. Inspect its actual edit/new-record
and version-history transitions before changing them. Do not repeat the repaired
proposal storage/link path or invent real follow-up evidence. Live collection-only
processing proof/investor acceptance and historical-reference schema remain open.
Logs: /tmp/charlie-T332-{frontend,backend,build,ui,deploy,verify}.log.

T332 production verified: Render fc876ea4aa781530652ea767026e10965a3f2cda;
Cloudflare f8c52ac4-9551-4d06-bb0e-c810f6847dc0. Exact hosted JavaScript,
service-worker bytes and HTML marker match. Read-only auth/identity guards pass;
agent healthy (8.2 seconds). Activity reports no unavailable dependencies,
unchanged research/audio truncation, CVS running and zero full-note rows. No
collection or research dispatch, investor action or duplicate worker. Local
fixture server stopped after testing. All intentional changes committed.

Concrete next gap: ResearchWorkbench currently replaces its draft on New work,
Review/update and Use historical version without a draft recovery copy or dirty
warning; company remount also loses it. Add scoped unsaved-work recovery and
explicit replacement handling around that existing workbench, preserving work/
case revisions and any uncertain save request. Do not auto-save research, approve
proposals or add another workbench. Empty live due queue cannot supply acceptance
proof; source-only processing/investor and historical-schema gaps remain open.

## T331 — Independent unfinished thesis-review and event-note drafts

Switching processing purpose previously reset outputs while carrying the same
sources/instructions into the other workflow. Each purpose now retains a separate
unfinished draft: selected collected/history originals, output choices, instructions,
event identity, meeting settings and full-note options. Switching restores that
purpose only; first use starts empty with its own allowed output default. No
source choices or instructions are copied across purposes. Discarding or reconciling
a saved proposal clears only the active purpose draft and preserves the other.

Browser-session recovery uses a validated two-purpose envelope under the existing
collection/API key. Legacy single drafts migrate into their recorded purpose only.
Malformed recovery is not silently repaired; storage writes are read back for
verification. Submitted request recovery stays immutable and separate. No backend
or frozen legacy collection/processing authorization changed.

Validation: 240 frontend tests, 64 focused disposable backend proposal/note/coverage
tests and production build pass. Actual-component synthetic UI at 390/1280px tests
purpose roundtrips, reload, required source metadata recheck, scoped discard and
lost event-save reconciliation retaining the thesis draft. One mocked no-generation
proposal POST per width; no processing approval. Existing corrupt/denied storage,
write-failure and lost-save regression scenarios also pass. Phone screenshot inspected.
Full safe backend last passed 1,672 in T327; backend source unchanged here.

Next: verify exact hosted release. Continue company navigation/unsaved-edit acceptance
from this checkpoint, especially browser storage failure recovery and switching
between saved assignment identities. Do not duplicate coordinator/purpose machinery.
Live collection-only -> specifically authorized processing -> saved output proof
and investor acceptance remain open, as does permitted historical-reference schema.
Original Pipeline and automatic-synthesis backfill pause remain unchanged.
Logs: /tmp/charlie-T331-{frontend,backend,build,ui,recovery,deploy,verify}.log.

T331 production verified: Render 98d6362eeb7968d608e21acd3f70e2be4db05c32;
Cloudflare d4edefd3-43d4-4971-9e19-eeb9328361fe. Exact hosted JavaScript and
service-worker bytes and HTML marker match. Read-only identity/auth guards passed;
agent healthy (3.8 seconds). Activity has no unavailable dependencies, unchanged
research/audio truncation, CVS running and zero full-note rows. No dispatch or
investor action. Additional synthetic navigation check at 390/1280px switches
collection identities and returns: drafts remain isolated and original choices
restore. No implementation change needed for the existing keyed boundary.

Next durable action: continue the remaining company-workspace acceptance using
read-only existing saved meeting/follow-up destinations and their return navigation;
repair only a demonstrated delivery or recovery gap. Avoid repeating purpose-draft,
source inventory or unchanged legacy assignment checks. Preserve the external
live collection-only processing/acceptance and historical-schema gaps. Do not expand
the shared approval dashboard before the connected stock journey has real proof.

## T330 — Refresh wider-library metadata without losing selections

The collection-to-processing handoff now offers a read-only library refresh that
restarts pagination while preserving selected original identities. Failed refreshes
retain prior rows but mark metadata unconfirmed and prevent saving selected library
sources. Retry repeats the failed first or later page exactly. New selections and
pagination cannot bypass a failed read; explicit deselection remains available,
including an original that becomes restricted. Changed first pages expose unseen
selections until more metadata is loaded or the investor explicitly removes them.
No source is automatically selected, removed or processed.

Validation: 238 frontend tests, 64 focused safe backend proposal/note/coverage tests
and production build pass. Actual-component synthetic browser checks at 390/1280px
cover pending/failed refresh, first-page retry, unseen retained selections, later-page
failure/retry, changed eligibility and explicit removal. Only fixture GETs occurred;
no proposal save, processing approval or paid generation. Screenshot inspected.
Full backend last passed 1,672 in T327; this increment changes frontend only.

Next: verify T330 exact production revision/assets. Then audit the existing
collection-to-proposal handoff for a concrete readiness gap around failed or
incomplete collected-source inventories, using fixtures first. Do not repeatedly
rescan unchanged legacy assignments. Genuine collection-only completion, specific
processing authorization and investor acceptance remain unproven; historical
reference schema remains unavailable. Original Pipeline and backfill pause remain.
Logs: /tmp/charlie-T330-{frontend,backend,build,ui,deploy,verify}.log.

T330 production verified: Render bf0aea6129fb46e0aea88b39fca0c16e77db28d8;
Cloudflare 7a44dcff-8d5b-49ec-a875-48ee47113f6b. Exact hosted JavaScript,
service-worker bytes and HTML marker match. Read-only auth/identity guards passed;
agent health was ok (7.7 seconds). Activity had no unavailable dependencies, the
same research/audio truncation, CVS running and zero full-note rows. No archive
rescan, collection dispatch, paid generation or investor action occurred.

Adjacent collected-inventory audit completed with actual components and fixture
GETs at 390/1280px: service failure, incomplete receipt rows and mismatched hashes
all retain choices, block saving and recover after a valid refresh. Existing guards
work; do not rebuild this path. All intentional source/generated changes are committed.

Next durable action: continue company-workspace acceptance for saved objects and
navigation/unsaved edits, including transitions between longitudinal thesis and
event-note proposal setup. Identify a demonstrated functional gap before editing;
retain existing source, recovery and purpose machinery. The new single-stock
collection-only -> authorized processing -> saved-output proof is still pending
real completion/authorization; it cannot be fabricated with synthetic data or by
replaying legacy ABT/UNH. Broader shared-dashboard expansion remains deferred.

## T329 — Server proposals stay readable when browser recovery fails

Processing-proposal reads no longer depend on browser recovery storage. Verified
server proposals remain visible when the local submission record is unreadable or
malformed. A distinct recovery warning blocks new/replayed submissions while
preserving the original local record; restoring storage and refreshing reconciles
it. A storage write failure stops before any proposal POST. Pending recovery data
is validated without rewriting its request identity or frozen choices, including
legacy collected-only selections and full-note/meeting options.

Server-read failure still disables proposal decisions; local-storage failure is
not misreported as a missing server proposal. Exact saved receipts clear resolved
submissions only when local cleanup succeeds. Lost-response recovery keeps the
same saved submission frozen and reconciles via a read, not another dispatch.
Existing backend authorization and byte/baseline guards remain unchanged.

Validation: 237 frontend tests, 64 focused disposable backend processing-proposal,
full-note and coverage tests, and production build pass. Actual-component browser
checks with production parent styles at 390/1280px cover corrupt/denied reads,
write failure before POST, unavailable server status, selected-library read failure,
retained selections and lost-save receipt reconciliation. Only fixture reads and
one mocked no-generation proposal save were used; no processing approval clicked.
Full backend last passed 1,672 tests in T327; no backend source changed here.

Next: verify exact deployment, then continue the integrated source-to-output
acceptance matrix using existing tests/fixtures. No new completed collection-only
request was observed in T328; avoid repeating the unchanged archive audit. Real
request-specific processing/investor acceptance and historical-reference schema
remain open. Preserve original Pipeline, collection authorization and synthesis pause.

T329 production verified: Render ea9b3230c18f1a1af828cdae01ec199119f575c3;
Cloudflare 62febe4d-7f81-4ae9-a9cb-188e27185f9a. Exact hosted JS/service-worker
bytes and HTML marker match. Backend briefly returned 502 during rollout and then
passed exact-revision checks. Read-only auth/identity checks and Mac health
(27.5 seconds) passed. Activity had no unavailable dependencies; background
research/audio truncation, CVS running and zero full-note rows remain unchanged.
No archive rescan, collection dispatch, paid generation or investor action occurred.
Logs: /tmp/charlie-T329-{frontend,backend,build,ui,deploy,verify}.log.

Next concrete recovery fix: ProcessingSourceLibrary currently permits initial
browse and next-page retry, but no full metadata refresh once loaded. Add an
explicit read-only library refresh that restarts pagination, preserves selected
identities, reports unloaded selections, and blocks saving selected metadata while
refresh is pending/failed. Test changed first-page contents and interrupted later
pages; do not auto-remove/reselect sources or widen processing authorization.
The existing backend suite already covers exact replay, source/baseline drift,
full-note planning and shared-report dispatch; do not rewrite that machinery.

## T328 — Exact thesis-review loading and recovery

An exact thesis draft now loads independently of the inbox. Inbox failure no
longer blocks a direct saved-output link. Bounded reads, cancellation and selection
ownership prevent a late initial/previous response from replacing a newer choice.
The response must match the selected draft ID and include a usable review payload;
unknown baseline freshness cannot enable approval. Selecting/reloading clears the
previous review and consent, and loading/errors expose no approval controls.
A failed or mismatched read offers an explicit retry of that exact draft only.
Mutations and backend approval/baseline rules are unchanged; no automatic retries.

Validation: 236 frontend tests, 11 focused existing backend thesis-import tests
and production build pass. Browser checks at 390/1280px cover failed inbox with
successful deep link, ignored late response, mismatched identity, exact retry,
consent reset, and actual 15-second read timeout. Only synthetic GETs were allowed;
no approval was submitted. Full backend suite last passed 1,672 in T327; unchanged
backend was not rerun wholesale for this frontend-only increment.

Read-only real payload checks: ABT pending/non-stale and UNH previously approved
still load with exact identity and source-register matches (8/6 sources). Local
replay of those saved payloads in the actual review component passed at 390/1280px
without page overflow or script errors. This is saved-state/render evidence, not
a new investor decision or proof of the collection-only processing path. Private
payloads and screenshots remain outside the repo in restricted /tmp/charlie-output-audit.

Next: verify exact release, then inspect source-readiness/recovery for any existing
completed collection. Preserve pending investor decisions and unavailable external
proof while continuing confirmed engineering gaps. Collection-only requests still
authorize no synthesis; original Pipeline and backfill pause remain unchanged.

T328 production verified: Render c23f78089c973b064ee875768dccc596cad1f774;
Cloudflare 6001ba8a-5532-4d3e-bfe4-d7eb314dc104. Exact hosted JS/service-worker
bytes and HTML marker match. Read-only auth/identity guards and Mac health
(13.8 seconds) passed. Activity returned no unavailable dependencies, unchanged
background research/audio truncation, CVS running, and zero full-note rows.
Read-only assignment archive remains four entries/no next page; completed ABT/UNH
are legacy non-collection-only requests with no processing-proposal/full-note receipt.
No new usable collection-only completion was found; no coordinator was awakened.

Next durable action: inspect the existing integrated processing-proposal tests and
exercise any uncovered source-selection/read-failure -> immutable proposal-save
recovery boundary with disposable fixtures and provider stubs. Reuse existing
coordinator paths, do not add another worker or repeat the unchanged archive audit
without new completion evidence. Real processing authorization/acceptance and the
historical-reference schema remain external gaps; synthetic checks cannot close them.
Logs: /tmp/charlie-T328-{frontend,backend-focused,build,ui,real-review-audit,
real-ui,deploy,verify,journey-audit}.log. No paid generation or investor decisions.

## T327 — Assignment visibility survives background backfill

Home/Activity gives coordinating research assignments separate attention, active
and recent query budgets from other mp_jobs. Busy evidence/collection queues can
no longer displace all assignment progress, recovery or recent delivery entries.
Queries remain bounded and read-only, retain NULL-stage legacy work, and preserve
existing parent/child deduplication. Recent-result truncation is now reported too.
The UI explicitly limits counts/search to loaded items; an empty filtered snapshot
is not a claim that no matching saved work exists. Assignment history remains the
independent route to older assignments. No shared approval-dashboard expansion.

Read-only live delivery check: ABT recovered one-pager and summary, plus UNH saved
one-pager, all returned HTTP 200. Saved HTML renders at 390/1280px without page
horizontal overflow; the UNH embedded image loads. Representative screenshots
inspected. This establishes route/render availability, not source accuracy,
investment quality or investor acceptance. Private bodies/screenshots remain in
restricted /tmp/charlie-output-audit, outside the repository. Live T326 Activity
included CVS running but reported background research/audio truncation; the
assignment starvation risk was reproduced with disposable database fixtures,
not claimed as an observed missing CVS row.

Validation: 22 focused backend tests (including >200 background items in each
status group, retained assignments, NULL-stage work and unchanged stored rows),
235 frontend tests, Python compilation and production frontend build pass.
Synthetic actual-component browser checks at 390/1280px verify partial-snapshot
warnings, search-empty wording and existing exact-note navigation with GET-only
fixtures. Full safe backend suite: 1,672 tests passed. Release verification follows below.

Next: verify exact deployed revision/assets and live bounded inventory. Then
inspect the existing thesis-review destinations for ABT/UNH and source-to-output
identity continuity without making research decisions. Genuine completed
collection -> explicit processing approval -> saved output remains unproven;
no processing is authorized by this audit. Historical reference schema and
investor acceptance gaps remain unchanged. Preserve backfill synthesis pause.

T327 production verified: Render 6a76fa3283235dddb29bcbc7b3875e701f3dadbd;
Cloudflare f7103aa2-b7c7-4cd7-86c2-5255094930a5. Exact JS/service-worker bytes
and HTML marker match. Read-only auth/identity checks passed; Mac health reported
ok (82.9 seconds). Activity had no unavailable dependencies, retained CVS running,
reported existing background research/audio truncation, and had no full-note rows.

Existing thesis destinations also returned HTTP 200 with exact ticker/draft IDs:
ABT pending/non-stale, UNH already approved. Their registered filename/SHA-256 sets
exactly match their saved assignments (8 and 6 respectively; zero missing/extra).
These are pre-existing legacy decisions/receipts, not a new processing approval or
proof of the collection-only handoff. A read during rollout returned transient 502;
the bounded read was repeated after exact revision verification. No mutation,
model call or original reprocessing occurred. Logs: /tmp/charlie-T327-{focused,
backend,frontend,build,ui,deploy,verify,thesis-audit}.log.

Next checkpoint: render the existing exact thesis-review destinations with their
saved state and test unavailable/slow-response navigation without approving them;
fix any demonstrated review-delivery issue. Then trace any newly completed existing
collection into source readiness using read-only evidence. Do not synthesize the
backfill, duplicate Operations collection, or label the eight priorities complete.

## T326 — Read-only Home inventory includes full Lab notes

Activity/Home now includes queued/running standalone Lab notes, recovery cases,
current drafts awaiting investor review and recently accepted current revisions.
Acceptance of an older revision does not accept a newer draft. A draft job without
a saved version is attention, not delivered. Read-only queries project identity,
ticker, dates and status only; no note text, source bodies, investor identity or
plan context reaches the inventory. No leases, worker or approvals are invoked.

Separate bounded budgets retain active/recovery work despite large review queues;
truncation and unavailable note dependencies remain explicit. Old note review and
recovery items stay actionable. A child execution item is suppressed only when a
loaded same-company parent records its matching state at least as recently; stale
or missing parents cannot hide newer progress. Draft review stays distinct from
parent completion. Links open the exact saved note and guidance distinguishes
review, queued generation, uncertain paid outcomes and revision acceptance.

Validation: 21 focused backend tests, full safe backend suite (1,671), frontend
suite (235), Python compilation and production build pass. Synthetic browser checks
at 390/1280px exercise review/recovery/queued/accepted lanes, exact note identity,
partial snapshot messages and no horizontal overflow; screenshots inspected.
Only fixture GETs were allowed. Live source-to-approved-output/investor evidence
remains open; automatic synthesis stays paused and original Pipeline is unchanged.

Next: verify hosted Activity can read the added inventory without declaring an
unavailable dependency, then reconcile actual saved jobs and outputs. Continue
existing workflow repairs, not another orchestrator or broad approval dashboard.
The collection/explicit-processing/accepted-research proof and historical-reference
schema remain open; never treat synthetic note inventory as that proof.

T326 production verified: Render 82347761e4798196f3d14f9740960231bacf8b98;
Cloudflare 8153645b-83d6-4cc4-a1d8-d2c4fbeb02a3. Exact hosted JS/service-worker
bytes and HTML marker match. Read-only auth/identity guards and agent health
(1.5 seconds) passed. Hosted Activity returned no unavailable dependencies and zero
full-note rows. It explicitly reported truncation of Research workflows attention,
Research workflows active and Audio processing attention. This is not evidence of
complete live Home coverage. Logs: /tmp/charlie-T326-{focused,backend,frontend,
build,ui,deploy,verify,journey-audit}.log.

Read-only full assignment-history page has four entries and no next page: one
running, two complete, one cancelled. Exact completed reads identify ABT
f9e363e4-597e-4394-b9d4-36d83def935f (8 sources, 2 artifacts) and UNH
e998e805-0bd4-49ce-aafa-2af123e1aace (6 sources, 1 artifact). Neither is
collection-only or linked to a processing proposal; neither has a full-note status.
No completed collection-only request was found for the new live-journey proof.
No coordinator wake, collection, proposal save or processing authorization occurred.

Next independent work: reconcile these existing ABT/UNH saved output destinations
and render availability at desktop/mobile using read-only requests, preserving
private content. For Home, investigate the explicitly truncated categories using
bounded metadata only; do not claim all work is represented by the current snapshot.
Repair demonstrated delivery/visibility faults rather than adding another worker
or expanding the shared approval dashboard before proof. Historical schema remains
unavailable per historical-security-mapping.md; do not restart provider discovery
or infer historical security semantics from a current profile.

## T325 — Full-note saved-output and recovery navigation

Focused assignments now expose confirmed full Lab drafts in Saved deliverables,
with note-specific review copy and the existing exact ticker/note route. Draft
receipts remain reachable when the parent needs attention. Pending/attention notes
have a separate progress/recovery panel; parent completion or a reserved ID never
creates a saved-output claim. Missing and malformed identities do not fall back to
an unfocused Lab screen. Collection-only requests expose no note processing.
Existing history links and other saved outputs remain available; opening a link
starts no generation and performs no research acceptance.

Validation: eight focused delivery/model tests, full frontend suite (234) and
production build pass. Interactive synthetic browser checks at 390/1280px exercise
keyboard tab navigation, exact focused links, partial results, attention-only and
missing-receipt screens. Screenshots inspected; no horizontal overflow or browser
errors. Only a synthetic saved-preview GET was permitted; no production requests,
processing, retries or approvals. Backend behavior is unchanged; its safe suite
last passed 1,667 tests in T324, not rerun for this frontend-only increment.

Next critical path remains genuine collection receipts -> selected processing
proposal -> expressly approved generation -> saved output/review. Latest CVS read
is documented under T324; do not confuse an unchanged queued collection with new
progress. While Operations collection and investor evidence remain pending, perform
a read-only reconciliation of Home/company saved-work visibility against actual
jobs and outputs, and repair demonstrated gaps. Defer broad shared-dashboard
expansion; historical reference-schema and eight-priority acceptance remain open.

T325 production verified: Render dd7118e01745a34459d756f609e580265402c9b9;
Cloudflare 1255b8f7-0bb8-4365-9b2a-f92baee37b20. Exact hosted JS/service-worker
bytes and HTML marker match; read-only authentication/identity guards and agent
health (11.2 seconds) passed. Initial Cloudflare API timeout was reconciled against
deployment history/hosted T324 before retrying. A transient older service-worker
response cleared; complete verification passed in /tmp/charlie-T325-verify-confirmed.log.
Other logs: /tmp/charlie-T325-{focused,frontend,build,ui,deploy,deploy-retry}.log.

Read-only Home audit during rollout returned 502, then a connection error for
/api/activity. ABT and CVS note-job reads subsequently returned 200 with zero jobs.
Do not claim live Home completeness or real-note navigation acceptance from these
reads. Static audit found activity_snapshot.SOURCES does not include standalone
pipeline_lab_note_jobs; parent assignments can appear but that is not a complete
note inventory. Next inspect the existing bounded inventory adapter and route map,
add safe note visibility if confirmed (deduplicate against assignment children,
include unknown/unavailable states), and test it using isolated saved-state fixtures.
This repairs existing Home visibility; do not build a new approval dashboard or
worker. Keep actual collection-to-approved-output and investor evidence gaps open.

## T324 — Saved full-note scope and source context survive review/export

New assignment full-note plans carry versioned server-owned research provenance:
explicit longitudinal thesis review or identified event/debrief, and exact-matched
frozen source dates/roles when available. The generated draft stores that record
independently of model prose. Edits retain it, changed plans/draft provenance are
rejected, and exact revision reads and Markdown/Word exports preserve it. Existing
plans and notes are not retrofitted; missing structured scope remains explicit.

The review screen separates event-focused work from longitudinal review, shows
unknown publication dates and source metadata without inferring freshness, and
states that thesis implications need a separate proposal. Metadata is escaped for
portable export. No approval, current thesis, original Pipeline or automatic
synthesis setting changes; no new provider calls or workers.

Validation: 41 focused tests, 24 final export/version checks, full safe backend
suite (1,667), frontend suite (231), compilation and production build pass. Six
synthetic browser cases cover event/thesis/legacy records at 390/1280px, including
untrusted title text, unknown dates, black Calibri styling and no horizontal overflow;
mobile and desktop screenshots inspected. Word tests verify metadata and black
Calibri runs. These are synthetic tests, not a real approved source-to-output run.

Next: verify genuine collection receipts and processing-proposal readiness, then
observe explicitly approved generation and exact saved draft links before widening
the shared dashboard. Preserve request-specific approval and the backfill pause.
If external evidence remains unavailable, audit existing linked-output navigation
and recoverable failure presentation using saved-state fixtures; avoid adding more
orchestration. Historical valuation/reference-schema and wider eight-priority
acceptance remain open.

T324 production verified: Render dca701e9a58718711a15f88282cf1898d586ebcb;
Cloudflare 2c19dcf6-648d-4453-b13c-4cc41d4612b4. Exact hosted JS/service-worker
bytes and HTML marker match. Read-only authentication/identity guards and Mac agent
health (87.7 seconds) passed. Logs: /tmp/charlie-T324-{focused,export-final,backend,
frontend,build,ui,deploy,verify}.log. Focused CVS inspection at 20:26:04 UTC found
assignment running, nested collection queued, zero receipts and no saved issue.
The requestId read did not wake the coordinator. No live acceptance was claimed.

Next actionable navigation gap: src/assignment-review-model.mjs omits labNoteId
from reviewDocuments; the full-note link exists in Sources/progress/history, but
not the prominent Saved deliverables tabs. Stock-analysis focused assignments do
not enable Lab-mode delivery controls. Add a saved-note tab only for a confirmed
draft receipt, with accurate note-specific copy and the existing focused Lab route;
retain a recovery link/status for incomplete or attention notes and do not imply
parent completion proves note delivery. Test attention/partial outputs, missing
receipts, exact ticker/note routing and mobile tab navigation without API generation.
This is output discoverability, not a missing storage link or completed live proof.

## T323 — Frozen per-source context reaches generation

New processing proposals now freeze a versioned source-evidence manifest alongside
the selected identities and include it in the proposal digest. It records each
original's collection/supplemental role, publication date, publisher, recorded type
and thesis-register reference status. The shared report request validates exact
IDs/names/hashes and includes the manifest in its request fingerprint. Extraction
attaches that frozen metadata to each source; author and reviewer prompts receive
it with explicit uncertainty and untrusted-evidence guidance. Live library metadata
cannot replace the approved dates/roles. Metadata is not placed in the bounded
free-text investor question or duplicated in the author context.

The full-note adapter uses the same manifest in its immutable context; existing
plan and call-prompt hashes protect replay. Saved report inputs and existing note
plans are reused unchanged. Legacy proposals without this versioned manifest keep
their previous contract and prompts. Source metadata is bounded at 128 KB; full-note
context is checked against its existing 500 KB bound at proposal save. These are
processing bounds, not a collection-library limit. No new worker or paid stage.

Validation: 81 focused tests cover exact identity/metadata mismatch, invalid dates,
unknowns, bounds, metadata drift, proposal-to-coordinator handoff, prompt delivery to
synthetic authors/reviewers, immutable full-note replay and legacy compatibility.
Full safe backend suite (1,646), frontend suite (231), compilation and production
build pass. All provider execution used injected fixtures; no real generation, approval,
acceptance or collection commands were issued. Screen layout is unchanged.

Next critical path: inspect genuine collection receipts when available, verify a
new processing proposal carries the frozen manifest, and observe expressly approved
generation/saved outputs. Before more dashboard work, audit new saved draft notes
for clear event/thesis purpose and source-date/role visibility in their review view;
metadata delivered to a model is not evidence that its final note retained it.
Continue independent fixes while external collection/investor evidence is pending.
Shared-dashboard expansion, historical schema and eight-priority acceptance remain
open; automatic synthesis remains paused and original Pipeline is preserved.

T323 production verified: Render 1cf3805779cad5bcb00edf0822672eb35ddce2ae;
Cloudflare 6c5422ef-247a-4cea-846a-81f21a1f2cde. Exact hosted JS/service-worker
bytes and HTML marker match. Read-only authentication/identity guards and agent
health (110.2 seconds) passed. Logs: /tmp/charlie-T323-{focused,backend,frontend,
build,deploy,verify}.log. No new live collection-to-output or investor acceptance.

Next-action audit: pipeline_lab_notes.normalized currently preserves sourcePack
identities and generationEvidence, but no structured purpose/source-date register.
pipeline_lab_note_response.store_draft materializes from the final reply plus original
identities and warnings; src/pipeline-lab-note.jsx renders that register without
frozen roles/dates. Next add server-owned, versioned provenance from the immutable
note plan to NEW drafts, retain it through edits/history/export, and display explicit
purpose/event identity and source roles/dates. Do not infer purpose from a title,
relabel old drafts, substitute live metadata, or rely on model prose as the register.
Keep plan/call replay and saved-note revision identities unchanged for legacy jobs.
Test source-pack mismatch, metadata drift, edit retention, legacy replay and mobile
review/export rendering with synthetic fixtures. Real approved-run proof remains
separate and pending; no collector or processing approval was triggered here.

## T322 — Frozen source provenance reaches derivative outputs

New summary notes, stock summaries and both one-pager renderers now carry frozen
collection/supplemental roles, publication dates, publisher, recorded source type
and thesis-register reference status into their source appendices. Metadata joins
require matching filename and SHA-256 plus an unambiguous frozen document identity;
missing/changed/legacy context is disclosed instead of substituted from today's
library. A source reference still does not prove incorporation or current validity.

Saved extraction limitations (including omitted charts/layout) and research-context
omissions are displayed separately and escaped. The infographic no longer claims
text was excerpted when saved coverage records no omissions. Processing-proposal
outputs label discovery dates separately from publication dates and analytical
history. Source appendices retain black Calibri text and responsive layout; compact
one-pager bodies remain unchanged except for the date label. Renderer versions:
research-onepager-v5 and stock-infographic-v26. No saved artifact, approval, source,
worker or accepted thesis is rewritten, and no provider calls are added.

Validation: 84 initial focused tests; final renderer checks (37), full safe backend
suite (1,641), frontend suite (231), Python compilation and production build pass.
Synthetic browser checks inspect all three output layouts at 390/1280px, assert
provenance/extraction text, black Calibri styling and no horizontal overflow.
Screens were visually inspected. This is synthetic rendering evidence, not real
research quality or investor acceptance. No paid runs or research decisions.

Next critical path: inspect real completed collection receipts/proposal readiness
and observe expressly authorized processing. Independent engineering next: audit
whether the shared research and full-note prompts receive the per-source frozen
roles/dates (not just generic scope text), preserving existing saved research inputs.
Do not create another orchestrator or expand the shared dashboard before connected-
journey proof. Historical schema and broader eight-priority acceptance remain open.

T322 production verified: Render f286797abcadd5f1b058aa14613856f8af4bd223;
Cloudflare 5c6b5966-3638-4d25-bcbc-4307fc4ef65f. Exact hosted JS/service-worker
bytes and HTML release marker match. Read-only authentication/identity guards and
agent health (75.5 seconds) passed. Logs: /tmp/charlie-T322-{focused,renderers,
backend-final,frontend,build,ui,deploy,verify}.log. Focused CVS read at 19:56:00 UTC:
assignment running, nested collection queued, zero receipts, no saved issue. This
read used requestId and did not wake the coordinator. No new live-run acceptance.

Next-action audit confirmed: research_assignments.py adds only generic mixed-pack
scope to researchInput.question; it does not include per-source frozen roles/dates.
company_research.py freezes originals without that metadata. The full-note adapter
pipeline_lab_note_service.assignment_note supplies only thesisBaseline as context.
Implement a bounded, versioned frozen source-context handoff using existing workers,
matching exact identities/hashes. Include it in request/plan digests, preserve old
saved researchInput and note plans on replay, and do not cram an unbounded library
into the shared report's 12,000-character question. Test drift, purpose separation
and replay without provider calls. Then inspect genuine authorized run evidence.

## T321 — Combined selected-evidence review before proposal save

The collection-linked processing form now reviews collected and supplemental
history in one pack before save: source roles, recorded publication range and
unknown dates, comparison with the discovery window, individual selected sources,
and counts of unselected collection/loaded library entries. Unknown or invalid
publication dates never fall back to upload time. Partial library pagination is
explicit; a date range is not continuous coverage or proof of source relevance.
Thesis and event guidance retain their distinct analytical scopes.

Matching recorded hashes across both lists flag possible duplicate copies without
automatic removal. Each selected source can be explicitly removed from this review.
Missing metadata, unavailable selections and failed/loading metadata reads block a
new save until resolved; restored selections remain intact. Absent/different hashes
do not prove uniqueness. Existing server save/approval checks still verify actual
bytes, permissions, duplicate originals, size limits and frozen baseline references.
Saved proposal summaries remain frozen and do not use this current metadata preview.

Validation: 231 frontend tests and production build pass; synthetic full-app tests
at 390/1280px cover cross-list duplicate warnings, unknown publication dates,
explicit removal, reload with unloaded supplemental selections, and recovery before
save. Previous download, lost-response and approval guards also pass. Screens were
visually inspected; no horizontal overflow. All mutation calls were intercepted;
no real generation, processing approval or investor acceptance. Backend code did
not change; latest broader safe backend evidence remains T319's 1,635 tests.

Next critical path: verify a genuine completed collection against the inventory,
then observe request-specific investor-authorized processing and saved output
links. Latest recorded CVS evidence remains 19:22:56 UTC: queued with zero sources;
no new live completion is claimed. While awaiting real evidence, audit the frozen
selected-pack-to-shared-report handoff for visible excerpt/omission provenance and
purpose separation; fix concrete gaps without dispatching research. Shared Ready
expansion, historical reference/schema work and eight-priority live/investor
acceptance remain open. Collection workers and automatic-synthesis pause unchanged.

T321 production verified: Render e0986ec166da76e3ba8d7496afe566b2fe0d0c5b;
Cloudflare 8d8c7854-8d13-44cc-97ea-1b84de64e5a6. Exact hosted JS and service-worker
bytes, HTML release marker, authenticated read-only guards and healthy agent
(70.7 seconds) verified. Logs: /tmp/charlie-T321-{frontend,build,ui,deploy,verify}.log.
No additional live collection completion or investor acceptance evidence was obtained.

Next-action audit: research_assignment_outputs.note and research_onepager source
registers currently render original hashes and excerpt coverage limitations but
omit the frozen processingSourceContext roles/publication dates and textExtraction
limitations. Carry these into new derivative drafts using exact frozen filename/hash
matching to labPack/sourceContext; do not infer identity by filename alone or replace
old saved artifacts. Preserve concise one-page layout with the detailed provenance
in the source appendix. Add synthetic rendering tests before release; no paid runs.

## T320 — Authenticated original downloads and receipt-byte verification

Follow-up to T319 in the same build session: review found that ordinary browser
links cannot carry Charlie's required Authorization header. The collected picker,
supplemental library and frozen proposal sources now download through the existing
authenticated fetch path. Credentials are never placed in URLs. Where a collection
or frozen-source hash exists, browser SHA-256 must match before the file is saved.
Changed, empty, oversized and failed responses surface an error; no misleading
original is downloaded. Supplemental originals without a recorded hash retain the
existing current-file semantics and are verified at proposal save/approval.

Validation: 226 frontend tests and production build pass. Full-app synthetic
390/1280px tests assert the Bearer header, compare actual downloaded fixture bytes,
block changed bytes without another download, and exercise both collected and
supplemental controls. Earlier picker, draft-recovery and approval-guard checks
also pass. The unchanged backend code passed 1,635 safe tests for T319;
no backend code changed for this authenticated-download correction. No real source
file or research output was generated or accepted during UI testing.

T319 deployment evidence: Render 0fb84dbc4d3c8eccff9dfdbd8f151d66df3fed1d,
Cloudflare f249ae77-c9fa-40d1-8fe9-debfe65cfc48; exact hosted artifacts and read-only
endpoint guards passed. The latest 30 assignments contained no completed source-
only collection, so the positive inventory path remains synthetic-tested. CVS
remained queued, zero verified sources, no saved issue, fresh Mac report at
19:22:56 UTC. Processing-sources correctly refused that unfinished parent.
Do not treat T319's href-only browser test as authenticated download evidence;
T320's actual download assertions replace it.

Next: continue the T319 selected-pack review work while genuine collection waits;
then verify real receipts/proposal readiness and observe expressly approved
processing. No shared-dashboard expansion or eight-priority completion claim
without the connected-journey and investor acceptance evidence.

T320 production verified: Render bc6ac1297035cbffa29ec052ccc82afcdd7b4649;
Cloudflare 284d4b45-6bdb-40a0-b025-b4972e065283. Exact hosted JS/service-worker
bytes and HTML marker match; Mac-agent health ok (102.3 seconds). Authenticated
read-only original/library/inventory guards passed. Actual browser download proof
uses synthetic originals with asserted Bearer authentication and SHA-256 bytes,
not licensed production downloads or investor acceptance. Logs:
/tmp/charlie-T320-{frontend,build,ui,deploy,verify}.log; backend evidence remains
/tmp/charlie-T319-backend.log. No real paid generation or research decisions.

## T319 — Organized collected evidence before processing approval

Completed collection receipts now have a read-only metadata inventory scoped to
the exact assignment/company. The collected-source picker groups by document type,
sorts by recorded publication date (unknown last), searches filename/publisher/
author and offers a selected-only view. Filtering preserves choices and reports
hidden selections. Missing, ambiguous and restricted originals remain visible.
Duplicate receipt hashes prevent newly selecting a second identical copy; no
original is removed or silently deselected. Restored conflicting choices remain
subject to the existing save/approval checks. Source guidance differs for thesis
review and event notes. Collected and supplemental rows link to stored originals.

The metadata read neither retrieves source bodies nor verifies current bytes.
Links open the current stored file; proposal save/approval still recheck originals
against frozen receipt hashes and permissions. Failed/mismatched inventories keep
selections and prevent a new proposal save until recovered. Existing frozen
proposals, original Pipeline, collection workers and synthesis pause are unchanged.

Validation: 57 focused isolated-Postgres tests, full 1,635 safe backend tests, 224
frontend tests, Python compilation and production build pass. Synthetic full-app
390/1280px checks cover grouping/search, hidden selections, duplicates, missing
sources, exact original links, mismatched metadata recovery, draft reload and
processing-approval guards. Screens visually inspected at both widths. All UI
POSTs are mocked; no real generation or investor decision was submitted.

Next critical path: inspect the genuine CVS collection's saved stage and, once
complete, compare its receipts with this inventory and the processing proposal.
Record live evidence independently of simulated UI checks. Explicit processing
approval is still required; shared-dashboard expansion remains after genuine
connected-journey proof. Independent next work: pre-save selected-pack review
across collection and supplemental history (counts/known dates/unknowns/duplicate
receipts and exclusions), reusing this inventory and frozen coverage semantics.

## T318 — Collection-linked processing approval status guards

Critical-path handoff increment: saved processing proposals and save receipts now
validate company, parent collection, collection dates, purpose/output compatibility,
revision/digest, original identities/hashes and the displayed full-note contract.
Partial, duplicate or mismatched lists cannot replace valid saved rows or enable
action. Failed status refreshes preserve the previous proposal for inspection but
block saving, approving and cancelling until a valid scoped read succeeds. Read
failures remain separate from mutation errors. No new worker or automatic dispatch.

Validation: 221 frontend tests, 54 disposable-Postgres processing-handoff tests,
Python compilation and production build pass. Full-app synthetic 390/1280px checks
cover failed reads, wrong company/collection, duplicate rows, retained proposal
content, blocked actions and recovery on a valid refresh. Existing local-draft,
lost-save-receipt, source-selection, coverage and mock approval/output-link journeys
also pass. All UI POSTs are intercepted fixtures; no real processing was approved.

Live checkpoint at 18:59 UTC: CVS collection-only assignment
6cdf8f71-0e5c-49c4-838a-525c0731a105 remains running; nested result.collection.status
is queued, Mac report 18:59:17 UTC, no collection issue, no verified-source receipt.
Earlier top-level collectionStatus reads were not the collection status field;
use result.collection.status. Collection is owned by Operations; no retry/new
worker was launched. Next inspect verified receipts and processing readiness when
this authorized collection completes, then obtain genuine investor processing
approval. Independent next work: make the larger collected evidence list as
reviewable by date/type/original as the supplemental library, without changing
frozen requests or selecting evidence automatically. Shared Ready expansion and
all-eight completion remain behind the documented acceptance evidence.

T318 production verified: Render c0a28a26a48f9ad690e8cc7eba1623597a83c1b9;
Cloudflare f52db857-27df-45aa-8101-2415f4584e32. Hosted JS/service-worker bytes
and HTML marker match. Mac-agent health ok (55.9 seconds). Read-only checks passed
for proposal authentication/invalid-parent refusal, original/library guards and
existing exact saved proposal identities with wrong-company refusal. No real
processing proposal was created, approved or cancelled. Logs:
/tmp/charlie-T318-{frontend,backend,build,ui,deploy,verify}.log.

## T317 — Meeting-answer submission recovery across reloads

Critical-path recovery increment: before dispatch, meeting-answer proposals now
persist the exact request identity and saved follow-up revision in per-tab session
storage, scoped to API/company/follow-up identity. Reload performs read-only exact-ID
reconciliation. A matching saved receipt restores its exact review link and clears
the unresolved intent; a missing receipt requires explicit retry of the same frozen
request. Newer follow-up revisions never silently replace an unresolved request.
No answer bodies, credentials or automatic retries are stored or introduced.
Malformed/unavailable/nonpersistent storage and mismatched receipts block unsafe
submission. Status-read errors remain separate from submission messages.

Validation: 218 frontend tests, four existing backend meeting-proposal identity
checks, Python compilation and production build pass. Full-app synthetic checks
at 390/1280px cover lost-response/reload recovery without a second POST, unchanged
request identity across a changed follow-up revision, wrong-company receipt refusal,
unreadable/unavailable storage, exact review links and Back/Forward. Browser POSTs
are intercepted fixtures only; no real comparison or investor decision was made.
Production verification is recorded below after release.

Next: inspect the genuine CVS collection-only assignment's exact-byte receipts and
linked processing-proposal readiness once collection completes; processing remains
investor-authorized. Independently inspect recovery of definitively rejected/stale
follow-up submissions without clearing ambiguous paid outcomes. This increment
closes reload loss, not cross-device/session recovery or all eight priorities.
Shared Ready expansion remains after genuine connected-journey proof. The last
verified CVS checkpoint (T316, 18:41 UTC) was running, collecting/verifying originals,
zero verified sources and no saved error; no collection status was supplied.

T317 production verified: Render a747635f5a698ffaa84b56418efa147d29e23775;
Cloudflare 092ff131-62f8-4395-8143-9a934d0b6702. Exact hosted JS/service-worker
bytes and HTML marker match. Mac-agent health ok (119.5 seconds). Three existing
ETN exact-proposal reads, wrong-company refusal, follow-up query identity, empty
history, authentication and malformed filters passed. An additional seven safe
backend read-query tests passed (11 focused backend checks total). Render returned
one transient 502 during rollout, then exact-revision verification succeeded.
All live checks were GET-only; no collection, synthesis or investor decision was
submitted. Logs: /tmp/charlie-T317-{frontend,focused,read-tests,build,ui,deploy,verify}.log.

## T316 — Follow-up proposal links and atomic history navigation

Meeting-answer follow-ups now retrieve their own proposal history independently
of the company's ten recent jobs, preserving each saved follow-up revision and an
exact review link. The read is bounded to 30 with explicit truncation. A separate
company-active-proposal lookup checks all dates and prevents an unrelated active
proposal from being misidentified as this follow-up's result. Empty, failed and
identity-mismatched reads stay distinct; failed refreshes retain saved links while
blocking new submission. Reads never authorize processing or accept research.

The full-app journey exposed a shared routing defect: native hash/popstate events
under the legacy React root committed view/section/work changes separately, adding
mixed-destination history entries. Those restore updates are now batched. A single
Back/Forward restores the originating company review or exact saved proposal,
including after reload. No execution worker or original Pipeline was changed.

Validation: 29 focused backend tests, 1,632 safe backend tests, 215 frontend tests,
Python compilation and production build pass. Full-app synthetic 390/1280px checks
cover follow-up revision/identity, older links, active-company separation, empty vs
error, reload and back/forward with zero API writes. The earlier Activity exact-link
and rejected-mock-decision regression also passes at both widths. Production
verification follows; no real proposal was submitted, dismissed or accepted.

Next critical path: recheck the existing genuine collection-only assignment's saved
stage once, without waking/restarting collection, then inspect exact-byte receipts
and processing-proposal readiness if it completed. Investor-specific processing
approval remains separate. Independent job-recovery gap: meeting-answer proposal
submission identity currently survives only in memory; persist the exact unresolved
intent across reload and reconcile it without dispatching another paid comparison.
Reuse the existing proposal endpoint, work revision and review route. Shared Ready
expansion still follows genuine connected-journey proof; all broader acceptance
gaps remain in the eight-priority ledger.

T316 production verified: Render 5bb7e5e15e67f0cc97e87b75d1b504f53e6d4b9e;
Cloudflare 81ee7b8a-e5d4-44d2-a3c2-383ec453dd8e. Exact hosted JS/service-worker
bytes and HTML marker match; Mac-agent health ok at 104.8 seconds. Three existing
ETN exact-proposal reads and wrong-company refusals passed. The new follow-up query
returned explicit empty history separately from active-company status; authentication,
invalid/ambiguous-filter, original/library refusal checks passed. All live checks
were read-only; the new real follow-up-to-proposal journey is not claimed accepted.

October 15 18:41 UTC focused CVS checkpoint: assignment
6cdf8f71-0e5c-49c4-838a-525c0731a105 remains running, collectionOnly true,
step Collecting and verifying originals, zero verified sources and no saved error.
Collection status was not supplied in this response; do not infer queued or failed.
No processing readiness is established and no collector/coordinator was restarted.
Next independent engineering is durable meeting-answer submission recovery: save
its exact request ID and follow-up ID/revision before POST, reconcile via exact-ID
GET after reload, and retain ambiguous intents without automatically submitting or
retrying. Storage failure must prevent a new submission; a changed follow-up must
not silently replace an unresolved intent. Keep generation/acceptance decisions
explicit and preserve Operations ownership of collection.

## T315 — Preserve rejected review-action messages

Follow-up to the T314 exact evidence-proposal navigation fix: focused read errors
and review-action errors now have separate state. A successful status poll cannot
clear a rejected decision message. Missing/error reads still withhold focused
proposal actions; retrying the read never substitutes another saved proposal.

T314 was deployed to the frontend but its final verification was superseded by this
release. T315 includes that complete navigation fix. Validation: 213 frontend tests,
production build, and full-app 390/1280px synthetic checks, including a deliberately
rejected mock decision followed by a successful status poll. Navigation performed
zero writes; only the isolated mock rejection was exercised. No production decision
or generation was sent. Backend is unchanged from T314's 26 focused tests and
1,628-test broader suite, plus final compact-ID regression. Exact production
verification follows. Next action remains the T314 saved-object acceptance audit;
genuine collection-to-approved-output and investor acceptance are still open.

T315 production verified: Render c8cfee06d6dfe4f895721f4ce456be8a2168c55c;
Cloudflare c2e8e66c-adad-4902-a4f5-5e8fee86e854. Exact hosted JS/service-worker
bytes and HTML marker match. Mac-agent health was ok at 14.3 seconds. Three
existing ETN proposals (one awaiting approval and two failed) each returned only
the requested identity; wrong-company requests returned no rows. Authentication,
malformed-ID and original/library refusal checks passed. All live checks were GETs.
The initial health check briefly returned 502 during deployment; final exact-revision
and endpoint verification succeeded. T314 is included in this verified release.

Concrete next action: MeetingAnswerProposal currently displays linked work-evidence
jobs but sends every review link to the general company evidence screen. Reuse the
new amendment work route for each linked saved proposal, preserving follow-up
revision and explicit no-match/error handling; test reload and back/forward without
creating or accepting research. Do not introduce another proposal/orchestration
layer. Genuine collection-to-approved-output proof, shared Ready expansion,
historical reference semantics and eight-priority acceptance remain outstanding.

## T314 — Exact saved evidence-proposal navigation

Read-only Activity inspection found eleven evidence-amendment rows, including
multiple ETN and DOV proposals. Their links previously discarded job identity;
the destination selected the newest active company proposal even when the clicked
row referred to an older failure. Activity now carries an amendment work identity.
Evidence review retrieves that exact company/stage/thesis-target record, including
records older than the ten-item recent list. Missing, wrong-company, wrong-target,
failed-read and mismatched-identity results never select another proposal.

Focused historical review hides new-comparison authoring and has an explicit
return to company proposals. Browser back/forward preserves the selected identity.
Opening, restoring or retrying a read cannot start research or accept edits. Existing
explicit proposal decisions remain in the existing workflow. No original Pipeline,
automatic-synthesis policy, research content or collection request was changed.

Validation: 26 focused backend tests (including compact saved IDs), 1,628 broader
safe backend tests before the final compact-ID regression, 213 frontend tests,
Python compilation and production build passed. Full-app synthetic 390/1280px
checks cover Activity navigation, older/newer proposals, back/forward, missing
records, outages and identity mismatch, with zero writes/page errors or horizontal
overflow. Production verification follows. This closes a demonstrated review-link
defect, not full Home/company or end-to-end acceptance.

Next: verify the deployed exact-ID read using existing saved records; retain the
genuine collection-to-explicit-processing-to-output gap. Continue saved-object
navigation and unavailable-service acceptance while Operations owns collection.
Shared Ready expansion still follows connected-journey proof. Historical reference
semantics, real recovery/provider evidence and investor acceptance remain open.

## T313 — Recover unsaved processing-proposal choices

The proposal form now retains authoring choices in session storage scoped to API
and collection identity: selected originals/supplements, purpose/event details,
outputs, focus, full-note/PDF choices and meeting settings. Reload/navigation in
the same tab restores them with an explicit notice. Successful save or deliberate
discard clears the local draft. Source and baseline checks still run at save and
approval; restoring does not authorize processing or accept research.

Local authoring is separate from the existing exact pending-submission record.
A lost save response reconciles against the saved proposal without submitting a
second request, then clears authoring. Pending submissions cannot be discarded via
the authoring reset. Malformed/storage-failed drafts are explicit; no credentials,
source bodies, request IDs, approvals or hashes are stored in the authoring record.
This is per-tab recovery, not server autosave or cross-device backup.

Validation: 211 frontend tests and production build pass. Synthetic 390/1280px
full-app checks cover reload restoration, scope, discard, successful-save cleanup,
lost-response reconciliation and explicit approval; all APIs are intercepted and
remote fonts blocked. Backend behavior is unchanged from T312's verified 1,625-test
suite. Production release verification follows; no paid work or live approvals.

Next critical path: inspect the existing source-only assignment's collection and
exact-byte receipt boundary read-only to establish why no completed source-only
parent is yet available. Diagnose a concrete coordinator/import defect if supported
by saved evidence, without duplicating Operations collection or submitting research.
Then observe the genuine connected journey when request-specific authorization is
available. Shared Ready expansion follows that proof. Historical schema and wider
live/investor acceptance remain open; do not certify all eight priorities complete.

T313 production verified: Render 3198f900b0c74bc3ba3b673545cf9ccdd8160977;
Cloudflare d4d9248c-1197-4b92-b899-df4c048dc01e. Exact hosted JS/service-worker
bytes and HTML marker match; Mac-agent health ok at 71.7 seconds. Original/library
authentication and missing-identity refusals pass. No live processing, source
mutation, paid research or investor decisions were performed.

Read-only delivery checkpoint (October 15, 18:09 UTC): CVS source-only assignment
6cdf8f71-0e5c-49c4-838a-525c0731a105 is running at collecting/verifying originals,
linked to collection 9f7ced1d-7b7a-42d1-9747-6e51f0cfff4d, queued with zero sources
and no recorded issue/error. Its four source-category tasks are pending. The fresh
collection snapshot reports 66 queued, one collecting and three attention; this
establishes queue state, not a cause or a stalled-worker diagnosis. No collection,
policy, approval or coordinator mutation was made. Operations owns this queue.

Next action: retain the genuine collection-to-output acceptance gap, and inspect
existing saved Home/company job and output links against read-only records while
collection proceeds; fix demonstrated delivery/navigation defects without starting
research. On genuine source-only completion, check exact-byte receipts and linked
proposal readiness, then await the investor's request-specific processing approval.
Do not repeatedly poll the unchanged queue or expand the shared dashboard before
connected-journey proof. Historical reference semantics and investor acceptance
remain open independently of these releases.

## T312 — Frozen evidence coverage in processing proposals

Saved processing proposals now expose a read-only summary derived solely from
frozen sourceContext and the saved discovery window. It separates selected
collection/supplemental/unknown roles, recorded publication range, unknown dates,
before/within/after-window counts, source types and exact-byte saved-thesis register
references. Missing legacy metadata stays unknown; current library metadata is
never substituted. Existing proposal digests, choices and authorization are unchanged.

The UI distinguishes a requested collection window from observed selected dates,
and explicitly avoids continuous/exhaustive coverage, accepted-thesis incorporation
or freshness claims. No-reference sources are not automatically classified as new
or unused. Older foundational sources remain valid selections for longitudinal
review. This is deterministic metadata accounting, not model-assisted screening.

Validation: 28 focused tests, 1,625 safe backend tests, 208 frontend tests, Python
compilation and production build pass. Synthetic 390/1280px browser checks (all
APIs intercepted; remote fonts blocked) cover saved coverage/reference limits and
explicit approval. Production verification follows. Original Pipeline, active
collections, automatic-synthesis pause and investor approval boundaries are preserved.

Next independent engineering: protect unsaved source/purpose/output choices when
navigating away from the processing-proposal form, with a scoped local draft and
explicit restored-choice notice. Restore only authoring choices, never pending
approval or an execution request; keep the existing exact submission/replay key.
Revalidate sources/baselines at save/approval. Genuine collection-to-approved-output
proof still awaits a completed source-only assignment and investor authorization;
shared Ready expansion remains after that proof. Historical schema and wider
live/investor acceptance gaps remain open; none of the eight priorities is closed.

T312 production verified: Render bff1b81648aed33a7bb117bac61330685631be8e;
Cloudflare 29f53b34-f643-4dd5-b75d-731133d57a4a. Exact hosted JS/service-worker
bytes and HTML marker match; Mac-agent health ok at 2.0 seconds. Original/library
authentication and missing-identity refusals pass. No live processing, source
mutation, paid research or investor decisions were performed.

## T311 — Full-note source readiness before processing approval

New full-note processing proposals now run local source planning at save. They
freeze source representation hashes, batch count and extraction warnings alongside
the T310 settings. Exact original IDs/bytes remain bound. Approval rechecks the
representation, the queued assignment checks it before starting shared research,
and the note adapter checks it again before enqueueing. Changed extraction cannot
silently substitute a different representation. Legacy T310 proposals retain their
frozen contract; no retrospective authorization or automatic reprocessing occurs.

The review displays planned originals/batches and per-source limitations. Unreadable
or omitted originals, damaged/encrypted PDFs, unapproved PDF-text conversion and
more than eight generation batches are blocked before saving. Oversized PDFs that
need OCR are explicitly blocked; interactive checks do not launch OCR, token-count
APIs or model calls. Native PDF page planning does not prove every figure is
readable. Provider context/budget validation still occurs at execution. Collection
breadth is unchanged and can exceed the selected generation pack.

Validation: 39 focused tests, 1,620 safe backend tests, 208 frontend tests, Python
compilation and production build pass. Synthetic 390/1280px review checks cover
readiness/warnings (all APIs intercepted, remote fonts blocked). Fixtures cover
representation drift, queue delay, PDF policy/OCR refusal, legacy replay and saved-
note integration. Production verification follows. No paid research or live approvals.

Next: genuine completed collection → explicitly approved processing → saved
outputs proof remains open. While waiting for that evidence, priority 3 independent
engineering is the saved proposal's coverage summary: selected publication range,
unknown dates, collection vs supplemental counts and exact-hash thesis references,
with clear limits (references do not establish incorporation). Reuse frozen source
metadata; no inferred accepted-thesis freshness, model screening or new coordinator.
Shared Ready expansion remains after the connected proof. Eight-priority live and
investor acceptance and historical security reference-schema gaps remain open.

T311 production verified: Render 5691d01d3323ad96dc40b2188b734a83b4056f34;
Cloudflare 56dd5159-eacd-4c11-8d6d-63dc650117e4. Exact hosted JS/service-worker
bytes and HTML marker match; Mac-agent health ok at 4.3 seconds. Original/library
authentication and missing-identity refusals pass. A read-only complete archive
inspection found four assignments, two completed, zero eligible completed source-
only assignments and no remaining history cursor. No live approval, paid research,
source mutation or Operations collection action occurred.

Next-action implementation map: processing_proposal_sources.context already
freezes role, ISO-normalized publishedDate, publisher, sourceKind and exact-hash
referencedBySavedThesis for each selected documentId. Derive a bounded coverage
summary from those frozen values and the saved discovery window, not current live
metadata or thesis.updated_at. Count known/unknown dates and types, collected vs
supplemental originals, historical/outside-window sources and hash references;
show observed date range without calling it continuous/exhaustive coverage. Keep
legacy proposals without sourceContext explicitly unknown. Tests must cover mixed
roles, missing dates, out-of-window history, legacy rows and no false thesis-
incorporation or freshness claims. Existing UI: src/processing-proposals.jsx.

## T310 — Frozen full-note and meeting processing choices

Collection-linked processing proposals now support the full versioned Lab note
and meeting preparation. Save freezes note model, purpose-specific prompt, investor
focus, PDF-text fallback choice and configuration digest; approval dispatches that
snapshot without consulting changed defaults. Public review exposes model/hash,
representation and up to eight additional calls capped at 32,000 output tokens.
Meeting date/type are frozen and use the existing shared report, without another
generation stage. Missing integration preserves the pending proposal. No changes
to the original Pipeline, collection workers or automatic-synthesis pause.

Next: prove one genuine completed collection → saved proposal → investor-approved
processing → saved outputs journey. The last read-only archive check found no
eligible completed source-only assignment; do not manufacture this proof through
paid QA. Continue independent source/output readiness engineering while awaiting
that evidence; shared-dashboard expansion follows connected proof. Full eight-
priority acceptance and historical reference-schema work remain open.

Validation: 19 focused proposal tests, 1,613 safe backend tests, 208 frontend
tests, Python compilation and production build passed. Synthetic browser checks
cover the 390/1280px proposal flow (all APIs intercepted; remote fonts blocked
after a font-load timeout), frozen note disclosure,
meeting requirements, reload and explicit approval. Release verification follows.
No live processing, research acceptance or collection actions were performed.

T310 production verified: Render 8e19f199b3e003d05a46a4fcd3d16550f31cbff2;
Cloudflare 0145a47d-41c2-4194-9016-633061bf3e28. Hosted JS/service-worker bytes
and HTML marker match. Mac-agent health reports ok (71.7 seconds old). Original
and library authentication/missing-identity refusals pass. No production writes
or paid runs were used for verification.

Next concrete engineering increment: use the existing local-only
pipeline_lab_note_sources.prepare planner when saving a full-note processing
proposal. Freeze representation hash, batch count and warnings in the proposal;
show unreadable/unsupported originals, PDF-text requirements and the eight-batch
bound before approval. Recheck the frozen representation before dispatch and pass
it through assignment_note; never invoke token-count/model APIs for this check.
Currently T310 freezes the representation policy, but actual readable/batch
planning still happens in assignment_note after the shared report. Surface this
remaining readiness gap rather than calling the full end-to-end build complete.
Keep real connected proof pending a completed source-only collection and explicit
investor processing approval. Do not expand the shared dashboard ahead of that
proof, duplicate Operations collection, or run paid research solely for QA.

## T309 — Foundational evidence in collection-linked processing proposals

The handoff now allows explicit supplemental selections from the same company's
stored-original library. The library is metadata-only, paginated, grouped by source
type and sorted by recorded publication date within groups, with search and clearly
labeled filename suggestions/unknown dates. Collection members are excluded from
this supplemental list; excluded/reference-only sources cannot be selected. Nothing
is preselected. At least one collected original retains the collection link.

New proposals freeze collection vs supplemental source roles, metadata dates and
exact-hash references found in the saved thesis source register. A reference does
not certify incorporation or current validity; absence means unknown, not unused.
Selected byte-identical duplicates are rejected. Source IDs, company, permissions,
bytes, baseline and 60 MB pack bound remain checked at save/approval. Existing T308
proposals keep their frozen choices and replay hashes. No new browser worker or
collection is created. Collapsing the handoff retains unsaved in-screen selections;
only saved proposals are durable across navigation.

Validation: 1,609 safe backend tests, 208 frontend tests, focused 15-test handoff
suite, Python compilation and production build pass. Full-app synthetic 390/1280px
checks cover supplementary selection, exclusions, search, pagination, collapse
retention, saved roles, reload and explicit processing links. No paid research,
production processing approval or source mutation was used for testing.

Next critical path: complete full-note and meeting choices in this proposal flow,
with exact frozen generation settings/cost disclosure; continue read-only inspection
for a genuinely completed source-only request. Real processing waits for its explicit
investor authorization. Unified dashboard expansion follows the connected proof.
Historical schema, real output quality and eight-priority acceptance remain open.
The wider picker lists supported stored originals; iCloud-only/research-storage
sources still use the existing Lab import path before this handoff can select them.

T309 production verified: Render d297b2b0f7df70bc86e2d99efb6bf1558efdf661;
Cloudflare 66aa4d12-a1aa-4733-ba7e-e01527309697. Hosted JS/service-worker bytes
and HTML marker match; final Mac-agent health ok at 5.8 seconds. Original endpoint
and new library endpoint authentication/missing-parent refusals pass. A transient
502 during rollout cleared before the final complete verification. A subsequent
read-only archive inspection covered all four current assignments (two complete),
with no eligible completed source-only parent and no further history cursor. No
live proposal or processing approval was created for QA. This preserves the genuine
journey/investor acceptance gap; independent handoff engineering continues.

Next-action detail: freeze full-note model/prompt/representation choices in the
proposal at save, expose their digest/model and up-to-eight additional calls, and
pass those exact settings to the existing assignment note worker after approval.
Add meeting date/type from the shared report with no extra generation stage. Do not
silently replace saved generation settings at approval or build another coordinator.

## T308 — Completed collection to explicit processing approval

Completed source-only assignments now expose “Choose sources & prepare processing
approval” above their history. No originals are preselected. The investor selects
from that collection, distinguishes longitudinal thesis review from a dated event
note, chooses draft outputs, and saves an immutable proposal without generation.
The proposal freezes source identities/bytes/hashes, collection dates, research
purpose, output choices and thesis/research baseline references. It does not alter
the source-only parent's authorization. Saving and reading do not wake workers.

Explicit approval checks the exact revision/digest, original permissions/bytes and
current baselines, then atomically links one deterministic assignment using the
existing coordinator. Changed evidence, stale baselines, another unfinished ticker
job or missing credentials block dispatch. Cancellation, concurrent approvals and
lost-response retries retain the same identities. Approved processing uses the
frozen originals without another collection, and links to saved jobs/outputs.
Approval authorizes generation only; finished research still needs investor review.

Validation: 1,603 safe backend tests and 208 frontend tests passed; final focused
handoff tests passed 10 after adding parent eligibility coverage. Compile/build and
full-app synthetic 390/1280px selection, event scope, save, reload, approval and
saved-job link checks passed. No production processing, paid QA, thesis acceptance
or automatic-synthesis change was made. Script: check-processing-proposals-ui.py.

Scope/next: this first handoff selects from one completed collection. Supplementing
foundational originals from the wider library, full-note/meeting configuration in
this handoff UI, and the shared Ready dashboard remain subsequent work. The normal
Lab full-note/meeting paths remain available. First inspect a genuine completed
collection through this UI, preserve missing-coverage/history gaps, and observe an
investor-authorized processing run without creating paid QA. Only then expand the
shared dashboard; historical schema and real-output/investor acceptance remain open.

T308 production verified: Render cf6511b8b03794e28ad37d8f1f656adce739914c;
Cloudflare 8477f2b5-56bc-4dd7-941d-9ea1af208915. Exact hosted JS/service-worker
bytes and HTML marker match. Final agent health was ok at 4.7 seconds. Initial
rollout checks saw transient 502/500 responses; the complete final read-only check
passed, including original authentication/missing-identity refusal. The new proposal
endpoint returned 401 unauthenticated and 409 for the still-running CVS collection.
CVS 6cdf8f71-0e5c-49c4-838a-525c0731a105 remains source-only/running with no
completed source receipt in its assignment yet. No completed source-only parent was
found in the latest 30-row archive page; this is not an exhaustive historical audit.
No live processing proposal was created or approved for QA. Genuine end-to-end and
investor acceptance remain open. Continue independent wider-library foundational
source selection/coverage work while awaiting an eligible real collection and
request-specific processing authorization; do not expand the dashboard first.

## T307 — Distinct longitudinal thesis review and event-note intent

New coordinated assignments freeze a researchPurpose: thesis_review or event_note
with event title/date. Server validation rejects event requests for thesis/whole-
stock outputs or a saved thesis-source selection. Explicit purpose enters research
instructions; event full-note follow-through freezes an event-debrief prompt rather
than the holistic note prompt. Summary output and saved history label purpose and
state that event completion does not update or establish thesis freshness. Recovery
receipts compare purpose/event identity. Legacy frozen requests remain unchanged.
Standalone Lab full-note generation remains its existing holistic-note path; this
release does not retrofit every note workflow or implement the pending-approval
handoff. Next: linked processing proposals from completed source-only assignments,
then exact-revision explicit approval using existing workers. See the revised
charlie-finish-sequence.md; dashboard expansion follows the connected handoff.

Validation: full safe backend suite, 35 focused assignment tests, 4 purpose tests,
208 frontend tests, Python compile/build and synthetic full-app 390/1280px event
form/submission checks pass. Fixtures exercised frozen event dispatch/replay and
no thesis delivery; no paid research or production processing was submitted.

T307 production verified: Render e45e516271fd7b612f4efe3aedb46e5e5fd0fecb;
Cloudflare 40451eec-1784-4060-922d-74394fdfb0fe. Hosted JS/service worker bytes
and HTML marker match; agent healthy at 3.7 seconds. Original authentication and
missing-identity refusal pass. Full suite passed 1,563 tests; final focused purpose
and assignment checks passed 39 after the additional replay test/event-date guard.

## Finish sequence and reporting cadence — October 15

The user authorized the explicit sequence in docs/charlie-finish-sequence.md and
requested status updates every 15 minutes. The existing development heartbeat is
ACTIVE at that interval with explicit progress reporting. Revised critical path: finish the collection-to-processing handoff and prove one
stock journey before expanding unified processing visibility. T308 adds the first
durable handoff; see charlie-finish-sequence.md. Analyst /approve accepts completed output; /run starts
generation. Keep those actions distinct and preserve the backfill synthesis pause.

## T306 — Ready checklist independent of unrelated desk loading

Ready to process previously waited for six unrelated research-desk reads before
mounting its own checklist. It now loads its own proposals/settings immediately,
without starting the desk overview poll while that section is open. Switching to
other desk sections resumes their normal refresh; their failures remain visible
there rather than blocking or mislabeling the ready checklist. Its own refresh,
error/selection disabling and explicit processing approval remain unchanged.

Validation: 207 frontend tests and production build pass. Full-app synthetic
390/1280px checks confirm the checklist is usable during an unrelated desk outage,
that overview reads resume on navigation, and that returning isolates those errors.
No submission or API write was made. Earlier read-only live Home/Lab/Ready checks
at both widths reported no request/page errors or document overflow; these are
screen checks, not collection/generation or investor-quality acceptance.
T306 verified in production: Render 7033b812e17f4f1ec719449a8276b0467f856258;
Cloudflare 70c52ff2-1503-47e7-b591-a5587765ea03. Exact hosted JS/service-worker
bytes and HTML marker match; Mac agent healthy at 74.1 seconds. Original access
checks pass. Read-only production-backed checklist loaded four proposals at both
390/1280px with zero API/page errors, overflow or writes. Nothing was processed.

Next: continue saved-object journeys and complete long-content/error-state
acceptance; keep automatic synthesis paused and Operations collection separate.

## T305 — Keyboard navigation in Lab source settings

The Lab source dialog now moves focus to Close when opened, keeps Tab and
Shift+Tab within its visible enabled controls, and supports Escape through the
existing unsaved-selection/note confirmation. Escape does not close while a parent
operation is busy. Closing restores the opener, or the stock search for a direct
link. Original Pipeline and collection/synthesis settings are unchanged.

Validation: 207 frontend tests and production build pass. Isolated full-app
390/1280px fixtures exercise initial focus, both Tab boundaries, dismissed and
accepted unsaved Escape prompts, and focus restoration with zero API writes.
This is bounded keyboard acceptance, not a whole-product accessibility audit.
T305 production verified: Render 4485e518dc611d37343b8361eb12142d790ff81e;
Cloudflare 9894e14e-1881-4045-8554-b12754286add. Exact hosted JS/service-worker
bytes and HTML marker match; Mac agent healthy at 88.1 seconds. Authentication and
missing-original refusal pass. Shared UI foundations also pass all 28 theme/viewport
combinations using the installed Python Playwright driver package (the default Node
module lookup was unavailable). No paid calls, approvals or API writes were tested.

Next: continue primary-workspace long-content/error-state and real-object
navigation acceptance; historical provider and genuine-run evidence gaps remain.

## T304 — Recover unsaved Lab source selections

Lab retains unsaved thesis/note source choices in the same browser tab across
reloads and navigation. Matching saved revisions restore the local draft; a newer
central revision requires explicit recovery or discard. Nothing saves centrally
or starts research automatically. Broken/unavailable browser storage is visible;
this is session recovery, not cross-device backup. Collection/workbench links also
warn before leaving unsaved selections. Initial hydration is gated so empty loading
state cannot overwrite existing choices; persistence runs before the next paint.

Validation: 207 frontend tests and production build pass. Synthetic full-app
390/1280px browser checks cover reload recovery, undo clearing the draft, and
explicit recovery after a central revision change, with no API writes. Original
Pipeline, queued collection and automatic-synthesis settings are unchanged.
T304 production verified: Render revision
7dd7345e202b499555817e4c502408c219afbe78; Cloudflare
4ee093dd-568c-44db-87d6-3ffc16a695cb. Hosted JavaScript and service worker
match built bytes; HTML release marker is T304. Mac agent reports healthy (110.1
seconds). Original endpoint authentication and missing-source refusal also pass.

Next: continue full-workspace acceptance and provider-evidence gaps; this bounded
recovery improvement does not certify all eight priorities or real end-to-end runs.

## T303 — Recorded meeting answers to reviewable thesis proposals

Saved follow-ups now offer explicit thesis comparison from their recorded answer.
The server resolves the exact work revision, meeting/question IDs and answer hash,
checks the current case/assumption, and freezes an attributed evidence snapshot.
Only recorded answer text is citable; the question, analyst interpretation,
resolution and next action are separate context. This is not a verified transcript.
The existing amendment workflow handles checkpoints, independent review, before/
after edits and investor acceptance; no live thesis writes occur on submission.
Changed work/answers/case block dispatch and application. Stable request replay and
one active thesis proposal prevent duplicate submission. Each meeting-evidence
model call is reserved durably; an interrupted call without a saved stage cannot
be replayed automatically. Existing document comparisons retain their own path.

Lab links the selected ticker to the existing company review workbench. The original
Pipeline and backfill synthesis pause remain unchanged. This fills a priority-6
engineering gap, not end-to-end live acceptance or all eight priorities.
Validation: 1,559 backend / 205 frontend tests pass, Python compile and production
build pass; isolated 390/1280px component checks cover saved-revision submission,
active-proposal blocking, review routing and separate question/answer/interpretation.
No paid research or investor approval was executed. T303 is verified on Render
14639b997131c2ee505d254d51187b6a4378d7cf and Cloudflare
76402880-6dd3-4bb7-ba57-3f6662c0cbb8, including exact hosted JS/service-worker
bytes and HTML marker. Mac agent healthy at 63.4 seconds on the release check.
Next: verify this handoff with an investor-requested real meeting/answer when chosen;
continue Lab/whole-workspace acceptance and historical provider evidence gaps.

## T302 — Ready to process synthesis checklist

Added a prominent Ready to process link in the desktop sidebar, mobile workspace
menu, Research desk and Collection view. The checklist lists detected CATALYSTS
folder proposals, supports ticker/event filtering and explicit multi-selection,
and queues only selected jobs. It leaves all automatic synthesis switches unchanged
and never approves finished research. STOCKS libraries and analyst tasks link to
their existing output/review controls; this is not a claim that every imported file
is a ready generation job. Latest 100 proposals are disclosed.

Collection and the checklist now show the three independent automatic synthesis
settings with direct links, including honest unavailable/expired states. Backfill
synthesis remains paused. Proposal approval validates up to 100 UUIDs and atomically
transitions only still-proposed synthesis jobs; repeat clicks cannot create jobs,
and alerts are acknowledged only for actual transitions.

Verified T302: 1,547 backend and 205 frontend tests pass; Python compile/build pass.
390/1280px synthetic browser checks verify selected-only dispatch, hidden-selection
counts, no automatic mutations and readable panel width. Render revision
5a77e9de34c962ae196b6dd7d3c6b61f0b55d652 and Cloudflare version
c9ec2023-138f-487d-a5bd-1b43460ddcad verified with exact hosted JS/SW bytes and
HTML marker. Mac agent healthy (93 seconds); production read showed four pending
proposals, both global synthesis switches off and zero analyst switches on.
No production synthesis or paid QA run was launched.

## T301 — Backfill automatic synthesis paused

Investor requested no automatic synthesis for newly downloaded backfill originals.
Verified production settings: catalyst folder Auto-fire off (already off), new-file
research intake disabled (was on), all analyst earnings/takeaways auto modes off
(Medical Devices was enabled and is now disabled). Prior settings saved privately
in the AlphaSense state folder. Keep off until investor re-enables them.

Fixed scheduled collection dispatch forcing every pending recap activity through
/run even when analyst auto mode was off. Scheduled collection now leaves pending
activities alone; explicit researchCommand dispatch remains explicit authorization.
Local audit found no unfinished researchCommand, note, or generation-bearing
assignment; CVS catch-up is source-only. No originals or research results deleted.
One META synthesis 7e09d0ea-1aaa-4a96-86e4-b56c2cfa3272 was already running from
13:50:53 UTC before the pause; it was not cancelled or retried.

Controls: Catalysts / Auto-Pilot; Analyst team / each analyst / Auto Mode; Research
desk / Evidence & changes / new-document automation. Collection/import continues.
Verified T301: 1,544 backend unit tests and 203 frontend tests passed; compile/build
passed. Render a6cde8d56eb39407b0dda98a15b3a4e5ec63ac82 and Cloudflare
8b3e486e-d8bc-4023-8fe7-cdce80bfedb0 verified, including exact hosted JS/SW bytes,
HTML marker, and healthy Mac heartbeat (54.4 seconds). Post-release API reads confirm
both global switches false and zero analysts with automatic earnings/takeaways on.

## T300 — Collection attention recovery and complete unfinished inventory

Audited all 112 attention requests, including older items hidden by the latest-50
snapshot. Cancelled 33 false/stale automatic signals and 11 duplicate/superseded
requests after reviewing frozen context and canonical receipts; originals and
canonical jobs remain intact. Requeued 66 for verified browser/source completion,
not claimed complete. AVB successor destination and AMZN external terms acceptance
remain explicit user dependencies. Private audit records preserve every old issue.

The snapshot now includes all unfinished work plus the latest 50 terminal requests;
the authenticated sync envelope allows 5 MB. Broker duplicate comparison recognizes
only the observed full delivery-watermark line after source IDs match. HUM, IQV and
LH original/candidate pairs matched per-page extracted research with this rule;
unknown footers, changed body text and blank pages still fail closed. GOOGL's earlier
temporary candidate is absent and requires a verified re-export. Originals were not
rewritten or bulk reclassified. Existing attribution/duplicate guards already cover
many historical false triggers; retries still require primary-event verification.

CVS last full/condensed thesis save was August 25. Queued source-only assignment
6cdf8f71-0e5c-49c4-838a-525c0731a105 for July 17–October 14 and up to 200 relevant
originals across all four categories. A last-save timestamp is not an evidence
cutoff; seven-day event recaps are separate from thesis catch-up. No research or
thesis approval was launched for this audit.

Also fixed workbench condition validation overwriting the work-record ID with the
last condition ID, which could break subsequent revision saves. Regression coverage
keeps record/request/revision identity stable as conditions reorder or disappear.

Verified release T300: 1,543 backend unit tests and 203 frontend tests passed;
Python compilation and production build passed. Render revision
18c8964241bf10e6d65fba3f6b8c3ae7dbb242b0 and Cloudflare
4623ab85-5231-417a-8c85-d34b9e32db05 verified with exact hosted JS/service-worker
bytes and HTML marker. Mac agent restarted, healthy at 8.3 seconds on final check.
Initial deployment checks briefly returned 502/stale heartbeat; subsequent reads
recovered. Cloud snapshot contained 122 requests with AVB/AMZN still attention.
CVS catch-up reached the Mac as request 9f7ced1d-7b7a-42d1-9747-6e51f0cfff4d,
queued with four pending searches. Existing CVS recap pipeline job
17e9a1d8-81b7-455a-8fb4-fe631a81e9d3 completed at 13:46:51 UTC, and activity
a3ab6d7b-14db-4901-97df-16b372b67bb1 is pending_review, not approved.
Next: observe Operations recovery receipts, reconcile any renewed source errors,
resolve AVB organization with investor, and continue answer-to-proposal engineering.

## T297–T299 — Configurable collection library and larger selected packs

Collection controls default to 40 relevant originals and accept 1–1000; the explicit
scope is frozen and reconciled on submission/replay. Legacy requests lacking the
field retain eight. Source-only library verification processes one original at a
time before completing without research. Lab checks, original imports, exact-ID
handoffs and versioned notes accept more than eight originals (up to the existing
1000-reference settings bound). Per-original/pack byte limits remain 15/60 MB.
Full notes retain complete size-aware batching and eight-call budget; Stock Analysis
retains its disclosed bounded excerpt context, not full-library exhaustive review.
Original Pipeline behavior is unchanged; no paid research or approvals for QA.

Final validation: 1,540 backend tests and 203 frontend tests passed. Synthetic
mobile/desktop checks submitted a 25-original source-only scope and verified its
matching receipt; the mobile layout was inspected. A 25-source note preparation
test verified five complete batches and rejected omission. Larger iCloud/Research
receipt validation includes every identity. Generation rejects oversized packs
before loading source bodies; collection-only verifies one original at a time.
Model-policy/build gates passed. Verified Render
49904729bb9f0a6d7027801937b066ddddbd26ad and Cloudflare
928df50e-538f-44db-aee1-036f557c33b4 with exact T299 hosted JS/service-worker
bytes and HTML marker. Agent restarted to reload collection helpers and verified
healthy (70.1 seconds). A transient 502 on a read-only missing-original check
returned the expected 404 on retry; unauthenticated access returned 401.
The Operations automation retains its separate chat and now honors frozen scope.
One CVS event request completed with one exact-byte imported original and a saved
activity receipt (autoRan false); the second was collecting. This is collection
acceptance, not proof of finished recap or a live greater-than-eight research run.
Continue eight-priority follow-through from the acceptance ledger; no all-done claim.

## T296 — Scheduled event originals can reach Charlie

Registered scheduled recap requests now enqueue eligible event-folder PDFs into
exact-byte cloud original sync; standalone event runs and managed command imports
remain separate. Completion requires matching receipts before recap dispatch and
retains eventSources. Topic metadata accompanies new imports; existing bytes and
metadata are preserved. Eight-original research assignment bounds are unchanged.
Synthetic tests cover event handoff, preserved destination, exact replay and blocked
dispatch without a receipt. Full backend/frontend suites and build passed.
Verified Render 01d9b50aa7e8bc450a940a74593a59eaf64c0989 and Cloudflare
732983fc-c446-469c-85d4-68f6759ea939, exact hosted T296 assets and healthy agent.
Both CVS event-import requests were requeued without dispatch reservations and the
cloud snapshot acknowledged. Its separate older stock request remains blocked on
AlphaSense date-filter verification. No collection/research completion is claimed.

## T295 — Eight-priority audit and connected Home/company navigation

The user renewed completion of all eight priorities. Use
`docs/eight-priority-acceptance.md` as the explicit evidence/remaining-work ledger;
Lab micro-releases are not phase acceptance. Read-only live inspection confirmed
WELL remains attention with no report/completion and unknown provider outcome.
ABT has a complete assignment, visual/stock-summary artifacts and available pending
review package; this is saved-output evidence, not quality approval.

Home upcoming meetings now navigate to the exact saved meeting and company, using
Eastern calendar dates and rejecting invalid dates/identities. Company quick
access includes research/outputs, Lab sources, meetings and valuation/scenarios
while preserving ticker and section. The existing visual style is retained.
201 frontend and 1,533 backend tests passed, plus model-policy/build gates.
Synthetic 390px/1280px browser checks verified exact meeting/company destinations
without writes; the mobile company panel was visually inspected. No paid research,
research decisions, original changes or external messages. Verified Render
`613002c220cecef3dc45aa3f1f12204482ab7abb`, Cloudflare
`a585d667-886e-4a71-ad3f-c0db47c37e21`, exact T295 hosted JS/service-worker
bytes and HTML marker. Agent healthy (87.9 seconds old); endpoint auth checks passed.
Follow-through code audit also found the existing answer-hash/assumption-linked
versioned workbench; extend/verify its proposal connection rather than duplicate it.

Next: continue the historical provider-schema boundary and audit/implement the
explicit meeting-answer-to-proposal handoff; do not substitute cosmetic Lab work.
A user question is pending for a genuine research ticker/output request because
paid research solely for acceptance testing remains prohibited. All eight outcomes
remain subject to the acceptance evidence described in the ledger.

## T294 — Inspect the checked source pack before generation

The Lab source-check result now expands into the reported original filenames,
exact byte counts, source identities and optional recorded SHA-256 fingerprints,
labeled with task and saved revision. Previously only the checked count was shown.
Partial verified originals remain inspectable alongside blockers; this does not
turn a partial check into a ready pack. No downloads, source moves, additional
checks or research are triggered by expanding the receipt. Original Pipeline is
unchanged.

200 frontend tests, model-policy gate and build passed. Synthetic desktop/390px
checks verified that the expanded receipt shows both original names, correct sizes
and stored identities and exposes the recorded fingerprint. All API calls were
mocked; no paid research or approvals. Verified Render
`82b1330cc2540cc3a06364753228aa9c5ac67a29`, Cloudflare
`01a7117c-9146-4a3f-8429-bb657a9c0351`, T294 HTML and exact hosted JS/service-worker
bytes. Agent healthy (97.5 seconds old); endpoint authentication checks passed.
Next: real source-to-output acceptance and investor review remain open; preserve
the historical valuation provider-schema checkpoint.

## T293 — Bind source checks to the saved selection

Lab validates source-check responses before displaying success or making generation
controls available: matching task/revision, checked-only state, unique selected
original IDs, names, hashes, byte bounds and a complete pack when unblocked.
Malformed or mismatched responses leave the check unavailable with a recoverable
error. Valid blockers and older servers without generation support remain readable.
The backend still performs byte hashing and rechecks originals before dispatch;
this frontend validation is not independent byte verification or research approval.

200 frontend tests, model-policy gate and build passed. Synthetic desktop/390px
checks rejected an unselected original and then displayed the matching check.
Only mocked check requests were issued; no research or approvals. Verified Render
`2eef477733e2f8e4b3bd5687a3912761b35dfd5b`, Cloudflare
`1c61fff0-2f26-482a-9b51-4c37c584d32f`, T293 HTML and exact hosted JS/service-worker
bytes. Agent healthy (64.4 seconds old); endpoint auth checks passed. Backend/agent unchanged.
Next: authorized real source-to-output acceptance and investor review remain open;
historical valuation remains at its documented provider-schema checkpoint.

## T292 — Filter Lab sources by storage location

Lab source review can now isolate Charlie originals, Research storage or iCloud
files while retaining document-type, date and text filters. Clear source filters
restores the full inventory view without changing selections, sort or grouping.
This makes import candidates easier to review without moving originals or treating
storage location as evidence of byte verification. Original Pipeline is unchanged.

198 frontend tests, model-policy gate and build passed. Synthetic desktop/390px
checks isolated each storage location and reset filters, preserving both selected
originals and an unselected iCloud file with zero writes. Verified Render
`738ce27a16f094c468319c4557e7b1b6072f5a5e`, Cloudflare
`5c3cd956-1ced-4648-911f-137e42c127d4`, T292 HTML and exact hosted JS/service-worker
bytes. Agent healthy (5.7 seconds old); endpoint authentication checks passed. Backend/agent unchanged; no paid research or approval actions.
Next: real source-to-output and investor acceptance remain open; preserve the
historical valuation provider-schema checkpoint.

## T291 — Resolve unavailable Lab selections individually

Lab now lists missing selected originals individually, with readable iCloud
folder/filename or stored-source identity and a per-item deselection checkbox.
Previously only a missing count was visible, so users could not remove one absent
source without clearing the task selection. Changes stay local until Save Lab
settings; the other task and original files remain untouched. Reload can restore
unsaved removals. Source identities remain inspectable; no filename is guessed for
missing Charlie originals. Original Pipeline is unchanged.

198 frontend tests, model-policy gate and production build passed. Synthetic
390px/desktop browser checks deselected one missing original, preserved visible
sources and the other task selection, then restored it through reload with zero
API writes. Verified Render `6466f954f100154d9edd45af3f416573e62acbd7`,
Cloudflare `7d4e6085-e46d-44e5-97a8-ad7cac4281dd`, T291 HTML and exact
hosted JS/service-worker bytes. Agent healthy (95.6 seconds old); endpoint auth
checks passed. Backend and agent unchanged.
Next: real source-to-output acceptance and investor review remain open; historical
valuation remains at the documented provider-schema checkpoint.

## T290 — Validate Research-storage import receipts

Research-storage import success now requires matching request/company/task/base
revision, the next saved revision, no research dispatch, and nonempty bounded
source/destination/hash/size receipts. When the original saved revision is still
loaded, returned Research identities must exactly match its selected originals.
Replay against a newer loaded revision validates the original request signature
and receipt structure, without comparing against unrelated newer selections.
This is receipt validation, not a new browser-side hash of original bytes; the
backend remains responsible for exact-byte verification. A malformed success
preserves pending identity and existing inventory rather than announcing success.

198 frontend tests, model-policy gate and build passed. Synthetic desktop/390px
checks retained a wrong-task receipt and reconciled a subsequent matching receipt
with the same request body. All writes were intercepted fixtures; no real import,
paid research or investor approval was performed. Verified Render
`b755a5d18865fa4acf1a070b221ac66658750b60`, Cloudflare
`83ab3d75-e127-44ea-b019-df8d3d05f35d`, T290 HTML and exact hosted JS/service-worker
bytes. Agent healthy (3.3 seconds old); endpoint authentication checks passed.
Backend/agent unchanged. Next: real source-to-output and investor acceptance remain
open; preserve the historical valuation provider-schema checkpoint.

## T289 — Read-only reconciliation before iCloud resubmission

A retained iCloud import submission now checks its exact saved request through the
read-only status endpoint first. Matching company/task/revision and verified
receipts clear local uncertainty without submitting again. Only a confirmed 404
permits resending the same saved request identity; authentication, network and
receipt mismatch failures retain it. Invalid local request shapes are refused
before constructing a status URL. Original Pipeline remains unchanged.

197 frontend tests, model-policy gate and build passed. Synthetic desktop/390px
checks retained a mismatched company response, then reconciled a matching queued
request with zero API writes. No paid research or investor approvals occurred.
Verified Render `52d5d3d898c99c6ba1dbaad8fc10e76c77c6fa3c`, Cloudflare
`45a1564e-9687-49f9-8256-1fb788c17999`, T289 HTML and exact hosted JS/service-worker
bytes. Agent healthy (82.8 seconds old); endpoint auth checks passed. Backend and
Mac agent unchanged.
Next: follow the Lab real-run acceptance sequence on authorized research; synthetic
recovery checks do not establish source coverage or investment quality.
Concrete next engineering item: Research-storage imports in `pipeline-lab.jsx`
still clear pending state after request-ID-only validation; bind their returned
input/revision/source/destination/hash/size receipts before displaying success.

## T288 — Validate iCloud import completion receipts

Lab verifies import identity, company, task/revision, frozen original hashes and
sizes, destination identities and completed selection revision before displaying
completion or clearing a submitted request. Malformed status preserves the last
known progress and disables new imports until a valid refresh. Exact-byte checks
remain enforced by the backend; the UI now refuses incomplete completion claims.

196 frontend tests, model-policy gate and build passed. Synthetic desktop/390px
checks refused a mismatched hash without refreshing inventory or reporting success;
a subsequent valid receipt preserved unsaved source selections and respected a
cancelled reload. No API writes or paid research were used in these UI checks.
Verified Render `d77ba2e021399999201e1ed483623db7f681a221`, Cloudflare
`73048bdc-e4f7-4cc2-b6de-d2d6c64cd97d`, T288 HTML and exact hosted JS/service-worker
bytes. Agent healthy (67.5 seconds old); endpoint auth checks passed. Backend and
Mac agent unchanged.
Next: real source-to-output and investor acceptance remain outstanding; continue
from the Lab acceptance sequence without launching paid research merely for QA.

## T287 — Bind submission recovery to the frozen assignment plan

Assignment submission receipts and read-only reconciliation now require matching
company, dates, output set, focus/horizon, public-data choice, source-only choice,
Lab selection/version/digest, full-note representation choice, meeting settings
and refresh origin. Matching just the request ID no longer clears pending intent.
Server-generated execution fields are ignored; documented whitespace/output-order
normalization and omitted false choices are supported. Missing or mismatched plans
retain the exact request for inspection without dispatching replacement research.

194 frontend tests, model policy and build passed. Synthetic desktop/390px checks
verified that a same-ID/different-output receipt preserves recovery, then a matching
receipt clears it through GET reconciliation with zero writes. Verified Render
`b4307fa0889a42adf23b40333422cbedb3db6562`, Cloudflare
`c310c6ca-8ee0-4091-903c-c0af4b7ac2d3`, T287 HTML and exact hosted JS/service-worker
bytes. Agent healthy (76 seconds old); read-only endpoint auth checks passed.
Backend/agent unchanged; no paid QA or approvals.
Next: actual source-to-output acceptance still requires an authorized real request
and investor review. Historical valuation stays at its documented provider-schema
checkpoint. Continue independent recovery/receipt consistency review as needed.

## T286 — Open Lab directly from a ticker

Lab now accepts a ticker directly even when it is absent from the stock cards.
The action opens source settings/collection controls and updates the company route
so reload/bookmark restores the chosen ticker. It performs no ticker-add write,
creates no thesis, and starts no collection or research. Syntax validation matches
the Lab API; it does not verify the company's identity. Original Pipeline remains
unchanged. Lab navigation now uses the existing company-aware routing callback.

192 frontend tests, model policy and build passed. Synthetic desktop/390px checks
verified invalid/multiple-symbol rejection, normalized new-stock entry and reload
without server writes or generation. Mobile form inspected; no horizontal overflow.
Verified Render `bdf0fbe5d495269fc436f1a93ca858446ec67c2e`, Cloudflare
`06b0f811-5aaa-4a45-8096-d08323f6d95d`, T286 HTML and exact hosted JS/service-worker
bytes. Agent healthy (72.2 seconds old); read-only endpoint auth checks passed.
Backend/agent unchanged; no paid QA or approvals.
Next: follow an actual authorized request through collection and saved drafts for
real source-quality/investor acceptance. Historical valuation retains the documented
provider-schema checkpoint; ticker entry alone is not completed automation.

## T285 — Visible partial delivery and downstream failures in Lab

Coordinated Lab runs now show each requested output's saved-receipt status above
the collapsible history. A failed full note stays visible beside already saved
thesis/one-pager drafts, with an exact note/recovery link. Parent completion and a
reserved note ID do not prove delivery; absent receipts are explicit. Recorded
output errors remain visible even alongside a saved receipt. Source-only runs
state that no paid outputs were requested. Original Pipeline behavior is unchanged.

191 frontend tests, model policy and build passed. Synthetic desktop/390px checks
verified partial outputs, downstream failure and recovery link remain visible with
history collapsed, with zero writes. Mobile layout inspected; no overflow.
Verified Render `b77edfdd43d0d2aab91c978973eb39f83f073cbc`, Cloudflare
`0223306a-0b7a-4691-81f0-4f2d64b2e9de`, T285 HTML and exact hosted JS/service-worker
bytes. Agent healthy (65.6 seconds old); read-only endpoint auth checks passed.
Backend/agent unchanged; no paid QA/approvals.
Next: exercise the full source-to-output acceptance sequence only on a real
authorized research request; inspect remaining engineering gaps without launching
paid QA. Historical valuation stays at its documented provider-schema checkpoint.

## T284 — Compare local note recovery with a saved revision

Lab note review now offers a read-only comparison of local title/prose with the
saved revision currently open, with both revision numbers explicit. It works for
in-progress edits and recovery from an older baseline. Desktop uses parallel
columns; mobile stacks them. It does not fetch or claim the newest revision,
rebase edits, save research or change acceptance. The original-revision recovery,
explicit discard and server conflict checks remain in force.

188 frontend tests, model policy and build passed. Synthetic 390px/1280px checks
verified exact titles/prose, read-only fields, current/older baseline labels,
recovery after navigation and explicit discard with zero server writes. Mobile
comparison inspected visually; no horizontal overflow. Verified Render
`60cbe4e5ecc0ce2408938065b0682e50f7bacddb`, Cloudflare
`2a229277-0a8a-48a7-9d8f-dedd979200ee`, T284 HTML and exact hosted JS/service-worker
bytes. Agent healthy (0.3 seconds old); read-only endpoint auth checks passed.
Backend/agent unchanged; no paid QA or investor actions.
Next: real collection/source-quality/investor acceptance remains outstanding;
review the coordinated Lab run's presentation of partial outputs and actionable
failures without dispatching test research. Historical provider schema remains
at docs/historical-security-mapping.md's documented checkpoint.

## T283 — Recover local note edits across navigation

Lab now retains pre-submission title/prose edits in sessionStorage, scoped to API,
stock and note identity with the exact base revision. Reopening the same revision
restores its edits. If the saved revision advanced, recovery stays separate and
opens its original revision explicitly; it never rebases onto the latest draft.
Existing server revision conflicts still apply. Confirmed saves and explicit
discard clear the copy; uncertain submitted edits retain their existing replay
identity and take precedence. Corrupt/quota-failed recovery is visible, not treated
as saved. No server autosave, new generation or acceptance occurs from editing.
Session storage is limited to this browser tab/session, not cross-device backup.

188 frontend tests, model policy and build passed. Synthetic 390px/1280px checks
verified reload and app navigation recovery, changed-baseline separation, original
revision restoration and discard with zero server writes. Lost-response reconciliation
also passed on both viewports, including clearing the local copy after confirmed save.
Verified Render `19cd248e50023c4d8c14dd5d5bd3d44b5447241d`, Cloudflare
`232cb1a5-f2f2-4dea-9153-e254fcab91c2`, T283 HTML and exact hosted JS/service-worker
bytes. Agent healthy (11.9 seconds old); read-only endpoint auth checks passed.
Backend/agent unchanged. Real collection/source-quality and investor
acceptance remain unverified. Next: make revision-conflict comparison easier without
automatically rebasing or overwriting investor edits; retain the independent
historical provider-schema checkpoint from docs/historical-security-mapping.md.

## T282 — Protect edits when leaving Lab note review

Closing Lab settings, opening another saved note from its job row, explicit
Discard, and Lab's own navigation controls now ask before abandoning changed
note prose or title. Cancelling preserves edits; returning to baseline permits
clean navigation. A beforeunload guard covers page reload/close where supported.
Pending uncertain submissions still use their existing session recovery and
cannot switch notes through job-row buttons before reconciliation. Unsaved work
is visibly labeled as screen-local: this is not autosave and does not intercept
all application-wide sidebar/hash navigation. Save a revision before leaving.

186 frontend tests, model policy and build passed. Synthetic desktop/390px checks
verified cancellation, explicit discard, clean close, title-only edits and the
unload guard without server writes. Existing lost-response edit recovery also passed
synthetic reload/replay checks on both viewports. Verified Render revision
`2b1ae015dc24e33493f9d950ad083a255a1c2b2f`, Cloudflare
`a03f417e-db4b-4e66-b32c-c5fdb58e3126`, exact hosted JS/service-worker bytes and
T282 HTML. Agent healthy (91.7 seconds old); read-only original endpoint checks passed.
Backend/agent unchanged; no paid research or investor actions. Historical provider
documentation checkpoint is recorded in docs/historical-security-mapping.md;
current OVERVIEW documentation does not resolve historical currency/schema needs.
Next: persist pre-submission note edit buffers across app navigation with exact
base-revision conflict handling; real source-quality/investor acceptance remains
unverified. Do not treat these local checks as a complete unattended research run.

## T281 — Consistent source dates and metadata labels

Lab source sorting, recency filters and date display now share timestamp parsing:
naive database timestamps are UTC regardless of the browser's time zone. Calendar
publication dates retain their day; impossible dates such as February 30 are unknown
and excluded from publication-only/recency views instead of rolling into March.
Unknown document kinds fall back to filename suggestions without a recorded-type
label. Original Pipeline, stored metadata, selections and research are unchanged.

186 frontend tests, model policy and production build passed; focused date tests
also passed in Pacific/Honolulu. Synthetic 390px/1280px checks verified displayed
publication dates, source selection and exact fixture downloads with zero writes.
Verified Render revision `390a4bd47ef33af2f4e7f6b2a8101f6837875078`, Cloudflare
`95b1de04-5615-4555-b309-d859e0905db7`, T281 HTML and exact hosted JS/service-worker
bytes. Agent healthy (92 seconds old); read-only original endpoint checks retained
401 without auth and 404 for absent identity. Backend unchanged; no paid QA or approvals.
Next: real source-quality/investor acceptance remains unverified. Independent
historical valuation work remains at the provider-schema/assignment-locked storage
checkpoint in docs/historical-security-mapping.md; do not enable ingestion from
synthetic evidence alone.

## T280 — Inspect originals from the Lab picker

Stored thesis originals in Lab now have a download-for-review action, using the
exact storage ID and company scope rather than filename matching. The read-only
endpoint applies existing original eligibility/15 MB bounds, checks stored bytes,
returns the unchanged attachment and its SHA-256, and uses no-store/nosniff/sandbox
headers. Existing central authentication applies. Missing, malformed or excluded
originals fail visibly. Research-storage and iCloud-only sources still need their
existing explicit import before this action is available. No files move and no
analysis, extraction or model call occurs from reviewing an original.

Verified Render revision `451c50354b00e5166e1bbb845c5a9eaf78e36501`, Cloudflare
`5bc4ab5b-0041-4c09-b165-534c29aa95b8`, T280 HTML and exact hosted JS/service-worker
bytes. Agent heartbeat healthy (65.6 seconds old). Live read-only checks confirmed
401 without auth and 404 for an absent exact identity with auth. 1,533 safe backend
tests, 184 frontend tests, compile, model policy and build passed. Synthetic desktop/
390px download checks verified fixture bytes and no writes; backend tests distinguish
same-named IDs and reject wrong-company, malformed and excluded originals.
No paid QA or live research/approval changes. Next: real source-quality/investor
acceptance evidence; historical valuation remains at its documented security-mapping
provider-schema/assignment-locked storage checkpoint.

## T279 — Collected-source follow-through

While Lab assignment controls are open, a newly completed browser-source assignment
with a saved source list refreshes clean source settings/inventory automatically.
Unsaved selections instead remain intact with a completion notice and comparison/
reload guidance. Existing completed assignments offer a visible Review collected
sources in Lab action that returns to the source picker with the same protection.
Restoring the same source identities now clears dirty state regardless of selection
order. The initial status snapshot does not trigger automatic reloads; completed assignments
from saved Lab selections are excluded. No extra browser worker, import, selection,
research submission or approval is dispatched. Completion is not exhaustive coverage.

Verified Render revision `ece442b57e6acc9e44678cf770953780a678e7b8`, Cloudflare
`3784be66-15c9-47ef-b853-5819e0a4814d`, T279 HTML and exact hosted JS/service-worker
bytes. Agent heartbeat healthy (3.8 seconds old). 184 frontend tests, model policy
and build passed. Synthetic 390px/1280px checks verified new assignment completion,
explicit source review, dirty-selection protection and automatic clean inventory
refresh with zero writes. Backend unchanged; no paid QA/live research or approvals.
Next: real collection/source-quality and investor acceptance evidence; continue
independent engineering gaps as found.

## T278 — Compare and reconcile source choices

Dirty Lab selections can now be compared with the latest saved configuration,
showing source identities present only locally or only in saved settings for each
task. The investor can retain local choices against that baseline for review, or
explicitly confirm replacing them with saved choices. Neither action saves,
imports or starts research. The subsequent save retains server revision checks.
This supplies a recovery path after background imports or another device changes
settings without silently merging unlike iCloud/Charlie source identities.

Verified Render revision `b6ad7141da41bba6e3582ae812dc19503840aab2`, Cloudflare
`bbaac0aa-0888-494a-9790-ac6afe0b15fd`, T278 HTML and exact hosted JS/service-worker
bytes. Agent heartbeat healthy (73.4 seconds old). 183 frontend tests, model policy
and build passed. Synthetic 390px/1280px checks compared updated saved settings,
retained local choices, then explicitly adopted saved choices with zero writes.
Backend unchanged; no paid QA or live research/approval changes.
Next: collection follow-through and real source-quality/investor acceptance evidence.

## T277 — Source groups in Lab

The source picker now presents matching documents in labeled document-type groups
with counts, keeping the selected sort order within each group. Investors can
switch back to a flat list. Grouping composes with search, publication-date filters
and selected-only review; selection identities and saved settings do not change.
This organizes the display without moving originals or treating folder names as
relevance. Recorded versus filename-suggested types remain labeled per source.

Verified Render revision `a8515c90b5f3edd6c30290d88bced990b4686f89`, Cloudflare
`8fd90468-3bd1-484f-88a6-8b03b6e021af`, T277 HTML and exact hosted JS/service-worker
bytes. Agent heartbeat healthy (54.9 seconds old) after transient deployment 502.
183 frontend tests, model-policy gate and build passed. Synthetic 390px/1280px
checks verified group/flat toggling, publication filtering and hidden selections
with zero writes. Backend unchanged; no paid QA or live research/approval changes.
Next: source-review reconciliation and collection follow-through; real source
quality and investor acceptance remain open.

## T276 — Explicit uncertain-edit recovery

Lab now restores an edit with an unconfirmed save response from the existing
session journal when its note is reopened, showing the submitted title/text read-only
and an explicit Reconcile same edit action. It reuses the original event identity,
baseline and body; a later edit cannot silently replace or be discarded in favor
of that pending request. Discard and acceptance are disabled until reconciliation.
Storage verification occurs before submission. Definitive validation/conflict
responses clear the pending identity; ambiguous failures preserve it. Recovery
is scoped to the same browser session; this is not cross-device unsaved storage.

Verified Render revision `bd9bd1a3ee03702469b408904c3825a14dceadc7`, Cloudflare
`924c1046-6e7a-49da-b43b-a32580379fc7`, T276 HTML and exact hosted JS/service-worker
bytes. Agent heartbeat healthy (4.9 seconds old). 182 frontend tests, model-policy
gate and build passed. Synthetic 390px/1280px checks simulated a lost edit response,
reloaded the page, restored read-only submitted text and reconciled the identical
event/body. All writes were intercepted fixtures; no live research or approvals.
Next: source-review reconciliation and collection follow-through; real source
quality and investor acceptance remain open.

## T275 — Preserve edits during background imports

A completed iCloud import no longer automatically reloads Lab settings while the
investor has unsaved source selections. The current selections stay visible and a
notice explains the completed import and explicit reload. Clean settings still
refresh automatically. Any prior byte-check result is invalidated in both cases.
Reload keeps its existing discard confirmation and revision conflicts remain
server-enforced; this does not silently merge or overwrite imported selections.

Verified Render revision `1f801dbf7ddc5ce2cf9195fa84a50db17b175af9`, Cloudflare
`2fdc2526-bcaa-498c-870f-ca015d21e071`, T275 HTML and exact hosted JS/service-worker
bytes. Mac heartbeat healthy (10.5 seconds old). 182 frontend tests, model policy
and build passed. Synthetic 390px/1280px checks verified background completion
preserves dirty selections without inventory reload, and declining explicit reload
keeps edits; zero write requests. Backend unchanged; no paid QA/live approvals.
Next: source-review reconciliation and collection follow-through; real source
quality and investor acceptance remain open.

## T274 — Complete revision browsing

Lab notes now page through older revisions beyond the first 50, preserving loaded
history when switching revisions. An exact opened revision stays represented in
the selector even if outside the loaded page. Failed history requests leave the
cursor available for retry. Discard unsaved edits now restores the saved title and
text, so reentering the editor cannot resurrect discarded changes. No research,
acceptance or stored-note mutation occurs from browsing/discarding.

Verified Render revision `bdd7a37a1b647ea56ee91e7506b04b6d6dc68f63`, Cloudflare
`d49783b9-d449-40fd-b555-f55d79c28e93`, T274 HTML and exact hosted JS/service-worker
bytes. Agent heartbeat healthy (79 seconds old). 182 frontend tests, model policy
and build passed. Synthetic desktop/390px checks loaded 60 revisions, selected the
oldest without losing its option, discarded/reopened edits, and refused cross-stock
notes with zero writes. Backend unchanged; no paid QA or live approvals.
Next: source-review and collection follow-through usability; real source-quality
and investor acceptance remain open.

## T273 — Publication-date source review

Lab can now restrict the source view to recorded publication dates, excluding
upload/modified dates, invalid dates and future dates. Combine with the existing
recency/type/search filters to review recent publications without treating an old
newly uploaded report as new evidence. The default inventory view is preserved.
Deselect visible removes only the displayed task selections, preserving hidden
and missing selections; neither filter nor selection edits start research or save
automatically. Original Pipeline and source files are unchanged.

Verified Render revision `e3b96dfd394c36eb425950a41cea0d4935fa3d3f`, Cloudflare
`c8372f70-f7a7-4909-9d7b-377ea3652635`, hosted T273 HTML and exact JS/service-worker
bytes. Agent heartbeat healthy (81.3 seconds old). 182 frontend tests, model-policy
gate and production build passed. Synthetic 390px/1280px browser checks verified
publication filtering and deselection preserve hidden selections with zero writes.
Backend code was unchanged; no paid QA or live research changes.
Next: continue source-review and collection follow-through usability; real source
quality and investor acceptance remain open.

## T272 — Revision-specific review receipts

Direct Lab draft reads now include the exact revision's acceptance timestamp (or
an explicit unaccepted result), independent of the latest 30 jobs. Previously an
older accepted revision could be mislabeled after a newer revision was accepted.
The review screen uses that receipt, disables repeat acceptance for that revision
and reloads its receipt after an investor action. No approval is performed by the
worker; investor identity is not exposed by this read response. Original Pipeline
and stored research are unchanged.

Verified source/backend revision `c99f16466eb7697678c98bbe8799df54fe4a628e`;
Cloudflare `4a74bde1-ff44-49b1-ad6f-cde18e66a914`. Hosted T272 HTML and exact
JS/service-worker bytes matched; Mac heartbeat healthy (74.4 seconds old).
1,532 safe backend tests, 181 frontend tests, compile, model policy and build passed.
Synthetic 390px/1280px checks verified accepted older-note display and disabled
repeat acceptance outside the recent list, reload and cross-stock refusal with
zero write requests. No live research, approvals or paid QA were performed.
Next: source-review usability; real-run collection/source quality and investor
acceptance still need evidence.

## T271 — Exact full-note navigation

Assignment output links now open the matching stock settings and exact saved Lab
note, including after reload and when the note is outside the 30 recent jobs.
Cross-stock note links fail closed; unavailable drafts explain the gap without
substituting another note. Opening a link only reads saved data. Older notes whose
acceptance receipt is outside the recent list display an explicit unknown status.

Validation: 181 frontend tests, model-policy gate and production build passed.
Synthetic 390px and 1280px browser checks verified direct older-note access, reload,
cross-stock refusal, readable layout and zero write requests. No paid QA or investor
approval. Backend code and original Pipeline were unchanged. Verified Render revision
`c520b1af8dc04ed6282b64189fddda4b81b26b9c`, Cloudflare deployment
`2399bab9-9e55-4e2a-844f-dd1a3b4984d9`, T271 hosted HTML and exact hosted
JS/service-worker bytes. Mac heartbeat healthy (70.6 seconds old).
Next: continue source-review usability and exact acceptance receipts for older
drafts; real collection/source-quality and investor acceptance remain open.

## T270 — Stop the full-note child with its assignment

Stopping an opted-in assignment now fences the deterministic full-note child in
that same stop transaction. Queued or running work becomes attention with a
parent-stopped reason; its lease is revoked, so subsequent batches cannot dispatch.
An already dispatched provider call may finish and retain its reply. Existing
saved drafts remain available. Explicit recovery cannot reopen a stopped child.
The Lab explains this state and removes the misleading recovery button. Legacy
Pipeline, originals, existing research and approvals are unchanged.

Validation: isolated worker lease/recovery and coordinator stop tests, broader safe
backend/frontend suites, compile, model policy and build. No paid research or live
job mutations for testing. Verified backend revision `565eb2c5aac7e6794a99f85c82f9d53a57e6ff51` and
Cloudflare `d187835e-4f17-427a-86d7-04a0f520eb3c`; hosted HTML T270 and exact
JS/service-worker bytes matched. Mac heartbeat healthy. 1,529 safe backend tests
plus the final 32-test coordinator suite passed; 180 frontend tests, compile,
model policy and build passed. No live stop or paid execution was used for QA.
Next: continue newly imported source review and exact output navigation; real-run
acceptance remains outstanding and Operations owns browser collection.

## Research Pipeline Lab T269 — integration release

Verified release: source commit `0f9963f872bff6f553b8278a07ac18a1c73590d4`;
Cloudflare version `0b364407-9143-4029-b955-33b147903ca1`. Render /health
reported the exact commit. Hosted JS and service-worker bytes matched the build;
HTML reported T269. Authenticated ABT note-job/config/inventory reads passed and
unauthenticated note reads returned 401. 1,528 safe backend tests, 180 frontend
tests, compile, model-policy gate and required build passed. Synthetic desktop and
390px mobile checks passed, including source-only submission, lost-response/reload
replay and note edit/review; Word export had a real table and Calibri styles.
Mac agent restarted after verifying zero running pipeline jobs/collection leases;
no startup error indicators, then a healthy production heartbeat. No paid QA,
external messages, thesis changes or note acceptance were performed.

Full Lab notes now connect authenticated submission, durable plans/call journal,
lease-renewing worker, review/edit/history, Word/Markdown export and exact-revision
investor acceptance. Legacy Research Pipeline and research_notes are unchanged.
Central credentials and the approved research picker are reused, with 32K output
cap, token-count preflight and monthly budget check before each fresh dispatch.
No SDK retries or provider fallback. Unknown calls stay attention; saved replies
materialize without spending again. Source hashes/representation are rechecked.

Lab collection controls now offer a source-only assignment (no provider key or
research dispatch) and an explicit opt-in full Lab note following the existing
coordinated collection/research path. The latter uses the same verified originals,
submission-frozen thesis context/playbook/model and deterministic note identity.
The parent remains running until the full note is saved; downstream attention is
reported without hiding other saved outputs. No second browser worker is created.

Stock settings retain separate thesis/note selections and the existing import
controls. Future browser original imports carry recorded type and evidenced author
metadata; old metadata is preserved. Filename classifications remain labeled as
suggestions. Source-only completion requires inventory reload to review new items.

Word exports contain real tables, source manifest and quality caveats, with Calibri
and black text throughout. Acceptance is a separate revision receipt, allowed only
for password-authenticated investors; machine API keys cannot approve research.
Later edits remain unaccepted and prior accepted revisions remain accessible.

Validation: safe backend suite, frontend suite, compilation, model policy and
production build; synthetic 390px/1280px UI checks cover source-only submission,
lost-response/reload identity reuse, full-note review and revision editing. No paid
QA or real research/approval mutation. See release verification below for results.

Remaining acceptance: run the real user-authorized collection→exact-byte import→
full note/proposals→review flow and inspect factual/source quality. Synthetic tests
cannot prove AlphaSense completeness or professional investment quality. Mac awake,
agent, Codex, network and signed-in Chrome remain required. No automatic investor
acceptance, no arbitrary paid retry, and no claim that all eight priorities are done.
Historical valuation work remains at its separate checkpoint. Next engineering
follow-through: real-run findings, newly imported source review and richer observed
metadata coverage; do not repeat the now-integrated full-note scaffolding work.

## T268 — Task-specific source-selection guidance in Lab

Lab now provides collapsible thesis-versus-note guidance for each suggested source
type: thesis guidance emphasizes changed assumptions, contrary evidence and useful
baselines; note guidance emphasizes the specific event/question and attribution.
The UI explicitly says these are type-based prompts, not content review or relevance
scores. No source is selected automatically. A Review selected sources only toggle
helps inspect the chosen pack; the screen counts selections outside the current
filters, including missing files, so a narrow view cannot imply they were removed.
Legacy Pipeline and stored selections remain unchanged by filtering.

Verified release: backend a1acce1e08aa24eb85f3dd9b004d281bba0a4169;
Cloudflare c8c2dee0-4cb6-4d4a-af39-61d9107ec1f5; hosted T268 HTML and exact
JS/SW bytes. All 179 frontend tests, model-policy check and production build passed.
No Python behavior changed; the previous 1461-test backend suite remains applicable.
Mocked 390/1280px checks exercised task-specific disclosures, selected-only filtering,
independent task selections and import reconciliation, with no horizontal overflow.
Live read-only ABT inventory/config and import-list routes returned 200; unchanged
agent healthy at 20.1 seconds. Proxy briefly transitioned before read checks passed.
No live imports, research generation or investor approvals. Remaining: richer recorded metadata and observed type,
author and collection-window details; full note draft/version integration; opt-in
orchestration and a real investor-authorized acceptance run. These prompts are not
an automated relevance assessment or a proof of professional research quality.

## T267 — Lab iCloud import integration

Wired the three prior local checkpoints into authenticated API routes, the existing
Mac agent's minute poll, and separate Lab controls. The user saves a task selection
and explicitly requests an import. Exact STOCKS/CATALYSTS folder identities are
frozen with hashes before upload; missing/download-needed files, symlinks, changed
bytes, filename conflicts and stale settings fail without substituting originals.
All selected copies and the chosen task's configuration update commit atomically.
Imports start no research. Originals and legacy Pipeline behavior stay intact.

Durable queue, freeze, completion receipt, attention, retry and cancellation survive
page reload and agent restart. An ambiguous network response is reconciled with the
same request identity. Agent failures report bounded codes rather than source or
transport details; attention jobs wait for explicit retry. UI polling shows queued,
frozen and attention states and reloads inventory/config after verified completion.
Mac awake/online, running agent and downloaded files remain explicit dependencies.

Verified release: backend e700f3420fc0d0139c0601bb13cf65d0f08beb1c;
Cloudflare 0517fb96-c539-4360-88bf-5469951d4ef7; hosted T267 HTML and
JS/SW match local bytes. 1461 backend / 178 frontend tests, Python compilation,
model-policy check and production build passed. The first build exposed a JSX
extension mismatch in the new component import; fixed and rebuilt successfully.
Generated bundle retains existing intentional Markdown line-break whitespace.
Live ABT import-list and authenticated agent-pending endpoints returned 200 with
zero requests. ABT inventory remained 60 documents. No live import was submitted.
Before agent restart, running pipeline/transcription counts were zero. Restarted
agent, inspected new stderr (no traceback/import errors), and verified heartbeat
healthy at 6.7 seconds. Existing startup inventory scans delayed the first heartbeat
for several minutes; account for that dependency on future restarts.
Synthetic PostgreSQL, filesystem and HTTP/agent tests
cover exact paths, cancellation, concurrent requests, immutable manifests, atomic
rollback and lost responses. Mocked mobile/desktop UI checks cover a lost queue
response, reload, same identity reconciliation and receipt-driven selection reload.
No real user import or paid research is launched for QA. This is implementation
coverage, not end-to-end investor acceptance. Next: richer observed metadata and
source task relevance, full draft-note versions, opt-in orchestration and real-run
acceptance. Historical valuation remains at its earlier documented checkpoint.

## Pending Lab iCloud import — HTTP/agent adapters checkpoint (not released)

Added pipeline_lab_icloud_api.py with bounded JSON user queue/list/status/cancel
routes and additionally credential-gated agent pending/freeze/complete routes.
Responses are private/no-store. Agent completion keeps transaction errors outside
the commit context. Added pipeline_lab_icloud_agent.py: one bounded request per
poll, server status reconciliation before source reads, durable server-side hash
freeze before the first body upload, exact-path/hash-bound retries and exact
completion receipt checks. Lost freeze or completion responses stop that poll;
subsequent polls reconcile rather than substituting sources. No model calls.

Both adapters remain unregistered and uncalled in production. T266 remains live.
Bounded attention codes and explicit retry are also implemented: pending polls
exclude attention requests; retry restores queued/frozen state without changing
identities, and the stock cannot create a competing request while attention remains.
Next concrete integration: wire agent failures to these bounded attention reports;
register the blueprint with normal app authentication
and the existing Mac ApiKey predicate; add a scheduled agent poll using existing
credentials (one job per poll). Add Lab import request-ID persistence, pending
status/retry/cancel and receipt-driven config reload. Then run desktop/mobile and
restart/lost-response checks, bump all release markers, build, push/deploy, restart
the changed agent and verify live authenticated reads. Do not start real imports
or paid research just for QA. Existing originals and legacy Pipeline stay intact.

Validation: 1459 safe backend tests, compilation and model-policy check passed.
New HTTP/agent fixtures cover credential denial, request bounds, lost responses,
source changes after freeze, cancellation, bad receipts and attention retry. All
sources are synthetic; no production writes or agent restart. Local checkpoint
only; complete integration and the full release before claiming availability.

## Pending Lab iCloud import — durable transaction checkpoint (not released)

Added pipeline_lab_icloud.py: durable PostgreSQL request identity, per-stock
pending-request exclusion, saved task/revision and exact folder references,
immutable hash-manifest freeze, atomic all-original import with byte receipts,
revision-checked task-only selection updates, cancellation and read-only completion
replay after later settings changes. Filename conflicts, changed hashes, stale
settings and missing identities roll back all copies and configuration changes.
No schema migration is needed; namespaced app_settings records hold the bounded
command/receipt. No API or agent registration exists yet, so production stays T266.

Next: register authenticated user queue/status/cancel and agent-only pending/freeze/
complete routes, with bounded request bodies and actionable status. Wire an agent
poll to persist/freeze all hashes before uploading any originals, read on retries
using the frozen hashes, and reconcile existing completion receipts before reads.
Then add Lab request identity persistence, progress/retry/cancel controls and exact
receipt reconciliation. Test Mac interruption and lost responses, then complete
release markers/build/deploy and verify live reads. Preserve queued/frozen records
on errors; catch validation errors outside commit contexts to ensure rollback.
This checkpoint and its predecessor are local only, not pushed or deployed.
Validation: 1443 safe backend tests, touched Python compilation and model-policy
check passed. Disposable PostgreSQL tests cover restart/replay, concurrent request
IDs, immutable manifests, cancellation, byte conflicts and stale configurations.
No production writes, live original reads, agent restart or paid research occurred.

## Pending Lab iCloud import — exact-path reader checkpoint (not released)

Added pipeline_lab_local.py and synthetic filesystem tests. The reader accepts only
an exact catalog folder/filename under the configured STOCKS or CATALYSTS ticker,
walks directory descriptors without following symlinks, rejects placeholders and
unavailable/oversized sources, bounds reads to 15 MB, detects in-read changes, and
can require the frozen SHA-256 on retry. It never searches by filename, hydrates,
uploads, moves files or starts research. Same names in different folders remain
separate. This module is deliberately not wired to the running agent or UI yet.
Production remains verified T266; iCloud import is still unavailable in Lab.
Validation: 1437 backend and 178 frontend tests, Python compilation and model-policy
check passed. All filesystem tests use temporary synthetic originals. No agent
restart, production import or paid research occurred. This local checkpoint is
not pushed or deployed; finish the durable command integration before releasing.

Next concrete step: add a durable Lab import command/receipt in PostgreSQL using
saved task/revision + exact source references and one client request identity;
agent must persist its frozen hash manifest before upload, then use this reader
with expected hashes on retries. Receive originals idempotently with exact-byte
receipts and filename-conflict protection. Update only the chosen Lab task after
all receipts verify and only if its revision remains unchanged. Surface stale
settings, offline Mac, missing/download-needed sources and conflicts explicitly.
Then wire the Lab import/retry/status UI, test restart/lost responses and deploy
through the complete release procedure. Do not reuse the in-memory filename-only
legacy fetch path, and do not claim this helper establishes live import acceptance.

## T266 — Recorded collection provenance in Lab

Lab source rows now expose a collapsible recorded browser-collection receipt:
observed AlphaSense research permalink, collection run and recorded SHA-256.
This is explicitly historical metadata, not a fresh byte check, source sufficiency
or exhaustive-search claim. The inventory allowlists fields and rejects credential,
sign-in, foreign-host, fragment and malformed URLs. No source bodies or arbitrary
metadata are returned. Opening the disclosure does not change source selection.
No originals, legacy Pipeline settings, collector schedule or agent were changed.

Verified release: backend 80918c4a2c8221af4f9f888e349e2e39787cee05,
Cloudflare 2eb3172a-f85d-4b0d-b028-51aca9bc8a27; hosted HTML T266 and
JS/SW exact-byte matches. 1432 backend and 178 frontend tests, compilation, model
policy and build passed. Mocked 390/1280px checks confirm disclosure/link rendering,
retained checkbox selection and import replay, with no overflow. Live read-only ABT
inventory returned 60 documents, eight recorded receipts and eight observed links.
Agent recovered from deployment transition to healthy at 12 seconds. One inventory
read during transition failed; repeat after readiness succeeded. No live research,
source changes or approvals. Remaining order: durable exact-folder iCloud import
with source identity and restart recovery; richer observed type/author/window
metadata; task relevance; full note draft versions; opt-in orchestration and real
investor acceptance. The existing filename-only/in-memory iCloud fetch path is not
an adequate foundation for replay-safe Lab imports; do not reuse it implicitly.

## T265 — Exact-byte Research-storage imports for Lab

Lab can deliberately copy saved Research-storage selections into the stored-original
research path. Imports verify exact bytes, preserve the Research originals, and
update only the selected Lab task. Filename conflicts, stale revisions, cross-stock
IDs and reference-only targets block the entire transaction. Durable receipts and
client request identity reconcile a lost response without duplicate copies. No
research starts during import. Research storage is labeled separately in the catalog.

Validation: isolated PostgreSQL tests cover atomic rollback, unchanged originals,
separate task settings, replay, byte conflicts, invalid bytes and excluded targets.
Release verified: backend 7512560252f26efac276b1035b35b0fd18ec2e86,
Cloudflare c71af9b3-4a4a-462c-a30d-4405d678bfad, hosted T265 HTML and
exact JS/SW bytes; unchanged agent healthy at 4.1 seconds. All 1429 backend and
178 frontend tests, compilation, model policy and build passed. Synthetic 390/1280px
browser checks exercised a lost import response, page reload, same-request replay,
and reconciled selection without horizontal overflow. Live validation only read
configuration and rejected an unsaved request with 400; no real originals were
copied for QA and no paid research ran. Initial Cloudflare upload-session error
10013 recovered on one deployment retry. iCloud-only import remains unsupported; do not confuse
this bounded Research-storage copy with the full browser-to-draft acceptance path.
Next: iCloud exact-identity import, richer metadata/relevance, full draft-note
versioning and opt-in orchestration. Legacy Pipeline behavior remains unchanged.

## T262–T264 — Lab selected-source generation and browser-only direction

User confirmed no AlphaSense API/MCP access. Browser collection in the separate
Operations chat is the required integration. Ongoing build automation now reads
docs/research-pipeline-lab.md and prioritizes its remaining sequence while keeping
the original Pipeline intact. No new collection worker or live research launched.

Checked Lab selections can now start the existing coordinated assignment engine:
thesis selection defaults to a reviewable proposal; note selection defaults to a
summary-note draft and cannot request thesis changes. Additional assignment outputs
can share the chosen pack. Assignment notes are saved artifacts, not yet the
original Pipeline's full note workflow or published research_notes records.

Submission freezes task/revision/digest and exact stored IDs, filenames, lengths
and hashes into the assignment. IDs/bytes are checked again at research submission
and before worker calls. Missing, modified or restricted inputs block; an explicit
empty selection never becomes all files. Same request replay retains the original
manifest after settings change. This is an immutable manifest, not a duplicate byte
archive. Saved-source runs skip collection commands; stop does not create a browser
cancellation command. Browser collection + generation remains a separate explicit
option, with Mac/agent/Chrome/MFA dependencies visible.

The catalog now exposes allowlisted recorded publication/publisher metadata,
recency filters and publisher search. Labels distinguish added/modified dates;
calendar dates no longer shift a day in New York. Cards show last Mac-reported
collection state and successful-through dates; stale status never implies current
coverage. Same-named sources remain separate. Originals and legacy Pipeline
settings/behavior are preserved.

Validation: 1423 backend / 178 frontend tests, Python compilation, model policy and
production build passed. New isolated PostgreSQL tests cover saved-selection
submission, replay after config changes, no collection command, synthetic draft
delivery, stale manifests, and worker identity changes before model calls. Mocked
390/1280px full-app checks verify selection-bound submission and layout. No paid
QA, live config writes or investor approvals. T263 additionally gates generation
on the server capability receipt, so an older backend cannot silently treat a
Lab run as a browser-collection request during rollout. Synthetic mobile/desktop
checks cover both unavailable and available capabilities. T264 normalizes legacy
text publication dates; a real-handler regression covers text/date/missing/invalid
values. Live ABT inventory returned 200 with 60 documents, 8 recorded publication
dates and 7 publishers. Missing metadata remains missing, not inferred.

Release verified: backend f2a0f4d679dfce72ea691fc9e15fda40c759c3c4;
Cloudflare 31e69e42-5cd0-4b77-b6f0-d22e8997f030; HTML T264 and versioned JS/SW
match local bytes. Unsaved Lab selection rejects with 409; unchanged agent healthy
at 4.1 seconds. Live paid generation remains deliberately untested. Full safe
backend suite reran after the date fix; all tests passed.

Next: exact-byte imports for iCloud-only/research-storage selections, richer
browser receipt metadata and relevance guidance, full note/version integration,
and source-only refresh/inventory reconciliation in Lab settings. These remain
open; do not declare all planned Lab features or unattended acceptance complete.
Historical valuation remains at T259.

## T261 — Pipeline Lab stored-original preflight

Added a read-only Check selected originals action for centrally saved Lab task
selections. It resolves exact document_files IDs within the ticker, rejects stale
configuration revisions, bounds the pack to eight originals / 15 MB each / 60 MB
total, decodes and hashes stored bytes, and identifies missing, invalid, unsupported
or same-filename selections. Empty selection never expands to all files. iCloud
and research-storage selections remain explicit blockers until their import and
execution paths are supported. No bodies or credentials are returned.

This is a check, not a persisted immutable source pack, provenance/licensing proof,
freshness check, iCloud equality receipt or permission to dispatch research. Lab
generation remains unavailable. Original Pipeline is unchanged. Next: persist a
bounded immutable pack with byte revalidation at dispatch, then connect an explicit
reviewable thesis mode and draft note mode with idempotent jobs; no filename-only
handoff. Preserve T259 historical-mapping checkpoint.

Validation: 1414 safe backend tests, 176 frontend tests, compilation, model policy
and production build passed. Synthetic full-app 390/1280px tests exercised the new
check action, task isolation, saves and no generation requests; mobile inspected.
Release verified: backend dea92819a5401722f8e8d4fef2d091e5033fa3a4;
Cloudflare ba215a91-9ac7-44fb-b2e2-218fbd79e704; hosted HTML T261 and
versioned JS/SW bytes match. Read-only check rejects unauthenticated access (401)
and absent saved ABT settings (409/private/no-store). Live successful byte checks
were not exercised because no Lab configuration is saved. Agent healthy at 14.3
seconds, unchanged. No live config writes or paid/model QA.

## T260 — isolated Research Pipeline Lab preview

User explicitly requested retaining the existing Pipeline, including its direct
thesis-update option, while experimenting separately. Added pipelinelab under
Automations with the same stock universe. No original Pipeline handlers or
controls changed. Lab source settings use a separate per-ticker app_settings
namespace, optimistic revisions and idempotent save replay. Explicit empty thesis
and note selections stay empty. Concurrent-device conflicts preserve local edits.

The Lab keeps same-named inventory records separate by storage ID / iCloud folder,
provides search, suggested-type filters, date/name sorting, task selections and
bulk selection. Added/modified dates are explicitly not publication dates; inventory
presence is not exact-byte proof. Partial inventory failures disable saving. No
files move. Existing coordinated ResearchAssignment controls can be opened within
the Lab, but explicitly use their own source policy rather than the Lab selection.

This is a preview, not a complete clone of every execution feature: saved Lab
selections are NOT yet wired to note/thesis generation. Original Pipeline remains
the execution option for those selections/workflows. Do not imply that source
refresh runs merely by opening settings. Do not claim full automation complete.

176 frontend tests, 1411 backend tests, compilation, model policy and build passed.
Synthetic 390/1280px full-app checks verified separate task selections, reopening
saved settings, duplicate names, filters and no generation requests. Mobile render
inspected. No paid QA, thesis changes, approvals or live config writes. Release
verified: backend 9af79e198a477797e0d24cbb7d5dcd9143fb6e59;
Cloudflare a8c5de21-f6a8-47f7-a4f1-dd01d7d3423f; HTML T260 and versioned JS/SW
bytes match local assets. Authenticated Lab config GET returns 200/private/no-store;
unauthenticated GET returns 401. Agent healthy (7.7-second staleness), unchanged.

Next user-facing priority: wire Lab selections to a bounded immutable source pack
and explicit generation modes, retaining original Pipeline unchanged. Add verified
publication/type metadata and managed collection freshness. Do not send selected
filenames to legacy generation until identity ambiguity and empty-selection
semantics are resolved. Historical valuation work remains at T259's checkpoint.

## T259 — internal pending security-mapping evidence contract

Added a pure source-bound security-mapping adapter and replay checks. It freezes
candidate/edition identity, assignment-scoped exact JSON bytes, field citations,
retrieval date and acquisition metadata. Identifier/currency matches remain
pending claims, never proof of price-currency semantics, historical applicability,
share class or split compatibility. Tampering, ambiguous fields and changed context
are rejected. No endpoint/storage ingestion is wired, no live provider was called,
and historical valuation readiness remains false. See historical-security-mapping.md.

1408 safe backend tests, 174 frontend tests, compilation, policy and build passed;
six mapping tests cover scope, bytes, exact fields, replay and forged readiness.
No UI behavior changed. Generated CSS cleanup from T257's removed local-key form
is included (only unused focus rules removed). Release verified: backend
12ce0fa0ee304bac04f54de5cc40d56362d804fd; Cloudflare
fd5934d0-eda9-4c02-959e-a86a24511cdc; hosted HTML T259 and versioned JS/SW
bytes match local assets. Agent healthy (8.4-second staleness), unchanged.
This is internal groundwork only, not enabled historical mapping or valuation.
Next: implement assignment-locked retained security-reference storage with exact
replay receipts after choosing an actual source schema. Do not infer historical
currency/share continuity from a current company profile. All eight acceptance
priorities remain open; originals and investor decisions are unchanged.

## T258 — mobile thesis date sorting

The mobile ticker row was hard-coded alphabetical and ignored thesisSortBy.
Both it and the sidebar now use sortTheses; the compact row exposes a labeled
Ticker A–Z / Newest updated selector. Dates sort descending, invalid/missing dates
last, ticker ties deterministic, without mutating saved research. 174 frontend
tests, model-policy gate and production build passed. Synthetic 390/1280px browser
checks cover mobile sort changes and desktop shared state, GET-only traffic and
no horizontal page overflow. No backend change or paid QA. Release verified:
backend 2aeba22271be329d65cc2267e273a3973fc7b6ec; Cloudflare
d3c98265-6541-4af3-96ac-87ad803a5e0d; hosted HTML T258 and versioned JS/SW
match local bytes. Agent healthy (40.5-second staleness), unchanged. Mobile
screenshot inspected; browser check /tmp/charlie-T258-ui.py.

## T257 — thesis shared-connection status recovery

Investment thesis no longer offers a device-local API-key entry form. A failed
shared provider status check now shows an unavailable state with an explicit
read-only retry; only a confirmed missing connection directs to central Settings.
Malformed status responses are unavailable, not missing. Storage cleanup failures
cannot turn a successful server status response into a missing-key prompt.
Production read-only status confirmed all three providers configured (not a paid
provider validation). 173 frontend tests, model-policy gate and build passed.
Synthetic 390/1280px tests cover failure, retry recovery, configured/missing states,
no local-key prompt, overflow and GET-only traffic. Backend unchanged; no paid
calls or research mutations. Release verified: backend revision
9ce87c90abb72de19bbdf437bff47f90144093ca; Cloudflare
5e02eaa4-c06b-40ae-a293-d3c8ca66f9e8; hosted HTML T257 and versioned JS/SW
bytes match local assets. Agent healthy (22.2-second staleness), unchanged.
UI regression script: /tmp/charlie-T257-ui.py; screenshots checked at 390px.

## T256 — explicit currency and share-basis compatibility gaps

### T256 verified release receipt

Backend health verified 28e3b8de708659410738c645a58c729d12f42539. Cloudflare
bd807f30-0591-4d86-8435-988416b8a96e deployed; hosted HTML references T256 and
versioned app/service-worker bytes match local assets. Agent healthy at 7.9-second
staleness, unchanged/not restarted. 1402 backend and 173 frontend tests passed,
along with synthetic mobile/desktop checks, model-policy gate and production build.
Historical ingestion remains disabled; this release makes missing currency and
share-basis evidence explicit, not historical valuation complete. No paid QA,
research mutation or investor approval.

Historical candidates now freeze per-observation compatibility diagnostics. SEC
EPS denomination is carried only from the extracted USD/shares fact; price currency
remains unknown because the supported raw DAILY original does not establish it.
Neither the symbol nor earnings denomination can fill that gap. Missing financial
inputs retain null bases/denominations. Share-class and split-basis compatibility
remain explicitly unestablished, with valuationReady=false.

The input preview displays these limitations beside the numbers and warns against
deriving a valuation multiple from them. It rejects falsely asserted price currency
or compatibility status. Old previews lacking diagnostics show an unavailable
warning. Candidate digests now bind this added diagnostic; old previews must be
reassembled, without rewriting originals or approving research.

1402 safe backend tests, 173 frontend tests, focused candidate checks, compilation,
model-policy gate and build passed. Full-app synthetic 390/1280px checks passed for
the USD-earnings/unknown-price distinction, retained review workflows and GET-only
traffic; desktop rendering inspected. No live provider calls or paid QA. Logs
/tmp/charlie-compat-{focused,suite,ui}.log and /tmp/charlie-T256-{front,build}.log.
Release verified in the T256 receipt. Historical ingestion remains disabled.

Next: a dedicated, source-bound security/currency mapping receipt is needed; the
current two original types cannot prove it. Define that evidence contract and
replay binding before allowing mappings to affect valuation. Keep corporate-action,
filing completeness, provenance and investor-review requirements independent.
All eight priorities still have outstanding real-source/unattended acceptance.

## T255 — source consistency warnings in historical input previews

### T255 verified release receipt

Backend health verified 8d0130d829c7fbeb61dfb2dcd376da1345193d84. Cloudflare
e82e2121-3518-4506-b6b7-6951117f192f deployed; hosted HTML references T255 and
versioned app/service-worker bytes match local assets. Agent healthy at 14.3-second
staleness, unchanged/not restarted. 173 frontend tests, synthetic mobile/desktop
checks, policy gate and production build passed. No backend change (last backend
suite 1401 at T254), live acquisition, paid QA, research mutation or approval.

The retained-input preview now explains acquisition checks separately for the
selected price and earnings originals. Missing checks/metadata stay explicit;
provider, issuer/endpoint, collector-version and retrieval-date mismatches receive
plain-language warnings. Consistent claims explicitly remain unverified. Validation
rejects checks for another source, false verification, unknown codes and contradictory
statuses before displaying the preview. Older responses without the new checks
show an unavailable warning, never an implicit pass.

173 frontend tests, production build and model-policy gate passed. Full-app synthetic
390/1280px checks verified price consistency and earnings issuer/date mismatch
warnings, existing review/coverage navigation, no overflow and GET-only traffic.
Mobile preview inspected. No backend/agent changes; backend suite not repeated
(last 1401 at T254). No live retrieval, research changes or approvals. Logs
/tmp/charlie-T255-{front,build}.log and /tmp/charlie-consistency-view-ui.log.
Release verified above.

Next: bounded security/currency/share-basis checks from retained source fields,
with explicit gaps when the original cannot establish compatibility. Maintain
filing completeness, corporate-action and real-source review gaps. Production
historical ingestion stays disabled; all eight priorities retain open acceptance.

## T254 — historical candidate versions bind acquisition evidence

### T254 verified release receipt

Backend health verified b88f487fd9383c2586e080ac063c6c90791c81b9. Cloudflare
4652089f-89bd-4e4e-a8e5-e770bb727a31 deployed; hosted HTML references T254 and
versioned app/service-worker bytes exactly match local assets. Agent healthy at
33.3-second staleness, unchanged/not restarted. 1401 backend and 171 frontend tests,
14 focused candidate/provenance tests, compilation, model policy and build passed.
No live evidence retrieval, paid QA or investor approval. No UI behavior changed;
per-original consistency presentation remains the next action below.

Candidate assembly now includes bounded acquisition consistency diagnostics for
retained originals: expected provider, fixed adapter endpoint (including saved SEC
issuer CIK), collector version and UTC retrieval date. Checks never fetch URLs or
certify origin. Missing metadata remains missing; contradictory claims produce
explicit gaps. Even consistent metadata stays unverified, and source provenance,
valuation readiness and all existing approval gates remain unresolved.

The candidate digest now binds a canonical digest of every original's acquisition
metadata. Changes to acquisition time/provider/endpoint can no longer replay an
old candidate as unchanged merely because financial bytes match. Existing candidate
previews must be reassembled when this additional evidence binding differs; no
saved originals or pending investor decisions are rewritten. Diagnostics are in the
read-only candidate API payload; the existing UI still shows the overall unresolved
source-provenance warning, not the new per-original consistency details.

1401 backend tests, 171 frontend tests, 14 focused candidate/provenance tests,
compilation, model-policy gate and production build passed. Synthetic tests cover
metadata-only replay invalidation, wrong issuer endpoint/date and continued lack
of approval. Logs /tmp/charlie-consistency-{focused,suite}.log and
/tmp/charlie-T254-{front,build}.log. No live acquisition or paid QA. Release verified above.

Next: present per-original acquisition consistency gaps in the input preview,
then address security/currency/share basis and filing completeness with bounded
source-backed checks. No endpoint/hash alone establishes real provenance. Production
historical ingestion stays disabled; real-source and unattended acceptance are open.

## T253 — acquisition evidence visible in historical review

### T253 verified release receipt

Backend health verified 6666e0a7a6d1bc2e9fa8eadf49486d91cca9745c. Cloudflare
a8f5d1f0-9662-4b91-97ee-b2080d7f3ecb deployed; hosted HTML references T253 and
versioned app/service-worker bytes match release assets exactly. Agent healthy at
22.7-second staleness, unchanged/not restarted. 1399 backend and 171 frontend tests,
18 focused API/storage tests, synthetic mobile/desktop UI checks, compilation,
policy gate and build passed. No live retrieval, paid QA, research mutation or approval.
Historical ingestion remains disabled and recorded metadata remains unverified.

The authenticated read-only original inventory now returns validated acquisition
metadata without source bodies. Legacy schemas remain readable without migration;
missing metadata is explicit. Invalid stored metadata is withheld rather than
exposing credentials or hiding the original inventory. All acquisition states
remain unverified. The review view distinguishes missing details from recorded
claims and expands provider, observed endpoint, time and collector version as
plain text. It does not follow URLs, fetch sources, approve evidence or valuation.

1399 backend tests, 171 frontend tests, compilation, model policy and build passed.
18 focused API/storage tests verify safe exposure, damaged metadata suppression,
legacy schema reads without DDL and immutable originals. Full-app synthetic
390/1280px checks passed for recorded/missing acquisition display, expanded details,
existing coverage/review navigation and GET-only traffic. Mobile screenshot inspected;
long endpoints wrap. Logs /tmp/charlie-acquisition-view-{focused,suite,ui}.log and
/tmp/charlie-T253-{front,build}.log. No live retrieval or paid QA. Release verified above.

Next: define bounded provider/issuer provenance checks against the retained receipt
and saved company identity; endpoint text alone cannot certify provenance. Keep
security/currency/share basis, corporate actions, filing completeness and investor
review unresolved until independently evidenced. Production historical ingestion
stays disabled; real-source benchmarks and unattended acceptance remain open.

## T252 — acquisition metadata wired into historical adapters

### T252 verified release receipt

Backend health verified afcb110f15be0b4921cfee4df0342626c01cd552. Cloudflare
120497ad-6b97-4b4d-9156-78c1437f885b deployed. Hosted HTML references T252 and its
versioned app.js bytes plus service-worker bytes match release assets exactly.
The unversioned app URL returned an older CDN cache entry; the actual HTML script
URL was separately checked and matches. Agent healthy at 22.5-second staleness;
unchanged/not restarted. 1398 backend and 169 frontend tests passed, with 23 focused
synthetic adapter/recovery checks, compilation, policy gate and build. No live
source retrieval, paid QA, research modification or approval. Historical ingestion
remains disabled; this release does not establish real-source provenance quality.

SEC and compact price adapters now retain provider, fixed observed endpoint,
UTC acquisition timestamp and collector version with exact originals and receipts.
Price query strings/credentials never enter metadata. New original identity uses
the reserved retrieval UUID (or a fresh UUID for internal unreserved ingestion),
so two independent same-day acquisitions cannot overwrite each other's timestamps.
Identical bytes from independent acquisitions remain separate evidence; selection
may correctly require disambiguation. Existing hash/day receipts remain untouched.

Reserved replay still returns the exact retained receipt without another provider
request. Synthetic PostgreSQL interruption tests verify bytes and acquisition
metadata commit together and survive response loss; direct replay is blocked.
1398 backend tests, 169 frontend tests, compilation, policy gate and build passed.
23 focused adapter/retrieval tests passed. Logs /tmp/charlie-acquisition-{focused,suite}.log
and /tmp/charlie-T252-{front,build}.log. No live source retrieval or paid QA.
Production historical ingestion remains disabled; provenanceVerified=false and
valuation/source/corporate-action gaps remain unchanged. Release verified above.

Next: expose retained acquisition metadata safely in the read-only historical
original inventory and evidence view, including explicit missing legacy metadata.
Do not infer certified provenance from an endpoint or hash. Real-source quality and
all eight priorities still require their outstanding acceptance evidence.

## T251 — immutable historical acquisition metadata foundation

### T251 verified release receipt

Backend revision d87930314716ad57777069fa340a72bf0bb58f5b verified. Cloudflare
6a5451c0-b075-45aa-9ca1-cc844768fda2 deployed; hosted app and service-worker bytes
match local assets exactly. Agent healthy at 20.3-second staleness, unchanged and
not restarted. Safe backend suite 1396, frontend suite 169, focused storage tests,
compilation, model policy and production build passed. This is storage groundwork;
provider adapters and public evidence presentation are still pending, and production
historical ingestion remains disabled. No live sources or research were changed.

Historical original storage can now retain bounded provider identity, observed
HTTPS endpoint, timezone-qualified acquisition time and collector version. Metadata
is compared on replay alongside exact bytes/date/kind; existing receipts cannot be
relabelled or silently enriched. Credentials, query strings, fragments and caller
verification flags are rejected. Legacy rows read without schema mutation and retain
missing metadata. Every read explicitly reports provenanceVerified=false: recording
acquisition claims is not certifying provider provenance or valuation readiness.

1396 safe backend tests, 169 frontend tests, Python compilation, model-policy gate
and production build passed. Ten focused synthetic tests cover immutable replay,
legacy schemas, scope/hash checks and metadata rejection. After the broader suite,
the read query was optimized to inspect column existence without JSON-encoding
original bodies; focused tests passed again. No live ingestion or paid QA occurred.
Production remains read-only for historical ingestion; no investor approval changed.
Logs /tmp/charlie-provenance-{focused,suite}.log and /tmp/charlie-T251-{front,build}.log.

Next: wire acquisition metadata into the trusted SEC/price adapters with explicit
retrieval identity semantics. Their current content-hash-plus-day IDs cannot accept
changing per-call timestamps on same-day replays; resolve that before wiring. Then
expose safe provenance metadata in the read-only evidence view. Metadata alone must
not clear source-provenance/security/corporate-action/filing-completeness gaps.
Release verified above; all eight priorities remain open to acceptance.

## T250 — preserve assignment review during invalid status responses

### T250 verified release receipt

Backend health verified revision 97451e9f487b9113c50ebe65ddc0dd7e2571dc18.
Cloudflare 0f5818c4-43fd-4de1-b7b2-9b94f57cc32e deployed; hosted JavaScript and
service-worker hashes exactly match release assets. Agent healthy at 33.7-second
staleness, unchanged/not restarted. 169 frontend tests, build and policy gate
passed; mobile/desktop polling recovery validated with synthetic fixtures only.
No backend changes, paid QA, research mutation or investor approval.

Provenance next action: historical_valuation_source_store currently retains exact
bytes, kind and retrieval date but no provider/observed URL identity. Extend trusted
receipt metadata and its immutable comparison before enabling any ingestion path;
legacy rows must stay explicitly unverified. Do not certify provenance from hashes
alone or accept client-supplied URLs as trusted evidence.

The saved-assignment list now validates response structure, company identity,
unique job IDs, supported status and basic input/artifact shape before replacing
visible jobs. Invalid polling retains the last good list, displays an actionable
status warning and pauses new submission until a valid refresh arrives. Saved
submission reconciliation uses the same validation before clearing its identity.
No retries, approvals, provider changes or backend mutations were introduced.

169 frontend tests, model-policy gate and production build passed. Full-app
synthetic 390/1280px checks verified good → malformed → good polling: saved output
links remain visible, new submission blocks during uncertainty and recovers with
valid status. All fixture calls were GET. Logs /tmp/charlie-list-ui.log and
/tmp/charlie-T250-{tests,build}.log. Release verification recorded above.

Next: historical valuation source provenance remains the earliest independent
engineering gap. Continue from the existing receipt/date/readiness modules;
real-source quality, legacy ambiguous outcomes and unattended acceptance remain
open. Do not substitute more status polling for implementation or paid acceptance.

## T249 — reliable saved choices at assignment start

### T249 verified release receipt

Backend health reports 63672a035c6805a65a94eae121d217eea24a493b; Cloudflare
1da03882-acfc-4a23-87e7-23259427d878 deployed. Hosted app and service-worker bytes
match local release assets exactly. Mac agent healthy, 13.5-second staleness at
verification; unchanged and not restarted. 167 frontend tests, production build,
model gate, delayed-default and invalid-default full-app checks passed at 390/1280px.
The browser fixtures exposed a missing documents array in the synthetic inventory;
fixing that fixture resolved its initial rendering failure. No live research run,
provider call, or approval used. Backend suite not repeated for frontend-only change.

Assignment intake now waits for validated saved output/horizon defaults before
allowing edits or submission. A slow response can no longer overwrite choices
already made by the investor. Invalid or unavailable defaults visibly fall back
to standard choices for review. Output names are consistent and collection timing
no longer promises a fixed worker interval. Existing saved request recovery remains
independent; no provider calls or investor approval behavior changed.

167 frontend tests, model-policy gate, production build, and full-app synthetic
390/1280px delayed-default and invalid-default fallback checks passed. All browser
fixture calls were GET; no paid QA or research mutation. No backend changes.
Release verified below. Logs /tmp/charlie-defaults-{tests,ui,fallback-ui}.log
and /tmp/charlie-T249-build.log.

Next: continue ticker-only intake/recovery clarity and historical source provenance.
Historical valuation and true unattended acceptance remain incomplete; do not replay
ambiguous paid calls or treat draft completion as investor approval.

## T248 — company-scoped saved assignment archive

### T248 verified release receipt

Verified backend 284894733d094ba0817d1f1e0bd853d62d7ae301 and Cloudflare
373affff-eb65-4d36-8ea4-a248f55c141b. Hosted app and service-worker bytes match local
release assets exactly. 165 frontend tests, focused full-app mobile/desktop checks,
production build and model-policy gate passed. No backend changes; unrelated backend
suite was not repeated. Agent health ok with 96.5-second staleness, unchanged and
not restarted. Logs /tmp/charlie-T248-{build,deploy}.log and
/tmp/charlie-company-archive-{tests,ui}.log. No live research mutation or approval.

Stock Analysis now has a "Find older [ticker] assignments" entry beside the saved
assignment workspace. It reuses the read-only archive, locked to the current company,
without asking the investor to re-enter its ticker. The existing Home/Activity
archive retains its all-company filter. Changing company/API remounts the archive,
clears old rows and aborts old requests, preventing cross-company results from
persisting. Exact saved-assignment links preserve the current review route.

165 frontend tests and full-app synthetic 390/1280px checks pass: Home pagination,
failed-page retry, filtering, exact archive navigation, company-only request scope,
company heading, hidden redundant filter, output reviews and no overflow/mutations.
Mobile company archive screenshot inspected. No backend/agent changes or paid QA.
Logs /tmp/charlie-company-archive-{tests,build,ui}.log. Release verification follows.

Next: examine the ticker-only assignment intake and its recovery/status explanation
for unnecessary decisions and inconsistent output labels. Keep source/date/output
choices frozen and investor review explicit. Historical valuation/source provenance,
legacy ambiguous provider outcomes and real unattended acceptance remain open;
do not claim all eight priorities complete or replay paid calls for acceptance.

## T247 — saved assignment archive on Home and Activity

### T247 verified release receipt

Backend e96e8783758b883a3d29ef8147ea600fbea90372 and Cloudflare
f0e11801-98be-4b62-bce7-060a59d7d7ad verified. Hosted app/service-worker hashes match
release assets. 1392 safe backend tests, 165 frontend tests, Python compilation,
model gate and production build passed. Full-app synthetic archive checks passed
at 390/1280px, including following the archive's exact assignment link. Logs:
/tmp/charlie-T247-{backend,build,deploy}.log and /tmp/charlie-archive-{frontend,ui}.log.

Live ABT-filtered archive GET returned 200/private-no-store with one metadata-only
assignment and no next page; unauthenticated GET returned 401. Agent health ok,
15.8-second staleness; unchanged agent not restarted. No live research was launched
or changed. Multi-page behavior was tested only against synthetic/disposable data.

Added "Find older assignments" to Home and Activity. The archive supports company
filtering and load-more pagination across all saved dates, with explicit status and
links to exact assignments. Completed remains distinct from approved. Reads return
only metadata and never wake the coordinator or expose research/source bodies.
The 30-row keyset pages preserve created_at/id ordering and filter-bound cursors.
Failures loading older pages retain loaded rows and offer retry. Closing, changing
company or unmounting aborts pending work and invalidates stale responses.

165 frontend tests and synthetic full-app 390/1280px checks cover retained rows on
failed page load, retry, ticker filter/empty results, exact saved-assignment links,
continued output review, GET-only requests and no overflow. Mobile screenshot
inspected. Backend tests cover 65 historical rows, equal timestamps, insertion
between pages, invalid filters and no coordinator wake. Exact suite and deployment
verification follow below. No paid QA, research decisions or original changes.

Next: inspect coherent company-workspace entry points and output labels so the
same archive/review path is discoverable from an individual company. Preserve
historical ingestion/mapping/provenance and real unattended acceptance gaps; all
eight priorities remain open. The archive is navigation, not approval or recovery
of an ambiguous provider attempt.

## T246 — direct access to finished assignments on Home

### T246 release receipt

Verified backend revision 8040257deca61cc2cecd814ee373e50ac2be2f12 and Cloudflare
43f725b1-ca1a-4d69-a58b-20920c69b878. Hosted app/service-worker bytes match local
assets exactly. Agent health returned ok/13.2-second staleness after a transient
502 during backend replacement; unchanged agent was not restarted. No backend
source changed, so validation used the 163 frontend tests and focused full-app
synthetic navigation checks rather than repeating the unrelated backend suite.
Build/model-policy checks passed. Logs /tmp/charlie-T246-{tests,ui,build,deploy}.log;
mobile screenshot /tmp/charlie-T246-home-390.png. No production research mutation.

Home now keeps up to three recent completed coordinating assignments visible in
"Recently finished assignments", with a direct "Review saved outputs" button for
the exact company and assignment. Stalled/current work keeps its existing four
slots. Completion is explicitly distinguished from investor approval; collection,
cancelled, malformed and duplicate rows are excluded. Backend recent-window scope
is unchanged, so this is not a complete archive of older saved assignments.

163 frontend tests, model-policy gate and production build pass. Synthetic full-app
390/1280px checks verified Home with simultaneous stalled work and partial snapshot
warnings, the exact assignment click destination, existing saved-output preview,
summary retry, thesis link, downloads, no overflow and GET-only activity. Mobile
screenshot inspected after the splash disappeared. The first desktop URL assertion
was made before React navigation completed; corrected the test to await navigation.
No backend or agent behavior changed, and no paid QA or approval occurred.

Next: strengthen Home/company navigation to older saved assignments beyond the
24-hour Activity window, without implying completed jobs have been approved. Keep
historical valuation/source-ingestion gaps visible; all eight acceptance priorities
remain open. Release verification follows below.

## T245 — saved-date evidence coverage in one-pager review

### T245 verified release receipt

Backend 62aa367733eaf9de615e07a9e3414dc378cfb8c8 verified live. Cloudflare version
4a287565-4fe7-46a1-8fa4-883a07282c29; hosted app/service-worker hashes match local
assets exactly. 1389 safe backend tests and 162 frontend tests passed; compilation,
model gate and production build passed. Full-app synthetic 390/1280px checks passed
and mobile coverage screenshot was inspected. Logs /tmp/charlie-T245-{backend,build,
deploy,ui}.log and /tmp/charlie-edition-frontend.log. Generated bundle diff includes
pre-existing literal Markdown trailing spaces; source changes passed inspection.

Authenticated live ABT edition-readiness GET returned 200/private-no-store, five
saved fiscal-end dates and needs_evidence_review, with valuationReady=false and
dispatchAllowed=false. No source retrieval or research mutation. Agent health ok,
11.5-second staleness; unchanged agent was not restarted. Real matching-source
results remain synthetic; ABT historical originals remain absent.

The saved-evidence panel now automatically checks historical coverage at the saved
annual fiscal-period ends, without the investor entering dates. Calendar anchors
are explicitly not verified trading sessions: exact-date gaps remain visible and
no adjacent price is substituted. Dates are derived on the server from the locked
financial snapshot and verified combined baseline. Invalid/conflicting periods
withhold the date series. The authenticated read-only endpoint accepts only the
expected baseline, never proposed dates or financial amounts. No provider retrieval,
paid dispatch, thesis edits or approvals are enabled.

Frontend validates matching baselines/dates, safe status qualifiers and remaining
valuation checks before display. Failed date coverage leaves the original inventory
available with a visible error; stale responses are discarded using the existing
abort/generation guard. Manual retained-input inspection remains available.

Synthetic full-app checks at 390/1280px cover automatic coverage, manual and auto
candidate previews, missing/ambiguous results, stale input clearing, existing output
links/retry/download, no overflow and GET-only requests. Mobile coverage screenshot
reviewed. Real-source coverage/financial quality is still unproven: ABT has no
historical originals. Exact tests and deployment receipts follow below.

Next: source ingestion remains disabled pending verified provider configuration,
security/share-class mapping and provenance. Do not treat this evidence UI as a
completed historical valuation. Continue the next independent Home/workspace
navigation priority while retaining those acceptance gaps and investor review.
Acceptance remains open across the eight priorities.

## T244 — historical readiness for frozen date batches

### T244 release receipt

Verified backend b55806ea33c792bfd24f7cfa6da7f0ed87db8f33; Cloudflare deployment
d1c6c961-cec5-4f56-9a27-94711341d46f. Hosted app and service-worker bytes exactly
match local release assets. Safe backend suite: 1379 passed; frontend: 159 passed;
Python compilation, model-policy gate against 75097e5 and production build passed.
Logs: /tmp/charlie-T244-{backend,frontend,build,deploy}.log. No UI layout changed.

Live authenticated ABT GET for two historical dates returned 200, private/no-store,
needs_evidence_review on both dates, valuationReady=false and dispatchAllowed=false.
This is honest absent-evidence behavior, not real-source valuation acceptance.
Mac agent health was ok with 18.2-second staleness; unchanged agent was not restarted.
No provider call, original import, saved research mutation or approval occurred.

Added an authenticated read-only historical-readiness API for one to thirty exact
frozen dates. It reads the complete assignment-scoped retained inventory once under
the target/source locks, then returns per-date selected receipts, plan/candidate
digests and explicit missing/ambiguous coverage. No original bodies leave the API.
The readiness digest binds the baseline and all dates; replay rejects changed
sources, competing receipts or target changes. Inputs selected never implies a
validated valuation or permission to dispatch: valuationReady and dispatchAllowed
remain false, and mapping, corporate actions, filing completeness, provenance and
investor review remain unresolved. No live coordinator transitions or paid calls.

Synthetic/disposable PostgreSQL coverage includes one body load per batch, absent
schema without DDL, partial coverage, foreign/over-bound inventory, changed targets,
corrupted bytes, concurrent target/receipt edits, request bounds and authentication.
Frontend behavior is unchanged apart from the release marker. Validation and live
release verification are recorded below after deployment.

Next: connect the batch readiness result to the saved one-pager evidence display
using existing frozen financial dates, with explicit gaps and no new provider
calls. Before durable coordinator checkpoint writes, define the canonical date
policy and verify source-ingestion mapping/provenance. ABT still has no retained
historical originals; real valuation acceptance and all eight phase acceptances
remain open. This release does not claim ticker-only valuation completion.

## T243 — automatic retained-input matching

Historical input preview now offers Find matching retained inputs for an exact
requested date. An authenticated read-only plan endpoint checks the complete bounded
assignment inventory and chooses a price/SEC pair only when each has one eligible
receipt. Missing coverage and ambiguous sources stay explicit; manual receipt
selection remains available in a collapsed section. No latest/first receipt or
nearby-date fallback. Dates, source hashes, retrieval vintages and frozen baseline
are bound to the plan; changed UI inputs clear old results. Candidate amounts stay
unapproved, with mapping/corporate-action/provenance checks unresolved.

The server rejects over-bound inventories instead of treating a recent slice as
complete, checks source scope/exact bytes, and holds assignment/original locks.
POST/provider retrieval/research writes remain disabled. This is deterministic
matching over already-retained originals, not ticker-only collection or valuation.

Validation: 1365 safe backend tests, 159 frontend tests, compilation, model policy
against 75097e5 and required production build passed. Synthetic full-app checks at
390/1280px covered automatic unique selection, ambiguous/missing coverage, manual
selection, old-result clearing, existing deliverable flows and GET-only/no-overflow
behavior. Mobile result screenshot inspected. No paid QA or investor decisions.
Deployment verification pending. Next: coordinator integration can consume these
plans without choosing ambiguous evidence; external currency/share/corporate-action
validation and live unattended acceptance remain open. Continue independent Home
and workspace work where those external evidence gaps block valuation progress.

### T243 verified — October 14, 2026, 12:16 AM New York

Backend 2a7a3da5917ff398005a18e6710a52194c5f70b0 is healthy. Cloudflare
01bce8a7-f6f9-413f-a891-9c2ce61385b5 serves exact tested app/service-worker bytes.
Authenticated ABT automatic-plan GET returned 200, needs_evidence, zero retained
historical originals, valuationReady=false and private/no-store. No original was
fetched or invented to satisfy the check. Extracted/ambiguous paths were validated
with synthetic fixtures only. Agent reported ok (103.4 seconds); unchanged and
not restarted. Temporary Render replacement 502 cleared. No paid research or
investor decisions. This verifies retained-input matching, not ABT valuation or
full ticker-only unattended operation.

Next: consume deterministic retained-input plans in coordinator readiness metadata,
without paid dispatch or automatic research changes; freeze any selected receipt
identities and report missing/ambiguous coverage. Preserve valuation mapping,
corporate-action and provenance acceptance gaps. If external evidence blocks that
step, continue the next independent unified Home/company-workspace acceptance item.

## T242 — retained historical input preview

Historical evidence panels with retained price and SEC originals now offer a
read-only exact-date input preview. The authenticated GET endpoint accepts one
bounded selection, exact receipts and the expected frozen baseline; it loads and
locks only that assignment's originals, extracts the raw close and pre-date annual
EPS, and reports missing/invalid evidence without adjacent-date substitution.
Input edits clear old results; obsolete reads are aborted. No source fetch, model
call, research save, approval or valuation multiple is introduced. Currency/share
mapping, corporate actions, completeness and provenance remain explicit unresolved
checks. When either original type is absent, no preview form is shown.

This releases the candidate assembler/replay and locked-storage adapter developed
in prior wakes. Snapshots bind the source hashes, selection, original retrieval
dates and frozen baseline. Changed evidence requires a new version. Original byte
bounds, assignment scope and exact hashes remain checked; source bodies are not
returned. Production POST remains disabled, including provider ingestion.

Validation: 1353 safe backend tests, 158 frontend tests, Python compilation,
model policy against 75097e5 and production build pass. Synthetic full-app checks
at 390/1280px previewed retained inputs, cleared stale results on date change and
preserved saved-document/retry/download/thesis flows with GET-only requests and
no horizontal overflow. API tests cover missing evidence, stale targets, auth,
malformed/oversized/duplicate selections and POST rejection. No paid QA.
Deployment verification pending. Next: bind trustworthy currency/share-class and
corporate-action evidence before any multiple can be claimed, and integrate safe
retained-source selection into the coordinator; provider retrieval remains gated.
All eight acceptance phases and ticker-only unattended proof remain open.

### T242 verified — October 13, 2026, 11:18 p.m. New York

Backend 694e87a4b18aca172c4856ea720780f68e6ad119 is healthy. Cloudflare
85130574-1c19-4197-b8fc-9acaf316cae5 serves exact tested app/service-worker bytes.
Authenticated read-only candidate smoke check against ABT with deliberately absent
receipt IDs returned 200, two missing-evidence gaps, valuationReady=false and
private/no-store. This is missing-evidence verification, not a live financial result.
Real extracted inputs were tested only with synthetic originals. Agent healthy at
21 seconds; unchanged and not restarted. Temporary Render replacement 502 cleared.
No original, research, approval or provider mutation. No paid QA.

Next concrete engineering step: deterministic selection planning from the retained
inventory for a coordinator-requested exact date, with ambiguity/missing coverage
reported rather than silently picking another source/date. Keep mapping, provenance
and corporate-action acceptance open and multiples withheld; move to independent
Home/workspace priorities if those require unavailable external evidence. Prior
local candidate checkpoints are now superseded by this release.

## T241 — historical evidence inspection integrated

Saved recovered one-pager reviews now include a collapsed Historical valuation
evidence panel. It reads retained-original inventory, unresolved retrievals and
pending review versions for the bound edition, then rechecks saved evidence when
opening a version. Empty history, unavailable context and changed baselines remain
explicit. Parallel inventory responses must match all frozen financial/source/
parent-edition digests; obsolete reads are aborted on navigation.

Production registration requires an authenticated investor session or machine key
and is explicitly read-only. POST is rejected before database/provider access,
even if provider configuration is supplied. No retrieval, proposal creation,
approval, automatic valuation calculation or paid call is enabled by this release.
The full historical foundation and synthetic tests are now included as dependencies;
its write/ingestion paths remain inaccessible in production. Targets still require
a valid saved issuer identity and coherent edition; failures do not invent values.

Validation: 106 focused historical tests, 1333 safe backend tests, 157 frontend
tests, compilation, model policy against 75097e5 and production build passed.
Synthetic full-app 390/1280px checks opened the new empty-evidence panel and existing
previews, summary retry, thesis link and download; GET-only and no overflow.
Production verification pending. Next: configured source provenance/entitlement,
source-backed historical diagnostics and investor acceptance; all eight priorities
and ticker-only unattended acceptance are still incomplete. Operations stays separate.

### T241 verified — October 13, 2026, 9:47 p.m. New York

Backend health reports ad41d84412b412c77f83e5ac3b26931f102fb241.
Cloudflare d78d5463-ee53-429d-b72f-b47f2abdce0a serves exact tested app and
service-worker bytes. All three authenticated ABT edition inventories returned
200 with valid baseline metadata and zero historical records, accurately showing
that evidence has not yet been collected. Mac agent healthy at 17.8 seconds;
unchanged and not restarted. Temporary Render replacement error cleared.
No paid research, original changes or investor decisions. This completes read-only
review integration, not historical valuation generation or unattended acceptance.

Next implementation: add a deterministic proposal builder from already-retained
verified SEC/price originals, with explicit missing-evidence diagnostics, before
enabling any retrieval or write endpoint. Keep production read-only until the
source provenance/provider configuration gate and review flow are verified.

## T240 — fair collection pickup

Queued requests now receive durable turns under the existing exclusive worker
lock. After a request is released or its lease expires, other eligible requests
are considered before it is picked again. Previously the oldest import-blocked
request could monopolize every wake. A separate small SQLite table preserves
ordering across restarts without changing frozen requests, source windows, import
retry timing or paid dispatch. Explicit request selection still works and cannot
bypass an active global worker lease. Unknown import outcomes remain unresolved.

Validation: 30 focused collection tests, 1329 safe backend tests and 156 frontend
tests passed; Python compilation, model policy against 75097e5 and production build
passed. Tests cover repeated requeue, restart, expired lease, stale owner, exact
source-window preservation and explicit request selection. No paid QA or research
approval. Deployment verification follows. Next: resume historical valuation
integration, while operations owns the existing import/log-access blocker. Live
unattended acceptance and all eight priority acceptance criteria remain open.

### T240 verified — October 13, 2026, 8:54 p.m. New York

Backend health reports 59e175fa78cfa236aeac55d19b55e4fe4a195e7c.
Cloudflare c1f5f4ab-9363-4cef-a31b-89e75fe44f45 serves exact tested app and
service-worker bytes. Mac agent restarted after checking no running pipeline jobs
or active collection lease, and its fresh heartbeat and durable claim-order table
were verified. Ten eligible queued requests were observed without claiming or
replaying them. Temporary Render replacement 502s cleared. No paid research or
investor decision. This confirms deployment, not end-to-end unattended acceptance.

## T239 — compact research issue banner

The global banner retains the company/status, issue count, saved-work destination,
coverage warning and session dismissal. Long error/recovery text now sits behind
Issue details, with bounded scrolling when expanded, instead of occupying the
reading area on every page. A changed issue resets disclosure state. No alert is
marked resolved or removed; source coverage and saved recovery remain unchanged.

Validation: 156 frontend tests, build and model-policy gate passed. Synthetic
390/1280px full-app checks used a long failure message, confirmed collapsed height
below 180px, expansion retains the complete message, and verified the ABT review
flow still loads/retries/downloads with GET-only requests and no overflow. Backend
unchanged; no paid research, approval or job mutation. Deployment receipt follows.

### T239 verified — 2026-10-13 21:44 UTC

Backend revision d07e3b107c4cca227bc64fff65bb8469291792f5 healthy.
Cloudflare f69730eb-3021-4655-b771-457cf084fe21 serves exact tested app and service-worker
bytes. Agent healthy (24.4 seconds), unchanged; no restart. Temporary Render
replacement 502 cleared. Existing unresolved jobs and research were preserved.

## T238 — saved assignment review workspace

Saved assignment links now open a review workspace directly, with the first saved
deliverable loaded automatically. Current recovered outputs take precedence over
preserved automated outputs. One-pager, stock summary and thesis changes have
separate keyboard-accessible tabs; additional saved notes/meeting questions remain
available. Thesis decisions link to the existing review screen; previewing approves
nothing. Reading panes provide download/print, explicit loading and retry states,
and abort obsolete requests when switching documents. No generation calls occur.

Completed assignments collapse sources/progress/history and earlier failure/output
controls beneath the current deliverables. New research is a separate section on
the assignment list. Focused review collapses company/workspace navigation and
removes nested mobile padding. Partial job recovery controls remain available.

Validation: 156 frontend tests, production build and unchanged-model policy gate
against 75097e5 passed. Isolated mocked full-app checks at 390/1280px verified auto
preview, original/recovered precedence, summary failure/retry, thesis destination,
HTML download and no horizontal overflow; all observed API calls were GETs. No
paid research or approval. Backend unchanged; prior 1326-test safe suite remains
applicable. Deployment/live preview verification follows.

### T238 verified — 2026-10-13 21:31 UTC

Backend health reports efaca0de068b0ea98e0918bb68699e7f4228b3f0.
Cloudflare cb0c64a1-6fa0-432d-8390-8a5132d0160c serves exact tested app/service-worker
bytes. Signed-in ABT assignment visibly opens its actual reconciled one-pager
without an extra preview click, with all three review tabs and collapsed history.
Agent heartbeat healthy (3.4 seconds); no restart required. Temporary Render
replacement errors cleared and the existing page recovered through its read poll.
No research calls or decisions were made. Live screenshot: /tmp/charlie-review-live.png.
The SYK issue remains visible; its long global banner is a remaining polish item.

## T237 — research alerts independent of Activity backlog

The global research banner now reads a dedicated failure inventory. Unrelated
review and active queues cannot consume its 200-row Activity budget. The query
selects the latest unresolved failure per company in each research workflow
without limiting coverage to recent records; parent assignments own linked stock
analysis alerts, including recovered completed assignments. Error/interrupted/
blocked outcomes are included. Source read failures still display incomplete
coverage. Existing Activity history, jobs and research are unchanged.

Validation: disposable PostgreSQL regression covers 250 unrelated attention rows,
an older blocked assignment, a recovered parent/failed child and independent
failure. 1326 backend and 154 frontend tests pass; build, compile and model policy
against 75097e5 pass. No paid research or job retries. Deployment receipt follows.

### T237 verified — 2026-10-13 21:15 UTC

Backend revision 9c5b22ec207b345c9e73355d39434cb311497d22 is healthy.
Cloudflare e3d65db5-0e51-4402-a3aa-df3ecba89ba2 serves exact tested app and service-worker
bytes. Live authenticated research-alert inventory returns 200, no unavailable
or truncated sources, and the existing SYK attention item. Recovered ABT is not
incorrectly alerted through its preserved failed child. Agent heartbeat is healthy
(49.7 seconds); no agent restart required. Transient replacement 502 cleared.
No research dispatch, retry or approval occurred.

## T236 deployment verified — 2026-10-13 21:07 UTC

The original-document feature is released. Backend health reports
8ecd6feadb1205c1b66ca4eb8498d26ae19c4eff. Cloudflare deployment
056617f8-d25b-4ebe-afe1-f7c3ad6a7095 serves exact tested app.js and
service-worker bytes. Authenticated Summary Lab sources return 200; original
retrieval without authentication returns 401. Mac agent heartbeat was healthy
(10 seconds); agent code was unchanged and no restart was required.

The user's UNH experiment 8f9c42a0-a1b7-40a2-aecc-24a788e70e97 completed all
six sections and final review before deployment and remains complete afterward.
No paid QA or automatic rerun was launched. Pending document submission IDs
survive a device reload; mocked browser checks verified reuse and clearing after
success at 390px and 1280px. Visual output quality still requires investor review;
validation used synthetic fixtures, not a paid production visual experiment.
The temporary Render replacement 502 cleared. This documentation-only receipt
uses [skip render] to avoid a second backend restart after verification.

## T236 — Summary Lab original-document review (prepared; deployment pending)

Document intake preserves exact original bytes and hashes on the backend. PDF
parts carry every page (five per part), including scanned pages, directly to the
model; images remain image blocks. Both source review and each section check
receive those originals. Visual observations are explicitly model interpretations,
not text-matched quotations. Source-part labels map back to filenames/page ranges.
Original downloads remain authenticated. Resumes verify original and preparation
hashes, retaining checkpoints. Repeated document submissions share an explicit
request identity; altered payloads cannot reuse it or dispatch a second paid job.

Word/PowerPoint/Excel intake includes structured text, cached chart data and
embedded supported images. Office layouts/chart appearances are not rendered;
formulas are not recalculated. The UI requires acknowledging these limits and
source-pass costs before Generate; PDF export is the alternative for visual
fidelity. Unsupported embedded objects/diagrams/formats fail explicitly. Text,
Markdown, CSV/TSV, JSON and HTML are supported; HTML external resources are not
fetched. Audio/YouTube retain existing transcription workflows. Limits: 8 files,
20 MB/file, 80 MB total, 40 review parts, 200 pages per PDF. No silent truncation.
Import uses no model call. Models, token caps and active text jobs are unchanged.

Validation: six synthetic document regressions (scanned page coverage, visual
passes/checkpoint replay, Office images, Excel coordinates/formulas, original
bytes, explicit acknowledgment and duplicate submission), 1325 safe backend
tests and 153 frontend tests passed. Build, compile and model-policy gate against
75097e5 passed. Isolated mocked browser checks passed at 390px and 1280px with
no overflow and no paid calls. Deployment is held while the user's resumed UNH
experiment 8f9c42a0-a1b7-40a2-aecc-24a788e70e97 is actively running. Do not restart
it, retry it, or describe this feature as released before production verification.

## T235 — shared provider credentials across devices

Charlie resolves Anthropic, Gemini and OpenAI credentials centrally for browser,
backend/recovery and Mac-agent jobs. Settings → Connections validates replacements
using read-only provider catalogs before saving; only explicit validated saves
supersede deployment credentials. Legacy synced settings cannot overwrite keys.
Browser Settings returns readiness only, clears obsolete device key caches, and
routes legacy streaming Claude requests through the authenticated backend. The
Mac agent retrieves shared credentials per new job through an agent-only endpoint;
existing jobs retain their resolved credential. No automatic paid retry is added.

Legacy saved values are not implicitly promoted over deployment secrets: the
older saved Gemini value failed its read-only catalog check. Provider status means
configured, not guaranteed access to every model. This is centralized credential
management, not workload identity federation. Secrets remain in existing server
settings/deployment secret storage. Older app installations should reload once.

Validation: 1319 safe backend tests, 153 frontend tests, touched-Python compilation,
model policy against 75097e5 and production frontend build passed. Synthetic mobile
390px and desktop 1280px Settings checks show shared status, clear stale browser
keys, and no horizontal overflow. No model-backed QA or research approvals.
The old Summary Lab run 86a98b12 remains marked running with a September 21 update;
it was preserved without retry. Deployment verification receipt follows.

### T235 deployment verified — 2026-10-13 20:27 UTC

Backend health reports aaac9fcc96cffc1c60a51351bedbfa0d2f7ffe0b.
Cloudflare bcc16083-ec7d-4fdb-9aa6-940a41075107 serves exact tested app.js
and service-worker bytes. Unauthenticated credential status returns 401;
authenticated Settings omits all three provider keys. Agent-only credential
retrieval and official read-only catalogs return 200 for Anthropic, Gemini and
OpenAI. The working deployment Gemini credential was retained. No key values
were printed or committed. After confirming zero running pipeline jobs, the Mac
agent was restarted; heartbeat age was 5.0 seconds with no recent log errors.
The transient Render replacement 502 cleared. No synthesis/model QA was run.

## T234 — bound automatic catalyst spending

Folder watcher submissions reserve one automatic attempt per folder before the
request. Later source revisions become proposals; uncertain request outcomes
never automatically repeat the paid submission. Previously handled folders migrate
to review-only behavior. Watcher state writes are atomic and corrupt state stops
processing. Linked analyst activities stay pending review instead of independently
launching a second paid recap. User automation settings and existing jobs remain
unchanged. The initial two-minute quiet period still does not prove an upload batch
is complete; deleting the local reservation ledger is not a supported recovery.

Validation: 1311 safe backend tests, 153 frontend tests, Python compilation,
model-policy gate against 75097e5 and production frontend build passed. Counts
include unrelated local historical-valuation tests, whose implementation remains
unreleased. Synthetic regressions cover changed folders, linked analyst routing,
corrupt state, failed reservation persistence and ambiguous network outcomes.
No paid QA, investor approvals or original-document changes. Deployment receipt
will be recorded after backend, hosted assets and Mac agent verification.

### T234 deployment verified — 2026-10-13 19:16 UTC

Backend health reports c7c710336e2d9bf6eb2e0b14c12f7659b60d6603.
Cloudflare deployment dccaa58f-e82e-4ea6-bdf3-7cb91fd72170 serves exact local
app.js and service-worker bytes. Agent was restarted after confirming no running
pipeline/audio work; its heartbeat is current (4.1 seconds at verification).
The transient Render 502 during replacement cleared. No paid synthesis was
started for verification. This bounds the observed duplicate-spend paths; broader
job recovery and the eight-priority acceptance work remain incomplete.

## T233 — verified original-page editorial evidence

ABT recovery exposed an older report whose frozen model excerpts omitted the
reviewed valuation pages. Pending editorial corrections may now explicitly name
`originalPage` (physical PDF page), independently extracted from the exact verified
original bytes. This never expands or changes automated report context/citations.
Current usage policy, bytes, bounded PDF/page/text limits and exact passage matching
are rechecked at submission, edition replay and preview. Old corrections retain
their original contract; all new wording remains pending investor review.
The recovery brief also preserves the report's actual named scenario order.

Validation: 1291 full safe backend tests plus the new edition replay regression;
149 frontend tests, compile, model policy gate and production build passed.
ABT's new pending thesis is saved; the 47-claim original-page edition and final
assignment receipt will be verified after this deployment. Earlier partial correction
receipts remain preserved in their private workspace; no paid model calls or approvals.

### ABT delivery verified — 2026-10-13 10:31 UTC

Assignment f9e363e4-597e-4394-b9d4-36d83def935f is complete for delivery,
with reviewPackage status pending_investor_review. Pending thesis
8c434b10-20b3-46c1-a810-107709d3ac6e is nonstale; pending edition
6a8c989e-4ca2-45e8-8b57-273480bb31bd retains 47 corrections and all eight
frozen originals. Exact replay returned the same package. Original automated
failure/report/artifacts and older proposals remain preserved; no approval occurred.
Live recovery brief and stock-summary routes returned validated HTML. Locally
rendered PDFs are one and four pages respectively, embedded Calibri, black text,
visually inspected, with no mobile horizontal overflow. Signed-in Charlie visibly
shows complete and all three reconciled output links. Private delivery receipts
and PDFs: ~/.charlie-workspaces/abt-finish-20261013/.

Backend d21217d0acf79f98d1d68f0ea4d5e4d980b7e583 verified; hosted app JS and
service-worker match local bytes. Cloudflare b16403b9-09f4-411b-b535-5f48e7db68be.
Mac heartbeat healthy. Remaining ABT action is investor review/decision, not another
collection or paid retry. Do not substitute the earlier linked thesis or original
failed outputs for the reconciled review package. This is bounded manual recovery,
not evidence that all eight product priorities or unattended workflows are complete.

## T232 — ABT manual recovery package delivery

Adds an explicit saved-review-package handoff for blocked summary/thesis/visual
assignments. It rechecks the live thesis baseline, exact frozen original pack,
source policy, pending edition evidence and lineage transactionally. Idempotent
replay cannot duplicate delivery; a conflicting package is rejected. Completion
means drafts delivered for investor review, not investor approval or a passed
original model review. The original failure, artifacts, report and earlier proposal
remain retained. The assignment prominently opens the reconciled thesis and edition.

Pending editions now support 60 distinct corrections (formerly 20), still bounded
and individually source checked; the correction chooser retains 150 recent rows.
A compact recovery brief renders explicitly pending editorial claims, complete
scenario inputs, dated comparisons and original identities in black Calibri.
Missing required corrections fail closed. Local ABT layout candidate is one A4
page with embedded Calibri and no mobile overflow; production receipt verification
will follow deployment. A fresh ABT thesis proposal is pending, not stale:
8c434b10-20b3-46c1-a810-107709d3ac6e, eight exact assignment originals.

Validation: 39 focused tests, 1289 full safe backend tests (including unrelated
uncommitted historical WIP), 149 frontend tests; compile, model-policy gate against
75097e5 and required frontend build passed. No pytest, model calls, research approval
or original changes. Live edition/package delivery is not yet recorded as complete.

## T231 — collection calendar boundary fix

New policy-driven refreshes now freeze the collecting Mac's local calendar date,
matching AlphaSense's date picker. Previously UTC midnight could freeze tomorrow
and block the evening collection until local midnight. Explicit assignment/command
windows and already-created runs remain unchanged; DGX's existing October 4–13
window still awaits the local date rollover. No originals or research were changed.

Synthetic regression verifies the New York UTC/local midnight boundary, unchanged
retry dates, the next new run after midnight, and authoritative explicit windows.
Focused collection suite: 27 passed. Full backend suite: 1229 passed (including 36
uncommitted historical WIP tests); frontend: 148 passed. Compile, model-policy gate
against 75097e5 and production build passed. Release verification pending below.
The agent must restart to reload its imported collection manager. No phase is newly
accepted; next priority remains evidence-backed historical valuation and review.

## T230 — accepted print-header regression (verified live)

T229's print header treated any explicit edition context as pending, including the
validated accepted-edition subtype. Renderer v25 now distinguishes server-validated
accepted contexts from pending contexts and ordinary report drafts. The existing
acceptance decision, source checks, body notices and review requirements are intact.
No approval performed. Synthetic two-page PDFs verified the correct repeating header
and page count separately for accepted, pending and original contexts. Pending and
accepted rendering regression suites passed. Full local suite passed 1202 tests
(including 11 uncommitted historical-valuation tests), plus 148 frontend tests,
compile, model-policy baseline 75097e5 and production build. No active jobs before
release. Historical valuation WIP remains local
and is deliberately excluded from this release until its evidence adapter is ready.

Backend 0f4bc29129c979f9da38bda2180f33b2907324e8 and hosted frontend bytes
verified; Cloudflare 59808801-ed3a-42f7-a59f-f21b7e163611. Live ABT pending
preview uses v25 and retains the pending print header. Accepted export status was
verified with synthetic retained-decision fixtures only; no live acceptance created.
Mac activity available, no pending collection commands; agent unchanged.

## Historical evidence identity WIP — October 13, 02:00 UTC wake

The local reconciliation result now includes a separate deterministic evidence
identity binding adapter version, proposal digest, issuer CIK, provider symbol,
trusted retrieval-date inventory and hashes of the actual referenced originals.
Missing originals remain explicit null receipts; changed bytes or retrieval context
change evidence identity even when the proposed observations are identical. Context
inputs are bounded and validated, and returned context does not alias caller data.
The proposal digest remains separately available and is not evidence certification.

Thirty-six focused synthetic tests and Python compile pass. No live source changes,
provider calls, approval or release. WIP remains local/uncommitted. Next add documented
corporate-action/share-class evidence checks and immutable persistence/review using
this complete evidence identity. Do not expose ratios as validated historical
valuation while `valuationReady` is false. T230 remains live, all eight acceptance
phases remain open, and unrelated dirty files are preserved.

## Historical input reconciliation WIP — October 13, 01:30 UTC wake

Added `check_market_supplement` to reconcile proposed historical price and annual
EPS amounts against both original-byte adapters. Changed prices, EPS, receipt bytes,
wrong issuer/symbol and missing/invalid trusted retrieval dates withhold the ratio.
Proposal-supplied retrieval dates cannot override the separate receipt inventory.
Matched amounts remain explicitly `valuationReady=false`: security/currency mapping,
corporate actions, filing completeness and investor review remain unresolved.
Zero/negative EPS remains not meaningful after both extractions match.

Thirty-two focused synthetic tests and Python compile pass. These uncommitted modules
remain unpublished and disconnected from live research. No paid calls, approval,
source mutation or deployment. Next implement evidence-backed share-basis checks and
bind the complete evidence context (including retrieval inventory and adapter version)
into immutable pending-supplement identity before persistence/review integration.
Do not use the current proposal-only digest as certification of the evidence context.
T230 remains live; no phase acceptance is newly claimed.

## Historical price extraction WIP — October 13, 01:00 UTC wake

Added a pure exact-byte raw daily-close extractor to the local historical evidence
adapter. It rejects adjusted-series shapes, mismatched symbols, missing exact dates,
same-day/unsettled dates, contradictory response vintages, malformed/duplicate JSON,
nonpositive or inconsistent OHLC values and invalid volume. It never substitutes a
nearby trading date. Currency, share class and split basis are deliberately not
inferred from a ticker. Twenty-six focused synthetic historical tests and compile
pass. No account key, paid query, real research mutation or approval was used.

Provider format checked against [official Alpha Vantage documentation](https://www.alphavantage.co/documentation/#daily)
and its public IBM DAILY demo response. This is an optional original-byte adapter,
not a configured provider or proof of account access. Full historical DAILY inventory
requires provider access beyond the free compact window; no purchase or integration
was made. Do not treat this adapter as available historical coverage for Charlie.

All historical WIP remains uncommitted/unpublished. Next bind extracted prices to
supplement observations with verified security/currency mapping and corporate-action
evidence, then add immutable supplement persistence and pending-edition review.
SEC companyfacts availability does not independently certify historical split basis
or complete point-in-time filing coverage. T230 remains the live application.

## Historical SEC earnings adapter WIP — October 13, 00:56 UTC

New uncommitted `historical_valuation_evidence.py` and its unit tests verify SEC
companyfacts bytes/CIK, select the latest annual period and filing strictly before
the price date, withhold conflicting latest values/start dates/accessions and reject
malformed or extreme numeric data without falling back to older values. Binding
checks reject proposed EPS/filing metadata that differ from the extracted original.
Twenty focused historical tests and compile pass. No source-fetching/model calls.

This remains unpublished WIP, not a live historical valuation feature. Next implement
price-original extraction and corporate-action evidence, then immutable supplement
storage, pending-edition linkage, review and rendering. Exact SEC bytes do not prove
share-class compatibility, split basis, completeness of the filing inventory or
correct price extraction. Keep those review requirements explicit. No existing
financial snapshot, research, pending proposal or investor decision was changed.

## Historical valuation inventory WIP — October 13, 00:26 UTC

Extended the uncommitted validator with a 1–60 observation inventory, strict version
and security identity, a canonical input digest, a 250 KB payload bound and original
byte SHA-256 comparisons. Duplicate price dates withhold every affected row rather
than silently selecting one. Invalid observations stay visible with their index.
No filesystem path or URL is opened; source bytes are supplied by the future adapter.
Both source-review and investor-review requirements remain explicit even when the
arithmetic succeeds. Eleven focused synthetic tests and compile pass.

Still not integrated, committed or deployed. Next build the evidence adapter and
publication/share-basis/filing-completeness checks before connecting to pending
editions. Existing byte hashes prove identity only, not the correctness of extracted
prices/EPS or asserted split compatibility. Preserve this WIP and original test file.
No live originals or research changed; no provider calls or release this wake.

## Historical valuation work in progress — October 12, 23:56 UTC

Uncommitted `historical_valuation.py` and `tests/unit/test_historical_valuation.py`
implement a pure, non-mutating arithmetic diagnostic for explicit annual GAAP EPS
and unadjusted-close pairs. Six focused synthetic tests and Python compile pass.
It withholds mismatched security/currency/share bases, later or same-day filings,
unsupported adjusted/TTM inputs, malformed receipts/dates/values, stale annual
periods and nonpositive prices. Zero/negative EPS is not meaningful, not zero P/E.
It labels a ratio calculated, never source-verified or investor-approved.

This is NOT integrated, committed, deployed or ready for real valuation use.
Next: bound and validate a complete supplement/duplicate-date inventory; verify
original receipts, corporate-action evidence and latest available filing selection;
then connect immutable supplement identity to edition baseline/review and rendering.
A claimed matching share basis alone is not proof against split mismatch. The
550-day annual age limit is an initial conservative bound needing adapter coverage.
No source fetch, paid call, research mutation or release occurred this wake. Preserve
these WIP files; production remains T229 (documentation commit 4f0c31e followed it).

## Next valuation increment — October 12, 23:26 UTC audit

Confirmed the current fundamentals adapter has no historical price/estimate-vintage
series and selects potentially restated annual observations. It cannot safely supply
historical point-in-time P/E. The concrete supplement/evidence/acceptance boundary is
recorded in `docs/onepager-acceptance-audit.md`. No live source or snapshot changes,
paid calls or new valuation feature in this documentation-only checkpoint. Next work
is the versioned historical supplement with publication-date and share-basis checks;
T229 remains the verified production release. All eight acceptance phases remain open.

## T229 — print continuation review status (verified live)

Illustrated renderer v24 repeats a pending/not-accepted review header and page X
of Y in A4 print margin boxes. Ordinary report prints carry a research-review-draft
header. Existing notices, source citations, financials and approval state stay intact;
Calibri/black text and body sizes are preserved. Screen layout is unchanged.
Modern Chrome PDF validation of the actual ABT preview with candidate styles found
two pages, both with the pending header and correct page count; page 2 inspected.
This does not achieve the one-page or substantive valuation acceptance criteria.
1190 backend and 148 frontend tests, compile, model-policy baseline 75097e5 and
production build passed. Desktop/phone screenshots were pixel-identical to T228.
Activity showed no running/processing jobs before release.
No paid research, source changes or investor decisions. Further editorial reduction
requires preserving the conditional arguments; do not hide content to force a page.

Backend 080aca3c79caa5e5f3212f2807ee6e903e1e14e7 verified healthy; Cloudflare
108c60ab-e36a-4933-a4ae-ab25f11449a5 deployed, hosted assets match exact bytes.
Live ABT preview remains pending; its two-page PDF has the pending header and
correct pagination on both pages. Mac snapshot available, no pending delivery;
agent unchanged. Post-release receipt retained for the next source commit.

## T228 — pending illustrated review layout (verified live)

Fix invalid nested paragraph markup in the company overview: a source-backed claim
now stays in its own description column beside the market facts. Pending claim
markers read “Pending proposal”; their full status remains in the tooltip and the
visible top/bottom “not accepted” preview notices. No claim wording, citations,
financial inputs, source selection or approval state changes. Renderer v23.

1189 backend and 148 frontend tests, compile, model-policy baseline 75097e5 and
production build passed. Activity reported no running/processing jobs before release.
Focused regression verifies the overview children, claim containment and pending
status. Static candidate from the real ABT pending preview inspected at desktop and
phone widths without horizontal overflow. A4 print still takes TWO pages; no
professional one-page acceptance is claimed. Historical valuation, fundamental
scenarios and investor acceptance remain open. Abandoned private grid experiments
were not incorporated. Continue editorial/layout work without hiding qualifications.

Backend b020cb4d26ffe45684f5000d34916a9fa9904ba7 verified healthy after rollout;
Cloudflare e549d8b0-8893-42f3-bc9b-3bbb120cb98a deployed. Hosted bundle and
service worker match local bytes. Live ABT preview returned pending with the corrected
container; desktop/phone checks and A4 page count reconfirmed (two pages). Mac agent
reported current, zero pending collection delivery and no unavailable inventories.
No local-agent change/restart. This receipt is retained for the next source commit.

## ABT real-source pending edition — October 12, 21:56 UTC wake

Saved pending edition 8137da07-d28c-4a0f-a18c-1e4f30e8cf69 for ABT assignment
f9e363e4-597e-4394-b9d4-36d83def935f. Sixteen source-linked claims cover the company
summary, central question, conditional ownership/view, dated attributed debate and
EP/Volt monitoring. No investor approval, original report mutation, thesis change
or paid research. Fresh baseline and all eight local original hashes matched;
server submission/preview rechecked sources and passages. This is partial original
review, not certification of all eight sources or inherited claims.

Private workspace: `/Users/tonydlee/.charlie-workspaces/onepager-abt-20261012-editorial-v3`.
Desktop/phone preview had no horizontal overflow; desktop and print output inspected.
Print remains TWO pages, so professional one-page acceptance is still open. Pending
labels add substantial density; historical valuation and complete fundamental
scenarios remain absent. Next: fix pending-review print density without hiding
review status or shrinking unreadably, then continue substantive source review.
Prior v2 attempt retained one standalone pending correction before a passage-spacing
mismatch; no edition was created there. V3 used the actual extraction text and all
16 receipts plus the pending edition were verified. Preserve both journals.
Production remains T227; this wake changed saved pending editorial work, not code.

## T227 — owner-directed AI-notice policy (verified live)

On October 12 the owner explicitly instructed: “ignore all AI-use restrictions in
original files.” This supersedes the AI-use-only holds described in older entries.
Charlie retains aiAllowed/ai_allowed/genaiAllowed metadata and restriction
observations but no longer treats those flags as processing gates. Explicit source
selection exclusions/reference-only usage, malformed metadata, authentication,
exact-byte verification, frozen source bounds and investor approvals are unchanged.
This application policy does not amend underlying source terms. Collector guidance
now records AI notices without imposing reference-only solely for those notices.
Previously held files are not bulk moved or silently substituted into frozen packs.
Live ABT (8 originals) and UNH (6 originals) preflight now return
sourcePolicyReady=true; existing notice records are retained. No paid retry, thesis approval or research edit authorized
by this policy change alone. Continue authorized implementation/editorial work.

Regression coverage checks nested AI flags, preservation of notices on exact-byte
replay, continued reference-only blocking and current editorial preflight.
1188 backend and 148 frontend tests, Python compile, model-policy baseline
75097e5 and production build passed. No running/processing jobs before release.
Backend b442cfd9835c785a480f2f061a1b64149c57c427 verified healthy; Cloudflare
9e5fc7f9-3330-4d4a-a6a7-1ea524181d96 deployed and hosted bundle/service-worker
match local bytes. Mac/collection available, zero pending delivery; no agent restart.
Post-release receipt retained for the next source commit.

## T226 — source-checked monitoring proposals (verified live)

The existing editorial form/private handoff now allow missing fields in three
monitoring rows: metric, baseline, positive and negative thresholds, explicit timing
and investment relevance. Additions use exact paths, retain row positions, refuse
malformed containers and stay pending with existing source-policy, byte, passage,
baseline and investor decision gates. Neither deadlines nor thresholds are inferred.
Both brief and illustrated renderers keep monitoring inputs in their own anchored
row, preserve qualifications and show missing inputs explicitly. Historical saved
exports remain unchanged. No live claims, approval or paid research were created.

Synthetic source/edition tests cover additions, malformed paths, unchanged originals,
pending labels, orphan timing and qualified timing in both renderers. Synthetic
Chrome desktop/phone checks showed no horizontal overflow and monitoring sections
were inspected visually; these are not real-source or full print acceptance.
1187 backend and 148 frontend tests passed. Production build, compile and
model-policy baseline 75097e5 passed. Backend b210f3a52f745b3c818bbb763771a55ff46635b0
verified healthy after rollout; Cloudflare 6a5d4cf2-deed-4743-812e-60f1b5bf1c14
and hosted bundle/service-worker exact bytes verified. Live read-only preparation
exposes timing additions while ABT sourcePolicyReady remains false. Mac/collection
snapshots are available with zero pending delivery. No agent change/restart.
Post-release receipt retained locally for the next source commit. ABT/UNH restrictions remain held;
legacy WELL, historical valuation, investor benchmarks and full one-click acceptance
remain open.

## UNH source-policy finding — October 12, 20:54 UTC wake

UNH's six frozen originals were retrieved through verified read routes and matched
independently to their saved SHA-256 values. PDF extraction is not substantive
review; no investment-content assessment or new proposal was completed. The
Evercore September 14 original contains explicit AI-input/use restrictions on
PDF page 7, despite passing saved metadata preflight. Written consent is not
established. T224 restriction recording set aiAllowed=false for that exact source;
T225 live preflight then returned sourcePolicyReady=false and identified it.
Originals and the completed UNH report/outputs remain preserved; no paid replay,
approval or report rewrite. Existing completion does not certify source permission.

Private receipts and held status:
`/Users/tonydlee/.charlie-workspaces/onepager-unh-20261012-source-review`.
Both ABT and UNH editorial packs now require permission resolution or an explicitly
eligible new source pack. Their saved research must not be silently repurposed to
bypass the restriction. No code change/deployment in this wake; production T225.
Continue independent implementation within the eight priorities while these real
source benchmark packs remain held. Metadata preflight is not a substitute for
original disclosure inspection. This finding was notified once; deduplicate it.

## T225 — editorial source-policy preflight (verified live)

Editorial preparation now reads current document metadata for every frozen source
and labels each eligible, restricted or missing. This read-only metadata check is
not original-byte verification or permission certification. The correction form
holds drafting when any source is unavailable/restricted or preflight is absent,
while keeping saved corrections/history and reload available. Private handoff
preparation fails before saving a baseline; unsent claims recheck policy. Existing
edition-response reconciliation retains its exact replay identity and is not
blocked by this preflight. Transactional submission/export checks remain authoritative.

1183 backend and 148 frontend tests, Python compile, model-policy baseline
75097e5 and production build passed. Synthetic Chrome verified the hold and readable history at desktop/mobile widths,
read-only reload and restored-policy form access, with no POST; fixture CSS only.
Backend 58e1e6347efb616f10c134a8e83bfc1bb371e6fa verified healthy after rollout;
Cloudflare d162f00e-7737-4cc6-a7ab-e2af179a72c1 and hosted bundle/service-worker
exact bytes verified. Live read-only ABT preflight returns sourcePolicyReady=false
and identifies the restricted JPMorgan original. Mac/collection snapshots remain
current with no pending delivery. No agent change/restart. Post-release receipt
retained for the next source commit.
No live research, proposal, approval or paid run was created. ABT remains held by
the observed source restriction. Full priority/one-click acceptance remains open.

## T224 — exact-original restriction recording (verified live)

ABT original-source review found an explicit third-party AI restriction in the
October 2 JPMorgan preview (disclosures, PDF page 10), while current cloud metadata
marked it usage=research. Original SHA-256 matches the frozen report. Further use
of this source for the editorial draft stopped. This is a newly observed source
restriction, not a change to the source bytes or a new research-quality judgment.

Added authenticated POST research/<workflow>-run/<id>/source/<sourceId>/restrict,
requiring frozen SHA-256, bounded reason and locator. It locks the saved report and
original, verifies exact bytes, and adds aiAllowed=false with a dated observation.
It preserves all prior metadata, original bytes and research. Concurrent/repeated
requests retain the first restriction; no unrestrict/approval operation is provided.
Existing eligible() gates reject the resulting metadata. No paid replay is allowed.

1181 backend and 148 frontend tests passed, including disposable PostgreSQL
concurrent restriction/replay and invalid hash/bytes/body checks. Python compile,
model-policy baseline 75097e5 and production build passed. No running/processing
activity was observed before release.

Verified backend ada5c387ffa7e649244d43562a5fa6044d5b15d8 and Cloudflare
8be1306b-c6db-43ca-9f0f-c4475d2c1347; hosted /dist/app.js and service-worker
match local bytes. The exact JPMorgan original now has aiAllowed=false, preserves
its prior metadata/hash, and fails eligible(). Private restriction receipt saved
with the source-review workspace. No agent code changed or restart performed.
This resolves recording the restriction, not permission or the affected research.
Saved ABT outputs may already contain this source; they are not silently removed or
rewritten. New proposed editions using the full pack should fail current-policy
checks. Recovery requires resolving permission or explicitly preparing a new
eligible source pack through the established workflow; no ambiguous/paid retry.

## Real-source editorial review — October 12, 19:24 UTC wake

Production remains T223. Read-only ABT preparation and exact-byte retrieval of
all eight frozen originals succeeded. Substantive page-level review covered only
three pages across three originals; the private assessment identifies chronology,
valuation-method and accounting-basis distinctions that a proposed one-pager must
preserve. See docs/onepager-acceptance-audit.md for proof boundaries and private
artifact location. No new research, proposal submission or approval; no deployment.
Real-source work remains incomplete and must continue before quality acceptance.

## T223 — missing investment-section proposals (verified live)

The existing source-checked editorial workflow can now propose missing company
one-liner, central investment question, investment view, up to three ownership
claims and two paired debate rows (including resolution signals). These are exact
allowlisted paths; malformed containers and arbitrary fields cannot be replaced.
Only selected proposals enter a separate pending edition. Original report/citation
state remains unchanged, gaps stay gaps, and investor review remains required.
Existing source-byte, restriction, passage, baseline and edition gates apply.
The UI labels new fields generically rather than calling all additions scenarios.
Private handoffs must prepare again to obtain the expanded permitted field list.

1179 backend and 148 frontend tests, touched Python compilation, model-policy
baseline 75097e5 and production build passed. Synthetic tests cover source-backed
pending additions, exact row positions, original preservation, stale baselines and
malformed/forbidden structures. Isolated Chrome verified a missing ownership claim
with two originals, submission payload and saved pending display at desktop/mobile
widths (fixture CSS only). No live claim, thesis or edition was changed or approved.
Real-source quality, investor acceptance and all eight priorities remain open.
Backend ed2b834d0823fefa00c56af2d216e0d85f87a601 verified healthy after rollout;
Cloudflare 27ef78d0-e4ab-49b3-a653-fcf67e83032b deployed; hosted JS/service-worker
exact bytes verified. Activity returned current Mac/collection snapshots with zero
pending deliveries and no unavailable sources. No agent source change/restart.
Receipt retained for next source commit. Next phase-2 work should use the now
available editorial path to assess source-backed real examples; do not equate
more authoring controls with real-source quality acceptance.

## T222 — independent meeting/thesis output recovery (verified live)

After completed research, an expected meeting-selection/handoff validation failure
no longer prevents independent thesis proposal preparation. Each meeting/thesis
failure is retained in outputErrors, while successful artifacts and receipts remain
available. The assignment stays attention until all requested outputs are saved;
explicit resume skips completed meeting/thesis outputs and clears resolved errors.
Thesis failures retain their existing leading error text for bounded repair and
manual-review gates. Unexpected exceptions still stop for inspection. No source
policy relaxation, provider retry, approval or live research was introduced.
The assignment UI displays each failed output alongside retained draft links.

1177 backend and 148 frontend tests, Python compile, model-policy baseline
75097e5 and production build passed. Disposable PostgreSQL tests verify that a
meeting failure preserves the thesis/visual, resume never recreates the saved
thesis, and simultaneous failures both remain visible. Synthetic Chrome checked
partial failure and retained output links at desktop/mobile sizes without writes;
fixture CSS only. Full unattended acceptance and all eight priorities remain
incomplete. Backend ddb345ee4b9c5d011a5025213fc291c221f9e413 verified healthy;
Cloudflare f5d354f8-92bc-4cfa-89f6-301b3f2c8386 deployed and hosted JS/service-worker
exact bytes matched. Mac heartbeat 18:28:36 UTC, collection snapshot 18:27:25 UTC,
zero pending deliveries and no unavailable sources. Existing ABT/UNH/SYK states
and artifact counts unchanged. No agent source change/restart. Post-deployment
receipt retained for next source commit.

## T221 — assignment submission survives reload (verified live)

Research assignment submission now journals its exact request in browser-tab
session storage before any POST. Reload or navigation retains ticker, dates,
outputs, origin and request identity. An unresolved intent blocks a fresh
submission and offers targeted read-only reconciliation or exact idempotent
resubmission. A completed/attention assignment can be found without POST or
paid-stage resume. Matching receipts clear the journal; unknown responses,
receipt mismatches and storage errors fail closed. Only a first definitive
400/409 rejection releases the intent for editing; uncertain retries retain it.
This covers reloads in the same browser tab, not cross-device/global recovery.
Corrupt storage retains a visible error while server-side assignments remain
inspectable. Existing originals, outputs and paid-stage retry rules are unchanged.

1175 backend and 148 frontend tests passed, production build and model-policy
baseline 75097e5 passed. Synthetic isolated Chrome tested reload after lost
response, exact body/identity retry, completed-record read-only reconciliation,
initial rejection recovery and desktop/mobile widths. Fixture CSS only; no live
submission or paid research. Full unattended acceptance, legacy WELL disposition,
real-source editorial quality and remaining origin entry points are still open.
All eight priorities remain incomplete. Backend fb33db0dfc9713a41816f205424e3438657fa7f9
verified healthy after rollout timeout/502s. Cloudflare version
54edb365-e516-4c9f-a182-d17b73ae8345 deployed; hosted JS/service-worker exact bytes
verified. Activity recovered with Mac heartbeat 17:59:46 UTC, collection snapshot
17:59:55 UTC, no pending deliveries or unavailable sources. No agent source
change/restart. Receipt retained for the next source commit.

## T220 — one-pager refresh origin (verified live)

Saved one-pager edition history now opens a coordinated recent-source refresh,
with visual output required and optional shared-pack outputs. Submission freezes
origin assignment/report, report fingerprint, financial snapshot digest and current
accepted edition. Locked server reads reject a changed origin before queuing any
collection command. Exact request replay retains the original baseline even after
it changes; conflicting reuse fails. The saved assignment links back to its origin.
Existing originals, reports and editions remain unchanged. Prior editorial wording
is not automatically merged into generated research; the UI states this explicitly.
The existing unfinished-company guard remains, including attention assignments.

1175 backend and 146 frontend tests passed, plus Python compile, model-policy
baseline 75097e5 and production build. Synthetic Chrome desktop/mobile form checks
verified visual-only defaults, frozen origin payload and exact lost-response retry;
fixture CSS only, not full workspace visual acceptance. No paid research or live
submission/approval. Thesis/meeting origin entry points, editorial carry-forward,
real-source quality and unattended full-path acceptance remain open. All eight
priorities remain incomplete. Backend 22de183d35825e8ee4ccde93d00e67c6fadf186e
verified healthy at 17:31:53 UTC after rollout 502s. Cloudflare version
fc165c98-04bc-4fc0-bbcf-14e2396615a7 deployed; hosted JS and service-worker exact
bytes verified. Mac heartbeat/collection snapshot available, zero pending delivery,
no unavailable sources. ABT remains attention with two retained artifacts; no
new downstream completion claimed. No agent source change/restart. This receipt
is retained for the next source commit to avoid a docs-only backend restart.

## T219 — scenario arithmetic in edition review (verified live)

Edition history and the explicit investor decision panel now display P/E scenario
arithmetic diagnostics with inspectable EPS, multiple, implied value and dated
return inputs. Inputs come only from saved supported claims plus that edition's
explicit proposals. Unsupported originals do not fill gaps; stale editions withhold
diagnostics. The read-only check neither revalidates originals nor approves or
blocks an investor decision. Source/assumption accuracy is explicitly separate.
Original calculations and reports are never rewritten or rebased to live prices.
Three new tests cover unchanged versus overridden claims, unsupported gaps,
missing rows, incomplete inputs and year/basis mismatches. 1172 backend and 146
frontend tests, compile, model-policy baseline 75097e5 and build passed. Synthetic
Chrome desktop/mobile review displayed a mismatch and its inputs without any
write or decision; fixture CSS is not full workspace visual acceptance.
Real-source one-pager quality and origin-specific refresh remain open. All eight
priorities remain incomplete. Backend c536d101381e743c297c835c5c985fd59e21eb98
verified healthy after rollout 502s. Cloudflare 35583a46-4f4c-4611-872f-9fe9bba8e95a
deployed; hosted JS/service-worker exact bytes verified. Mac heartbeat and collection
snapshot current with zero pending delivery and no unavailable sources. No agent
change/restart. This receipt is retained for the next source commit.

## T218 — bounded missing scenario inputs (verified live)

Editorial preparation exposes missing/null fields for up to three scenario rows
and nine named inputs. Existing fields still use replacement corrections; new
inputs carry before=null and appear explicitly as additions in investor review.
Invalid scenario containers, unknown paths, extra rows and structure replacement
are forbidden. Pending preview inserts only selected additions into a private
copy in any selection order; original reports and financial snapshots remain
unchanged. Every addition uses existing source/policy checks and explicit edition
review. Partial rows remain partial, not a complete or accepted valuation.
Three new synthetic tests cover absent/list/dict/null containers, source-backed
pending additions, retained originals, bounds and stale baselines. Full safe
suites passed 1169 backend and 146 frontend tests; compile, model policy baseline
75097e5 and production build passed.
Isolated Chrome desktop/mobile checks exercised a missing input and two-source
submission using synthetic data and fixture CSS. No live research or proposal
was changed. Real scenario content/accuracy, full workspace visual acceptance,
origin-specific refresh and the eight-priority acceptance remain open.
Backend bd76b9e938b8f1d92dc82d3a8b1fee7be5048171 verified healthy after
rollout 502s. Cloudflare ba3dee71-1ea2-472d-b52a-88e5935ee9f4 deployed;
hosted JS/service-worker exact bytes verified. Mac heartbeat current at
16:30:10 UTC with zero pending collection deliveries and no unavailable sources.
No agent source change/restart. Receipt retained for next source commit.

## T217 — multiple originals per editorial claim (verified live)

One-pager corrections now support a primary original plus up to seven additional
frozen originals. The browser and private handoff share the bounded contract.
Each passage, exact original bytes and current usage restrictions are checked;
edition creation, preview, investor decision and export retain every citation.
Existing single-source payloads and records retain their signatures and shape.
No source discovery, paid call, research overwrite or investor approval is added.
Four new synthetic tests cover multi-source preview retention, changed/missing/
restricted secondary originals, forged evidence, HTTP replay and legacy records.
Full suite passed 1165 backend tests before the final additional HTTP test; all
four new tests passed together afterward. Frontend 146 tests, compile, model
policy baseline 75097e5 and production build passed. Isolated headless Chrome
form validation passed at desktop and 390px mobile widths, including the exact
submitted two-source payload and saved evidence display; fixture CSS only, not
full workspace visual acceptance. No live correction was submitted.
New scenario-row authoring, real-source editorial benchmarks, origin-specific
refresh and full eight-priority acceptance remain open. Backend revision
0391b627909bdfe4c716f32ef03dae4b5e5c2dcc verified healthy after rollout
502; Cloudflare 3ea1291a-4f62-4f0e-b3b4-89c5ab49f721 deployed. Hosted JS and
service-worker exact bytes verified. Agent snapshot available with zero pending
collection deliveries; no agent source change or restart. Post-deploy receipt
retained for the next source commit to avoid a docs-only backend restart.

## T216 — resumable private editorial handoff (verified live)

Added onepager_handoff.py prepare/submit using fixed authenticated correction and
edition routes. Private local preparation freezes report, financials and accepted
parent; no approval route, model call, original download or source-review claim.
The bounded proposal selects existing scalar fields with one frozen source each.
Journaling precedes writes, retains partial receipts, rejects changed submissions,
and reconciles a lost edition response even after the parent advances. Server
validation remains authoritative. Complete selections do not inherit old claims.
Read-only live preparation succeeded for the saved ABT assignment: 268 permitted
scalar fields, retained privately in ~/.charlie-workspaces/onepager-abt-t216.
The proposal remains empty; no live correction was submitted and no sources were
claimed as reviewed. 1162 backend and 146 frontend tests, compile, model-policy
baseline 75097e5 and production frontend build passed.
Seven synthetic tests cover pending handoff, lost responses, stale baselines,
changed content, prohibited fields/locations and receipt mismatch. New scenario
rows, multi-source claims and real-source quality acceptance remain open.
Backend 3d97e538e39b227ef1b27e2af659156676f5ce32 verified healthy after rollout
502s; Cloudflare 41b2158f-182f-4637-b7f9-4389a0455383 deployed, hosted JS and
service-worker exact bytes verified. No Mac agent source change/restart. Final
receipts and documentation clarification retained for the next source commit.


## T215 — bounded metadata recovery (verified live)

Audited the eight acknowledged startup uploads from 10:41 EDT. Two Agilent
originals have empty cloud metadata but retained eligible collector records and
matching local original hashes; six ABBV originals have empty metadata and no
matching collector records. Prior ABBV metadata cannot be inferred. An earlier
ABBV batch logged an ambiguous response, so eight acknowledgements are not proof
of the complete affected set. No research rerun or unknown metadata repair.
Added explicit restoreEmptyMetadata to the authenticated collector import route.
Recovery requires an existing exact-byte original and validated collection payload;
only an entirely empty metadata record can be filled. Nonempty metadata and usage
restrictions remain untouched. Exact metadata replay succeeds without mutation;
missing/different originals fail. Local source policy and original checks still
apply before any recovery submission. Automatic import behavior is unchanged.
Focused tests cover restoration, idempotency, restrictions, other metadata and
missing/changed bytes. Both Agilent records were recovered through the authenticated endpoint after
local policy checks; server exact-byte receipts and independent metadata reads
verified their provenance. Private audit: AlphaSense/startup-upload-audit-20261012.json
under Charlie Application Support. ABBV prior metadata remains unknown.
1155 backend and 146 frontend tests, Python compilation, model policy and build
passed. Backend b2782091b854150f7be7c9fe76be4465d14bdc4e verified; Cloudflare
841b6082-f63d-4dda-84f1-f5400dbdf77f and hosted asset bytes verified. No agent
source change/restart in this increment. Post-deployment receipts are kept here
for the next source commit to avoid an extra docs-only backend restart.
All eight priorities remain incomplete. Next return to the one-pager quality and
origin-specific refresh work after verifying the bounded recovery.

## T214 — fail closed on unavailable startup inventory (verified live)

A Mac restart during the T213 backend rollout exposed an existing recovery bug:
non-200 document inventories were treated as empty, triggering duplicate original
uploads; non-200 note lookups other than actual absence also attempted imports.
Stopped that startup pass, preserved originals, and changed both import paths to
abort on unavailable/unexpected inventories. Only the exact known note-not-found
response permits a note scan. Document inventories require a complete list with
valid filenames. No original bytes are read on inventory failure. Existing files
are not renamed, removed or mass-reprocessed for validation. The affected startup
logged some duplicate uploads before it was stopped; no claim that all source
metadata was audited. Agent resumed with the fix once T213 backend was healthy.
Startup writes additionally use insert-only conflict handling, preserving bytes
and policy metadata if a document arrives after inventory. Counts come from the
server receipt. Four focused synthetic/disposable-DB tests exercise HTTP/auth errors,
timeout, malformed inventories, existing-file suppression and preservation.
1154 backend tests, 146 frontend tests, focused preservation tests, touched Python
compilation, model-policy baseline 75097e5 and required production build passed.
Backend 30fbe2ccde05e29879a8280f01597d427b844cdd verified healthy after rollout
502s. Cloudflare 2084d522-9b90-44f3-a6ce-6735f62dfe36 deployed; hosted JS and
service-worker bytes match. Agent 14:49:10 UTC, collection 14:48:50, no pending
deliveries/unavailable workflows or active jobs. Agent was explicitly restarted
after rollout; the normal collector still reports incomplete catalyst sources,
which are not treated as research completion.

## T213 — shared-report meeting questions (verified live)

Added an optional fifth assignment output with frozen meeting date/type. Existing
four-output defaults stay unchanged. Supported questions are copied verbatim from
the same completed report, with report provenance and no extra generation call.
The handoff locks and revalidates every frozen original's exact bytes and usage
policy before saving. Its persisted selection and deterministic receipt recover
an interrupted response without duplicate meetings or new research runs. Missing
supported questions leave the assignment in attention with other artifacts saved.
This is a question transfer, not the full generated meeting-preparation workflow.
No live approval or paid QA run occurred. Synthetic browser submission verified
required date, meeting type, five selected outputs and queued persistence.
Focused tests cover source restriction/byte changes and interrupted handoff recovery.
1150 backend and 146 frontend tests passed, along with compile, model-policy and
production build checks. Backend cd25e96eb769eb3ddb35de1e47228f43a202d789 verified
healthy after rollout 502s; Cloudflare a9384702-6bb2-4a05-8326-553c9f051f6c and
hosted JS/service-worker bytes verified. Mac reload exposed the T214 startup bug
below; reload completed with its fix. Browser proof: /tmp/charlie-t213-meeting.png.
All eight priorities remain open against the acceptance plan; continue real-source
one-pager quality and origin-specific latest-source refresh after this increment.

## T212 — investor edition decisions and explicit exports (verified live)

Backend 4a54455a47493504354a84d7806662ed258de721 verified healthy after transient rollout 502s.
Cloudflare faf1c078-57b6-4427-b748-8f57202d78c5 deployed; hosted JS and service-worker
bytes match the tested build. Mac heartbeat and collection snapshot were fresh,
no pending deliveries or active audio jobs. No agent source change/restart.

Implemented the full saved-edition review/decision/export path. Only a verified
password-investor session supplies the server principal; machine API keys, open
mode and client identity fields cannot approve editions. Review shows complete
before/after wording and corrections removed from the prior accepted selection,
requires explicit acknowledgement, and retains retry identity. Transactional
accept/reject uses the existing exact evidence and concurrency gates.
Accepted contexts revalidate the saved decision, immutable selection, all frozen
original bytes/policies and financial inputs. Both layouts distinguish human
editorial review from original model support; the shared evidence/thesis gate is
unchanged. Only an explicit accepted-version URL exports printable HTML. Pending,
rejected, changed and restricted evidence fails closed. Current/prior editions
remain separate; no original report, default artifact or thesis is overwritten.
Synthetic disposable-DB UI acceptance advanced the pointer and retained the prior
version; the browser downloaded its brief. Native Chrome printed both sparse
accepted layouts as one A4 page, visually inspected without clipping; Calibri
fonts retained. Desktop and 390px history layouts checked. Evidence remains in
/tmp/charlie-t207-preview/accepted-*-T212.*, with the downloaded synthetic brief
in Downloads and /tmp/charlie-t212-review.png. These are synthetic fixtures,
not investor quality acceptance or a live approval. No paid calls were made.
1145 backend tests and 146 frontend tests passed; focused suites, touched Python
compilation, model policy against 75097e5 and production frontend build passed.
Next continue the actual real-source one-pager quality gaps and cross-workspace
latest-source refresh; the eight acceptance criteria remain open.

## T211 — edition lineage reads (verified live; decision writes internal)

Commit 2c035aa pushed to main. Cloudflare a9b25dd3-bcce-4dfc-976f-b254a1cccd61
deployed; hosted /dist/app.js and service-worker bytes match. Render returned transient HTTP 502 during rollout, then verified healthy at
revision 2c035aace572eed027fb1291502f22319dddf451.
Mac last seen 14:09:03 UTC, collection 14:08:25, pending delivery zero and
unavailable empty. No active audio items observed; no agent change/restart.

Edition listing and preparation now read the separate decision history under the
assignment lock, carry the current accepted parent, and fail closed on missing or
inconsistent lineage/content. Recorded decisions are shown separately from immutable
pending content without exposing the investor authentication principal. Decided
editions cannot open pending previews; a new pending successor uses the current
parent. Replayed submissions report their effective decision state. No decision
write route or investor acceptance control is exposed, and accepted export remains
unavailable. Original research and default artifacts remain unchanged.
1139 backend and 145 frontend tests passed, plus focused tests, Python compilation,
model policy against 75097e5 and the required frontend build.
Three additional disposable PostgreSQL cases cover list/replay states, successor
preparation/preview and damaged lineage; frontend coverage checks decided preview
suppression. Synthetic real-blueprint UI inspection verified pending, rejected and
current accepted cards and the successor preview on desktop; the 390px viewport
had no horizontal overflow. This is synthetic evidence, not investor acceptance.
Next: accepted evidence/render/export and authenticated investor decision UI; keep
the write helper internal until those paths are coherent. All eight priorities
remain incomplete. No live decision, paid call or original-source change occurred.

## T210 — internal decision persistence (verified live; internal only)

Added an internal transaction helper for explicit investor decisions, without a
public route, UI control or automatic caller. It serializes each assignment's
lineage, reloads/locks the edition, report, corrections and all originals, invokes
the T209 validator, and stores a separate immutable decision with trusted caller
investor identity and database time. Accept advances only the separate edition
head; reject leaves it unchanged. Original report, assignment outputs, pending
edition and correction records remain untouched. Exact retries return the retained
decision even after later evidence changes or successor acceptance; changed
payload/actor or a second decision on the same edition conflicts.
Eight disposable PostgreSQL tests cover simultaneous replay, competing accepts,
rejection isolation, identity/scope, stale evidence, late transaction rollback,
successor rollback/advance and source policy locks through validation. No production
decision or schema was created. This helper is not an authentication boundary: the
future route must obtain investor identity from trusted server authentication.
Next integrate authenticated decision/list/preparation handling, current-parent
selection and decided-state previews, then accepted evidence/render/export and
investor review UI. Existing pending APIs are deliberately not wired to this store;
never expose its write operation before those read/lineage paths are coherent.
1136 backend and 144 frontend tests passed, plus Python compilation, model policy
against 75097e5 and the required frontend build. No product UI changed.
Backend f6345fe16464248d6b513f12cef8d39fbd3d9e49 verified healthy at
13:36:36 UTC after transient rollout 502s. Cloudflare
db271dd0-e923-4fa6-84fb-7a5ce13e7c52 deployed; hosted JS and service-worker
bytes match the tested build. Mac last seen 13:36:22, collection 13:35:55,
pending delivery zero and unavailable empty. No agent change or restart.
No live approval, paid call, research mutation or source changes occurred.

## T209 — decision identity contract (verified live; internal only)

Added an internal pure validator for future explicit accept/reject decisions.
It binds the exact edition, ordered corrections, report, financial snapshot and
expected accepted parent, rebuilds the pending record from server-loaded evidence,
and verifies every frozen original including unchanged-claim sources. Both actions
fail on stale/restricted/missing evidence. The returned intent has no accepted
status, human-review provenance or renderer claims; original records remain pending.
Six synthetic tests cover identity/flag rejection, changed parent, stale/tampered
records, complete-pack byte/policy checks and action-bound replay digests.
This is not connected to an endpoint or UI and cannot record investor decisions.
Next: authorized transactional decision persistence, idempotency and concurrent
parent locking, then accepted-context rendering and explicit version exports.
The persistence caller must check prior decision replay/conflict before fresh
validation, lock/reload the accepted lineage and all evidence, and commit its
separate decision plus accepted pointer atomically. A rejected edition never
advances the pointer. Selection semantics are a complete selection against the
original saved report, never an implicit merge of parent corrections. A future
review UI must make removed prior corrections explicit before acceptance.
1128 backend and 144 frontend tests passed, along with Python compilation,
model policy against 75097e5 and the required frontend build. No product UI changed.
Backend 8f84de04c1c1bd042a1ce9df398863fd70c7e4b9 verified healthy at
13:05:37 UTC after transient rollout 502s. Cloudflare
b1b72f47-e302-4150-b9c9-ee0984a11e81 deployed; hosted JS and service-worker
bytes match the tested build. Mac last seen 13:05:23, collection 13:05:29,
pending delivery zero, unavailable empty. No agent change or restart.
No live edition approval, research mutation or model call was performed.

## T208 print verification checkpoint — October 12, 12:35 UTC

Native Chrome Save as PDF was exercised through supported computer-use controls
for the synthetic pending investment map and brief. Both HTML files were compared
with fresh current-code renders and matched exactly. Both actual PDFs are one A4
page, embed only Calibri variants, retain the complete proposed claim, show three
not-accepted labels and two edition/report notices, and contain only black text.
Poppler page renders were visually inspected: no overlapping or clipped text in
these sparse fixtures; extracted character boxes remain within the page. Default
margins, headers/footers off, background graphics off. The temporary Chrome tab
was closed and existing tabs preserved.
Evidence is retained outside the repository and watched original folders at
`/Users/tonydlee/Charlie-private/onepager-review-20261012/pending-print-T208/`:
`pending-map-T208.pdf` SHA-256
`224cb9642be6580256831a8edb4adb61d6c96dc3117310ce796cea1b798304f7`;
`pending-brief-T208.pdf` SHA-256
`3774d03ca7c922bbadae40da6c57fcca66d93e770599d370629f0fdc549b42b7`.
This closes only sparse synthetic pending-print inspection. It does not verify
dense multi-correction pagination, real-source investor quality acceptance,
a production PDF export, accepted edition decisions/lineage or accepted exports.
Next implementation remains transactional investor decisions with exact parent
and evidence checks, followed by explicit accepted rendering/export; automation
must never approve a live edition. No code or live research changed in this
checkpoint, so tests/build/release markers were not repeated. T208 remains the
latest product release; its deployment receipts are recorded below.

## T208 — revalidated pending preview access (verified live)

Saved editions now expose Preview pending investment map and Preview pending
brief. The private/no-store GET route names both assignment and edition and rejects
unknown layouts/approval flags. It locks the assignment, edition, report, corrections
and every frozen original through revalidation and rendering. All pack originals,
including unchanged claim sources, must retain exact bytes and eligible usage.
Missing/changed/restricted evidence or stale financial/report baselines returns an
error without HTML. No schema writes, provider calls, acceptance or research changes.
The UI checks returned edition/report/company identity, uses an empty-sandbox iframe,
clears prior previews before opening/reloading and retains explicit pending labels.
Four disposable PostgreSQL tests cover both layouts, scoped/private read-only access,
no GET schema creation, unchanged-source restrictions, stale/tampered evidence and
concurrent updates blocked until rendering releases locks. One frontend identity
test rejects unrelated or accepted preview responses. 1122 backend and 144 frontend
tests, Python compilation, policy baseline 75097e5 and the production build passed.
Source whitespace checks pass; the generated bundle retains pre-existing Markdown
hard-break spaces in an unrelated template literal. Synthetic desktop and
390px mobile UI opened/switched both layouts against the real blueprint backed by
an isolated disposable database; reload clears the previous preview. Outer mobile
page width remained 390px. Evidence: /tmp/charlie-t208-ui/preview-desktop.png.
Backend f78b1c108fca575d9cad05b4e0c4d2433c92242b verified healthy after
transient rollout 502s. Cloudflare 2c893413-f80e-48ae-94df-dcbfbf9d10b9
deployed; hosted JS/service-worker bytes match the tested build. Authenticated
missing-edition preview returns 404/private no-store without creating data. Mac
last seen 12:07:44 UTC, collection 12:06:36, pending delivery zero, unavailable
empty. No agent change/restart.
The test server and temporary browser tab were closed. No live proposal was created
or approved. Actual PDF acceptance, investor decisions/lineage, accepted exports,
new rows and multi-source correction packages remain unfinished. This is preview
access, not completion of professional one-pager or one-click refresh acceptance.

## T207 — explicit pending renderer context (verified live)

Both brief and illustrated renderers now accept a typed pending edition only via
an explicit internal argument. Ordinary render calls retain identical HTML in
synthetic baseline comparisons. The shared valid_citations gate stays unchanged.
Each proposed claim, including direct titles/timing, carries pending provenance;
print-visible notices retain edition/report identity and deny acceptance. Readiness
separates pending paths from model-supported paths and does not borrow scenario
inputs across cases. Original report, context contents, assignment inputs and the
illustrated financial snapshot are checked before rendering. Long illustrated
claims remain omitted whole and diagnosed, while brief claims retain full wording.
Five additional synthetic tests cover both renderers, the brief's illustrated
forwarding path, stale/tampered context, financial drift, direct headlines, escaping,
readiness and whole-claim omission. Synthetic desktop and 390px mobile HTML were
visually inspected: pending labels/readiness are present, with no horizontal
page overflow. No actual PDF or investor quality acceptance is claimed.
1118 backend and 143 frontend tests, Python compilation, model policy against
75097e5 and the production build passed. Backend revision
b7a9b08f5092b8ad765a4b65d81aaeda93ac47d5 verified healthy after transient
rollout 502s. Cloudflare 6a1291d3-5ca3-4f0d-ac76-7fe8be4d2e89 deployed;
hosted JS/service-worker bytes match the tested build. Mac last seen 11:37:57
UTC, collection 11:38:12, pending delivery zero and unavailable empty. No
agent change/restart, live proposal mutation, paid call or investor approval.
No production route consumes this context yet; the next step is a private,
explicit edition preview route that locks/reloads server evidence in one transaction,
plus review UI navigation. Accepted decisions/lineage and revised exports remain
unimplemented. Original/default outputs and thesis handoffs are unchanged. Do not
broaden shared evidence rules or accept live proposals to validate this feature.

## T206 — isolated pending-preview evidence adapter (verified live)

Added onepager_edition_evidence.py as an internal, currently unused adapter.
It revalidates a server-loaded pending edition and its current original evidence,
then creates a deep-copied report and a separate explicit claim map. Corrections
carry pending_editorial provenance, edition/correction IDs and original source
metadata; they never acquire review=supported or passageMatched on the claim.
Original citations remain untouched and the shared valid_citations gate rejects
changed wording. Canonical array/escaped-key paths preserve same-case identity.
Four synthetic tests cover isolation, original retention, shared-gate exclusion,
source/report drift, tampered/accepted records and exact pointer replacement.
1113 backend and 143 frontend tests, compilation, model-policy baseline 75097e5
and the production build passed. Backend revision
37ba7197a700dbacff79048c5ae8049b69a3a4b3 verified healthy after transient
rollout 502s. Cloudflare f1cdaec9-73f7-43c2-b80b-401d3a3b35ab deployed;
hosted JS/service-worker bytes match the tested build. Mac last seen 11:04:13
UTC, collection 11:04:25, pending delivery zero, unavailable empty. No agent
change/restart, paid call or live research mutation. No new UI/print claim.
No renderer or endpoint consumes this adapter yet. Pending-preview layout, evidence
readiness, footer labels and both render entry points still require integration;
there is no new export, investor decision or source refresh in this increment.
The future server caller must lock/reload inputs in the transaction and pass the
typed context explicitly. Do not enable proposals via a client flag or broaden
shared evidence rules. T205 release receipts are also retained in this checkpoint.

## T205 — pending edition review screen (verified live)

The saved assignment infographic now includes “One-pager editions · pending review.”
Users can group 1–20 existing corrections, inspect original/proposed full wording,
claim type, reason, passage and verified original links, save an immutable pending
edition, and reload its retained comparisons. Report/assignment identity and stale
or competing paths are checked; an unchanged retry retains its submission UUID.
The screen explicitly states that acceptance and revised exports are unavailable.
No pending edition changes original exports, research or thesis state. It shows
up to 50 recent corrections and 20 editions; older navigation remains future work.
Three frontend tests cover ordered identity, bounds, stale/conflicting selections
and labels. Synthetic UI save/reload, desktop comparison and 390px mobile wrapping
were inspected using the actual component and workspace styles (no overflow).
1109 backend and 143 frontend tests, model policy baseline 75097e5 and the
production build passed. Backend e7ad825248b149c60e163d4b6b80834d5b941b8e
verified healthy; Cloudflare 93c06dde-52e9-44b5-b2e1-022828a04f8f deployed.
Hosted JS and service worker match tested bytes. Mac last seen 10:34:52 UTC,
collection 10:35:03, pending delivery zero and unavailable reads empty. No agent
change/restart. Generated bundle diff flags pre-existing Markdown hard-break
spaces in an unrelated template literal; source whitespace checks pass and the
literal was preserved. Synthetic desktop evidence: /tmp/charlie-edition-ui/desktop.png.
The harness used synthetic in-memory API responses with the pure edition validator;
T204's disposable database tests cover persistence. No production POST or paid call.
Next: explicit accepted/pending evidence adapters, transaction-safe investor decisions
and version-specific exports. Investor approval and substantive benchmark acceptance
remain open; grouping corrections is not a repaired professional one-pager.

## T204 — durable pending edition selections (verified live)

Added private/no-store GET/POST at /api/research/assignments/<id>/onepager-editions.
GET returns a baseline and up to 20 immutable pending records, marks changed
report/assignment/financial baselines stale, and never creates schema or work.
It explicitly does not reverify current original bytes or usage restrictions.
POST locks the saved assignment, report, selected corrections and eligible original
rows and uses the T203 contract with the full stored financial snapshot. Same-key
concurrent submissions persist one record; identical replay returns its identity,
changed payload conflicts, and failed validation rolls back. Stopped assignments
cannot receive new editions. Original reports, citations, corrections, assignment
outputs and theses remain unchanged. There is no acceptance endpoint, rendering,
preview or UI control yet; pending selections cannot become default exports.
1109 backend and 140 frontend tests, compilation, policy baseline 75097e5 and
the production build passed. Backend revision
55f45a923f69c25d29202cc99865e4c9a3e59002 verified healthy; Cloudflare
b79c7fde-72c6-4062-8606-e3a54462ceb5 deployed. Hosted JS and service worker
match tested bytes. Authenticated ABT/UNH preparation returned pending_only,
zero saved editions and private/no-store caching; no production POST was made.
Transient rollout 502s cleared, including a retried read-only UNH check. Mac last
seen 10:03:39 UTC, collection 10:03:20, pending delivery zero, unavailable empty.
No agent change or restart. No new UI/print acceptance is claimed.
Five disposable-PostgreSQL tests cover read-only preparation, concurrent replay,
restart, stale snapshots, restrictions, rollback, forged status and retained originals.
Next: explicit edition review navigation, renderer evidence adapters and transactional
investor decisions with separate provenance. Never accept live research for QA.

## T203 — pending-edition validation foundation (verified live)

Added a pure, inactive edition contract in onepager_edition_contract.py. It binds
an explicit ordered selection of 1–20 persisted corrections to assignment/report,
full saved financial snapshot plus vintage, frozen assignment input and parent.
It revalidates current original bytes, restrictions, passage matching and the
entire saved proposal/payload identity; duplicate paths and unrelated/stale records
fail closed. Only pending records are returned. This module has no route, database
write, renderer integration, acceptance action or provider call. Existing exports
and pending corrections are unchanged. The full saved financial snapshot must be
loaded by the future caller; assignment visualFundamentals metadata alone is not
that snapshot. Future persistence must lock and recheck inputs in its transaction.
Eight synthetic tests cover immutable originals, stale identities/financials/parent,
forged status/provenance, source changes, bounded/conflicting selections and order.
1104 backend and 140 frontend tests, Python compilation, model-policy baseline
75097e5 and the production build passed. Backend revision
69fc6fdf8125e8d8e967f31547bf9d492a657f62 is healthy after transient rollout
502s. Cloudflare ddd473b0-cc28-4cac-a91d-0bd5720bc017 deployed; hosted JS
and service worker match tested bytes. Mac last seen 09:34:12 UTC, collection
09:34:37, pending delivery zero, unavailable reads empty. No agent change or
restart, live research mutation, paid call or acceptance. No UI changed beyond
the release marker, and no new visual acceptance is claimed.
Edition persistence, investor decision UI, explicit renderer adapters, export and
real-source acceptance remain unimplemented; this is internal foundation only.

## Accepted-edition adapter checkpoint — October 12, 09:00 UTC

Traced the original-evidence gate across the brief/illustrated renderers,
readiness and assignment derivatives. Do not extend the shared valid_citations
function to accept human edits: that could promote them into unrelated outputs.
Recorded a dedicated, explicitly selected accepted-edition adapter contract in
docs/onepager-editorial-handoff.md, including stale/source/policy checks and
same-path concurrency conflicts. Existing pending corrections remain immutable;
acceptance and derived rendering are still unimplemented. This documentation
checkpoint also commits T202's verified production receipts. No live research,
correction, source or approval was written and no runtime behavior changed.

## T202 — pending source-linked corrections (verified live)

Completed stock reports can capture a proposed correction to an existing scalar
claim, with unchanged original wording, claim type, reason, frozen source passage
and locator. Server checks current report fingerprint, original bytes/hash,
source restrictions and exact normalized passage matching before insertion.
Schema and record are transactional; a submission UUID plus payload digest makes
same-key retries idempotent and changed payloads conflict. GET is read-only and
returns at most 50 recent pending records, labeling stale baselines. Original
report/citation state, thesis and one-pager exports are never updated. There is
no acceptance or apply endpoint/control. New rows, multi-source changes, reviewed
rendering, acceptance and private authoring helper remain future work. This is
a separate review record, not a corrected brief or completed phase.
Seven new tests include disposable-Postgres concurrent submission/restart,
rollback, source restrictions/hash changes, stale fingerprints, forged review
fields and original-state preservation. 1096 backend and 140 frontend tests,
compilation, model policy baseline 75097e5 and production build passed. Synthetic
UI save/reload and 390px wrapping inspected with the real component and workspace
styles; production proposals were not created for QA. Backend revision
c1f8beee8ced266a520134400fd21cb5bf46fa29 verified healthy after rollout 502s.
Cloudflare c507a651-2504-48ea-9147-d712427f729b deployed; hosted JS and SW
match tested bytes. Read-only ABT/UNH correction preparation returned 268/263
fields, 8/6 sources and zero pending records with private/no-store caching.
Mac heartbeat 08:40:35 UTC, collection 08:39:00, pending delivery zero and
unavailable reads empty. No agent changes or restart. Acceptance and application
remain unimplemented; existing exports and research are unchanged.

## Editorial handoff implementation contract — October 12, 08:00 UTC

Inspected report/source download, assignment visual rendering, current/original
view, stock-analysis UI and transactional meeting handoff. Documented the next
bounded end-to-end implementation in docs/onepager-editorial-handoff.md: immutable
proposal identity, source/hash checks, distinct human review, idempotent pending
submission, conflict-safe investor acceptance and original/preview/export
separation. The human-evidence renderer adapter remains a design requirement;
do not forge supported citations or change original research to preview edits.
No API, schema, helper, acceptance control or new runtime behavior was added.
This documentation checkpoint also records T201's already verified deployment.

## T201 — scenario evidence repair checklist (verified live)

The one-pager's collapsed Evidence readiness disclosure now lists the saved
scenario row and exact paths for eight operating, valuation and failure-condition
fields. Missing/placeholder, unmatched/stale and supported inputs are distinct.
Readiness is independent of label eligibility and page selection; no research is
changed. Existing conservative arithmetic checks run only on supported fields
from the same case. The first 20 saved numeric rows are inspected with an explicit
omitted-row count. Rejected claim bodies are not exposed. Long paths wrap and the
entire disclosure remains outside the print page. This is a repair checklist,
not new evidence, accepted valuation, or completion of the professional one-pager
phase. Source-checked editorial handoff and investor acceptance remain open.
Four additional tests cover exact field state, stale evidence, same-case arithmetic,
array/object input, bounds and no mutation. 1089 backend and 140 frontend tests
pass, along with compilation, policy baseline 75097e5 and production build.
Desktop Chrome disclosure inspected. ABT/UNH print bodies are byte-identical
after normalizing only the renderer version; no new PDF or mobile inspection.
Backend 0f3c6601c84f1f9964de52cf2de47751e2055dda verified healthy after
rollout 502s. Cloudflare 4d70eca0-ab65-4064-800b-0a342899add0 deployed.
Hosted JS/SW and both ABT/UNH v21 HTML match local bytes. No agent change
or restart, paid model run, research edit, approval or original mutation.
Activity initially timed out during rollout; read-only retry succeeded. Mac last
seen 07:37:25 UTC, collection 07:38:01, pending delivery zero, unavailable empty.

## T200 — distinguish case labels from financial claims (verified live)

The saved ABT review identified scenario names as hypotheses with no factual
claim to verify. Canonical Bear/Base/Bull names now act as structural labels
only when the same row has evidence-checked earnings/cash flow, multiple and
implied value. A label cannot promote unsupported financial inputs, combine
cases, bypass space limits or imply arithmetic verification. Arbitrary names
and duplicate canonical labels are not rescued. Existing supported-name rows
retain their behavior. No citation, review status or original report is changed.
Four added tests cover array/object rows, unknown/duplicate labels, incomplete
core fields, same-row identity, limits and no mutation. Synthetic desktop layout
inspected; fixed label/explanation separation. Existing ABT/UNH still lack
complete core inputs and correctly retain their scenario gap. This fixes a
rendering eligibility issue, not their substantive scenario deficiencies.
1085 backend and 140 frontend tests passed; Python compilation, model-policy
baseline 75097e5 and production frontend build passed. Backend
ebcbe70a9a72913fd105c3d7f8d4a1831c8ef5f9 verified healthy after rollout 502s;
Cloudflare a263573e-eb5f-47a3-bc90-3a285e7597e4 live. Hosted JS/SW and
ABT/UNH v20 renders match local bytes. Mac heartbeat 07:04:22 UTC, collection
07:04:35, pending delivery zero and unavailable reads empty. No agent change,
paid model run, source refresh, thesis approval or original mutation.

## T199 — core editorial readiness explanations (verified live)

Added read-only diagnosis for investment thesis, paired market debate and
investment view. Missing saved fields, unmatched/stale evidence, incomplete
same-row debate pairs, pairs outside the renderer's bounded rows and supported
text omitted for space have distinct repair explanations and exact claim paths.
The collapsed Evidence readiness section does not reproduce rejected claims,
change source matching, edit research or certify accuracy/materiality. Coverage
and debate gap messages now point to the diagnosis instead of implying that all
missing debates are length failures. Other section completeness, scenario
composition and source-checked editorial replacement remain outstanding.
Seven new synthetic tests cover missing/stale evidence, no cross-pairing, bounds,
placeholders, no claim-body disclosure, no input mutation and renderer integration.
Saved ABT diagnoses unmatched thesis/view and incomplete debate pairs; UNH's three
core sections render. Desktop Chrome disclosure inspected; ABT print preview
remains one A4 page with the disclosure excluded. No mobile viewport inspection
in this increment; existing wrapping and responsive styles are unchanged.
1081 backend and 140 frontend tests, touched Python compilation, model policy
against 75097e5 and production build passed. Backend revision
6847b7ce11477706e1466926e095cf4b72fa01cb healthy after transient rollout
502; Cloudflare 2ef3deb6-0628-41e5-bb29-68d6f5d1e3ed deployed. Hosted
JS/SW and live ABT/UNH v19 HTML match local bytes. Mac heartbeat 06:33:10 UTC,
collection snapshot 06:33:09, pending delivery zero, unavailable reads empty.

## Reference benchmark and evidence diagnosis — October 12, 05:56 UTC wake

Compared the user's DE reference image/calibration with saved ABT/UNH v18
structure and actual v16 Calibri PDF images. Recorded an agent-assessed acceptance
matrix in docs/onepager-acceptance-audit.md; no investor scoring or source accuracy
certification. Calibration has no source register and must not supply financial
facts. ABT has zero qualifying ownership-thesis fields and no complete same-row
debate pair, so these gaps are not print-budget failures. Both companies lack
complete supported scenario rows; do not splice isolated fields across cases or
substitute the separate pending thesis for the frozen report. Next bounded work:
structured readiness reasons (missing/unmatched, incomplete pair, over budget),
then a versioned source-checked editorial handoff. No paid calls, research writes,
approvals, runtime changes or deployments in this documentation-only increment.
All eight-phase acceptance remains open as previously recorded.

## T198 — Abbott historical earnings reconciliation context (verified live)

Verified Abbott's Jan 22, 2025 FY2024 release, annual reconciliation and notes 1–2.
Added a dated public historical supplement beside the GAAP charts and in the
source register. FY2024 diluted EPS $7.64 minus $2.97 net specified benefits equals
issuer-adjusted $4.67. Net earnings $13.402bn minus $5.202bn equals $8.200bn;
pretax/tax adjustments +$2.633bn/+$7.835bn reconcile the net adjustment. The
$7.497bn non-cash tax valuation-allowance benefit is distinguished from all net
specified items. This is issuer-defined non-GAAP, not analyst-normalized earnings.
Exact issuer/CIK, period, units, GAAP EPS/net-income and snapshot vintage gates
prevent attaching the note to mismatched/restated or pre-publication observations.
GAAP data and original research are unchanged. The public supplement is explicitly
separate from the frozen source pack, with publication/verification dates and a
SHA-256 receipt. Original public HTML retained privately, not in watched folders.
Source: https://abbott.mediaroom.com/2025-01-22-Abbott-Reports-Fourth-Quarter-and-Full-Year-2024-Results-Issues-2025-Financial-Outlook
Hash: 1b9f0f60323ba6095222a988a2cb1a99d56e433e96995766f2b495459378923a
Saved ABT v18 still prints on one A4 page in native Chrome/Calibri. UNH does not
receive Abbott context. Four tests cover arithmetic, issuer/vintage/period/units,
changed observations, duplicate rows and no mutation. Remaining years, historical
valuation, ABT thesis/monitor evidence gaps and eight-phase acceptance stay open.
1074 backend and 140 frontend tests, touched Python compilation, model policy
against 75097e5 and production build passed. Backend revision
42144caa496f4f78ca1b709a78e760f2f63563fa healthy after transient rollout
502s; Cloudflare 288770d8-1480-4458-9c68-8bcf6eb31ff2 live. Hosted JS/SW
and ABT/UNH v18 match local bytes; ABT has context and UNH does not. Mac
heartbeat 05:33:19 UTC; pending collection delivery zero and no unavailable reads.

## T197 — explicit saved-scenario arithmetic (verified live)

Added a conservative read-only P/E and price-return check to supported scenario
rows. Same fiscal year, GAAP/adjusted diluted-EPS basis, currency, positive inputs,
real reference date and explicit multiple rationale are required. Decimal arithmetic
compares saved output precision; missing/narrative/range/EV/FCF/total-return inputs
remain unverified. Mismatched results require review and are never overwritten.
Passing arithmetic does not certify assumptions, source accuracy or price targets.
See docs/scenario-arithmetic.md for the deliberately strict supported grammar.
No research schema/prompt, model, cap, source pack or active job changed. Existing
ABT/UNH have no supported scenario rows, so this does not fill their valuation gaps.
Synthetic valid/mismatch/missing rows inspected in native Chrome; saved ABT/UNH
privately re-rendered. Seven new tests cover arithmetic, metadata, precision,
invalid/oversized input, no mutation and supported-only renderer integration.
1070 safe backend tests, 140 frontend tests, touched Python compilation, model
policy against 75097e5 and production build passed. Predeploy bounded Activity
showed no running/processing items or unavailable reads; historical buckets are
truncated. Backend b58ed05e3b3d94c42625fb589dbea14fe1b78610 healthy after
transient rollout 502. Cloudflare 934e4110-f066-434a-8034-d5ebd33aa541 live.
Hosted JS/SW and ABT/UNH v17 renders verified as exact local bytes. Mac heartbeat
05:03:48 UTC; pending delivery zero and no unavailable reads. Later typed authoring
and broader valuation/reconciliation remain outstanding.

## T196 — Calibri export verification (verified live)

Installed existing Office Calibri regular/bold/italic/bold-italic copies in this
Mac user's Library/Fonts without replacing originals or publishing font binaries.
Chrome picks them up without a restart. Calibri metrics exposed a final-reference
spill in UNH v15; v16 tightens section/header/footer spacing only. Research text,
type sizes and source references remain intact. Native Chrome A4 PDF exports of
saved ABT and UNH v16 each contain one page. Poppler confirms every embedded font
is Calibri; rendered page images inspected with conclusion and references intact.
Private QA files: Charlie-private/onepager-review-20261012/*-v16-Calibri.pdf.
This resolves font availability on this Mac only: other devices still require
Calibri or a licensed export solution. No proprietary fonts shipped in repository
or hosted assets. ABT evidence gaps, valuation/reconciliation work, real-source
benchmarks and all eight-phase acceptance remain open. No paid research or
investor approvals performed. Browser test tab closed; existing tabs preserved.
Validation: 1063 backend and 140 frontend tests, Python compilation, model policy
against 75097e5 and production build passed. Backend revision
6e44f6668678b74a58c06562c546676f21b3e7c4 healthy after transient rollout
502; Cloudflare c0dc0235-5027-45b1-bf84-1d0052aad0fc live. Hosted JS/SW
and live ABT/UNH v16 renders match verified local bytes. Mac heartbeat
04:32:30 UTC; no pending collection delivery or unavailable reads.

## T195 — print pagination correction (verified live)

Native Chrome Save as PDF exposed a two-page UNH v14 map with the conclusion
and references spilling. V15 places an absent-scenario notice beside valuation,
retaining real scenario tables at full width, and tightens print whitespace,
peer-table padding and chart height. Existing research text and source references
are preserved; body text sizes are unchanged. Actual private Chrome PDF exports
of saved ABT and UNH v15 are one A4 page each, with browser headers/footers off.
Poppler page images inspected: conclusion and references present, no clipping.
This does not prove all report lengths fit. Both PDFs currently embed Helvetica
fallback despite the Calibri CSS: Calibri is bundled inside installed Office but
is not available to Chrome. Font portability remains an acceptance gap; do not
redistribute proprietary font files in public assets. ABT research gaps remain
explicit; this is not the separate pending rebuilt thesis or professional acceptance.
Validation: 1063 safe backend tests, 140 frontend tests, touched Python compile,
model policy against 75097e5 and production build passed. Bounded predeploy
Activity returned no running/processing items and no unavailable reads; historical
buckets are truncated. No agent code or paid research changed.
Backend 8b86396b643dc1f7f401414ed9b6c7d323291271 verified healthy after
transient rollout 502; Cloudflare e0a5c6a9-040f-4b15-af93-d57fea951848 live.
Hosted JS/SW and live ABT/UNH v15 renders exactly match verified local files.
Mac heartbeat 04:06:21 UTC, collection 04:06:26, pending delivery zero and
no unavailable reads. Private PDFs remain QA artifacts, not accepted deliverables.
Next: Calibri-capable export, valuation inputs/arithmetic and historical/GAAP
reconciliation; continue the eight-phase plan without marking it complete.

## T194 — saved scenario assumptions in investment maps (verified live)

The renderer exposes up to three supported scenario rows with operating conditions,
growth, margins, earnings/cash flow, multiple, implied value, dated return reference
and failure conditions. Every field retains its citation, complete qualifications
and row identity; missing/unreviewed fields remain missing. No derived numbers,
rebasing to current prices, probabilities or arithmetic certification. Mechanical
sensitivity remains separate. Future research instructions require valuation year,
accounting basis, units, multiple rationale and dated return reference within the
existing schema; no pinned jobs, models or caps changed. Full-width desktop table
and stacked 390px phone rows inspected with synthetic data, no horizontal overflow.
Saved ABT/UNH re-rendered privately: neither has supported scenario rows, so both
show the explicit gap. No paid research or thesis change. 1063 backend and 140
frontend tests, touched Python compilation, model policy against 75097e5 and
production build passed. Backend e4faa84eedf05f2e9f26e33880eb9735a88a211f
verified healthy after transient rollout 502s; Cloudflare
d477d224-9a11-4073-8c8a-e03d4eedf514 deployed. Hosted JS/SW exact bytes
and both production ABT/UNH v14 renders verified against private artifacts. Mac
heartbeat 03:32:57 UTC; no unavailable reads or pending collection delivery.
Predeploy bounded Activity showed no running/processing items; historical
buckets are truncated and not an exhaustive inventory. This is a provenance
and display increment, not a calibrated valuation engine or professional acceptance.
Next: typed, dated valuation inputs with arithmetic validation, historical valuation,
GAAP/adjusted reconciliation and actual print/export benchmark. All eight phases
remain incomplete; legacy WELL outcome remains unverified.

## T193 — structured risk and monitoring evidence (verified live)

One-pagers now render supported risk rows with their own earnings impact, timing
and early warning, plus supported KPI rows with baseline, positive/negative
thresholds and investment relevance. Each field retains its own citation and
qualifiers. Missing fields remain explicit; unanchored fields cannot migrate to
another row. Whole overlong rows are omitted with disclosure. Historical
strengtheners/breakers no longer masquerade as forward signposts. Where no KPI
metric is supported, paired debate resolution evidence remains separately labeled
and does not claim quantified thresholds or timing. No new periods are inferred.
1060 backend and 140 frontend tests, touched Python compilation, model policy
against 75097e5 and production build passed. Synthetic structured rows inspected
at desktop and 390px, with no horizontal overflow. Saved ABT/UNH privately
re-rendered without model calls or research changes. ABT loses the misleading
historical monitoring fallback and remains incomplete; this does not repair its
missing thesis or certify either example. Print pagination still unverified.
Backend d47b477e02afc41507c9f7e8a1935a3803f31498 verified healthy after
transient rollout 502s. Cloudflare df7ae8c0-ae49-4e3e-aaf3-54c1a8c1110f
deployed; hosted JS/SW exact bytes verified. Production ABT and UNH v13
artifacts exactly match private re-renders. Mac heartbeat 03:04:14 UTC,
no unavailable Activity reads or pending collection delivery. Predeploy bounded
Activity contained no running/processing stages; truncated buckets remain
non-exhaustive. Next: explicit scenario valuation inputs,
historical valuation and financial reconciliation, then real-source benchmark
acceptance. Phase-1 legacy WELL outcome and later phases remain open.

## T192 — preserve research order in one-pager selection (verified live)

Extracted stable evidence ordering into onepager_editorial.py. Removed numeric
and citation-count scoring, managed-care keyword bonuses, inferred topic labels,
and topic-based suppression. Supported claims follow their saved category and
numeric row order; whole-claim page limits and missing-section notices remain.
Duplicate suppression compares repeated text within a selected section, so a
headline or debate cannot consume the only thesis statement. Distinct arguments
sharing sector terminology remain eligible. Debates stay paired with their own
resolution evidence; unsupported topic labels become neutral numbered debates.
Future generation instructions request financially material arguments first;
existing report order is not retroactively certified as materiality ranking.
No model, token cap, saved research or source pack changed, and no paid QA.
1056 backend and 140 frontend tests, touched-module compilation, policy against
75097e5 and frontend build passed. Saved ABT/UNH were re-rendered privately;
ABT remains incomplete. UNH desktop and 390px layouts inspected; no horizontal
overflow. Neither example is professionally accepted. Backend revision
5dfccd9c691e9f6b03c202e165225f545774b02f verified healthy after transient
rollout 502s. Cloudflare 7cf33567-2b5d-4006-bb12-7fd0ff582b7d deployed;
hosted JS/SW exact bytes verified. Both production ABT/UNH v12 artifacts match
the privately inspected HTML exactly. Mac heartbeat 02:33:19 UTC; no unavailable
Activity reads. Predeploy bounded Activity showed no non-queued active work;
truncated historical buckets were not treated as an exhaustive inventory.
Next: structured prospective signposts and scenario valuation inputs with
provenance; do not confuse this deterministic selection fix with expert judgment.

## Phase-1 process-interruption acceptance — October 12, 02:00 UTC

Added real subprocess death/concurrency tests around the production reservation,
recovery and worker-presence functions, using only a disposable PostgreSQL cluster
on a private temporary Unix socket. No Flask application startup, model adapter,
production DB access or paid call. Four checks cover: death before reservation
recovers exactly once with frozen inputs; hard death after reservation leaves the
attempt uncertain and its batch slot occupied while unrelated work can recover;
four independent claimants cannot reserve the same run twice; separate processes
share the batch concurrency limit. Reporter expiry is evaluated using a supplied
future clock, not a 90-second sleep, and cannot authorize takeover. This extends
the earlier thread-level tests to OS process interruption; it is still synthetic
provider evidence, not proof of live provider cancellation or bill reconciliation.
All 1054 backend tests passed, including these four subprocess checks; the new
test module compiles. No runtime behavior or frontend assets changed; this is a
test/documentation increment. Commit 65c74d31a2b49282d44df4eb9900a73231fb0fa4
pushed; automatic Render rollout verified healthy after transient 502s. Hosted
JS/SW remain exact T191 bytes; no Cloudflare redeploy was needed. Mac heartbeat
02:03:57 UTC; no unavailable Activity reads. Keep T191 as the product release.
The legacy WELL
provider outcome and user-driven end-to-end live acceptance remain unresolved.
Continue the one-pager editorial/valuation work recorded in the saved-output audit;
do not replace missing investment content with more success labels.

## T191 — incomplete one-pager detection (verified live)

Read-only review of the saved ABT and UNH investment maps exposed a material
ABT quality failure: missing company description, paired debate and investment
view, plus a short operating driver substituted for the investment thesis.
The renderer now selects thesis claims only from investment-thesis evidence;
it flags missing rendered core sections prominently, including supported claims
omitted by length constraints. This is a completeness check, not a semantic
quality score or certification. Both saved examples were re-rendered privately
without changing original artifacts, research, sources or accepted theses.
ABT correctly shows four missing sections; UNH has the core sections, but its
professional-quality acceptance is still open. The separate rebuilt ABT thesis
proposal is unaffected. Phone inspection found and fixed ticker wrapping.
1050 backend and 140 frontend tests passed; compilation, model policy against
75097e5 and production build passed. Saved ABT and UNH evidence re-rendered
without new model calls. ABT notice inspected at desktop and 390px; no horizontal
overflow, ticker remains unbroken. Predeploy bounded Activity snapshot has no
running/processing/analyzing items and no unavailable reads; truncated history
is not proof that all jobs were inventoried. Backend revision
7b9afd85cc4f293314768bf3e2265f9f014d8cae verified healthy after transient
rollout 502s. Cloudflare aaf301c3-1fb4-473e-a8f1-1d7a75be292d deployed;
hosted JS/SW exact bytes verified. Production ABT v11 HTML matches the privately
inspected artifact exactly. Mac heartbeat 01:37:26 UTC, no unavailable reads.
See docs/onepager-acceptance-audit.md for the next content/valuation work.
No paid research or approvals. Phase 1 operational acceptance remains open;
this bounded phase-2 audit does not mark the eight priorities complete.

## T190 — run-scoped worker reporting

New analyst attempts persist reporting metadata tied to their reserved execution
identity before model work; a daemon refreshes it every 30 seconds and records
worker exit after cleanup. Activity inspection reports recent, expired (90s), exited,
unknown or unavailable reporter evidence. It never claims provider completion,
cancellation or safe replay. Old runs remain unknown; identities must match saved
reservations. UTC timestamps are explicit independent of DB session timezone.
A blocked final heartbeat is allowed to expire instead of overwriting an exit;
cleanup failures preserve the saved job result. No lease takeover or batch-slot
release is introduced. Synthetic persistence/expiry/identity/failure checks added.
1048 backend and 140 frontend tests passed; compilation, model policy against
75097e5 and production build passed. Predeploy Activity reports no freshly
progressing non-queued jobs in its bounded snapshot. Backend revision
874d9338e6c4a908cbd8031a659ca6e4979c4605 verified healthy after transient
rollout 502s. Cloudflare 15afc2b4-3fd0-40a7-b916-9625e39b15f2 deployed;
hosted JS/SW exact bytes verified. Mac 01:02:50 UTC, no unavailable Activity reads.
Legacy WELL correctly returns unknown worker presence and attention; its history
was not backfilled. Reporter persistence/expiry is synthetically verified, not a
live paid research benchmark. No paid run or approval. Phase-1 live interruption
acceptance and legacy provider outcome remain open; next prioritize acceptance
evidence and professional one-pager benchmarks rather than more status copy.

## T189 — audited unresolved legacy disposition

Old legacy analyst runs can record an unresolved outcome from Activity's saved-run
inspection. The server locks and rechecks the row: no recent progress within one
day, saved output/completion, execution enrollment, reservation, graph callback or
batch enrollment may be present. Malformed dates/logs fail closed. The action
only sets attention and appends a fixed audit event; it preserves previous logs,
outputs and completion fields and never retries or declares cancellation/success.
Concurrent repeats are idempotent. Reserved batches cannot use this action or
release a slot. Unknown provider billing remains unknown. 1045 backend and 140
frontend tests passed; compilation, model policy against 75097e5 and production
build passed. Final backend 1740861e7431c2e8784fb609e38d63073712833b verified
healthy after automatic Render deployments; transient 502s cleared. Cloudflare
3f84a317-a1c0-409e-9034-e6ee91dcafb6; hosted JS/SW exact bytes verified.
Applied the supported action to legacy WELL through its exact saved-run UI:
status attention, 23 logs (22 prior plus audit event), no report/decision/completion,
provider outcome still unverified. Activity retains it in Needs you even when old;
regression covers that visibility. Mac heartbeat 00:34:13 UTC, no unavailable reads.
Desktop outcome inspected and saved at /tmp/charlie-t189-well-unresolved.png.
At 390px, DOM/body/scroll width all 390 and inspection action remains available;
mobile screenshot capture was unusually scaled, so full visual mobile acceptance
is not claimed. No paid call, approval, cancellation or replay. The legacy run is
honestly dispositioned, but provider billing/outcome reconciliation remains open.
Next: durable worker-liveness evidence for new analyst runs, then professional
one-pager acceptance; the eight-phase plan is not complete.

## Phase-1 evidence review — October 11, 23:57 UTC

Read the exact legacy WELL saved-run record through the authenticated inspection
API. It was created March 23 at 18:53:21 UTC using anthropic/claude-sonnet-4-6;
system logs record graph initialization and analysis entry. Its 22 entries end
at 18:57:12 UTC. No saved report, decision, completion, execution reservation or
provider response reference exists. This proves recorded execution entry and
missing saved output, not absence of provider charges or a safe replay. Neither
current backend health nor repeated empty collection claims resolve it.

Next bounded recovery work: add a supported, audited disposition for old legacy
runs whose provider outcome cannot be established. Preserve originals/logs and
unknown outcome, avoid claiming success/cancellation, never create a replacement
attempt or release a reserved batch slot. Distinguish this disposition from proof
of provider reconciliation. New executions also need durable worker-liveness
evidence so future interruptions can be distinguished from stale database labels.
Do not manufacture retrospective ownership for legacy rows. Phase 1 acceptance
remains open; do not keep adding response-display changes as a substitute for
these operational controls. One-pager code/reference inventory was inspected
read-only; no source benchmark or investor acceptance was performed this wake.

## T188 — provider response references for recovery

Activity's recovery evidence now exposes up to 20 distinct saved provider response
references from valid returned graph callbacks. Persisted entries are revalidated
against the response-ID allowlist and valid execution/call UUIDs before exposure;
malformed entries and starts/errors cannot introduce references. Truncation is
explicit. These are reconciliation aids, not billing receipts, whole-job success
or permission to replay. Legacy WELL has no callback evidence, so this does not
resolve its outcome. No provider calls, approvals or job-state mutations occur.
Focused synthetic tests cover deduplication, malformed metadata and bounded output.
1041 backend and 140 frontend tests passed; Python compilation, model policy
against 75097e5 and production build passed. Backend revision
bec3a69295a6ccdcf24abbdbe97ae6dd4374e2a7 verified healthy; Render automatic
deploy observed. Transient 502s during switchover cleared. Cloudflare version
e16ff17a-c903-4a86-9fa2-03f5b3e380af; hosted JS/SW exact bytes verified.
Mac heartbeat 23:31:22 UTC, no unavailable Activity reads. Live WELL evidence
returns empty references and unchanged unverified outcome. UI reference rendering
validated by production build; populated-reference behavior has synthetic evidence
only, not a live provider call. No paid QA.
Continue phase-1 reconciliation.

## T187 — separate proposal association (verified live)

Blocked thesis assignments can associate an existing pending proposal through
POST /api/research/assignments/<id>/link-thesis with draftId. This uses the worker
lock, checks company, current pending status, equal frozen thesis baseline and
at least one exact original hash in common. Repeated same links are idempotent;
a different replacement is rejected. The association preserves the original
failed status, artifacts, source records and error. It neither approves a thesis
nor claims automated quality passed. The assignment UI links to the exact rebuilt
proposal and discloses partial source overlap and possible supplemental evidence.
Synthetic tests cover stale/company/baseline/source rejection, replay, preserved
research, no new calls and pending approval. 1040 backend tests and 140 frontend
tests passed; Python compile, model policy against fcc2598 and build passed.
Backend 2b4074c568c003670b8bfbbd54a4c98ead09e0ba verified healthy. This push
triggered Render Auto-Deploy normally; the earlier missing trigger cause remains
unconfirmed. Cloudflare 9f0985b3-4238-4e9e-9c54-a8f2c7adaaa3 and hosted JS/SW
exact bytes verified. ABT proposal 39df605a-c074-4f8f-8f2d-03e6e05a2807 linked to
parent f9e363e4-597e-4394-b9d4-36d83def935f: 4 of 8 original hashes shared,
10 source-register entries, original attention status retained. Live UI exact link
verified at normal and 390px phone width; no horizontal text overflow observed.
Screenshot /tmp/charlie-t187-abt-linked.png. No approval or paid replay.
Legacy WELL abe12953-4353-44e8-b7e9-00f81920d5cd remains unverified: March 23
running record, no saved report/decision, no reservation or provider callback
receipt. Do not infer no charge or replay it. Continue supported interrupted-job
reconciliation and one-pager acceptance work; all eight phases remain unfinished.

## T186 — exhausted thesis recovery guidance (verified live)

Assignments inspect the saved report on read to identify an already-used quality
revision. The review screen then offers Import & review thesis rather than another
Resume action. Newly exhausted proposals record explicit manual-review guidance;
legacy Activity alerts point to available recovery options without promising a
paid retry. Originals, outputs and accepted theses remain untouched. Read-only
inspection dispatches no research. Regression covers both legacy saved errors and
new exhausted reports. 1038 backend tests, 140 frontend tests, plus 15 focused
Activity tests after the final alert-copy change passed; compile, model-policy gate
and frontend build passed. Source pushed as 557dc3e. Cloudflare deployed
88994d1f-0af9-485f-a388-79cdac8725b9; hosted JS/SW exact bytes verified.
Backend revision 557dc3edf79be4cbeb8a4e6ad18681bc9afcdf04 verified healthy
October 11 at 23:00 UTC. After user signed in via Chrome Incognito, Render
history showed no deployment attempt for the pushed T186 commit. Manually deployed
that existing tested commit as dep-db618o59fdbs73eeh48g; build/deploy succeeded in
2m00s. A transient 502 during switchover cleared. Missing automatic trigger cause
remains unconfirmed; do not describe it as a failed build or proven webhook issue.
Authenticated ABT read confirms exhausted-retry/manual-review guidance, preserved
visual and stock-summary artifacts and eight source records. Hosted app JS and
service worker exactly match local release bytes. Mac heartbeat fresh; Activity
reads available. No paid research retry or thesis approval was performed.
Screenshot: /tmp/charlie-t186-render-live.png. Resume the phase-1 backlog; Render
sign-in is no longer the deployment blocker.

## T185 — protect blocked-job alert visibility (verified)

Activity selection now uses independent 200-row attention and active budgets,
with explicit truncation categories; global alerts warn on incomplete blocked
research coverage. Synthetic regression covers >200 active jobs plus blocked
assignment visibility and >200 blocked jobs. 1037 backend / 140 frontend tests
and frontend build passed. Python compile and unchanged model-policy gate against fcc2598 also passed.
Backend revision 423147a86d09f4cdff9051d7ebf42fdebe4feb26 verified healthy.
Hosted JS and service worker exactly match local release bytes; Cloudflare version
f8c27660-e1e1-4ddc-9686-04ebe28e3949. Live authenticated Activity now includes
ABT parent f9e363e4-597e-4394-b9d4-36d83def935f as attention. Both research
budgets are currently capped, so the frontend also warns of incomplete coverage.
Mac heartbeat fresh, no unavailable Activity reads. No research retries or approvals.
This is bounded visibility, not proof all eight workflow phases are complete.
Three release markers set T185. Preserve unrelated dirty state.

Historical audit of the first assistant proposal (superseded below): audit found
it does not: 4 pillars comply with 3–5, but 17 signposts exceed 4–6 and 16 risks
exceed 3–5. Descriptions/summary exceed sentence limits; named broker narrative
also conflicts with native style rules. Existing import schema validates only
structural compatibility (1–100 items), not the product writing contract. The
assistant incorrectly preserved the bloated baseline instead of consolidating.
User informed candidly. Proposal remains pending, unapproved. It is a cautious
selected-page evidence update, not an objectively strong finished investment
thesis; measurable signposts, prioritization, valuation/variant-view analysis and
broader source coverage remain weaknesses. Do not describe it as compliant.

## ABT rebuilt proposal — October 11, 2026

User-authorized rebuild saved separately as pending draft
39df605a-c074-4f8f-8f2d-03e6e05a2807; read-back verified pending, non-stale,
matching fingerprint and 4 pillars / 6 signposts / 5 risks. Selection prioritizes
economic materiality, measurable monitoring and explicit valuation assumptions.
Selected originals and public primary sources were reviewed; source references,
arithmetic, unchanged original hashes and a three-page Calibri PDF were checked.
Private files remain outside the repository. This is investor-review work, not
approval or proof of future returns. The old bloated draft remains preserved.
The automated parent remains attention: the separate draft does not retroactively
pass its source gate or complete the parent. Do not launch another paid retry.

## Collection monitor check — October 11, 20:53 UTC

Null local claim; no Chrome opened. Authenticated Activity reports zero pending
collection commands, fresh Mac/collection snapshots, no unavailable reads.
Direct assignment reads confirm unchanged ABT attention and separately prepared
thesis draft pending/non-stale; UNH complete and SYK known collection attention.
No retry or dispatch sent.

New alerting defect: Activity reports Research workflows truncation and omits
ABT's blocked parent from its items, although /api/research/assignments returns
it. The global research banner derives alerts exclusively from Activity items,
so the new banner cannot reliably surface this blocked assignment. Activity SQL
sorts attention rows after other nonterminal rows before the 200-row limit.
Recovery priority for implementation continuation: fetch bounded blocked jobs
independently of other active/history rows (or use an explicit alert endpoint),
expose incomplete alert coverage, and add a synthetic >200-active-row regression.
Do not describe T183 global alerts as fully reliable until this is corrected.
Five-minute worker checks read assignments directly and still detect this state.

## ABT recovery outcome after T184

The bounded quality attempt completed all 12 stages but again produced no
supported thesis statement. Its quotation matched; review rejected compound
wording (notably double-digit CRM versus Q2 9.5%). Direct original inspection
also showed the reviewer overclaimed that 8.5% did not describe Medical Devices:
the Q2 transcript explicitly says both Medical Devices and cardiovascular 8.5%.
Do not treat model review as infallible or relax source gates to force completion.
Parent f9e363e4-597e-4394-b9d4-36d83def935f remains attention, with saved summary
and visual verified HTTP 200 (9,335 and 60,837 bytes respectively). No further
paid retry was sent. Automatic workflow acceptance remains incomplete.

Used the documented thesis_handoff prepare/read/submit workflow for a separate
assistant-authored proposal. Eight originals were selectively reviewed (physical
page coverage recorded in the private package); 41 other inventoried originals
were not reviewed. Updated four pillars, 17 signposts and 16 risks, retaining
legacy identities and exposing unverified assumptions. No investor approval.
Draft 0d9203a9-f590-4e0d-854b-3e310bd1dcf3 verified pending, stale=false, eight
source-register records; fingerprint read-back matched. Review destination:
`?thesisDraft=0d9203a9-f590-4e0d-854b-3e310bd1dcf3#view=thesisimports&ticker=ABT`.
Private workspace is outside repository and watched source folders. No private
research or source bodies belong in commits. This draft does not relabel the
failed automated report as reviewed/supported and is not yet linked in the parent.

Next recovery improvements: show exhausted quality repair as a specific manual
review path (current parent error still suggests retry although the server blocks
another quality revision); link a matching separately prepared proposal to its
originating assignment with baseline/source checks; improve author/reviewer
claim granularity and review disagreement handling using synthetic fixtures.
Do not purchase another ABT call for QA or automatically approve the saved draft.

## T184 — bounded thesis quality recovery

ABT finished all 12 T183 stages and saved its summary and visual. Parent remains
attention because neither proposed thesis entry passed the source gate: one
unmatched quotation and one compound claim containing unsupported market-size
language. Existing investor thesis remains unchanged.

Explicit thesis repair now archives only report-0/review-0 returned receipts so
the rejected responses cannot be silently reused. Prior report/citations remain
in qualityRevisions; other ten stages stay saved. The author receives bounded,
untrusted review feedback and instructions to produce one narrow conditional
claim from an exact contiguous source passage. Source review remains mandatory.
The two-call quality revision has a separate one-revision limit; original provider
failure retry limits remain unchanged. Repeated quality repair is refused.

Validation: 1036 safe backend tests, 139 frontend tests, Python compile, production
build and unchanged model policy gate against fcc2598. No paid QA. Deployment
verified at backend 009dece1b5b3c500d11eb9e237642d2dfc122a59; hosted JS/SW
exact bytes matched. Cloudflare 61bac0fa-580a-4630-a42d-6df28fbb238f.
Sent exactly one parent resume, HTTP 200. ABT is running report-0 with ten
completed stages, qualityRetries report-0/review-0, one prior quality revision
retained. Subsequent final outcome is recorded above; the run has settled.

## T183 — quarantine bad citations and surface research failures

User reported repeated ABT stalls and missing proactive alerts. ABT report-4 has
one citation with a source ID absent from the frozen pack. Stock validation now
retains the draft while excluding unknown references and forcing that field to
needs_review/passageMatched=false. Rejected source IDs remain diagnostic metadata;
no guessed attribution or invented source is inserted. Later model review cannot
promote it, and its unresolved attribution stays in the review reason. Shape,
field paths, evidence types/bounds and other validation remain enforced. Other
research workflows retain their existing strict source behavior.

A global research-failure banner polls Activity every 30 seconds while Charlie
is mounted, including first-load failures, with exact saved-work navigation.
Parent/child failures group by company; session dismissal does not suppress a
changed error. Failed/partial Activity refresh is explicit. This is an in-app
banner, not OS push or an always-on offline delivery guarantee. Background
AlphaSense/downstream checking is now every five minutes, with explicit checks
of active/recently blocked parent assignments even when collection is finished.
Mac/Codex availability remains required; unchanged failures remain deduplicated.

Validation: 1035 safe backend tests and 139 frontend tests, Python compile,
production build and unchanged model gate passed. Synthetic CUA desktop/390px
banner inspection passed. No paid QA. Backend fcc2598339a826fdfe3bbe3203f6abf61aa76bac
verified healthy; hosted T183 JS/service worker match exact bytes. Cloudflare
version e23095fe-a9da-4be9-9182-1023e5deaf64. Sent one parent resume (no retry
acknowledgment needed, parsed report-4 already saved), HTTP 200. ABT now has nine
completed stages and is in review-4. The affected /catalysts/2/window citation
is explicitly needs_review, passageMatched=false, with the unknown-source reason.
Do not repeat resume or deploy while active; final outputs remain pending.
This verification note stays local until research settles.

## T182 — lossless report-envelope recovery

Diagnosed ABT report-1's preserved return privately: one premature root closing
brace before citations. Removing only that brace parses both report sections and
all 39 citations without editing their values. New stock-report fallback handles
only this exact envelope defect, rejects duplicate keys/truncation/extra fields,
and retains the original receipt. It does not synthesize missing research.
Explicit recoverSavedResponse on a saved known-failure resume validates the
recovered report against its frozen sources/schema before queuing; stores parsed
response for existing stage reuse and records the repair method. No paid call for
the recovered report stage. Remaining review/research stages retain normal budget,
source, model/version, worker ownership and investor-review checks. Assignment
resume forwards this explicit option; plain resume behavior is unchanged.

Focused isolated PostgreSQL checks passed for stage reuse/no repurchase and
unrepairable rejection without dispatch. 1034 safe backend tests and 137 frontend
tests passed; touched Python compile, build and unchanged model gate passed.
Backend f72a861fcd8570364e1aa4dd1d77a01911825ca2 verified healthy; hosted T182
JS/service-worker bytes match, CSS unchanged. Cloudflare version
113ca9e5-182e-4862-a82b-2eff41b77e5e. Mac healthy at 20:15:54 UTC.
Sent exactly one parent-assignment resume with recoverSavedResponse=true, HTTP
200. Live ABT state now records the repair and completed report-1; review-1 is
running. Ledger report-1 entries remain the two earlier returns at 20:01:26 and
20:02:57 UTC (estimated $0.4234/$0.4115), not new report-stage calls from recovery.
Full outputs remain pending. Do not repeat resume or deploy while active. This
verification note is intentionally local to avoid interrupting the live job.

## T181 — private saved-response inspection

Explicit per-run/per-stage response download returns only saved text and
allowlisted diagnostic metadata as an attachment. JSON MIME, nosniff, sandbox
CSP and private/no-store prevent treating model text as executable content or
shared cached content. Missing runs/stages return 404. No key lookup, worker
wakeup, model call or research mutation. Normal run APIs still redact raw text.
This enables diagnosis of preserved malformed responses without a paid retry.
T181 verified: 1030 backend / 137 frontend tests; compile/build/model gate passed.
Backend 98d85b2a4799f5e756938cad160090b516018746 healthy; hosted JS/SW exact bytes,
CSS unchanged. Cloudflare a5f9779a-7f48-44b9-98ee-a74d43c3f75b. Private ABT
download succeeded; raw response saved outside repo and not logged.

ABT at 20:07 UTC is attention on report-1 with invalid JSON; report-0/review-0
remain complete. Its current failed return is preserved (13,709 characters,
end_turn); one archived response is also reported. No resume was issued this wake.
Inspect the saved response before any retry. Phase 1 is still incomplete.

## T180 — read-only research usage reconciliation

Each company/committee/stock research run now has a no-store GET usage-evidence
endpoint. It verifies the saved run exists and reads at most 100 accounting
records for that exact run ID and feature, with explicit truncation. Only stage,
provider/model, time, token counts, attempt and estimated cost are returned; no
raw detail/source text or credentials. This does not contact a model, wake a
worker, approve research or infer a safe retry from missing records. Charlie's
ledger is not a provider invoice. Added to investigate the user's stalled ABT
assignment; its first response was not preserved by the older release.

Validation: 1029 safe backend tests, 137 frontend tests, touched Python compile,
production build and unchanged model gate against 67aa5c3 passed. Route tests
verify missing-run 404, no-store and no worker start; query tests verify exact
job/feature binding and field allowlisting. No paid QA. Backend revision
5ea4f92c0594f2fef30215f3d028e5a01cb60c4c verified healthy; hosted T180 JS/service
worker bytes match; CSS unchanged from T179. Cloudflare version
33c00234-fc73-4cc2-ae9f-fac28398a4df. Mac healthy at 19:56:34 UTC.

ABT user explicitly requested continued work after retry-cost disclosure. Read-only
ledger reconciliation found one report-0 returned usage record at 18:37:59 UTC:
Opus 4.6, 57,575 input / 6,077 output tokens, estimated $0.4398. Together with the
saved parser failure this establishes a returned failed attempt, not a live call;
it is not a provider invoice. Sent exactly one acknowledged resume to the parent
assignment at about 19:56 UTC, HTTP 200. Report f94fc11b-0bbc-561a-a340-99de8684e5dc
has now saved report-0 (15,375 characters, end_turn) and advanced to review-0
using the same eight sources. First stage recovery is verified; the full report
and requested outputs are not complete. Do not repeat resume. Do not
push/deploy while this user-authorized research is active. This handoff update is
intentionally local pending the live outcome; verify stages/artifacts before
claiming success. Phase 1 remains incomplete.

## T179 — visible saved-response recovery evidence

Stock Analysis, Deep Research and committee review show a shared recovery panel
for attention/cancelled jobs. It distinguishes unknown outcomes, preserved
interrupted returns and known failed responses requiring a new paid attempt.
Public diagnostics include stage, character count, SHA-256 fingerprint and an
allowlisted stop reason; response text and arbitrary provider fields stay private.
No resume semantics, approvals, models or paid dispatch behavior changed.
Older ABT remains unresolved: this cannot recover its unsaved response. Active
workers are not labeled interrupted. Archived count is responses, not all calls.

Validation: 1026 safe backend tests and 137 frontend tests passed; touched Python
compiled and unchanged model gate against 64facec passed. Production build passed.
Synthetic desktop and 390px iframe browser inspection verified disclosure content
and readable wrapping; fixed mobile counter spacing. No paid QA. Pre-release
Activity showed only the legacy unresolved WELL run marked running. Backend
cd133500ec82c1a1254223ab2f89c545789cf390 is healthy; hosted T179 JS/CSS/service-worker
bytes match the build. Cloudflare version 1e40eefb-d613-41a3-8a97-5fa516839e35.
Authenticated ABT read verified the new empty receipt diagnostics, private-state
redaction and unchanged attention state. Mac heartbeat fresh at 19:41:54 UTC; no
agent change/restart. Phase 1 remains incomplete: local parse-recovery controls
and evidence-based reconciliation of legacy attempts remain outstanding.

## T178 — preserve returned research before parsing

Company/committee/stock research now saves returned text and stop reason privately
in the owned job state before JSON parsing or usage logging. The callback follows
the generator checkpoint state, preserving earlier stages and the in-flight marker.
Only these two allowlisted response fields are stored; headers/credentials are
excluded. Normal read APIs redact raw and archived returns and expose only saved
stage names/counts. Existing source, budget, owner and version checks still apply.

JSON parser ValueErrors are classified as known returned-response failures instead
of network uncertainty. A saved return can be reused locally after an explicitly
resumed interrupted attempt; explicit retry of a known failed response archives
its prior return before a new paid call. No automatic retry, larger token cap or
model change was introduced. Persistence failure stops processing. ABT's earlier
response was never saved, so this release cannot recover it retroactively; do not
retry its unresolved reservation without usage review and user acknowledgment.

Validation: 1025 safe backend and 134 frontend tests, Python compile, production
build and unchanged model-policy gate against 63c25b2 passed. Synthetic tests
exercise the actual call function, failed parsing, cached response reuse, private
API redaction, persistence failures and isolated PostgreSQL multistage checkpoints.
No paid QA. Activity showed only legacy unconfirmed WELL running before release;
ABT remains attention. Backend f1875301b5fa48c2ec8d3c0d9c52b37a8c7187da verified
healthy; hosted T178 JS/CSS/service-worker bytes match. Cloudflare version
704d9daa-b061-486d-8b9b-4380a985365b. Authenticated ABT inspection verifies the new
receipt summary, no exposed raw receipts, and its unchanged report-0 reservation.
Mac heartbeat healthy at 19:10:28 UTC; agent unchanged. Next: a reviewable receipt
inspection/local parse-recovery UI and operator reconciliation for legacy attempts.
Phase 1 remains incomplete; later phases remain in the approved order.

## T177 — durable graph model-call evidence

New analyst executions attach a run-scoped LangChain callback through the pinned
TradingAgents propagator arguments. Before each graph model invocation, save the
Charlie execution/call UUID; record return/error events and allowlisted provider
response IDs when available. No prompts, source text, headers or exception bodies
enter this ledger. Evidence persistence errors propagate; no paid retry is added.
Activity Recovery evidence now summarizes recorded calls, returns, errors and
starts without a recorded outcome. Missing/error records never prove no charge,
cancellation or safe replay. Provider outcome remains unverified.

Coverage is explicitly graph callbacks only: initialization, non-model tools and
final signal processing can occur outside it. This does not reconcile legacy WELL
or recover interrupted calls. The pinned TradingAgents graph args path and upstream
LangChain callback contract were inspected; callback/database behavior is verified
with synthetic fixtures, not a paid live model call. Tests cover isolation, strict
metadata filtering, malformed evidence and propagation of persistence failure.
Validation: 1021 safe backend tests, 134 frontend tests, Python compile, production
build and unchanged model-policy gate against 1357b54 passed. Backend revision
6633bd19a9a882019806071b6d125e2143f55630 reports healthy. Hosted T177 JS/CSS/service
worker match exact local bytes; Cloudflare version d866da5c-8908-4fb5-b135-5a0ec0752943.
Authenticated saved-run inspection shows the new bounded modelCalls evidence.
Legacy WELL remains running/unenrolled with zero recorded callbacks and unverified
provider outcome. Mac heartbeat fresh at 18:43:09 UTC; agent code unchanged.

ABT live collection evidence (October 11): the user-authorized assignment completed
all four collection categories with eight eligible originals, iCloud preservation
and eight exact-byte Charlie receipts. Parent assignment advanced to research, then
stopped with a JSON parsing failure. Read-only inspection after deployment confirms
attention, inFlight=report-0, zero saved responses/completed stages and no artifacts.
No retry was issued. This is collection acceptance evidence only, not completed
thesis/summary/one-pager or all eight phases. Next phase-1 priority: preserve returned
company-research responses before parsing, classify parse failures explicitly, and
provide a safe inspection/recovery path. Current parser throws before the response
is saved; a paid retry requires inspection of usage and explicit acknowledgment.
Do not treat the existing ABT reservation as proof that no call ran.

## T176 — explicit execution evidence in Activity

Saved analyst-run inspection now exposes execution enrollment, reservation count
and up to five validated Charlie execution UUIDs. Evidence is derived from all
saved logs, independent of the last-100 display window; arbitrary log fields and
report bodies are not added to the response. The UI explains that these are
Charlie references, not provider request IDs, and that a legacy run with no
marker may still have executed. Provider outcome remains explicitly unverified.
This is a diagnostic increment, not reconciliation, cancellation or retry.
Legacy WELL remains unresolved; no production job was mutated.

Validation: 1017 safe backend tests and 134 frontend tests passed, plus Python
compile, production build and unchanged model-policy gate. Synthetic evidence
tests cover legacy/malformed logs, bounded UUID validation, and reservations
older than the displayed log window. Backend revision
f24deec58f425682364087b1f04b9964ca9f4440 verified healthy; hosted T176
JS/CSS/service-worker exact bytes and version verified. Cloudflare version:
bd272ef7-111d-43c6-bee6-afc5683da487. Read-only WELL inspection confirms legacy
unenrolled record, zero saved reservations, no report/completion, and unverified
provider outcome. Activity has no unavailable services or pending collection
commands; Mac heartbeat fresh. Agent unchanged/no restart. No paid QA.
Next: capture durable provider
request/outcome evidence and build supported recovery controls without treating
missing records or elapsed time as proof that paid work did not run. The graph
currently records coarse lifecycle logs rather than per-provider receipts; a
Charlie reservation UUID alone cannot resolve that gap retroactively.

## T175 — durable batch identity and pre-execution recovery

The user approved the eight-phase order and one-click latest-source refresh;
follow docs/charlie-investor-workflow-plan.md. Continuation now explicitly follows
that plan. All phases remain in progress, with phase 1 first.

New batch submissions atomically save frozen inputs, child run IDs and a request
receipt. Same-ID retries reuse children without dispatching another worker;
changed-input reuse is rejected. The browser retains uncertain submission IDs in
session storage and blocks simultaneous clicks. Batch enrollment logs persist
identity and concurrency; a database advisory transaction lock serializes claims
per batch. Outstanding running attempts retain their slots after interruption.
Recovery discovers only never-started new jobs; saturated batches cannot hide
unrelated eligible jobs. Existing single recovery and all legacy rows are retained.
No ambiguous attempt is retried or marked complete. Activity recognizes new batch
start recovery. This is per-batch concurrency fencing, not a global distributed
concurrency cap or live-provider reconciliation.

Validation: 1015 safe backend and 134 frontend tests pass; final focused tests
also cover missing-child refusal. Python compile, production build and unchanged
model-policy gate pass. Isolated database tests cover concurrent batch retries,
frozen-input conflicts, cross-worker concurrency, slot retention/release and
recovery fairness. No paid research or production submission used for QA.
Backend 7f99ba4b99819030358d995dd565d4025350d1e1 and exact hosted T175
JS/CSS/service-worker bytes verified; Cloudflare
30ac85b1-ec20-4a58-9988-75e1cf8d409c. Authenticated capabilities and Activity checked;
Mac code unchanged/no restart. Next in phase 1: supported interrupted-attempt
reconciliation and operational recovery controls, including legacy WELL. Later
phases and the full one-click update experience are not complete.

## T174 — resume observing selected analyst work

Analyst polling now follows the selected run and screen lifecycle. Returning to
the analyst screen immediately reads its saved state; leaving aborts pending reads
and fences late responses. The first read replaces old logs and later reads append
new entries. The confirmed run ID and ticker are retained in session storage;
same-tab reload starts in Restoring saved run and reads status when the screen
opens. No report bodies are cached, and no POST/research retry occurs on restore.
Unavailable browser storage does not crash startup. Selected completed runs can
be restored too; recognized terminal states stop observation.

Validation: 1013 safe backend and 133 frontend tests pass, production build and
unchanged model-policy gate pass. Synthetic observer tests cover immediate reads,
queued/running/complete, failed reads, cancellation, late-response fencing and
return reads from cursor zero. Selection tests verify identity-only restoration.
Backend a494b80bf4289cb7b70a79214becc0ebd055a6ca and exact hosted T174
JS/CSS/service-worker bytes verified; Cloudflare
74258956-9b0e-42d0-9254-1acae9e709fa. Activity health checked after rollout;
Mac code unchanged/no restart. No paid research, approvals or production job
mutations for QA. Next: durable batch recovery, batch submission
identity and supported interrupted-attempt reconciliation. This restores only the
last confirmed single-run selection in this tab, not cross-device navigation.

## T173 — duplicate-safe single analyst submission

The single-run screen retains a request UUID in session storage for the exact
settings until the server confirms the matching job. Double-clicks are blocked
synchronously; uncertain/failed replies preserve the identity for a deliberate
retry, including after reload in the same tab. Storage failure prevents dispatch.
The backend inserts that UUID once with conflict handling, compares saved frozen
inputs on replay, returns the same job and starts no second worker. Changed inputs
with the same identity are rejected. Existing callers without requestId retain
legacy behavior; batches and separate tabs are not deduplicated. Pending reads
and submission failures remain visible. No ambiguous paid attempt is replayed.

Validation: 1013 safe backend tests and 130 frontend tests pass, plus compile,
production build and unchanged model-policy gate. Six concurrent same-ID
submissions create one row; replay after reservation creates no new attempt;
changed-input reuse is rejected without altering the original. Screen tests
cover double-click blocking and persisted identity reuse. Backend revision
605b1e8fb883f06c4cf3d5982d7a89efddf86799 and exact hosted T173 JS/CSS/service-worker
bytes verified; Cloudflare 6b0a013c-d1dc-439c-8b05-de9067d3b716. No paid research
or production submission used for QA. Activity health checked; Mac code unchanged
and no restart. Next: durable batch recovery and submission
identity, selected-run reload restoration and interrupted-attempt reconciliation.

## T172 — keep queued analyst runs tracked on screen

The single analyst screen now starts at queued, keeps polling through queued and
running, and stops only for recognized terminal states. Failed/malformed reads
retain the last saved display. Reads are serialized and bounded to 15 seconds;
old poll responses cannot overwrite a newer selected run or stop its timer.
Queued runs disable the run button and show Waiting to start rather than Run
Complete. Failed runs say Run stopped. This fixes the T168 queue-state mismatch;
it does not add HTTP submission deduplication or reload restoration.

Validation: 1012 safe backend tests and 129 frontend tests pass, including the
actual screen polling function through queued, failed reads, running and completion.
Production build and unchanged model-policy gate pass. Backend revision
ef0d7e6e510cf1cc21333ff14f037772b71c11e1 and exact hosted T172 JS/CSS/service-worker
bytes verified; Cloudflare 9c2c87b1-f0c7-4ad4-bbe9-a2cd98a81648. No provider or
production job calls for QA. The status-read warning clears after a successful
read. Mac code unchanged/no restart; Activity health checked after rollout.
Next: batch restart bounds, submission deduplication, reload restoration and
supported interrupted-attempt reconciliation.

## T171 — distinguish unstarted jobs from uncertain execution

Activity projects durable enrollment/reservation markers without changing jobs.
Enrolled queued jobs with no reservation are labeled Waiting for first execution,
with explicit automatic-start recovery availability. After 15 minutes (or unknown
or future time), they remain in attention, including beyond seven days, and ask
for a backend worker check without duplicate submission. Already-reserved or
legacy uncertain jobs retain provider-outcome reconciliation. These flags are
saved evidence, never proof a worker is live. Exact-run inspection now labels the
creation timestamp Created rather than implying execution started then.

Validation: 1012 safe backend and 126 frontend tests pass; compile/build and
unchanged model-policy gate pass. Isolated PostgreSQL tests cover fresh/delayed/
old queued work with and without recovery, and reservation switching to uncertain
execution. Backend 4b4f405f5aaf20d50476359e7e9760e956229329 and exact hosted T171
JS/CSS/service-worker bytes verified; Cloudflare
03eafaf4-46be-4c8f-b641-a11a0ece9d56. Live Activity has no unavailable sources;
legacy WELL remains running/attention with execution unconfirmed, not pending
start. Mac heartbeat current at 16:11:02 UTC; no agent code change/restart.
No research, provider calls or job mutations for QA. Next: durable batch concurrency, submission deduplication and supported
interrupted-attempt reconciliation, then further research workspace simplification.

## T170 — recover single analyst jobs before first execution

New single-company analyst jobs opt into restart discovery. Every minute the
backend checks up to ten enrolled queued jobs older than two minutes, using their
saved ticker/date/provider/model. The existing committed atomic reservation fences
normal dispatch, concurrent recovery loops and process restarts. Once reserved,
an attempt is never automatically retried, even after a crash. Legacy and batch
jobs are excluded; batch concurrency is not yet durable. A retired model fails
before graph imports rather than acquiring a replacement. Recovery runs serially
within each process's loop; this is not a global concurrency queue. Capabilities
report single-start recovery separately from durable batch execution.

Validation: 1012 safe backend tests and 125 frontend tests pass, with compile,
production build and unchanged model-policy gate. Concurrent disposable database
recovery tests confirm one claim, preserved saved parameters and excluded jobs.
Backend 112172c93e97abc14307bda11ce7d56b23e7bd41 and exact hosted T170
JS/CSS/service-worker bytes verified; Cloudflare
7a768218-166c-4bf1-bbb0-cc5b780da557. Authenticated capability read confirms
single-start recovery enabled and interrupted retries disabled. WELL remains
running with 22 logs and no outputs. Mac heartbeat 15:42:30 UTC; agent code
unchanged/no restart. No paid research QA or live restart scenario induced.
Next: batch concurrency
persistence, submission deduplication, interrupted-attempt reconciliation, and
clearer recovery status in Activity. Existing legacy WELL state is untouched.

## T169 — truthful saved-report presence

Activity's exact analyst-run inspection excludes batch enrollment metadata and
empty values from saved-report presence. This applies regardless of recorded job
status and preserves every stored report, batch marker, log and job state. The
endpoint still returns only presence flags, never report bodies. Disposable
PostgreSQL coverage exercises queued/running/failed/complete states, metadata,
empty fields and genuine Markdown, and verifies unchanged records after reads.
1011 safe backend tests and 125 frontend tests pass, with focused database tests,
compile, production build and unchanged model-policy gate. Backend revision
782b046f510ab3592a657b8d9704fd0cae459c5e and exact hosted T169 JS/CSS/service-worker
bytes verified; Cloudflare a3463efd-1e0a-4e40-82c5-31490009de8f. Live read-only
WELL inspection remains running with 22 logs and no saved outputs; it was not
restarted or altered. Mac heartbeat current at 15:11:16 UTC, collection delivery
pending zero. No Mac code change/restart or paid research QA. Next: safe recovery
of enrolled jobs that never started, separate-submission deduplication and
supported reconciliation of interrupted attempts; never automatically replay
an uncertain paid request.

## T168 — one-shot analyst execution reservation

New single and batch analyst runs enroll as queued with a durable marker. Before
loading the research graph, a PostgreSQL conditional update reserves exactly one
execution attempt and records its identity/time. Concurrent workers, terminal
runs, already-attempted runs and legacy unmarked runs cannot start that saved job.
Reservation commits before provider work. No expiry/takeover or automatic paid
retry is added: interruption after reservation remains an uncertain outcome.
This does not deduplicate separate submissions or resume pre-dispatch queued work;
those are next steps. Existing logs, reports, model pins and legacy states remain.

Disposable PostgreSQL tests cover concurrent claims, replay refusal, legacy and
terminal states. A synthetic graph-entry test proves reservation refusal returns
before graph imports or writes. 1010 tests in the broad safe suite and the added
graph guard test pass, as do 125 frontend tests, compile/build and unchanged model
policy. Backend 501b0f56ab23e9b153d877977def1317cd2f2a91 and exact hosted T168
JS/CSS/service-worker bytes verified. Cloudflare
624b944b-2e52-4beb-bdd1-244cf242f7a2. Read-only live inspection confirms WELL
remains running with 22 logs and no outputs; no legacy job mutated. Mac agent
code unchanged/no restart; heartbeat observed 14:40:39 UTC. No paid research QA.

## T167 — inspect the exact analyst run from Activity

Analyst-team rows open a read-only inline inspection of that exact saved run,
including model, recorded state, output-presence flags and the latest 100 log
entries. No full report body is returned by this diagnostic endpoint. Refresh
retries only a read. Missing runs and failures remain visible; stale responses
are cancelled on selection/unmount, and ticker/run mismatches are rejected.
Desktop/phone layouts wrap long steps and bound the log list. Original run state
and any saved research remain unchanged; no automatic paid retry is introduced.

Validation: focused PostgreSQL tests verify bounded logs, invalid/missing IDs,
no report-body disclosure and unchanged database state. Synthetic browser checks
cover desktop/phone, long messages, read failure/refresh, close and GET-only
requests. 1007 safe backend tests, 125 frontend tests, Python compile, production build
and unchanged model-policy gate pass. Backend c9e427f74330b8c64ddff1985d9352892ab7af2d
and exact hosted T167 JS/CSS/service-worker bytes verified. Cloudflare
a713b887-368f-4e32-94a1-9905d2bee23a. Live authenticated WELL inspection
returns 22 saved log entries and no report/decision; anonymous access is 401.
Mac agent code unchanged and not restarted; observed heartbeat 14:11:41 UTC.
No production job or research mutation. Next: durable
execution ownership and a supported reconciliation action for interrupted runs.

## T166 — visible reconciliation for legacy analyst jobs

Activity now uses the last saved analyst-team log timestamp and keeps unfinished
legacy jobs with missing, future, or over-15-minute-old progress in attention,
including jobs older than seven days. It explicitly labels execution unconfirmed
and warns against a duplicate paid retry. This is a read-only projection: original
status, logs, reports and provider calls are untouched. Fresh logs retain the
normal active lane; completed jobs retain their completion state.

Build continuation restored as `continue-charlie-improvements`, without the prior
two-hour expiry. Remaining priorities include supported legacy-run reconciliation
and durable execution ownership, sourced historical valuation context, broader
issuer profiles and analyst-graded real-source output benchmarks. T166 does not
claim to resolve the WELL provider outcome or clear the model-maintenance gate.

Validation: 1006 safe backend tests and 125 frontend tests pass; Python compile,
production build and unchanged model-policy gate pass. Disposable PostgreSQL
coverage verifies projection and unchanged stored status. Backend revision
04712d4d6547625770eaf60a78620524786640c7 and exact hosted T166 bundle/service-worker
bytes verified; Cloudflare 91c4cff6-0c84-4781-ae31-c30f98a1e37e. Authenticated
Activity places the existing WELL job in attention with execution unconfirmed.
Mac heartbeat current; no agent restart, research dispatch or job mutation.

## T165 — preserve citations in printed visuals

Renderer v10 places citation destinations and safe original source links in the
visible footer. The expandable register is omitted from printing; its hidden
anchors previously left the one-page PDF without working citation destinations.
Source wording and original artifacts remain unchanged. 1004 backend tests, 124
frontend tests, compile/build pass; final footer change also passes focused tests.
UNH/DE/SYK render as one page with Calibri/black text and valid source links.
Backend 9a2549d and exact hosted T165 bundle/service-worker bytes verified.
Cloudflare 88aa4cf7-f3a7-40f3-a028-edd617356cb0; Mac healthy. Authenticated
production UNH export renders one page with 23 citation/source links, Calibri/black
text, and no text outside page bounds. No model calls or approvals used for QA.

## T164 — precise saved-data labeling

Illustrated renderer v9 calls the financial series "Saved GAAP history". Replaying
an older snapshot must not imply it was refreshed with the latest filing-selection
logic. Existing snapshot dates, observation register and original exports remain.
This is a caption correction, not a data refresh. 1003 backend tests, 124 frontend
tests, compile/build pass. Backend 4739060 and exact hosted T164 bundle/service-worker bytes verified;
Cloudflare 188d90ea-bd27-4bf6-a2e1-5d6ca0ece8b2. Mac healthy. Live UNH report
shows renderer v9; its exported PDF is one page, Calibri/black, no out-of-page text.

## T163 — saved financial history workbook

Research assignment and report visual views can export the retained annual financial
observations as Excel. Financial history and a separate observation register preserve
native units, zero/negative values, dates, source tags/calculations and filing links.
Missing values stay blank; incompatible units are withheld from standardized history
while the original observation remains inspectable. Calibri/black text, light fills,
frozen headers and filters support analyst use. This is a saved-value workbook, not
a forecast model or live market-data refresh. Export is authenticated and read-only;
no model, new research, thesis approval or mutation is performed.

1002 safe backend tests and 124 frontend tests pass, with compile/build.
Read-only export, missing data and unchanged assignment state are covered by isolated
PostgreSQL tests. Both workbook sheets rendered and inspected using saved UNH data.
Backend 8d72ac1 and exact hosted T163 verified; Mac healthy. Live UNH workbook
downloaded and parsed, with anonymous access rejected. No research dispatched.

## T162 — consistent visual across report and assignment

The Stock Analysis Infographic tab now uses its matching assignment's saved
research/public-data snapshot and current one-pager renderer. Viewing and exporting
never refresh prices, run a model or rewrite the original export. Snapshot date and
renderer version are visible; the original saved visual has a separate export.
Company/report identity and ambiguous-parent guards prevent picking another
assignment's visual. Standalone legacy Studio visuals remain a separate workflow;
its cache version was bumped for the current evidence checks.

998 backend tests, 123 frontend tests, compile/build pass. Isolated PostgreSQL
coverage verifies the report route returns the assignment layout, preserves the
original and creates no Studio output or model call. Backend a48ac3f and exact hosted T162 assets verified; Mac healthy.

## T161 — meeting preparation agenda and exact saved-meeting links

Activity includes a bounded seven-day preparation agenda using New York dates.
Saved question packs are distinguished from meetings needing preparation; neither
means analyst review or attendance. Completed/cancelled/archived meetings are
excluded. Undated and out-of-window meetings remain in Meeting Preparation.
The agenda does not create work, sync an external calendar or change job counts.

Meeting links now retain the specific meeting across reload and Back, including
links from research assignments and the research desk. Company mismatches and
missing meetings remain visible; stale reads cannot replace a newer selection.
A background meeting reload cannot redirect another workspace.
995 backend tests, 123 frontend tests, compilation and build pass. Additional
isolated PostgreSQL tests verify concurrent handoff reuse and deleted destination
handling. Backend 4616ce9 and exact hosted T161 assets verified; Mac healthy.

## T160 — saved research questions to Meeting Prep

Completed Stock Analysis reports can copy 1–10 selected diligence questions into
a dated meeting without a model call. Exact wording and originating report/path
are retained; source review status remains explicit. Selected questions become
must-ask planned questions with the existing answer-capture and version views.
No source passages are certified or copied into the meeting; originals stay with
the report. No thesis, decision or actual answer is inferred.

A single transaction saves the meeting, question set, planned answer records and
durable receipt. Identical report/selection/date/type submissions reuse the saved
meeting, including after a reload. Changed question fingerprints are rejected;
a deleted destination is not silently recreated. Inspecting the selector is read-only.
991 backend tests, 122 frontend tests, compilation and build pass. Isolated browser
save/open/answer/duplicate flows passed with synthetic data, including native date
input handling. No production meeting or answer was created for QA. Deployment
Backend a4148a7 and exact hosted T160 verified; Mac healthy.

## T159 — derivative evidence identity and fuller thesis arguments

New visual renders, summary drafts, stock summaries and thesis handoffs require
an unchanged populated report field, model-reviewed matched passage metadata and
an original belonging to the frozen report. Orphan/stale/unavailable citations
cannot enter a derivative. Original saved exports and research are retained.
The fallback one-pager denominator counts populated report fields, not just the
accepted subset. Source-change comparisons still distinguish wording from receipt
changes. Zero-valued fields remain valid; this is consistency, not factual proof.

The illustrated map now prioritizes complete investment-thesis arguments over
short driver labels. A generic investment-question placeholder is removed; an
actual question appears only if supported. Whole-claim length budgets remain.
Saved UNH and public-only DE/SYK layouts remain one A4 page with Calibri/black text
and no outside-page text. 986 backend tests, 120 frontend tests, compilation and build pass. Backend dda7b9b and exact hosted T159 assets verified; Mac healthy.

## T158 — due issue reviews and consistent evidence status

Activity and the existing research follow-through queue share the same issue selection.
Activity includes unsuperseded analyst issue reviews due on or before the current
New York date. Old due reviews remain in Needs you instead of aging into Older
unfinished. Reads are bounded, do not mark a review complete, and never dispatch
research or change a thesis. Exact links open the saved decision, with a deliberate
follow-up draft action. A superseding review/date preserves the prior history.
Business conditions are not automatically evaluated; there are no external alerts.

Stock report badges, counts, review checklist and thesis-draft preparation now
share the same current-field/source identity check. Orphan citations, changed
wording, absent originals and unavailable placeholders cannot earn a matched
badge or enter a thesis draft. Reported zero is preserved. These checks remain
mechanical passage/model-review metadata, not independent factual adjudication.
982 backend tests, 120 frontend tests, compile/build pass. Full extraction metadata no longer implies excerpts in derivative warnings. Backend 851a4b6 and exact hosted T158 verified; Mac healthy.

## T157 — financial vintages and calculation register

Annual observations now select the newest filing across supported tags; an old
revenue tag cannot mask a later amendment or changed tag. Conflicting newest
values are withheld, never replaced with an older value. Dates, accession format,
units, non-finite values and same-filing arithmetic are checked. New snapshots
record warnings and the restatement basis. Existing frozen snapshots are retained.
The visual's source register adds readable periods, unscaled values, definitions,
calculation formulas and SEC filing links. Quote dates do not certify the vintage
of provider-defined estimate multiples. No calibrated targets are inferred.

Frozen public SEC UNH/SYK/DE facts support five-year parser replays. DE's 2023/2024
operating margins are withheld because inputs come from different filings. These
are parser regressions, not independent investment-quality certification.
Saved UNH and DE/SYK public-only layouts remain one A4 page, Calibri/black, no
outside-page text. 978 backend tests, 117 frontend tests, compile/build pass. Backend 7e9aa42 and exact hosted T157 assets verified; Mac healthy.

## T156 — extraction completeness before model calls

New company/committee/stock runs reject an oversized or silently clipped
per-document extraction before any research call. The 160,000-character bound is
unchanged. New frozen sources record exact returned-extraction ranges and hashes;
shared-pack selection replaces this metadata only where text was actually omitted.
Word/table-order, cached spreadsheet-value and decoding limitations are explicit.
Full returned extraction is not full-document review or factual validation.
Existing frozen sources, reports and originals are not reprocessed.

Direct report links now put the saved report ahead of new-assignment setup.
971 backend tests, 117 frontend tests, compilation and build pass. Backend 5bb9e55 and hosted T156 verified; direct UNH report links keep setup collapsed.

## T155 — exact-original evidence downloads

Stock Analysis, Deep Research and Committee source/evidence views offer verified
original downloads. The authenticated read route resolves a source only within
its saved run and company, verifies both frozen identities and current stored
bytes, and returns an attachment with no-store/nosniff/sandbox headers. Missing,
changed, malformed or over-bound originals fail explicitly; no newer file is
silently substituted. The browser checks SHA-256 again before offering the file.
No extraction, model call, collection or job wakeup is added. Originals remain
unchanged. Human source inspection does not approve the research.

Synthetic exact-byte/tamper/unknown-source tests and focused disposable-PostgreSQL
route tests pass. 966 backend tests, 117 frontend tests, compilation and build pass. Backend 9ae97ea and hosted T155 assets verified. Read-only UNH original download matched the frozen SHA-256; anonymous access returned 401.

## T154 — research coverage and review checklist

Stock Analysis has a deterministic Coverage & review tab and export. It walks
saved report fields, distinguishes unavailable items from unresolved claims, and
counts a match only when unchanged wording has model review plus a matched passage
from a frozen original. Orphan citations cannot inflate coverage. Source selection
omissions, extraction limitations and missing coverage metadata remain visible.
Section links open the underlying report; no research or thesis is changed.
Counts include labels and periods and are not an investment-quality score.

Saved UNH inspection found 65 populated matched fields, 171 needing source review,
27 unavailable items, two limited originals and four without coverage metadata.
These are metadata/structural observations, not new factual adjudication. No paid
research was started. Exact assignment focus now hides the unrelated default
report until its explicit report link is opened; R0 no longer says saved thesis.
115 frontend tests and build pass. Backend 76576f4 and exact hosted T154 assets verified. Live UNH counts, section navigation and mobile width checked.

## T153 — exact saved-work links

Activity links select a specific research assignment, stock analysis, Deep Research,
committee review or Mac collection request. Work identity is bounded to compatible
route sections, persists through reload/Back, and is cleared on company/section
changes. A mismatched/missing item never falls back to a different saved job.
Collection remains limited to the latest 50-request Mac snapshot and states when
the linked request is outside it. Focused assignment reads use exact ID + company
and do not wake the coordinator. Existing authentication and mutation gates remain.
Assignment setup is collapsed while inspecting a direct link. No paid calls used.
964 backend tests, 111 frontend tests, compile/build pass. Backend b5c46da and exact hosted T153 assets verified. Activity opened the specific UNH assignment; reload retained its identity.

## T152 — collection follow-through and bounded investment maps

Collection opens with unfinished requests, attention first, scoped to the company
in the route. Investors can search companies, inspect saved searches/document
states, include finished requests, and use the existing exact-request recovery
controls. Policy creation is collapsed; current policies stay editable. Counts
explicitly describe the latest bounded Mac snapshot, not downstream completion.
Stale GET responses cannot overwrite newer reads. No frozen requests changed.

Investment maps retain whole source-supported claims and whole paired debates
within section budgets. Oversized claims are omitted with a full-research notice,
not truncated or automatically rewritten. Monitors remain paired with selected
debates and catalyst timing retains citations. Saved UNH and public-data-only
DE/SYK render as one A4 page with Calibri/black text and no outside-page text;
synthetic 200/400/800-character claims also stay one page. These checks do not
establish research completeness or universal layout fit. Existing saved outputs
are not overwritten. 963 backend tests, 109 frontend tests, compilation and build pass. Backend 6523f69 and exact hosted T152 assets verified. Collection company scope and mobile width inspected; no recovery actions executed.

## T151 — issuer-specific visuals and segment fidelity

The investment map adds sourced Deere/Stryker business profiles, bounded peer
sets and conceptual industry artwork. Healthcare wording/art remains UNH-specific;
general investment-test and debate labels no longer impose a recovery narrative.
Stryker segment aliases deduplicate only when values agree. Deere uses the mapped
operating-segment context and actual USD unit definitions. Missing research fields
remain explicit. Existing stored originals/reports/fundamentals are unchanged.

See docs/visual-business-profile-validation.md for public-source regressions,
actual retrieval observations and PDF checks. 960 backend tests, 106 frontend
tests, compilation and build pass. Backend 35e2e1f and exact hosted T151 assets verified; Mac agent current.

## T150 — direct workflow navigation

Activity and Today route known job types to the appropriate research-desk or
Stock Analysis section. Those sections have bounded URL parameters, survive reload
and browser Back/Forward, and can be bookmarked. Stock Analysis company switches
also update the address. Navigation does not dispatch research or apply proposals.
Links select a company/workflow, not an individual job ID; the saved job selector
remains necessary when multiple jobs share that company/workflow.

Validation: 106 frontend tests and production build pass. The preceding backend
change passed 956 tests. Backend 095a20f, exact hosted assets and authenticated reads verified. Cloudflare
8d9025d5-bf9e-4ff4-b8e4-7fd9f23b77a1. Live section links, reload and Back
verified; Activity opened SYK collection directly without submitting work.

## T149 — conservative catalyst issuer attribution

New catalyst candidates require an explicit ticker prefix or a saved company-name
prefix before automatic collection is eligible. Related-company feed membership
alone no longer qualifies. Short ticker words, missing company names, other issuers
and relationship headlines remain reviewable without consuming collection quota.
Saved attribution basis is a triage hint, not primary-source or event-date proof;
collection still must verify the issuer, actual event date and materiality. Existing
frozen requests are unchanged. No new provider/model lookup is introduced.

Validation: 956 safe backend tests, 103 frontend tests, Python compilation and
production build pass. Backend d2ccf67 and exact hosted T149 bytes verified.
Cloudflare 790b863b-6f4c-4c6e-aa74-15999d48bf89. No paid QA.

## T148 — explain waiting intake and expose its existing daily cap

Activity and automatic intake controls now explain waiting sources using the
worker's policy, UTC daily reservations, saved-thesis prerequisite and active/open
company proposal gates. The controls also inspect current server-key/budget gates;
Activity deliberately does not assert those checks succeeded. Reads do not dispatch
or mutate jobs. The existing 1–5 daily-comparison setting is now editable in the
UI, with a clear cost implication; current user settings are not changed by deploy.
Polling cannot overwrite a newer settings response. T147's empty state now directs
companies without a saved case to Current thesis rather than an absent baseline.

Validation: 952 safe backend tests, 103 frontend tests, Python compilation and
production build pass. Backend ebc195a and exact hosted bytes verified; authenticated
intake and Activity reads return actual review/baseline wait reasons. No settings
or research changed during live QA. See the finite checkpoint.

## T147 — saved-evidence change brief

The investment-case workspace adds What changed, a read-only brief combining case
revision differences, newly accepted evidence links and unresolved investment-case
proposals. Its default cutoff is an actual recorded evidence-proposal review, not
an inferred whole-thesis approval. If no usable baseline exists, the investor must
choose a saved revision. Pending proposals before the cutoff remain visible; their
updated timestamp identifies later repairs. Excerpts, source filenames, provenance
and unresolved checks remain visible. Coverage is bounded to the existing 100-item
history and 30-proposal windows, not a complete news/document scan. No model calls,
review decisions or thesis mutations occur. Unsaved editor changes are excluded.

Verified T147 backend 3893c89315a045a67ac5b60d085e9a9d733ebd0f and hosted
asset bytes. Cloudflare 95fe631d-2f2e-4d67-9b9f-bfb26cbade70. Auth checks passed;
live UNH correctly reports no investment-case baseline. Desktop/mobile inspected,
390px without horizontal overflow. 947 backend/103 frontend tests passed.

This is the first increment of the authorized two-hour investor workflow session;
see docs/investor-workflow-progress.md for the checkpoint and finite cutoff.

## T145 / T146 — investor exception inbox

Activity defaults to Needs you, separating investor review/proposals from jobs
whose progress needs checking. Processing and Waiting have separate counts and
filters. Today prioritizes exceptions before routine progress. Long-waiting queued
work stays Waiting; a stale processing state prompts inspection, never asserts
that a paid call stopped. Every row includes a next action. Catalyst signals now
show their saved review reason and workflow name rather than a generic status.
T146 removes duplicate collection issue headings and folds long diagnostics into
expandable details for mobile readability. Catalyst roundups, personal share-dealing
headlines and ambiguous multi-company feed associations now require review before
automatic collection, without consuming collection quota. This is a conservative
triage rule, not complete issuer/date verification; existing jobs are unchanged.
The Activity inbox is read-only triage: no jobs are resumed, proposals approved or limits changed.

Investor workflow priorities, in order:
1. Reliable exception handling and clear dependencies (T144/T145 improve this).
2. Strengthen catalyst issuer/event-date validation before expanding automatic
   collection. Live attention records include mismatched issuer and stale-event
   signals; existing frozen requests must be reviewed, never silently relabeled.
3. Evidence-led change briefs: material changes since the investor's last reviewed
   thesis, with source links, contradictions and explicit proposed edits.
4. Reusable coverage policies and event-triggered research with transparent budgets;
   extend existing intake/catalyst automation rather than creating duplicate engines.
5. Consistent professional one-pagers across issuers, then valuation history and
   defensible scenario assumptions; expand real-source analyst quality benchmarks.
6. Meeting/earnings preparation assembled from saved research and open questions;
   test recovery across every upstream dependency before calling this unattended.

Do not market complete automation: AlphaSense access/source restrictions,
ambiguous paid outcomes and investment approvals still require human involvement.
Validation: 947 safe backend tests and 98 frontend tests pass; Python compilation
and production build pass. Dark-theme inspection identified and corrected health
panel contrast by using theme variables. T145 backend revision was verified as
c022253098e5cfeb6a75761deaa93fba4a235037, with matching hosted assets and
390px mobile layout without horizontal overflow. Final T146 backend revision
verified: d458c5c68f719f85be0eaa31b51f639a9515dcc8. Cloudflare version:
e71a5c13-0233-45b2-9dd0-16a3c1b3d8df. Hosted index/bundle/service-worker bytes
match; authenticated reads returned 200, unauthorized access 401, invalid submission
400. Mac agent connected, collection snapshot current, no queued cloud delivery.
Desktop (1280px) and mobile (390px) have no horizontal overflow; Waiting filter
works and viewport was restored. All retrieval/dispatch failure-path tests used
isolated fixtures; no paid research was launched. Existing attention jobs remain
unresolved and unchanged.

## T144 — collection delivery visibility and public-data recovery

Activity and Today now distinguish Mac heartbeat, collection-report freshness,
and queued cloud collection commands awaiting Mac acknowledgment. Queue metadata
is aggregated independently of capped activity history. Unknown, future-dated,
partial and stale snapshots never appear healthy. The panels explain the next
check; a connected agent alone is not evidence of successful collection.

Completed visual assignments with incomplete public fundamentals expose a retry.
The retry is guarded by the last retrieval timestamp and the assignment lock.
Failed or still-incomplete replacements preserve the entire previous snapshot;
successful replacements archive it. Healthy v2 replays remain cached. Research,
original exports, saved thesis proposals and paid calls are untouched.

Outstanding priorities after this increment:
- Extend issuer-specific one-pager profiles and peer curation beyond UNH; verify
  density, evidence coverage and readability against the supplied visual standard.
- Add sourced historical valuation context and defensible scenario assumptions;
  current sensitivity arithmetic must not be presented as calibrated forecasts.
- Broaden real-source quality benchmarks with analyst grading across document,
  audio and company types; synthetic passing tests are not live quality proof.
- Audit interrupted-job recovery across credentials, process restarts and ambiguous
  provider outcomes; keep explicit confirmation for uncertain paid retries.
- Resolve individual collection source/authentication blockers through the managed
  workflow. Do not bypass restrictions or equate collection with research completion.

Validation: 945 safe backend tests and 97 frontend tests pass; focused coverage
checks old-command visibility, stale/future health timestamps, failed retrieval
preservation and duplicate retry caching. Python compilation, frontend build and
unchanged model-policy gate pass. T144 backend revision verified as
62986a763341410423fc8544bef764273ccb5ecd; hosted asset bytes matched. Cloudflare
version 17d80dcd-3cf0-4178-9a67-e926ee258947. Live Activity showed current collection
reports and no pending cloud delivery. T145 follows with theme/triage improvements.

## T143 — editorial investment map

Rebuilds the visual renderer as an A4 editorial map with conceptual healthcare
artwork, public UNH business descriptions, endpoint changes on five financial
charts, distinct supported thesis drivers, paired debates and resolution signals.
Public fundamentals v2 adds curated UNH comparables (CVS, CI, HUM) with matching
quote dates. The valuation matrix is arithmetic EPS/P-E sensitivity, explicitly
not calibrated forecasts or price targets. Other issuers retain a generic
source-backed layout; company-specific artwork/peer curation is currently UNH.

Completed visual supplementation upgrades v1 evidence to v2 once, archives the
previous evidence snapshot, and preserves original exports and report/thesis
references. Failed public retrieval leaves the prior snapshot untouched. No
research model or thesis approval is invoked. Missing peer data remains visible
in retrieval gaps. Historical valuation ranges and calibrated scenario forecasts
remain absent; these must not be invented to fill the reference template.

The actual existing UNH evidence rendered to one A4 page locally. 943 safe backend tests and 96 frontend tests pass; production build, Python
compilation and unchanged model-policy gate pass. PDF inspection confirms only
Calibri/Calibri Bold, black text, and no text outside the page. Production verified at `78652f8f6d9d006a9de3d7ea1e516825a5c60fa2`, Cloudflare
`9498f4ce-5fb2-4d14-894c-d29883bdf227`. Hosted index, bundle and service-worker
bytes match. Authenticated reads passed; unauthorized reads and invalid submissions
remain blocked. UNH v2 supplementation returned no gaps at
`2026-10-10T19:57:02.555767+00:00`; replay kept the same timestamp. Original
export bytes and saved report/thesis references remained unchanged. The actual
production HTML rendered to one A4 page with Calibri/black text and no clipping;
desktop/mobile iframe width equals scrollWidth (746px/353px). Mobile viewport
was restored. Mac agent remained connected. No paid research was run for QA.
User deliverable: Downloads/UNH-investment-map-v4.pdf and matching HTML/PNG.

## T141 / T142 — illustrated stock brief and public financial supplement

Implements an opt-in public financial supplement for visual assignments: five
annual SEC XBRL periods, issuer-verified inline-XBRL segment revenues, and a dated
Yahoo Finance quote with provider-defined multiples. New assignments default to
this visible choice; the selected window still governs event research. Existing
completed visuals can append a cached supplement through the authenticated
`visual-supplement` action without changing frozen inputs, original exports,
research claims, or thesis approvals. Retry is idempotent; no model calls are used
for supplementation. Public retrieval failures preserve research and are visible.

The SVG/HTML renderer supplies nine numbered panels, business and company
illustrations, five financial charts, source-linked views, valuation cards and
monitoring conditions. Calibri/black text and light fills follow user preferences.
Calculations require matching periods and accession numbers; invalid, future,
conflicting or nonfinite data are withheld. Intersegment sales are explicitly
non-additive. SEC receipt hashes and calculation inputs remain in the source
register. No claim of independently reviewed forward estimates is made.

The actual UNH saved report and public evidence were rendered as a one-page A3
PDF and inspected visually. Peer comparisons and calibrated scenario prices are
still incomplete and labeled as such; this release does not establish that the
full reference quality has been reached. Public data depends on SEC/Yahoo/network
availability; non-US or unsupported accounting mappings need attention.
937 safe backend tests and 96 frontend tests passed; production build, Python
compilation and unchanged model-policy gate passed. T142 verified at
`fd7b23280a8abd1962dad6270ca364d3c501ae23`, Cloudflare version
`4ef1728b-317f-4512-8b8b-f44a676d261d`: exact backend revision and hosted asset
bytes match. Authenticated APIs passed, unauthenticated access remained blocked.
UNH production public retrieval succeeded with no retrieval gaps; repeated
supplementation returned the same timestamp, original bytes and report/thesis
references remained unchanged. The hosted HTML was rendered to one A3 page with
only Calibri/Calibri Bold and black text. Desktop preview inspected; mobile iframe
368px width/scrollWidth has no horizontal overflow; viewport restored. Mac agent
continued running through deployment; unrelated pending catalyst sources remain.
T142 explicitly sets SVG chart labels to Calibri after PDF font inspection
found an SVG fallback; the regenerated PDF embeds only Calibri and Calibri Bold. No paid research ran for QA.

## T139 / T140 — visual brief repair

Replaces the coordinating assignment's generic first-two-fields boxes with a
source-linked editorial brief: paired competing views, recovery/pressure panels,
complete statements, broker-estimate labels, and explicit company valuation and
scenario/history gaps. Existing visual exports render from their saved report
without a model call or database mutation; `?render=original` retains the saved
original. Stock Analysis adds a sandboxed inline preview. No thesis was changed.

The actual UNH saved report was rendered offline to a one-page A4 PDF and inspected
visually using installed Calibri fonts, black text, and light fills. This verifies
that specific artifact, not arbitrary future report lengths. Long future claims
remain whole and may need more than one printed page. Missing company valuation
and financial history remain substantive evidence gaps. No paid QA research ran.
932 safe backend tests and 96 frontend tests passed; frontend build and unchanged
model-policy gate passed. T139 production revision and hosted bytes verified; desktop preview works. Mobile
inspection found nested panels squeezed the iframe; T140 expands it into a
full-width mobile overlay and aligns document reading order with section numbers.
T140 verified at `f025393f56eedd6a2c3061188be43975ee4d2d99`; Cloudflare version
`4e087b8a-15b4-40e2-9d3c-d49cef22d78e`. Backend revision and all hosted asset bytes
match. Authenticated production UNH HTML exactly matches the local renderer;
`render=original` retains the old export and the parent timestamp is unchanged.
Mobile preview fits at 390px (353px iframe content, no horizontal overflow),
desktop preview inspected, and viewport restored. Mac heartbeat healthy.
The follow-up passed 21 focused backend tests, 96 frontend tests and build.

## Start here

T134 repaired Mac delivery; T135 adds bounded source excerpts and overdue delivery visibility.
T136 repairs known-response recovery and reduces structured-output verbosity.
T136 is verified at `2bfc6257c395923647af5ba039c2fe61f0eddab2`. T137 Activity and
explicit thesis-quality recovery are verified at `27dafdfde7655343241cb3cf4cb4a986d60a953d`.
UNH completed all 12 stages, then its unsupported thesis group blocked handoff. Its
explicit two-stage repair completed with two supported thesis statements and the
other ten stages retained. Handoff then exposed legacy risks lacking triggerPoints.
T138 marks those missing legacy fields explicitly in the pending draft and corrects
Activity status grouping after production data verification. No further paid calls
were needed for the adapter repair. T138 is verified at `36cc9cdbfc506a89ec3b1d82095cf9bbb0d9d700`
with Cloudflare version `fd719525-2af3-47e6-b249-103c8a5b0966`. Hosted assets match locally built bytes;
928 backend and 96 frontend tests passed. Authenticated Activity succeeds; unauthenticated access
remains protected. Mac heartbeat is healthy. Desktop navigation and 390px mobile overflow checks passed.

UNH assignment `e998e805-0bd4-49ce-aafa-2af123e1aace` completed at 17:23 UTC October 10.
All 12 research stages are saved, with 66 supported fields and 171 requiring review.
Draft `5733d627-eedb-4b33-8628-0713f528272f` is pending, not stale, investorApproved=false:
five pillars, eight risks, seven explicitly marked legacy trigger gaps, six original source references.
The live thesis was not changed. The visual is saved and exportable; HTML metadata and coverage
warning were checked. Browser policy blocked local-file rendering, so no new visual-render claim is made.
Two restricted sources remain held; two eligible originals were excerpted with omissions recorded.
Activity shows the parent as Ready for investor review and opens UNH directly.
Other companies and legacy queued/attention jobs were preserved; their completion is not claimed.

- App: `https://charlie-deployment.tonydlee.workers.dev/?release=T138#view=activity`
- Backend: `https://equity-analyzer-backend.onrender.com/health`
- Repository: `/Users/tonydlee/Projects/equity-analyzer-backend`, branch `main`.
- Previous release: T132 / `66f67aa4`; T122 model policy remains unchanged.
- Local agent shares the model registry, reloads changed registry files between jobs, and reports its registry revision in its heartbeat.

Read `AGENTS.md` before changing anything. Preserve unrelated dirty and untracked files.

### T138 — current work versus review backlog

Production verification exposed legacy `needs_review`, `awaiting_approval`,
`proposed` and evidence-intake `submitted` statuses being treated as active.
Activity now classifies these accurately, keeps work unchanged for over seven days
under Older unfinished, and paginates visible rows. No jobs are deleted or marked
complete by this display change. Active rows are prioritized independently of
review-history volume. The Today snapshot prioritizes end-to-end assignments. Legacy risks without
triggerPoints are carried forward with an explicit missing-field note, preserving
original text/IDs and the untouched live thesis. Local adapter validation using
the actual UNH saved report and existing thesis succeeded without submission.

### T137 — central activity and bounded thesis-quality recovery

Adds an authenticated, read-only `/api/activity` inventory across saved research,
Mac collection, document processing and audio work. Active/attention records are
selected independently of recent completions, so old stuck work stays visible.
Parent assignments suppress their report/collection child duplicates. Payloads,
source bodies and credentials are not returned. Partial source failures and caps
are explicit. Activity is in the main navigation; Today shows a compact snapshot.
Desktop/mobile layout uses the existing workspace theme, with status filters,
search, elapsed times, Mac reporting status and company/workspace links.

The live UNH review found unsupported thesis fields. The matching-source gate is
unchanged. Explicitly resuming that specific quality failure retries only the first
author/reviewer pair, within the existing retry bound; it preserves old output in
`qualityRevisions` and all other completed groups. It may add two paid calls and
is never an automatic unbounded quality loop. Author guidance now favors one narrow
proposition and a source-first conditional thesis over compound claims.

The existing collection heartbeat remains every 15 minutes; its expired build
extension was removed. Empty local queues no longer count as proof that cloud
requests were delivered. Keep the Mac awake, Codex running and AlphaSense signed in.

Validation: 925 safe backend tests, 96 frontend tests, production build and unchanged
model policy. Synthetic desktop/mobile Activity checks passed, including ticker
shortcut propagation. Production verification is still required.

### T136 — bounded response and known-outcome recovery

The live UNH first author response reached its unchanged 10,000-output-token cap;
usage recorded one call at $0.5359, with zero completed report stages. Tightened
field/quotation lengths and populated-field guidance within the same six author
and six reviewer stages, same model and same token ceilings. Confirmed provider
returns (output cap/invalid JSON) now have a distinct known failure receipt; network
uncertainty still requires explicit retry acknowledgement. Resumes count retries
against the existing bound. Returned structured JSON is persisted before schema
validation so a validation repair can reuse it without another paid request.
Tests distinguish known failures from timeouts and prove no rebilling on repeated
validation failure. Mac report timestamps now explicitly identify UTC.
Live UNH remains the same authorized assignment/report, not a new QA research run.

### T135 — source context and stalled-delivery visibility

The live UNH assignment verified six exact-byte cloud originals (one conference,
one company release, four brokers); two more originals are held locally because
their disclosures explicitly prohibit AI input. All 57 broker result titles and
15 release titles were screened; presentation search was empty. Full-text review
of all matching results is not claimed. The six-source extraction was 187,848
characters, exceeding the existing 160,000-character ceiling before model stages.
Stock Analysis now fairly shares the same context ceiling across exact front/back
excerpts of longer sources, retaining smaller sources complete. Original hashes
remain frozen; supplied-text hashes, included ranges, omitted counts and coverage
warnings are saved and exposed in the report and derived drafts. This is partial
source coverage, not exhaustive document review. Per-document extraction/OCR
failures still stop safely. Other research workflows keep their existing bounds.
No model, output-token cap or call count was increased. Existing frozen source
packs are not modified on resume.

Undelivered commands older than five minutes and collection snapshots older than
three minutes now show actionable nonblocking warnings, which clear on recovery.
Checks: 914 safe backend tests, 93 frontend tests, production build, unchanged model
policy; local extraction of the actual six eligible originals fits 159,999 supplied
characters. No model QA run was launched. Resume the existing authorized UNH job
only after deployed revision verification; preserve its deterministic report ID.

### T134 — Mac research-assignment delivery repair

UNH assignment e998e805-0bd4-49ce-aafa-2af123e1aace stalled before collection:
the LaunchAgent uses system Python 3.9 without Flask, while the collection manager
imported its planner from the Flask coordinator. The exception was logged only at
debug level; healthy heartbeats did not prove command delivery. Moved validation
to a standard-library-only shared module and made collection-sync failures visible
at warning level. Regression validation must include Python without site packages
and the actual LaunchAgent interpreter, not just the repository virtual environment.
The existing UNH command was replayed idempotently through the normal sync path;
its receipt now points to queued request bb20d70d-f5fe-4b66-a440-6f3ac38b7142.
Collection/research completion is still pending, not validated by that receipt.

### T133 — one end-to-end research assignment

Stock Analysis takes ticker/date range/output choices and coordinates managed
AlphaSense collection, iCloud STOCKS handoff, exact-byte cloud imports, the existing
bounded Stock Analysis engine and saved source-linked drafts. Stable child IDs,
PostgreSQL ownership, local cancellation tombstones and frozen source/baseline
checks protect restart and duplicate dispatch. It advances on Mac heartbeats even
when the browser page is closed. Existing policies and live theses are preserved.
Output defaults are editable. Summary note, stock summary and compact draft visual
share the full report; a thesis draft/update goes to the existing pending-review
inbox. Thesis updates are additive evidence proposals, not automatic reconciliation
or approval. Partial outputs remain accessible after a later failure.

Dependencies remain Mac awake/online, running Mac agent, scheduled Codex worker,
signed-in Chrome/AlphaSense, source permission/selection, and configured model
budget/key. Unknown paid outcomes require explicit retry acknowledgement. At most
eight selected originals; no exhaustive-market or fresh-consensus claim. See
`docs/research-assignments.md` and the updated collection worker runbook.

Synthetic validation covers actual stock worker to actual thesis inbox with a
mock model, temporary SQLite collection/import/cancel/replay and disposable
PostgreSQL recovery/baseline/hash/duplicate tests. Desktop/mobile checks at
1440/390/320px cover submission, progress and stop with intercepted API calls.
907 safe backend tests and 93 frontend tests passed; production build and unchanged
model-policy gate passed. Additional focused reruns cover final draft rendering.
No new live collection, paid research, thesis approval or portfolio mutation was
performed for QA. Render recovered from a transient rollout 502 and reports
`d0cbd5283cfb51c378f603ad8a222d71f8351d8c`. Cloudflare deployment
`c694081d-117e-477c-b783-c1dcbfa92198` serves byte-matching T133 HTML, bundle and
service worker from 13 whitelisted assets. Authenticated assignment/default reads
returned 200, unauthenticated access 401, invalid empty submission 400 before
dispatch. The Mac agent was restarted after zero active pipeline/collection checks;
RunAtLoad/KeepAlive remain true, recent stderr had no errors and the post-restart
heartbeat was healthy (12.4 seconds old at verification). Live user-authorized
AlphaSense-to-generated-deliverable acceptance remains outstanding; no paid QA
assignment was launched.

### T132 — automatic originals into Stock Analysis

New collector-approved STOCKS handoffs now enqueue exact-byte cloud imports.
`collection_original_sync.py` provides durable retry/lease state, agent-authenticated
non-overwriting imports and hash receipts. The Mac processes three per manifest
cycle; collection snapshots expose the last 100 records and Stock Analysis shows
status/failures with snapshot time. No paid research or thesis changes are triggered.
Validation: 895 safe backend tests and 93 frontend tests passed; production build
and unchanged-model policy gate passed. Synthetic browser checks at 1440/390/320px
verified queue failure visibility and no horizontal overflow. Render health verified `66f67aa4bb4c927e059886b6c19039e0b7b2f2ec`; Cloudflare
`bb214e10-3b92-402f-a1d5-26b281d1fca3` serves matching T132 bundle/service worker.
The six user-authorized SYK originals have exact-hash import receipts and all six
are eligible in the live Stock Analysis picker. No Stock Analysis generation was
started. The Mac agent was restarted with zero active pipeline jobs; its existing
startup imports may delay the first normal polling cycle.
Only explicitly replayed older handoffs are backfilled; CATALYSTS retains the
existing command import path. See docs/stock-analysis.md for dependencies/recovery.

### T131 — native Stock Research Studio

Stock analysis is a new investment-case workspace tab with Snapshot, Deep research
and Update thesis modes. The supplied Studio schema/doctrine now run through
Charlie's durable frozen-source worker in a separate stock_analysis_runs ledger.
Reports capture canonical company ID, case baseline, prior report, original hashes
and field-level citations. Six structured generation/review pairs checkpoint before
paid calls. Source changes and wording changes are compared separately; no thesis
breaker or thesis edit is automatically accepted. Draft handoff remains unsaved until
the investor reviews and saves it.

Nine-panel source-linked HTML infographics are rendered without an image model and
saved idempotently in existing Studio storage. Comparable positive historical series
have conservative charts with readable labels and bounded horizontal scrolling; unavailable or unresolved fields remain gaps. Analyst
figure review is required before saving a visual. Model review is not factual proof.
No new secrets or model defaults. Current source-pack bounds and manual restart/retry
rules are retained. Legacy Deep Research and Committee remain available.

Validation: 885 safe backend tests, 93 frontend tests, production build and model
policy gate passed. Disposable PostgreSQL tests cover worker/storage/restart and
synthetic browser checks at 1440/390/320px cover report generation, evidence,
comparison, visual persistence and unsaved draft handoff without page errors or
overflow. No paid research or production case saves were run for QA. Real-source
acceptance, licensed consensus feeds and live web retrieval remain outstanding.
See docs/stock-analysis.md for scope and recovery. T130 first integrated the feature;
T131 keeps chart labels readable with bounded horizontal scrolling on narrow screens.
The real built application route and chart rendering also passed at 1440/390/320px.
Render reports `07a5a3b590acb4f92df0b3bbd80af8fd02a493e5`. Cloudflare deployment
`f2282ddc-3fd5-403d-992f-dc7b727d1b7c` serves byte-matching T131 bundle and service
worker, and release HTML references the versioned T131 bundle. Live authenticated
SYK listing returns 200 with 16 sections, unauthenticated listing 401, and invalid
empty submission 400 before model execution. No production report or case was saved
for validation. Audio/pipeline checks found no active processing; the unchanged
September 21 legacy Summary Lab running entry was preserved. Mac agent is healthy
with unchanged model registry `e372116305335f31`; no restart was required.

### T129 — Explain upload connection handling

Explain dispatch, status polling and follow-ups now use the app API proxy, avoiding
an unnecessary direct cross-origin backend connection. Dispatch is asynchronous,
so the old long-request timeout rationale does not apply. Network failures now
preserve attachments and describe uncertain submission without automatically
retrying a potentially paid POST. Oversized uploads, unavailable backend responses
(including HTML) and expired sessions show actionable errors. Initial polling stops
on terminal client errors instead of waiting twelve minutes for an expired job.

Regression tests use synthetic screenshot payloads and simulated network/HTTP
failures; no paid explanation was run. The reported original browser failure was
not reproduced; direct backend CORS preflight was healthy during diagnosis.
Validation: 876 safe backend tests and 90 frontend tests passed; production build
passed. Live authenticated empty-input submission through the hosted proxy returned
400 before any model call. Render recovered from a brief rollout 502 and reports
`3bfbb1f081b46eb28ed8c8fd351016f56ce2364f`. Cloudflare
`05cf4a19-adb7-44d1-8038-7c67013422f2` serves T129 with byte-matching
versioned bundle and service worker. Unversioned bundle remained intermediary-cached;
the release HTML uses versioned URLs. Mac agent unchanged; no restart required.

### T128 — historical balance sheet and investment committee

Operating scenarios now accept optional fiscal-year-end cash and total debt, with
explicit definitions, manual references or reviewed-source receipts. Both use the
model year/currency; net debt is computed only after scope comparability is confirmed.
Zero is supported; negative cash/debt are rejected. Forecast debt assumptions are
unchanged. New saves and previews recheck original permissions/hashes and linked
value/year/currency/definition; historical exports preserve receipts.

Committee is a separate workspace tab and durable `investment_committee_runs`
ledger, using the existing bounded research worker infrastructure. Five first-pass
roles (lead, upside, downside, accounting/evidence, valuation/expectations) see only
the same frozen originals and case, not other role outputs. Five evidence checks,
one linked challenge round and one lead response follow (up to 12 calls, 6,000 output
tokens each, plus explicit retries). Source text remains bounded to 160,000 characters
and eight originals. Same configured research model and monthly budget checks;
usage is recorded as investment-committee. These are roles of one model, not
independent humans. Lead responses are unverified draft interpretations; original
dissent remains visible. No automatic case changes or approval controls exist.

The shared worker now checks original hashes as well as permissions before calls.
Submission identity, per-ticker unfinished-job exclusion, database worker ownership,
pre-call reservations, saved stages, stop/resume and unknown-outcome acknowledgement
apply independently to each ledger. Interrupted jobs require explicit resume; there
is no automatic paid retry. Baseline drift is flagged; completed runs are immutable.
Committee IDs cannot be used as research receipts or proposal handoffs. Exports
preserve partial state, source hashes, dissent, challenges and unaccepted responses.

Validation: 876 safe backend tests and 87 frontend tests passed, with Python
compilation and production build. Synthetic browser checks at 1440/390/320px cover
cash/debt source linking, net debt, confirmation reset, committee findings, dissent,
source hashes and export; no overflow or page errors. Model-policy gate passes with
no protected defaults changed. Render recovered from a brief rollout 502 and reports
`72743fa21ddb2eb060d7dd42c7364f19c1382d43`. Cloudflare
`9665d04f-c122-4be1-bba7-e96f923a1af5` serves byte-matching T128 bundle/service
worker. Live authenticated committee listing confirms five roles and the new schema;
invalid submission returns 400 and unauthenticated listing 401. Synthetic nonpersistent
preview verifies historical net debt 200.00 and unchanged 21.95 share value; missing
scope confirmation returns 400. No paid committee or live investment-case saves
were used for QA. Predeployment audio/pipeline/SYK research checks found no active
jobs; the unchanged September 21 legacy Lab row was preserved.
Mac agent and model registry unchanged. Next: user-selected real-source acceptance
and comparison with the existing single-reviewer research on identical originals;
additional financial metrics, signed source observations and deeper sector templates.

### T127 — itemized EBITDA reconciliation

An optional bridge now records a signed starting EBITDA, its definition/source,
and up to 20 signed adjustments with source/rationale and recurrence classification.
Decimal arithmetic must exactly reconcile to the positive historical EBITDA used
by the operating model. Duplicate names, missing references, zero/nonfinite
amounts and mismatched totals fail preview and save. Calculated totals are replaced
on the server, not trusted from the client. Existing valuation formulas are unchanged.
Manual references do not constitute verified source receipts or GAAP reconciliation;
recurring/uncertain adjustments remain visible with a sustainability warning.
Edits reset confirmations and hide stale results. Saved exports retain the bridge.

Validation: 868 safe backend tests, 84 frontend tests, Python compilation and
production build passed. Synthetic real-component browser checks at 1440/390/320px
cover signed arithmetic, confirmation reset, mismatched totals, removal and layout.
No paid research or live case writes were used for QA. Render recovered from a
brief rollout 502 and reports `e4b40b7700d1096b769dd1eeafd0630ba300c1a7`.
Cloudflare `9e4c2aa8-f6b2-4da7-a32d-c1704073f6a9` serves T127 with byte-matching
hosted bundle/service worker. Authenticated nonpersistent synthetic preview verified
180 + 20 = 200 and unchanged 21.95 share value; mismatch returns 400, no auth 401.
Predeployment audio/pipeline checks showed no active jobs; the unchanged September
21 legacy Lab running row was preserved. Mac agent unchanged; no restart required.

Downloads access was verified on October 7 after the investor enabled it. Fifteen
permission-only requests (DGX, DHR, DLR, DOV, ELV, ETN, GD, GILD, HCA, HON, HST,
HUM, IDXX, IQV, LH) were resumed as queued with frozen windows/progress intact.
This is queue recovery, not completed collection. Issuer-mismatch and other pauses
remain for separate verification. Next: broader source-linked financial observations
and independent committee review, plus a user-selected real-source acceptance pack.

### T126 — industrials / medtech historical EBITDA baseline

The investor selected industrials/medtech as the first model expansion. Operating
scenarios now optionally accept positive consolidated base-year EBITDA, a source
reference and explicit historical/forecast definition comparability. Decimal
calculations show historical EBITDA margin, target-minus-historical margin in
percentage points and total (not annualized) EBITDA growth over the forecast.
Existing EV/EBITDA valuations and saved models without a baseline are unchanged.
This is not GAAP-to-adjusted reconciliation, a loss/recovery model, or automated
financial extraction. Meaning and comparability remain analyst attestations.

The existing reviewed-passage flow now supports EBITDA as well as revenue, with
separate receipts. Linking EBITDA requires the model year/currency to match and
sets its definition; changing value/year/currency/definition invalidates the link.
Preview and each new save recheck source permission/hash and derive receipt fields
on the server. Exact save retries replay the existing revision. Historical restore
retains the receipt without re-certifying current availability. Parenthesized
numbers are excluded from positive-number candidates rather than turning losses
into positive EBITDA. Unlink keeps the value as a manual input. Saved investment
map exports preserve both evidence receipts and the historical comparison.

Validation: 864 safe backend and 83 frontend tests passed; synthetic real-component
browser checks cover 1440/390/320px, arithmetic, stale-result hiding, definition
confirmation, evidence link/unlink and no page errors/overflow. No production
cases or research were saved, approved or generated for QA. Python compilation and production build pass. Render recovered from a brief rollout
502 and reports `6d87a60ba9f6fa871c741774c1aff3eb2228954e`. Cloudflare
`fe8baa60-474b-40d8-a370-0cd9b02688e2` serves byte-matching T126 bundle and
service worker. Authenticated nonpersistent synthetic preview returns 20% base
margin, 21% total EBITDA growth and unchanged 21.95 share value. Invalid evidence
returns 400; unauthenticated access returns 401. No active audio/pipeline jobs
preceded deployment; the unchanged September 21 legacy Lab row was preserved.
The Mac agent is unchanged and was not restarted. Next: explicit reported-to-adjusted EBITDA reconciliation and
broader financial observations, followed by independent committee review. A real
user-selected acceptance pack and macOS Downloads access remain outstanding.

### T125 — saved credential recovery

Automatic Summary Lab and legacy Improved-note recovery now prefer the server
Anthropic key and fall back to the existing saved Settings `apiKey`. The lookup
runs each sweep, so rotation/removal takes effect without a restart. It does not
persist keys on jobs or change eligible jobs, models, checkpoints, ownership,
concurrency or retry limits. Missing keys start nothing; database lookup failure
leaves jobs intact and is logged by exception type only.

Validation: six synthetic credential/recovery regressions, 860 safe backend tests
and 82 frontend tests passed. The broad suite still emits existing mocked Lab
worker exceptions from incomplete SQL fixtures; no live provider work was run.
Python compilation and production build passed. Render reports `14dd0278b08b04ad4ff3160cacb6b1af1d2e166a`; Cloudflare `b5e0eadd-175b-41ba-87b1-dad622af2471` serves byte-matching T125 bundle and service worker. No originals or research were modified. Downloads access remains denied
by macOS; restore Codex Files and Folders permission before resuming collection.
Next: complete a user-selected real-source acceptance journey, then broaden typed
financial observations/accounting reconciliation and sector templates before the
independent committee. Collection failure is not successful empty coverage.

### T124 — local assistant thesis handoff

`thesis_handoff.py prepare` captures the live baseline and inventories a source folder
into a private workspace outside watched source folders. The assistant reads selected
originals and writes the draft; `submit` validates, freezes the exact package before
upload, reads back its fingerprint, and saves a direct review receipt. Uncertain
uploads retry idempotently; changed baselines/sources block fresh submission. A local
file lock prevents simultaneous submission in one workspace. No approval or model
endpoint is accessible through this helper. Credentials use the existing Mac agent
convention and only the fixed production origin; redirects are refused.

`?thesisDraft=UUID` selects a specific review independently of the latest-100 list and
survives reload and app hash routing. Investor approval remains explicit. The UI and
AGENTS.md explain the assistant path; ordinary chats without local access retain the
manual file workflow. See docs/thesis-imports.md for recovery and dependencies.

Validation: 853 safe backend tests plus a new passing helper/disposable-SQL integration
test, 82 frontend tests, compilation and production build
pass. Synthetic browser/disposable SQL checks cover reload of the exact selected draft
and built-shell direct links at 1440/390/320px, without JavaScript errors or overflow.
The real SYK handoff preparation discovered an already approved draft; no duplicate
was submitted and no live thesis was changed. No paid model calls or original uploads.
Deployment verified: backend health reports `6b6d63c5cb53b718cce80a3d7340b9107f409411`.
Cloudflare deployment `fc3b6b42-5e99-4648-8f2c-040c9a8fa97f` serves T124 with matching
hosted bundle and service-worker bytes. Authenticated draft list/preparation return
200 and unauthenticated requests return 401. Only whitelisted assets were deployed;
active audio jobs were zero beforehand. The local agent was unchanged. A brief backend
rollout interruption recovered before final verification. SYK's existing approved
review matches the full-source draft's four research sections; no duplicate submitted.
Future requests: ticker + accessible source folder + research instructions, then investor
review/approval through the returned link. Requires the configured local Mac assistant.

### T123 — external thesis draft import and review

Companies → Import & review thesis (also linked from the Thesis toolbar) offers
Prepare for ChatGPT → Import draft → Review changes → explicit investor approval.
Preparation exports the current detailed thesis and a version fingerprint. JSON
imports support new names and upgrades, including the earlier proposed-v1 SYK file.
A durable inbox keeps pending/approved/dismissed drafts and source/provenance metadata.
Complete before/proposed sections show removed items, with readable desktop/mobile
layouts in black Calibri. References and supplied hashes are not certified originals.

Approval checks the unchanged baseline, then saves the native detailed thesis,
restorable history, evolution snapshot and idempotent receipt in one transaction.
Duplicate uploads reopen the same review; duplicate approvals replay the receipt.
Concurrent edits block stale approval; failures leave drafts recoverable. No model
calls or automatic downstream research, scorecard or report generation occur.
Full/condensed theses, scorecards and other derived outputs remain separate, with
an explicit warning to review/update them. Existing API execution is unchanged.
See `docs/thesis-imports.md` for format, lifecycle, dependencies and limitations.

Validation: 846 safe backend tests and 81 frontend tests passed; focused tests use a
new disposable PostgreSQL cluster (never the existing or production database) to
exercise restart, concurrent uploads/approvals, conflicts and forced journal rollback.
The browser flow passed with synthetic research and disposable SQL, including restart,
retry and conflict screens, plus the actual built app shell at 1440/390/320px.
Python compilation and production build pass. The private SYK JSON passed local format
validation; no real thesis was imported or approved for QA. Release verification is
recorded below.

Deployment verified: Render `/health` reports
`b27fb44db7dfc749e77c86c3eb4f9fb2ff8bd2c3`. Cloudflare deployment
`b9e0f3d3-2a3c-43d7-b291-ee127a7d013a` serves T123 with matching hosted
bundle and service-worker bytes. Authenticated draft listing and SYK preparation
return 200; both reject unauthenticated requests with 401. SYK preparation reports
initial mode; the production inbox is empty. No real draft was imported/approved,
no original was uploaded and no paid model QA was launched. Active audio jobs were
zero before deployment. Only whitelisted assets were uploaded. The local agent was
unchanged and did not require restarting. Next user action: import the full-source
SYK JSON, review it and approve explicitly in Charlie when satisfied.

### T122 — reviewed model defaults and recurring maintenance

`model_registry.json` centralizes primary backend/Mac workflow defaults, picker
choices, request settings, text prices and announced retirement dates. Sonnet 5.5
runs routine work and Lab checks with no up-front thinking (`between_tools`, high
effort); GPT-6 Luna handles bounded OpenAI validation/fast fallback with reasoning
off. Opus 4.6 stays the research/composition default. Opus 5.5 and GPT-6.1 Sol are
optional choices. Existing saved preferences and environment overrides stay pinned.
Browser recap/direct analysis obtains its settings from the authenticated API.
OpenAI fallback now sends native PDF parts instead of discarding the source.

Settings → AI models shows the deployed policy, sources, changes, retirement
notices and durable maintenance check status. Unknown ledger prices are NULL and
flagged separately; new shared adapter/Lab usage includes cache accounting and
registry revision, including GPT-6 long-context pricing. This remains an estimate,
not a complete invoice for tool fees, images, browser-direct or all Mac/helper calls.
Lab checker identity is checkpointed; partially checked legacy runs retain their
old checker. Known retired selections stop rather than silently remap a pinned job.

A daily Codex heartbeat `charlie-model-maintenance` is ACTIVE in the existing chat.
Its exact procedure is in `docs/model-maintenance.md`. It checks official sources
and account catalogs, documents migration evidence, applies the offline cost and
compatibility gate, runs safe tests and deploys eligible routine upgrades. Protected
research/image defaults or uncertain price/quality changes require attention. It
needs this Mac, Codex, network and deployment credentials; it is not a Render cron.
Unchanged checks only update the durable status, with no unnecessary deployment.
Interrupted releases resume from their recorded stage. No paid research QA is allowed.

Validation: 836 safe backend unit tests, 78 frontend tests, Python compilation and
production build pass. Real SDKs were exercised with synthetic HTTP responses for
Sonnet thinking options and OpenAI PDF/reasoning parameters. Policy tests reject
missing evidence, increased cache/token costs and protected research changes.
Synthetic panel checks at 1440/390/320px verify layout and error visibility.
No paid model quality evaluation, research approval, original-file edit or email.
Deployment verified: Render `/health` reports
`1f5db725e165f8fe54bba8a84038a480a9cfb607`; Cloudflare version
`362b7d36-7c08-4157-ba8f-000948eafbb1` serves matching bundle bytes and
`20261005-122` service worker. Authenticated model policy, picker, Lab default and
usage endpoints return 200; unauthenticated policy/picker requests return 401.
The deployed registry is `e372116305335f31`, with Sonnet 5.5 request options
confirmed and Opus 4.6 retained. The initial maintenance report is persisted.
The Mac agent was restarted; its heartbeat reports that same registry revision,
and its stderr has no recent traceback. Its separate Python 3.9 / Anthropic 0.86
runtime passed a synthetic request-serialization check (backend/dev SDK is 0.96).
No current transcription/pipeline jobs were active at rollout. One legacy v3 Lab
run has been labeled running since September 21 with no updates; it was preserved.
The October 23 GPT Image 1 / o4-mini retirement choices remain attention items;
there is no approved automatic image/agent replacement with proven equal task cost.

### T121 — Meeting Notes

Adds a separate shorthand Meeting Notes section to original Summary and Summary Lab.
The shared prompt in `meeting_notes.py` preserves substantive coverage, figures, qualifiers,
attribution and open questions while using fragments, bullets, familiar abbreviations and
occasional arrows. It forbids invented first-person participation, unsupported mental-state
claims, external legal corrections and converting uncertainty into certainty. The supplied
CI notes were used as a style reference only; no private source bodies are committed.

Original paste/document/audio/YouTube/podcast generation persists `meeting_notes` through
an additive schema migration. Existing rows are not backfilled. An unavailable extra pass
leaves the other sections intact; the saved Summary offers Generate Meeting Notes, which
runs only this section from saved source text. Its transaction advisory lock rejects concurrent
submissions and reuses existing output after a successful retry. A backend failure after a
model response but before commit can still require another model call; no exactly-once
provider guarantee is claimed. Existing clients omitting this field do not erase saved notes.

Lab v5 adds this section to source review/revision/checkpointing and all section actions.
Korean-only output includes Korean Meeting Notes; English/bilingual use English notes.
Older Lab runs retain their existing section plan in the UI and are not silently regenerated.
An older interrupted Lab run still follows the existing version guard (start a new experiment).
Both workflows support section copy/email/iCloud Word and full-document/bulk exports.
Note typography is black Calibri with fallbacks. Model usage increases by one original
composition pass and the Lab's additional draft/check/revision passes; no paid QA was run.

Validation: 824 safe backend unit tests, 76 frontend tests, Python compilation and production
build passed. Mocked browser checks cover Summary/Lab display at 1440/390/320px, no
horizontal overflow or page errors, and the saved Summary section-only generation button. Synthetic tests cover source input, empty provider output, SQL parameter
shapes, isolated export, legacy compatibility, section-only retry, concurrent requests and
Lab checkpoint reuse. Real generated-note quality remains for a user-directed source run.

Deployment verified: backend health reports `f568654ff7350e51bfefca27c2380a096d25a333`;
Cloudflare deployment `5f629f48-b15d-4098-a9dc-867ccf414eab` serves T121, matching
the local bundle hash and `20261002-121` service worker. Authenticated Summary listing
returns 200 with the new field on all 443 existing rows. Missing-summary section generation
returns 404 without a model call; unauthenticated requests return 401. Zero active audio
jobs were reported before deployment. No existing sources regenerated, emails sent, or
production note content modified for QA.

### T120 — revenue observation → operating model → case revision

Operating scenarios can select a printed number from a completed same-ticker
Deep Research run's supported reported-fact passage. `financial_observations.py`
rechecks exact passage identity and original content/permission, preserves the
printed token, converts units/thousands/millions/billions to millions, and requires
explicit analyst confirmation of issuer, consolidated annual revenue, fiscal
year, currency, accounting basis and original page/section. This is not automatic
financial-statement extraction, accounting reconciliation or an independent
verification of metric meaning. Guidance/estimates/unresolved claims are excluded.

The revenue amount, year and currency populate an unsaved model. A server-derived
receipt retains research/claim/source identities, excerpt, original/extraction
hashes and the specific checks. Preview and save recheck source permission/hash
and reject mismatched model revenue/year/currency. New case saves recompute the
receipt; forged client provenance is discarded. Exact retry receipts replay
without duplication. Historical restoration retains historical evidence without
claiming current source availability. Unlink is explicit and keeps the number
as a manual input. Existing models without this optional field remain compatible.

The in-app **Ticker-to-case workflow & test guide** explains all nine steps,
expected states, paid actions, recovery and current limitations, and downloads a
black Calibri HTML guide. Its isolated synthetic calculator check uses only the
nonpersistent preview endpoint, checks known outputs and zero-share rejection,
and never saves company data or calls a model. The same guide is checked in at
`docs/charlie-ticker-workflow.html`. Revision history now exposes operating-model
metadata alongside existing scenario/signal/evidence data.

Validation: 816 safe backend tests, 75 frontend tests, Python compilation and
synthetic browser flow. Browser checks cover source selection, exact token/unit
conversion, receipt rendering, valid arithmetic, stale-link rejection and the
isolated guide check; no overflow at 1440/390/320px and no console errors. Tests
cover changed/restricted/missing originals, unsupported claims, wrong ticker,
forged receipts, duplicate saves, unit/period mismatch and historical restoration.
No real research/observations/cases were created or accepted for QA. Production
build passes. Render health reports `b53d4e22f7cacfb2cd6468d9890bb20ce69d9ee7`;
Cloudflare deployment `ba2fcdd7-ef1d-4c31-a493-ae13f2d47615` serves T120 with matching
hosted bundle hash and service-worker version. Live ticker entry and guide-to-model
navigation passed. The hosted guide's isolated calculator check passed, including
zero-share rejection. Authenticated missing-evidence input returns 400 and the
unauthenticated observation endpoint returns 401. Full evidence attachment/save
was tested with hermetic synthetic API fixtures, not a real production case.
Paid research generation/quality was not exercised.

Next: richer typed metrics and accounting reconciliation, sector templates,
then bounded committee review against frozen research/case/model references.
Full paid research quality still needs legitimate investor-directed research;
synthetic checks are not real-source validation.

### T119 — empty operating-model workspace

Live T118 UI verification caught a null preview access when no model existed.
The guarded preview lookup now supports opening an empty case and removing a
model from the unsaved draft. A real JSX rendering regression covers empty,
newly added and removed drafts. No saved case data was affected.

Verified production revision: `882bbbe6145b39a42cc6db29bb10d580ad2ffff4`.
Render `/health` reports this revision with PostgreSQL healthy. Cloudflare version
`692a8a91-9f13-485b-b39f-fd4f154377db` serves T119; hosted bundle SHA-256 matches
local `dist/app.js`, and service worker is `20261001-119`. The hosted full app
successfully opened AAPL's empty Operating scenarios tab, added an unsaved model,
and removed that draft. No case was saved. 72 frontend tests and production
build pass; unchanged backend last passed all 808 tests for T118. Only whitelisted
assets were uploaded. No paid research or production data mutations used for QA.

### T118 — deterministic operating scenarios

Investment cases → Operating scenarios adds an optional EV/EBITDA model with
analyst-entered revenue CAGR, EBITDA margin, valuation multiple, net debt, other
senior claims, nonoperating assets and diluted shares. Shared currency, millions
and fiscal-year boundaries are explicit. This first template requires positive
EBITDA; it is not appropriate for banks, insurers, REITs or recovery models.
Existing EPS/P-E sensitivities remain unchanged in Current thesis.

`operating_model.py` validates and computes with Decimal; no model/provider call
is used. `/api/research/operating-model/preview` is nonpersistent. Case saves
recompute outputs, ignore client-supplied calculated values, and freeze normalized
inputs and `ev-ebitda-v1` results in the same immutable investment-case revision.
Source references remain manually entered and unverified. Changes invalidate
proposal context hashes and hide stale draft previews. Investor explicitly saves.

Snapshot, historical comparison and HTML investment-map exports include the
selected revision's scenario inputs and outcomes. Sensitivities perturb base
EBITDA and multiple independently. Reverse EBITDA holds the equity bridge and
multiple fixed; it is not observed consensus. Negative equity is explicitly
floored at zero and flagged, not represented as a negative share price or a
restructuring forecast. No probabilities, dividends, FX or discounting included.

Validation: focused arithmetic, reverse bridge, source-definition requirements,
unit/period rejection, negative-equity handling, preview purity and immutable
input normalization tests pass. 808 backend tests and 71 frontend tests pass;
synthetic 1440/390/320px checks cover editing, calculation, stale-output exclusion,
save payloads, invalid periods and overflow. No production models/cases or paid
research were created for QA. T118 backend health matched `5f7e981` and hosted
assets matched the build. Live nonpersistent arithmetic returned the expected
21.95 synthetic share value; the empty UI issue is fixed in T119 above.

Next: reconcile source-extracted typed observations before treating any model
input as verified; add sector-specific templates, then bounded committee review
against frozen research, case and model revisions. Real-source research quality
validation still requires an authorized user-selected pack, not paid testing.

### T117 — scheduler database-driver compatibility

Startup verification of T116 caught SQLAlchemy's newer default PostgreSQL driver
trying to import uninstalled psycopg v3. The scheduler now explicitly selects
Charlie's installed psycopg2 driver for generic PostgreSQL URLs, preserving
credentials and connection options. Other explicit drivers remain unchanged.
An isolated test verifies URL preservation without importing the app, connecting
to a database or starting any scheduled work. Frontend assets match T117.
Verified October 1, 12:52 UTC: Render `/health` reports
`f8a9f54adfaafa2252ace95d9cf3ca61bc3a4e57`; its startup log confirms
"Media tracker scheduler started". Cloudflare version
`c03418a5-8f61-4eb7-8980-032ec6f5c8da` serves T117. Hosted app bytes match
the local bundle; the service worker matches. Authenticated research listing
works through the Worker proxy. Live read-only navigation reaches Deep Research
and correctly disables submission with no selected originals. Full research
execution and generated report quality have only synthetic validation so far.

### T116 — durable source-backed Deep Research

Investment cases → Deep Research selects up to eight permitted stored originals,
freezes their byte hashes and the exact case baseline, and saves 22 structured
sections in six bounded model calls followed by six claim-review groups. Exact
passage matches are checked deterministically; model support review remains
separate from fact/interpretation classification and investor approval. Missing
coverage and unresolved claims remain visible. Source permissions are checked
before every stage. No web collection or paid QA is performed by this workflow.

PostgreSQL checkpoints precede every provider call. Duplicate submissions reuse
an ID, worker ownership prevents duplicate execution of a run, and uncertain
provider outcomes require an explicit paid-retry acknowledgement (bounded to
three such retries). Completed stages survive restart; recovery is explicit.
Stopped/partial runs remain readable. No automatic provider retries or fallback.
Full HTML reports retain unresolved claims; compact investment maps omit them.
Both exports identify source hashes, research revision and case baseline.

Completed research hands its originals to the existing reviewed thesis proposal
workflow with a durable researchRunId. Changed originals or case baselines block
that handoff. Initiation can prepare an unsaved case draft; the investor must
review and save it. Research completion never accepts a note or thesis change.

Render's prior build failed because floating TradingAgents HEAD required Google
SDK v2 while Charlie uses v1. Freeze TradingAgents 0.5.1 at its release commit and
langchain-google-genai 4.2.0. A clean dependency resolution dry run passed locally;
Render deployment must still be verified. No current environment was upgraded.

Validation: 802 safe backend tests and 69 frontend tests passed; isolated API
fixtures cover idempotency, restrictions, stale baselines, stop/recovery and
immutable completion. Synthetic browser checks at 1440, 390 and 320 px cover
selection, submission, recovery controls, source inspection, initial-draft
handoff and unresolved export exclusion. No paid or authenticated live model
run was used. Backend revision `4bbb545` is live and authenticated research listing returns
22 sections; unauthenticated requests return 401. No live research was started.
Frontend publication is bundled with the T117 scheduler compatibility fix.

Next: typed financial facts and a deterministic scenario engine, then bounded
committee synthesis and monitoring. Automatic issuer resolution, complete
historical/consensus coverage, cross-report reconciliation and simulation are
not implemented by this increment. See `docs/integrated-investment-workspace.md`.

### T115 — saved company Snapshot foundation

Research desk → Investment cases & portfolio now opens a Snapshot of the selected
company's saved investment case. It shows thesis, expectations, variant view,
change conditions, assumptions, current-wording excerpt links and missing case
fields. Historical snapshots and explicit earlier-revision wording comparisons
share existing immutable case history. HTML investment-map exports retain the
selected revision, evidence wording, uncertainty labels and black Calibri text.
Update thesis leads to the existing source-selection and reviewed-proposal flow;
it does not submit research or accept changes. A successful case save stays
available to Snapshot even if the subsequent history refresh fails; unavailable
save dates are explicitly labeled rather than invented.

This is the first foundation increment, not completion of the integrated research
workspace. No new backend, database migration, full 22-section research generator,
issuer resolver, committee or financial engine is introduced. Next: durable
structured research revisions with source inventories, section coverage and an
explicit case baseline, followed by the Deep Research workflow. See
`docs/integrated-investment-workspace.md` for the full sequence.

Validation: 791 safe backend tests and 67 frontend tests passed. Frontend checks cover saved identity, stale excerpt
exclusion, assumption additions/removals, and escaped versioned exports. Synthetic
browser checks cover desktop/mobile comparison, update navigation and historical
export; no paid research or investor acceptance was used. Local agent unchanged.

Deployment observation October 1, 12:14 UTC: source commit `27f4088` is pushed
and Cloudflare serves T115. Hosted frontend SHA-256 matches the local build and
the service worker reports the matching release. Render remains healthy but
still reports `195fd14` after several minutes; its redeploy is not confirmed.
This increment has no backend changes and uses existing endpoints. Do not claim
an authenticated live research run was tested; browser verification was synthetic.

### T114 — issuer ambiguity and follow-up screening

Leadership headlines without an explicit leading ticker now require review before
collection. A related-company feed does not establish which employer changed its
leadership. This deliberately also holds company-name-only leadership headlines;
full issuer-name resolution is still outstanding. Explicit ticker-led leadership
announcements retain the existing automatic path. Plural question headlines and
undervaluation/overvaluation follow-up questions are held as commentary. Held
signals remain visible and consume no automatic collection quota. No existing
research or pending requests are rewritten by these guards.

Operational inspection September 29: the latest 50 requests initially included
25 queued, 17 attention, seven completed and one collecting. AMAT's two saved
originals were confirmed under STOCKS/AMAT despite an incorrect status-message
abbreviation. AMAT's failed export and Agilent's now-current date-window request
were resumed with partial progress retained. This is queue resumption, not proof
of collection or analysis completion. Duplicate and issuer-mismatch holds remain.

Validation: 791 safe backend tests and 63 frontend tests passed; focused tests
exercise review visibility, quota preservation and subsequent valid dispatch.
No paid model runs, email or research acceptance were used for QA.

### T113 — repeat-headline collection guard

Exact normalized headlines for the same ticker/category within three days now
remain visible for duplicate review rather than automatically collecting again.
Generic clinical headlines still require a named clinical signature. This does
not establish event identity across differently worded follow-up articles.
Same-day nonclinical similarity no longer suppresses a new headline when its
numeric anchors differ, protecting changed guidance/authorization amounts.
Existing assignments and saved research are untouched. No collection is launched
by this release. Review-only signals cannot trigger the new cross-day hold.

Validation: 789 safe backend tests and 63 frontend tests passed; Python compilation
and production frontend build passed. Synthetic identity and dispatcher tests cover next-day republication,
review visibility, linkage to the original command, no quota use, changed amounts,
issuer separation and the bounded window. Live unattended end-to-end collection
and synthesis still require the proof described below.

### T112 — commentary screening before automatic collection

Catalyst discovery retains valuation commentary and industry/peer comparisons as
reviewable signals instead of automatically launching AlphaSense assignments.
These signals consume no automatic event quota. This is a bounded headline
heuristic, not entity resolution or proof of novelty; genuinely new event
announcements remain eligible under the existing rules. Existing requests are
not cancelled or rewritten.

Operational ledger inspection: LLY, BMY and MRK event collections are complete;
ABBV and BSX remain attention pending primary-event confirmation. JNJ remains
attention for inconsistent AlphaSense filters and a restricted broker source.
Other MRK requests have been held as possible duplicates. Collection completion
does not establish recap completion or accepted thesis changes.

Validation: 785 safe backend tests and 63 frontend tests passed; Python
compilation and production build passed. Focused catalyst tests cover review
visibility, no collection or quota use for commentary, and a subsequent genuine
approval still being queued. No paid research or email was used for QA.

### T111 — durable audio branch and collection safeguards

Opted-in SUMMARIES recordings now save the original Summary, completed audio-job
record, and queued automatic Lab experiment in one database transaction. The Lab
uses a stable audio-job identity, captures its source/baseline and prompt version,
and starts only after commit. Existing bounded recovery can find it after a
restart. A success-alert failure no longer stops the Lab branch or marks the saved
note as failed. Original and Lab prompts, output settings, and the current `**`
filename opt-in rule are unchanged. No historical recordings are backfilled.
Recovery after restart still requires the server environment API key; client-only
Settings keys cannot be recovered after process loss. No keys are persisted here.

AlphaSense workers now have a read-only `preflight --request ID --owner TOKEN`
check for live ownership, request state and enabled ticker policy. Lease renewal
and completion enforce those checks; completion checks again before reserving
paid dispatch and recording success. Explicit manual refreshes remain allowed
when the recurring policy is paused. A pause cannot undo an already sent request;
dispatch reservations still require inspection instead of blind retry. The worker
runbook distinguishes unavailable browser control from an actual signed-out/MFA
screen, and directs workers to check the supported native Chrome app surface.

Operational check September 26: native Chrome was controllable and AlphaSense
signed in. The existing ABBV regulatory request's September 20–26 press-release,
broker and transcript searches were reviewed. No matching approval-event source
was selected; unrelated results and pre-approval background were recorded as
exclusions. Request remains attention pending primary-event confirmation, with
zero downloads and no synthesis dispatched. Four existing LLY/BMY/MRK/JNJ requests
paused solely for unavailable native Chrome control were requeued after confirming
access. This is resumed work, not proof that downloads or analysis completed.

Validation: 783 safe backend tests and 63 frontend tests passed; Python compilation and production build checked. New synthetic
transaction tests cover rollback, committed recoverable rows, stable identity,
version preservation, and no automatic retry of failed experiments. No paid
research, email or thesis acceptance was used for validation. A future user-driven
opted-in recording remains the live proof of the new atomic-save path.

### T110 — faster heat-map prices

Supersedes T109's serial 40-stock downloads. The browser now uses three parallel
20-stock requests and a 15-minute session-only market-price cache, keyed by API,
period and ticker. The backend shares histories by ticker across overlapping
portfolios/indexes, coalesces simultaneous same-ticker downloads, and caps provider
concurrency at eight workers across requests. One-day tiles fetch five days of
history instead of two years; longer periods fetch/reuse two years. Missing prices
are not cached as successful results and failed batches remain retryable. Abort
checks prevent old views updating the current map. Per-quote fetch dates preserve
cache freshness. This still uses daily adjusted prices, not real-time streaming.

Validation: 774 safe backend tests, 63 frontend tests, compilation and production
build. Desktop/mobile synthetic browser checks cover all universes and failures.
A live local eight-stock sample loaded in 0.71 seconds; three overlapping stocks
then reused the server cache in under 0.01 seconds. This is not a full-index or
production latency guarantee. No private portfolio data or research was changed.

### T109 — heat map universe choices

The Universe dropdown now includes My portfolio, SPX (S&P 500), Nasdaq (Nasdaq-100,
confirmed by the user), RLV (Russell 1000 Value), and RLG (Russell 1000 Growth).
Index views use explicitly labeled iShares ETF equity holdings proxies: IVV, IQQ,
IWD, and IWF. These are not official index constituent feeds. Public issuer CSVs
provide dates, companies, sectors, and market values; weights are derived from
market values to retain small positions rounded to 0.00% in published weights.
Cash/derivatives are excluded. Holdings older than seven days display a warning.
Issuer files are cached for six hours; errors provide retry and never replace
saved portfolio holdings. Index holdings cannot be saved over the user's portfolio.

Prices load progressively in 40-stock batches using the existing authenticated
returns endpoint. Switching universe or period aborts old work; partial price
failures are visible with retry. No 100-stock truncation is applied to index views.
Published source dates and ETF proxy explanations remain visible.

Validation: 772 safe backend tests and 61 frontend tests passed. Production build
and compilation passed. Desktop (1440px) and mobile (390px) browser checks used
real public holdings with synthetic quotes, covering all four choices, full tile
counts, issuer failure/retry, partial-price retry, and portfolio preservation.
Live issuer checks returned 504 IVV, 101 IQQ, 870 IWD, and 371 IWF equity rows dated
September 24. No portfolio writes or paid research were performed for QA.

### T108 — portfolio heat map

Today → Portfolio heat map (`#view=heatmap`) is a separate holdings workspace. The
investor enters a dated portfolio name and percentage weights, or imports CSV/TSV.
Research coverage is never silently promoted to holdings. One shared snapshot persists
in PostgreSQL (`portfolio_heatmap_snapshot`); optimistic revision checks prevent one
device from overwriting newer edits. No real holdings were entered during QA.

Tiles use absolute position weights, grouped by editable sector, and signed adjusted
stock returns for color. Shorts retain negative weights; colors still show the underlying
stock return, not short P&L. Seven daily-data periods, search, sector filtering, a mobile
list, accessible blue/orange colors, per-tile dates, company navigation, and CSV export
are included. No portfolio-return or attribution claims are made from snapshot weights.

Market data uses the existing yfinance dependency through a bounded authenticated API.
Dividend/split-adjusted daily prices are cached for 15 minutes, with history reused across
period switches. Missing prices remain unknown; insufficient full-period history is not
substituted with an IPO-to-date return. Returns expose exact observation/baseline dates.
1m/3m/6m/1y use 30/91/182/365-day boundaries, YTD uses previous year-end, and 1d uses the
latest two daily observations. This is not an extended-hours or streaming feed.

Validation: 767 safe backend tests and 61 frontend tests passed; Python compilation and production build passed. Full-app browser
checks at 1440px and 390px used synthetic API fixtures and verified layout, tile selection,
period changes and saving without JavaScript errors. One live read-only ABT quote check
returned Sep 25 versus Sep 24 observations. No production holdings or research were changed.


## Product intent

Charlie is intended to become the primary research and decision-support workspace for a professional equity investor. It should ingest evidence, preserve source provenance, synthesize information in the investor's voice, maintain investment theses longitudinally, prepare meetings, coordinate bounded research agents, and automate repetitive work without silently making investment decisions or accepting research changes.

The design standard is institutional: concise hierarchy, readable outputs, defensible claims, explicit uncertainty, durable recovery, and usable desktop/mobile interfaces.

## System map

| Layer | Current implementation |
| --- | --- |
| Frontend | React 18. Most legacy UI and routing remain in `src/app.jsx`; newer workspaces use separate `src/*.jsx` modules. |
| Frontend build | `build-frontend.sh` runs Babel with required block-scoping transformation, then esbuild. Generated assets are committed in `build/` and `dist/`. |
| Edge | `worker.js` hosts static assets on Cloudflare Workers and proxies `/api/*` to Render. `service-worker.js` manages client caching. |
| Backend | Flask/PostgreSQL. `app_v3.py` remains the large central application; newer workflows are isolated in modules. |
| Mac agent | `charlie_local_agent.py`, managed by launchd as `com.charlie.local-agent`. It scans iCloud, handles local sources/audio/catalysts, syncs manifests, and participates in managed collection/recovery. |
| Primary storage | Production PostgreSQL plus user originals under iCloud `STOCKS`, `CATALYSTS`, and `SUMMARIES`. |
| Research collection | Managed AlphaSense browser workflow requires the Mac, signed-in Chrome, and scheduled worker availability. Public SEC/FDA/ClinicalTrials supplements are bounded and provenance-checked. |
| Production deployment | Push to `main` triggers Render backend deployment. Cloudflare frontend deployment is explicit through Wrangler. |

## Latest production changes

### T107 — broader catalyst discovery and safer duplicate handling

`catalyst_watch.py` now detects eleven bounded event families instead of four: clinical,
regulatory, financial results/guidance, M&A and strategic transactions, capital allocation,
leadership, legal, commercial, operational, workforce, and activist/ownership developments.
Routine earnings-date notices, conference appearances, ordinary dividends, previews and
rumours remain excluded. Lower-confidence commercial, workforce and ownership matches are
visible but wait for review rather than launching collection automatically.

Clinical identity now understands combined phases such as `2b/3`, recognizes a broader but
bounded set of asset suffixes, and can anchor on trial names wherever they appear. This
specifically prevents the two differently worded MRK BRUNELLO headlines observed in
production from launching two managed research requests. Non-clinical headlines also get
a conservative same-company, same-day, same-category similarity check. A match pauses the
second request for review; it never silently merges evidence or declares the events equal.

Validation: 762 backend unit tests and 56 frontend tests passed; touched Python compiled;
the production frontend build completed. The backend suite still prints the already-known
mock Summary Lab advisory-lock thread exceptions after those tests release their fake DB;
the suite passed. No paid research was launched for validation.

### Post-T106 — Summary Lab quality, cost accounting, and transcription evaluation

Commits: `7d321c4` through `d7ddb20`. These are in GitHub `main`; the backend is live at
`d7ddb20`. The frontend remains T106 because the only frontend-bearing commit in this
series (`e76115d`) shipped with the T106 markers and every later change is backend,
prompt, benchmark, or test code.

**Summary Lab model choice and cost visibility.** The composer can select from the
host-approved Anthropic models, while the existing default remains unchanged. Every Lab
model call now records provider, model and token use. Usage is recorded as soon as a
response returns, including responses that later fail validation or exceed the step's
budget; a failed paid call is therefore no longer missing from the ledger. Source markers
follow the reader's display preference when emailed: hidden markers are removed, shown
markers become restrained superscripts rather than raw `[P1]` text.

**Opus 5 token budgets.** Adaptive thinking counts against `max_tokens`. Two real Opus 5
runs spent their allowance thinking and returned no usable section. Each Lab step now has
a named budget with sufficient headroom, and an incomplete response reports the specific
limit. This changes the ceiling, not the default model, and does not itself make a run use
the full allowance.

**Analyst voice and quotation discipline.** Lab v4 treats a takeaway as a conclusion,
not an excerpt. Direct quotation is reserved for wording that is itself evidence: a
commitment, refusal, hedge, non-answer, qualified figure, or characterization that loses
meaning when paraphrased. Transcript repairs that context can settle are made silently
and logged in the review record instead of repeatedly narrated in the note. Genuine
ambiguity appears once where it changes the conclusion. This restraint does not suppress
analysis: a material inference is stated clearly and labeled as an inference.

**Transcription is measured before it is changed.** `scripts/compare_transcription.py`
is a read-only-by-default harness that compares role separation and fidelity, including
figures, date-like digit runs, disfluencies, and named-entity retention. The tested
`gpt-4o-transcribe-diarize` candidate lost material entities and meaning on the MCK excerpt
and rejects audio longer than roughly 23 minutes in one request. The temporary OpenAI
fallback was therefore removed. Production remains on the Gemini chain:
`gemini-2.5-flash`, then `gemini-2.5-flash-lite`. Audio usage is now priced and recorded.
Do not treat the comparison harness as a production transcription path.

**Proof boundary.** Prompt behavior is covered by focused tests but Lab v4 has not yet
been accepted on a paid real-source experiment. Do not launch one merely for engineering
QA. The next user-driven experiment should check quotation density, transcript-repair
noise, analyst judgment, entity preservation, section completeness, and the cost ledger.

Validation on September 22: 60 focused backend tests passed, 56 frontend tests passed,
and `app_v3.py`, `summary_lab.py`, and `scripts/compare_transcription.py` compiled. Two
mocked Summary Lab worker threads printed advisory-lock `fetchone()` exceptions after
their tests released mocked database state; the unittest process still passed. Treat that
test-fixture noise as worth cleaning up, not as proof of a production worker failure.

### T105–T106 — per-section actions, and one doctrine for both pipelines

Commits: `498271e` (section actions), `fac7b14` (shared doctrine). Worker
`2026-09-20T105`; backend `fac7b14`. 682 backend tests, 54 frontend tests.

**T105 — every Summary Lab section now carries the Summaries tab's four actions:**
Copy, Email, Email w/ options, Save to iCloud. Save reuses the existing Word exporter
the way `summary_comparison` does — `summary_lab.export_row` projects an experiment's
sections into the schema `_generate_summary_docx_bytes` already reads, rather than
teaching the exporter a second shape. Model text is escaped, not interpreted; the
transcript is never attached to a section export; an unfinished section returns 409
instead of an empty document. `create_blueprint` now takes the renderer and filename
helper, and answers 503 rather than failing if a server lacks them.

**T106 — the two pipelines were answering to two copies of the doctrine.** It lived in
`app_v3.py`, which `summary_lab.py` cannot import without a cycle, so the Lab carried an
older copy. `research_doctrine.py` now holds it, imports nothing, and both sides read it;
the Original's `TRANSCRIPT_DATE_RULE` and `RESEARCH_DOCTRINE` are reproduced **byte for
byte**, so its prompts are unchanged. Four Lab defects close with it:

| Defect | Was | Now |
| --- | --- | --- |
| Credibility rating | Lab forbade "numerical credibility scores" — the restriction T94/T95 overruled | Same defined 1–5 scale as the Original; interior-state claims still refused |
| Date shorthand | T97's `101` = 10/1 rule never reached the Lab | Lab gets the substance via `LAB_DATE_RULE`, without the bucket framework it has no equivalent of |
| Speaker labels | "Speaker 1/2" printed 13 times in Follow-up Questions, while the reviewer note warned the labels swap mid-P2 | Raw labels forbidden; attribute by role, or say the role is unclear |
| Section headings | Executive Brief headed itself "Key Takeaways" | Each section must head itself with its own name |

`VERSION` moves to `source-reviewed-lab-v3` so a re-import builds a fresh experiment
rather than matching the v2 row under the automatic-experiment conflict key.

**Unproven.** The four prompt changes are verified by inspection and tests, not by a paid
run. The next real SUMMARIES file should be checked for: a `Rating:` on the 1–5 scale in
the Lab assessment, no bare `Speaker 1/2`, no digit run read as a count, and a Brief that
heads itself as a Brief.

### T102–T104 — Summary Lab readability: mobile density, citations, reading layout, archiving

Commits: `4cbd5ce` (scroll button + mobile density), `6258a71` (source markers),
`39bd3dc` (reading layout, archiving, design tokens). Production: worker
`2026-09-20T104`, backend `39bd3dc`. 661 backend tests, 54 frontend tests.

**T102 — the scroll-to-top button never appeared in Summary Lab.** A document-level
listener already existed, but it only acted when the scrolling element's `className`
contained the Tailwind string `overflow-y-auto`. Every workspace styled with its own CSS
was silently excluded. The listener no longer gates on a styling class, so the button
follows any element that scrolls, including views added later. Same release: Summary Lab
on a 375px screen nested page + panel + reader padding and left ~263px for text (70% of
the screen); narrow-screen rules bring that to 339px (90%). The 600px block must sit
**after** the 900px block — equal specificity means the later one wins.

**T103 — 327 bracketed `[P1]` citations made the MCK note hard to read.** Each run now
renders as one deduplicated superscript, hidden by default, with a toggle that remembers
the choice. The transform runs on the rendered HTML outside tags, so it applies to every
saved experiment with no regeneration, and the stored text is untouched — Copy, Download
and Email still carry the literal markers.

**T104 — the reading layout wasted the window.** Opening an experiment kept a 330px rail
of source and list controls beside the document. It collapses into one command bar above
the reader; the reader is centred at its 94ch measure (766px with equal 227px margins at
1440px) instead of pinned left with 390px dead to one side.

**T104 — experiments can be archived, not deleted.** `archived_at` plus
`POST /api/summary-lab/archive` with `{ids, restore}`. Nothing is destroyed: the saved
Summary, its transcript and the iCloud original are untouched, and Restore returns the
row. Two guards matter — a **live worker refuses to be archived** (409, checked through
the same advisory lock `stop` uses) so paid work cannot be hidden mid-run, and the
**recovery sweep skips archived rows** so an archived stale `running` row cannot quietly
resume and spend money. Verified on production against the two dead Korean rows:
6 active → 4, restore returned one (4 → 5), re-archived → 4.

**T104 — Summary Lab ignored the house design system.** It hardcoded fifteen colour
literals, including `#c9a857`, a hand-matched copy of Dusk's brass, so it only ever
looked right in one theme. Every colour now resolves through `var(--accent)`,
`var(--line)`, `var(--surface)` with a fallback, matching the rest of the app, and status
renders as a toned chip. The reader's printed-paper surface keeps local `--lab-paper*`
tokens rather than raw hex.

**Everything listed here as open was closed in T106, recorded above.**

### T98–T101 — the MCK run: fan-out proven, orphan recovery, concurrency, clearer status

Commits: `08a3e11`, `5d9bc63` (orphan sweep), `73a0d3a` (section concurrency),
`b8661c9` (status line).

A real folder-dropped file, `MCK Mgmt Meeting @ DB - 091626.m4a`, finally proved the
recent work end to end — after two failed attempts that were **caused by deploying while
it was running**.

**Everything verified on the real note:**

| Check | Result |
| --- | --- |
| T96 — SUMMARIES fan-out | Lab experiment `e6edd9bc`, `automatic: true` |
| T97 — tiers agree on source type | Both `MGMT 1:1` |
| T97 — corrections log | 357 chars of real corrections; 0 identity entries, 0 "rendered correctly" (was 18 glossary entries) |
| T97 — date shorthand | Note carries `7/1`; no bare "71 states" |
| T95 — credibility | `Rating: [1-5]`, no score out of ten |
| T82/T85 — Lab recovery | `recovery_attempts: 1` — a deploy killed it mid-run and the sweep resumed it from checkpoints to completion |

**Operational hazard, learned the hard way.** Every push to `main` redeploys Render and
kills in-flight audio transcription. Two MCK attempts died this way, one of them to a
*documentation-only* commit. `AGENTS.md` says doc commits need no deployment; it does not
say pushing one causes a deployment regardless. **Do not push to `main` while audio is
processing.** Summary Lab jobs recover; transcription jobs restart from zero.

**T98/T99 — orphan recovery.** `_cleanup_orphaned_transcription_jobs` already existed but
ran only at import, so a job orphaned by one deploy waited for the *next* deploy to be
released; MCK sat stranded for half an hour. It now also runs every five minutes, keys
staleness on `updated_at` rather than `created_at` (a long transcription legitimately has
an old `created_at`), and both transcription and summarisation mirror their progress so a
live job stays outside the window. T98 briefly added a duplicate function; T99 removed it.

**T100 — section concurrency.** Measured: transcription ~4 minutes, five sections ~16,
run serially. The sections do not read each other. Key Takeaways, Questions, Assessment
and Meeting Summary now run concurrently; the Brief still follows Key Takeaways because
since T97 it reuses that tier's source-type classification. Results are keyed by section
name, never positional, so completion order cannot decide what is stored where — a test
makes them finish in reverse order and asserts it. Fatal/non-fatal semantics, tiers and
token budgets are unchanged. **Unproven:** no file has run under T100; expected ~16
minutes down to 8–10.

**T101 — status line.** It read "3 / 3 source parts reviewed · running" while four of five
sections were unverified, with Email all disabled and unexplained. It now reports sections
verified and names the phase, including the final cross-section review that used to look
idle because every other counter had topped out.

### T97 — spoken rate-cycle dates, the corrections log, and tier agreement

Commit: `0cb4230` — `Read spoken rate-cycle dates, and stop the corrections log becoming a glossary`

Three defects found in the real CNC management-meeting note. None were caused by T94/T95;
all pre-dated them in the original Summary prompt.

**Spoken dates survived as nonsense quantities.** Managed-care speakers say effective dates
as bare digit runs, and transcription renders them without separators. The note reproduced
**"71 states"** — there are 50 — and left **"101 implementation"** uncorrected although the
questioner said "October 1st" aloud in the same exchange. The user supplied the domain
reading: `11` = 1/1, `71` = 7/1, `101` = 10/1, and `"71 states"` means states whose rate
cycle begins 7/1. `TRANSCRIPT_DATE_RULE` adds this as a named correction class in STEP 1,
including the year-suffixed form (`"11 27"` = 1/1/27) and a prohibition on rendering a bare
digit run as a count when the sentence is about timing.

**The Transcript Corrections Log became a glossary.** It listed eighteen entries shaped like
`"ICHRA" → ICHRA … Transcript rendered correctly`, including NDR and RADV, which do not
appear in the transcript at all. The section now logs only terms whose wording actually
changed, and names the identity entry and the acronym definition as the defects they are.

**The two tiers disagreed on source type.** The Brief classified the meeting
INVESTOR/PUBLIC while Key Takeaways classified it MGMT 1:1. Each tier classified
independently, and nothing reconciled them. The Brief is generated after Key Takeaways, so
`_classified_source_type()` now extracts the classification already made and the Brief is
told to reuse it verbatim.

**What did work:** the T95 doctrine produced exactly the intended assessment — *"Rating: 4 —
mostly supported, with minor unsupported assertions"* on the defined scale, with drivers
named and unsupported claims separated out, while staying candid ("notable squishiness",
"investors hoping for an early read got shut down"). No score out of ten, no interior-state
inference.

Validation: 629 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified. **Unproven:** no summary generated under T97. The checks are
whether "71 states" becomes 7/1 states, whether the corrections log returns to real
corrections or "No corrections required", and whether both tiers agree on source type.

### T96 — the SUMMARIES fan-out was silently dead; job state no longer discarded

Commit: `2f80943` — `Stop transcription discarding the fields the caller set on a job`

A real folder-dropped file (`CNC CEO CFO Small Group - 091626.m4a`) transcribed and
summarised correctly but produced **no Summary Lab experiment**. The job reported
`summaryLabState: "not_requested"`.

T82 stored the upload's `origin` on the in-memory job dict. When transcription finishes,
`_run_transcription` **replaced that dict wholesale** with five keys of its own, so `origin`
was gone before the fan-out check ran — and the check correctly concluded that no fan-out
had been requested. The same replacement discarded `autoProcess`, which
`_mirror_transcription_state` reads when persisting the job.

The Mac agent was never at fault: it detected the file, sent `origin=summaries-folder`, and
its process was started after the T82 edit. The loss was entirely server-side.

- `origin` now travels as an argument through `_run_auto_process_audio_path` into
  `_run_auto_process_audio`, where no dict lifecycle can lose it.
- `_run_transcription` merges into the job dict instead of replacing it, on the success path
  and on all three error paths.
- A test walks the AST of `_run_transcription` and fails on any wholesale assignment to
  `_transcription_jobs[job_id]`. It caught a fourth site during this change.

**Lesson:** state set by a caller and read later by a different worker must travel as an
argument or in the database, not on a shared mutable dict that an intermediate stage owns.
The failure was silent because the fan-out check behaved correctly on the input it was given.

**Blast radius:** T82 shipped at 11:02 today and CNC was the first folder-dropped audio
after it, so one file is affected. Generating its Lab experiment now requires starting one
from the saved Summary in Summary Lab, which is a paid run and the user's call.

Validation: 617 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified. **Unproven:** no folder-dropped audio has run under T96.

### T95 — the assessment stays candid; the thesis contradiction is fixed

Commit: `d64e4db` — `Keep the assessment candid, and fix the thesis contradiction it caused`

T94 over-corrected. Three of its rules removed capability the original prompt had
deliberately, and one of them broke a live feature. The user caught all three.

- **"Don't hedge" had a purpose.** It existed to stop mushy notes, not to license
  invention. The doctrine now requires committing to a view — if an answer was weak, say so
  — and forbids only inventing a fact to support it.
- **BS detection was deliberate.** Calling out non-answers, evasions, redirections,
  rehearsed talking points and self-contradiction is the job of an assessment. Restored and
  required, with the wording quoted as evidence. The line is drawn at **interior state**:
  feelings, anxiety, morale, private belief and motive stay out, because a joke or a hedge
  is not evidence of them. That still prevents the observed failure, which was reading "I
  lose lots of sleep for lots of reasons" as concern about the CVS renewal.
- **Rating credibility is legitimate.** An unanchored "8.5 out of 10" is not: it implies
  precision that does not exist and cannot be compared between notes. The rating is restored
  on a defined 1–5 scale with stated anchors, and must name what drives it.
- **The baseline rule was wrong, not merely strict.** When a ticker has a registered thesis,
  `thesis_addendum` injects it and asks for per-pillar CONFIRMED / WEAKENED / NO MENTION
  verdicts — and T94 placed "no prior thesis is supplied, do not claim thesis confirmation"
  immediately before that block in the same prompt. The rule is now conditional: compare
  against a baseline where one is supplied, invent one where it is not.

**Lesson:** a rule written to prevent an observed failure removed three capabilities that
were not causing it. Before constraining a prompt, check what each instruction was for — the
"UNFILTERED" framing, the disingenuousness question and the credibility rating were all
deliberate, and only the unanchored scale and the interior-state inference were defects.

**Where the user wants this to go.** The stated goal is that over time the model judges what
is new, what contradicts a previous statement or thesis, and what differs from consensus.
The thesis half already exists via `thesis_addendum`. The missing half is prior-meeting
context: `company_history_recall.py`, `company_memory.py` and `thesis_history.py` hold the
material, but no summary prompt is given the last N notes for the ticker. Supplying them
would let the assessment say "this contradicts June" without inventing the comparison. That
is the natural next step for this workstream.

Validation: 614 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified. **Unproven:** no summary generated under the revised doctrine.

### T94 — convergence decided: improve the original, retire Improved

Commit: `26c8c37` — `Port the Improved pipeline's evidence discipline into the original Summary`

**This settles priority 3.** Direct comparison of the two prompts showed the original already
carries the stronger fidelity apparatus, and Improved carries almost none of it:

| Mechanism | Original | Improved |
| --- | --- | --- |
| Source-type auto-classification with distinct lenses | yes | no |
| Transcript-correction confidence taxonomy + corrections log | yes | no |
| No quantitative tightening ("teens" ≠ "low teens") | yes | no |
| Segment attribution discipline | yes | no |
| Clarifying follow-ups kept as separate Q&A entries | yes | no |
| Quarterly vs all-time scope discipline | yes | no |
| Quote-length rules, never paraphrase inside quotes | yes | no |
| Nine-point silent self-check | yes | no |
| Named-entity hallucination guard pass | yes | no |
| Known Unknowns with deflection phrase and next check | yes | no |

What Improved had was restraint in the **assessment** step. The original's assessment prompt
asked for a "CANDID, UNFILTERED" take, told the model not to hedge, asked whether anyone
"seemed disingenuous", and requested "Rate overall credibility of key claims" — which is
where the invented "8.5/10" and the psychology read of a deflecting joke came from. The
original's *summary* prompt was never the problem.

So the cheaper path to the user's goal was the reverse of the previous eight releases: port
Improved's four epistemic rules into the original rather than rebuild a dozen fidelity
mechanisms inside Improved.

- `RESEARCH_DOCTRINE`: separate statement from judgment and name the support and the limit;
  never infer psychology or motive; never assign a numerical credibility score; claim no
  novelty, consensus difference or thesis confirmation without a supplied baseline. It
  explicitly outranks the instruction to be candid.
- `ASSESSMENT_INSTRUCTION` replaces **five** near-identical assessment prompts that had
  drifted apart across the audio, document, podcast, meeting and manual paths. It stays
  candid and specific but evidences evasion by quoting wording rather than inferring intent.
- Both summary prompts carry the doctrine; their fidelity apparatus is untouched.

**The earlier instruction not to rewrite the original Summary's prompts no longer applies.**
It existed to protect the comparison baseline; the user has now decided the comparison's
outcome and directed this change.

**Improved is deliberately still running.** Retire it only after the user confirms the
improved original on a real source. Retirement means removing the `summary_comparison`
workflow, its UI and its automatic fan-out — not deleting saved notes.

Validation: 613 backend tests including a new doctrine suite, 46 frontend tests, production
build, Render revision and Cloudflare marker verified. **Unproven:** no summary has been
generated under the new doctrine.

### T93 — every Improved section is written from the source

Commit: `e4907ae` — `Write every Improved section from the source, not a summary of it`

T92 fixed the Q&A log by reading it from the source. The user pointed out the obvious
consequence: **every** section should be, because the goal is for Improved to replace the
original Summary. They were right, and the architecture was worse than it looked.

Improved split the source into 24,000-character parts, summarised each into a
topic-organised record, and wrote every section from those records. The source never reached
the sections at all. The original Summary, by contrast, passes the full transcript to each
section prompt — so Improved was structurally **less faithful than the thing it is meant to
replace**.

The map-reduce exists for sources too large for one prompt. Measured against the last 60
real sources, that case does not occur:

| | |
| --- | --- |
| CAH transcript | 37,453 characters |
| Median source | 39,618 |
| Largest of the last 60 | 213,720 (~53k tokens) |
| Sources above 300,000 characters | 0 |
| Model context | ~200k tokens (~800k characters) |

- Below `DIRECT_SOURCE_LIMIT` (400,000 characters) every section is written from the
  complete original source, marked authoritative, with the evidence records alongside as a
  navigation aid that is explicitly not a substitute.
- Above it the pipeline falls back to records and says so in both the prompt and the
  workspace, so a degraded basis is visible rather than silent.
- Record consolidation is skipped when the source is read directly; it only ever existed to
  shrink records for synthesis.
- `state.synthesisBasis` records which path ran and the method panel reports it.

Cost: each section prompt now carries the full source, roughly 9k extra input tokens per
section on a median transcript.

**Lesson:** the map-reduce was carried over from a context budget that no longer binds, and
it silently degraded every section. Before summarising a source for a model, check whether
the source fits — on this workload it always does.

Validation: 598 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified. **Unproven:** no note generated under `source-first-v7`.

### T92 — the Q&A log is read from the source, not from a summary of it

Commit: `c0da9ef` — `Build the Q&A log from the source, not from a summary of it`

The user compared the Improved Q&A log against the Original's and supplied the full
transcript. The Original captures essentially every exchange; Improved captured 10, labelled
most "(Implied)", and stated the source was management commentary rather than a
question-and-answer transcript. Both claims are false — the questions are verbatim in the
transcript from Speakers 2 and 3.

**This was a data-flow bug, not a prompt problem.** Every section including the Q&A log was
drafted from the evidence records, which are organised by topic and discard exchanges.
Measured on the saved note: the source has roughly 17 question turns, while the 15,265
characters of records retained **4 question marks and zero `Q:` markers**. The section was
asked to reproduce exchanges it was never shown, and — correctly forbidden from inventing
them — reported them as implied.

- The Q&A log is now generated per raw source part, checkpointed like the evidence records
  and joined in order. Parts containing no exchange are omitted.
- The instruction forbids describing a present question as implied or claiming the source
  lacks a Q&A structure.
- `qa_findings()` flags both a collapsed log and one that disclaims questions in a
  question-rich source.

Cost: one extra model call per source part, only for the Q&A section.

**Lesson:** a section whose job is fidelity to the source cannot be built from a summary of
the source. `brief`, `takeaways`, `assessment` and `questions` are syntheses and are
correctly record-derived; `qa` is a record and is not. Any future section should be
classified that way before it is wired up.

Validation: 593 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified. **Unproven:** no note generated under `qa-from-source-v6`. The
check is whether the Q&A log reaches roughly the Original's exchange count with no "implied"
labels.

### T91 — assessment stops transcribing, and dropped figures are caught

Commit: `7cec6ce` — `Stop the assessment restating the record, and catch dropped figures`

`readable-v4` was generated on the real CAH note. Measured against every predecessor:

| | conservative-v1 | readable-v2 | readable-v3 | readable-v4 |
| --- | --- | --- | --- | --- |
| Quotes per 1k chars | 4.5 | 3.7 | 0.6 | **1.3** |
| Total characters | 15,762 | 21,084 | 13,778 | **31,689** |
| Q&A exchanges | 0 | 9 | 3 | **14** |

v4 is the best note produced so far and resolves the original complaint: 71% fewer quotes
per 1k than the version first flagged, with 50% more content than v2 and the richest Q&A
log of any version. The checks behaved as designed — takeaways (4.4/1k, worst block 6),
assessment (3.5/1k) and questions (2.0/1k) were each repaired once and each *grew*, so the
shrink guard never had to discard a repair.

Two defects remained, both fixed in `readable-v5`:

- The assessment reached 11,233 characters against 6,767 of takeaways and opened with
  "MANAGEMENT STATEMENTS", restating the record instead of assessing it — a consequence of
  T90 removing the cross-section rule with nothing in its place. The instruction now says so
  explicitly and `assessment_findings()` flags a section disproportionate to the takeaways.
  The shrink guard is bypassed for that one repair, since a shorter assessment is its point.
- The 12–14% long-term algorithm was dropped from every section *and* from the management
  record, while 3.5% was asserted as the long-term target. It was caught only by grepping
  for that string. `figure_coverage()` now extracts distinctive figures from the evidence
  records, normalising spacing and dash style, and reports any the note does not carry.

`figure_coverage` **reports, it does not rewrite.** Another automatic edit risks the damage
v3 caused, and a missing figure is not always an error.

Validation: 587 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified.

**`readable-v5` was then generated on the real CAH note and both defects are fixed:**

| | v1 | v2 | v3 | v4 | v5 |
| --- | --- | --- | --- | --- | --- |
| Quotes per 1k chars | 4.5 | 3.7 | 0.6 | 1.3 | 1.7 |
| Total characters | 15,762 | 21,084 | 13,778 | 31,689 | 26,459 |
| Q&A exchanges | 0 | 9 | 3 | 14 | 10 |
| Assessment ÷ takeaways | 0.67 | 0.53 | 0.39 | 1.66 | 0.68 |
| 12–14% figure present | yes | yes | yes | **no** | yes |

The assessment fell from 11,233 to 5,257 characters and its ratio from 1.66 to 0.68, in line
with v1 and v2. `assessment_findings()` did not fire — the instruction alone was sufficient,
and the check stands as an unused backstop. `figure_coverage` reported 12 distinct figures in
the records with none missing from the note. Against the note originally complained about:
62% fewer quotes per 1k, 68% more content, and a Q&A log where there was none.

Open judgment call for the user, not a defect: v5's Q&A log labels most questions "(Implied)"
and closes with a note that the source is management commentary with moderator prompts rather
than a formal Q&A transcript. That is the anti-fabrication rule working, and it is why v5 has
10 exchanges where v4 asserted 14. Whether the hedging helps or reads as noise is a product
preference.

**Stop single-note tuning here.** Five regenerations against one CAH transcript produced two
regressions caused by generalising from a sample of one (T89 and T90 both document a case).
Further prompt work should wait for priority 6's frozen real-source packs so a change can be
scored across several meetings. The machinery to do that now exists: `quote_findings`,
`qa_findings`, `assessment_findings` and `figure_coverage` are all deterministic and can be
run over any note without a model call.

### T90 — the quota must not be met by deleting evidence

Commit: `055df48` — `Stop the quota from being met by deleting evidence`

`readable-v3` was generated on the real CAH note and measured against its predecessors:

| | conservative-v1 | readable-v2 | readable-v3 |
| --- | --- | --- | --- |
| Quotes per 1k chars | 4.5 | 3.7 | **0.6** |
| Total characters | 15,762 | 21,084 | **13,778** |
| Q&A exchanges | — | 9 | **3** |

The quoting complaint was solved. The note also lost **35% of its content**, and picked up
four defects worse than the one it fixed:

- The Q&A log fell to three exchanges and asserted that no others were identifiable, from a
  source containing dozens of questions. One answer was openly reconstructed from elsewhere.
- Sections began deferring to each other. The executive brief — the first thing read —
  contained "As noted in the takeaways", "per the takeaways", "in the assessment section".
- The FY27 metric regressed from correctly flagged as unstated (v2) to asserted as a 3.5%
  long-term algorithm alongside a contradictory 12–14% figure in the same section, which is
  the Original's error.

**The repair pass was not the cause** — it fired on one section only. Both prompt changes
were. T90 (`readable-v4`) keeps the code enforcement and reverts them:

- The numeric quota is out of the prompt. Stating it made the model aim for zero and reach
  it by dropping evidence. `quote_findings()` still enforces the ceiling, and the rules now
  state that converting a quote never means dropping the fact, number, qualification or
  attribution it carried.
- Sections are no longer shown each other. Each must stand on its own.
- A repair returning a materially shorter section is discarded and the original kept.
- `qa_findings()` flags a Q&A log that collapsed against a question-rich source, and the Q&A
  instruction forbids reconstructing an answer.
- The method panel reports what each check found and which draft was kept.

**Lesson worth carrying:** on this pipeline, a prompt instruction that competes with the
fidelity rules is either ignored or over-complied with by deletion. Both failure modes were
observed on the same note. Constraints of this kind belong in code, with a guard against the
model satisfying them destructively.

Validation: 580 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified. **Unproven:** no note has been generated under `readable-v4`.
The open question is whether it restores v2's content at v3's quote discipline.

### T89 — the quoting quota is enforced, not requested

Commit: `1b7ad81` — `Enforce the quoting quota instead of asking for it`

The user regenerated the CAH note under `readable-v2` and still saw heavy quotation.
Measured on the two saved notes rather than judged by impression:

| Section | conservative-v1 | readable-v2 |
| --- | --- | --- |
| Key takeaways | 6.3 quotes/1k chars | 4.6 |
| Executive brief | 4.2 | 3.6 |
| Follow-up questions | 3.4 | 1.2 |
| Investment assessment | 3.2 | 1.9 |
| Q&A log | — | 5.5 (new) |
| Overall | 4.5 | 3.7 |

`readable-v2` did work: density fell in every comparable section and broken numbered lists
went 21 to 0. But the note is 34% longer, so absolute quotes rose 71 to 79, and the rule
"at most one short quoted phrase per point" was ignored in **8 of 9 tagged takeaways**, one
carrying nine quoted fragments. The phrasing was ambiguous and a style preference loses to
the fidelity rules above it in the same prompt.

T89 (`readable-v3`) stops asking:

- Quoting is governed per section. The Q&A log and the per-part management records are
  exempt because verbatim is their job. The four analysis sections carry a stated quota.
- `quote_findings()` checks each draft in code and names the breach; a section over quota is
  redrafted once, instructed to keep every fact, number, qualification and attribution while
  converting the least informative quotes to reported speech.
- Sections already written are passed to later ones so caveats are referred to, not restated.
- The method panel reports which sections were redrafted.

Calibrated against the real note: brief (9 quotes, 3.55/1k) and takeaways (4.6/1k, worst
block 9) breach and would be repaired; assessment (1.88/1k) and questions (1.16/1k) already
comply, so no model call is wasted.

Validation: 575 backend tests including the enforcement and repair-pass tests, 46 frontend
tests, production build, Render revision and Cloudflare marker verified. **Unproven:** no
note has yet been generated under `readable-v3`. Whether the repair pass produces readable
prose without losing content is the next real-source check, and it is a paid run.

### T88 — regenerate an older Improved note in the current format

Commit: `15fa32b` — `Let an older Improved note be regenerated in the current format`

T87 added the Q&A log but left no way to obtain it. Existing notes carry their own prompt
version, and the workspace could only report **Not in this version**. The listing never
returned the pipeline version, the Generate button appeared only when no note existed at
all, and `start()` always passed `resumeId`, which resumes the old row under its own
version.

- The comparisons listing now returns `currentVersion`.
- When every saved note predates it, the workspace offers to generate the current version,
  naming both versions, stating that it re-reads the saved transcript and uses research API
  credits, and that existing notes are kept.
- That run omits `resumeId`, so it creates a note in the current version. Retry still
  resumes in place.
- The saved-version picker marks older notes as "older format".

Nothing is regenerated automatically: upgrading an existing summary is a paid run and stays
user-initiated. New summaries get the current format on their own.

Validation: 567 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified, and the panel confirmed in the browser against the real
`conservative-v1` CAH note. The generate button was not pressed.

### T87 — Improved notes: readable prose, topic tags, and a Q&A log

Commit: `5cbd098` — `Give Improved notes the readability the Original had`

Prompted by a real side-by-side review of a CAH management meeting. Findings from that
comparison, recorded because they bear on priority 3:

- The **Original** asserted "FY27 guidance of 3.5–4% EPS growth exceeds the long-term 3.5%
  target". The transcript never says EPS and never states a 3.5% long-term target; it
  contains Speaker 3's "3.5 to four is above 3.5" and, separately, Speaker 2's "12 to 14%
  long-term growth algorithm". The Original supplied the unit and dropped the conflicting
  12–14% figure. The Improved version flagged the ambiguity and preserved both figures.
- The **Original** also reported "High credibility (8.5/10)" — an invented numerical score
  the Improved rules already forbid — and inferred psychology, reading the CEO's joke "I
  lose lots of sleep for lots of reasons" as evidence of concern about the CVS renewal.
- The **Improved** version was materially less readable: quote-stuffed (eight quoted
  fragments in one CVS paragraph), repeated the same guidance caveat six times across
  sections, rendered broken numbered lists, and carried a far thinner Q&A log.

Neither version is objectively better overall, and no benchmark exists that could settle
it. T87 changes only the Improved pipeline, leaving the original Summary prompts untouched:

- `summary_comparison.py` RULES now make reported speech the default and reserve quotation
  marks for wording that is itself the evidence, at most one short phrase per point. It
  bans numbered lists, and requires each fact to be stated once rather than restated in
  every later section.
- Key takeaways open with a scannable bracketed topic tag, adopted from the Original.
- A new **Q&A log** section reproduces the substantive exchanges in order, preserving
  numbers, hedges, refusals and non-answers, and must say so rather than invent an exchange
  when the source has no real Q&A structure.
- `VERSION` moves to `readable-v2`. `summary_comparisons` is unique on
  (summary_id, source_hash, version), so existing notes are preserved and readable rather
  than mixed with output from a different prompt. Older complete notes now label a missing
  section **Not in this version** instead of a permanent "Waiting…".

Validation: 565 backend tests including a new cross-file contract test that every generated
section is rendered by the workspace, 46 frontend tests, production build, and the section
list verified in the browser against the real `conservative-v1` CAH note.

**No output-quality claim is being made.** The prompt now forbids the specific defects
observed; whether the result reads better on real sources is priority 2/3 work and needs
the user's own comparison on a new run.

### T86 — Summary Lab gives the page to whichever job is in front

Commit: `942407d` — `Let Summary Lab size itself to the task at hand`

The layout was fixed at `330px / 1fr` whatever the state. Measured at 1600px with no
experiment open: the composer had 330px (26%) while the empty "Independent source review"
panel held 962px (74%) and 1460px of height for 120px of placeholder text.

- With no experiment open the page is a single centred 900px column. The composer spans
  it: five intake buttons in one row, source dropdown 850px instead of 280px, and
  Experiment name beside Optional emphasis rather than stacked. The placeholder panel is
  gone; its orientation copy already exists in the page intro.
- While reading an experiment the two-column split returns, because a long note needs the
  width, and the composer collapses to a **New experiment** button. It went from 654px to
  192px, giving the Experiments list 786px.
- Mobile is unchanged in shape: single column, intake two across, fields stacked.

Verified in the browser against the built bundle by measuring the live DOM in all four
states — idle at 1600px and 375px, reading at both — including that the composer expands
on demand and nothing overflows horizontally.

### T84 / T85 — stop control and duplicate Summary Lab runs

Commits: `4065477` — `Let Summary Lab experiments be stopped, and stop duplicating them`,
`3d42157` — `Stop experiments a restart left running`

One real YouTube submission produced **three identical `korean_bilingual` experiments**
over the same 20k-character transcript. Investigated from the live rows, not reproduced.

- Root cause: the pending transcription job lives in `localStorage`, so every tab and
  every reload resumes monitoring it, and each resumed monitor called `startLab` on
  completion. The manual enqueue path had no duplicate guard at all, unlike the automatic
  one, so each POST bought another Opus multi-pass run.
- A Lab run triggered by a completed transcription now carries that job id, unique
  server-side, so every monitor converges on the first experiment. A deliberate Generate
  click sends no job id and still creates its own experiment, which is what
  `docs/summary-lab.md` specifies.
- New `POST /api/summary-lab/<id>/stop` and a **Stop this experiment** button. Cancellation
  is cooperative at the existing checkpoints: `save()` writes `cancelled` instead of
  `running` when a stop is pending and raises, so a stop cannot be papered over between
  stages, and a queued experiment never reaches the model.
- T85: a row left at `running` by a backend restart has no worker to reach a checkpoint,
  so the stop route tries the experiment's advisory lock. A free lock means nothing is
  working on it and the row is cancelled immediately.

Validation: 555 backend tests, 46 frontend tests, production build, Render revision and
Cloudflare marker verified. The duplicate rows were read from production through the
signed-in app; no experiment was started, cancelled or approved during the investigation.

**Known related design issue, not yet changed.** Summary Lab's YouTube and audio intakes
post to the shared `/api/youtube-summarize` and `/api/auto-process-audio` endpoints, which
always write a full original Summary (five sections plus Korean) to `meeting_summaries`
before Summary Lab starts its own experiment. One Lab submission therefore pays for both
an original Summary and a Lab run, and the original lands in the Summary tab rather than
where the user started. That is the current design — Lab compares against that baseline —
but it surprises the user and deserves an explicit decision.

### T83 — Catalyst synthesis becomes a named destination

Commit: `8ea85ab` — `Promote Catalyst notes to a top-level destination`

Catalyst synthesis was reachable only through Automations → Research agents → an
unrouted `Catalysts` pill, under a page heading that read `TradingAgents`. Three names
for one path, and the workspace had no URL at all.

- **Create → Catalyst notes** is now a top-level destination at `#view=catalysts`. It is
  linkable, bookmarkable and restored by the back button; `agentView` was local state, so
  none of that was previously possible.
- Arriving there shows a `Catalyst notes` heading and no TradingAgents framing or sub-tab
  row. The `Catalysts` pill was removed from the Research agents tab, leaving one path in.
- The agents sub-views (`research`, `new`, `batch`, `dashboard`, `history`) are now scoped
  to `activeTab === 'agents'`, so the last-opened agents panel cannot bleed into the
  routed Catalyst destination.
- Catalyst history is fetched on arrival. It used to depend on the pill's click handler,
  which a URL, a sidebar click or an alert action never invoked.
- Saving a synthesis previously ended in a blocking `alert('Saved to Research tab')` that
  named a destination without going there. It now shows an in-page confirmation naming the
  saved document, with a button that opens Library → Research documents.
- Fixed a pre-existing mobile defect on that screen: at 375px the Auto-Pilot `Auto-fire`
  select overflowed the card and overlapped the paragraph. The row now stacks below `sm`.

Validation completed for T83: 46 frontend tests (two new: `catalysts` in `VIEWS`, its
Create-group membership, its label, and `readRoute`/`routeHash` round-trip with ticker),
549 backend tests, production build, and a browser pass against the built bundle at
desktop and 375px. Verified in the browser: the sidebar entry and breadcrumb, the routed
heading, back-button restore, the Research agents tab still intact with no Catalysts pill
and no sub-view leakage, catalyst history loading on arrival, and the Auto-Pilot row
measured as non-overflowing at both widths. No synthesis was run, no proposal approved,
no note saved and no email sent during verification.

### T82 — correct the automatic dual Summary fan-out

Commit: `1dfaf72` — `Scope SUMMARIES fan-out and harden Summary Lab recovery`

T81 fanned every `/api/auto-process-audio` job into Summary Lab. That endpoint serves
two callers, so three real defects shipped with it. T82 fixes all three.

- **Duplicate paid Summary Lab runs.** Summary Lab's own Audio intake posts to the same
  endpoint and then starts its own experiment from the saved Summary. Since T81 each
  such upload produced two experiments over the identical transcript — two complete
  Opus multi-pass source reviews. Audio uploads now carry an `origin` marker, and only
  `origin=summaries-folder` (sent by `charlie_local_agent.py`) fans out. Unidentified
  callers do not fan out, so every failure mode is a missing experiment rather than
  silent duplicate model spend.
- **Summary Lab now adopts an automatic experiment instead of starting a second one.**
  If a completed transcription already carries `summaryLabId`, the workspace opens that
  experiment and says so. This holds even if a stale frontend bundle or an un-restarted
  agent disagrees about the origin marker.
- **Restart durability regression.** T81 moved `_mirror_transcription_state` after the
  two follow-on queue calls. A backend restart in that window left the mirror at
  `summarizing`, so the folder watcher kept the file in the `SUMMARIES` root and the
  next tick re-uploaded and re-transcribed audio that was already saved. Completion is
  now mirrored before the queues run, and the Summary Lab id is mirrored after.
- **False "Summary Lab did not start" alerts.** The watcher polls every 10 seconds and
  decided Lab state from the same response that first reported completion, before the
  fan-out had returned an id. The status route now reports an explicit
  `summaryLabState` (`pending`, `started`, `failed`, `not_requested`, `unknown`), the
  watcher waits out a bounded 60-second `pending` window, and it stays silent about Lab
  for uploads that never requested a fan-out. The database fallback never reports
  `pending`, because after a restart only a recorded Lab id proves the fan-out started.
- **Summary Lab recovery thread pile-up.** Only two experiments run at once, so a
  recovery thread can block on the semaphore for a long time. The 30-second sweep
  queued another blocked thread for the same experiment on every pass. Recovery now
  tracks in-flight experiment ids and starts at most one thread each.

Validation completed for T82: 549 backend unittests, 45 frontend tests, the research
quality self-test, `py_compile` on `app_v3.py`, `summary_lab.py` and
`charlie_local_agent.py`, and the production build. Render `/health` reported revision
`1dfaf726498be5ddde89bac233d7ea712f2fcbe2`, the Cloudflare worker reported
`2026-09-20T82` and served `service-worker.js` at `20260920-82`, and
`com.charlie.local-agent` restarted to `state = running` with a clean startup log. The
two new structural regression guards were confirmed to fail against the T81 code and to
pass now. No paid audio run and no model-backed workflow was launched for validation, so
the deployed fan-out behavior itself is not yet proven against a real recording.

Not changed in T82: automatic folder fan-out still uses Summary Lab's English mode, and
historical files under `SUMMARIES/Processed` are still not mass-reprocessed.

### T81 — automatic dual Summary processing

Commit: `d8c608d` — `Fan out SUMMARIES audio into Summary Lab`

New audio placed at the root of the iCloud `SUMMARIES` folder now follows the established original Summary workflow and also launches an independent Summary Lab experiment from the complete saved transcript.

- The original Summary remains the primary saved output.
- The older Improved comparison continues unchanged.
- Summary Lab receives a separate durable experiment using its own current prompt and settings.
- Automatic Summary Lab rows display `Auto from SUMMARIES`.
- Automatic experiments are idempotent by saved Summary, source hash, prompt version, and output mode.
- Interrupted automatic Lab jobs resume after a backend restart with bounded recovery.
- Lab completion/failure produces a Charlie alert.
- One branch can fail without preventing the other saved output.
- The transcription job records the linked Summary Lab ID, and the Mac completion notification states whether Lab started.
- Automatic folder jobs currently use Summary Lab's English mode.
- Historical files already under `SUMMARIES/Processed` were intentionally not mass-reprocessed because that would create large unrequested model usage.
- At deployment time the `SUMMARIES` root contained no waiting audio, so the first real new file remains the live end-to-end proof.
- T82 corrected this release's fan-out scope, restart durability, watcher notification and recovery sweep. Read the T82 section above first.

Validation completed for T81: 43 frontend tests, 18 focused backend tests, Python compilation, production build, Render health revision, Cloudflare T81 asset, and launch-agent restart. No paid audio run was launched solely for validation.

### T80 — Summary Lab language and email polish

Commit: `14784c4` — `Add Korean Summary Lab modes and clean email styling`

- Summary Lab YouTube intake mirrors original Summary language choices: English, English plus Korean interpretation, and Korean-only output where appropriate.
- Summary and Summary Lab email rendering was consolidated into a clean professional format.
- Removed the teal/blue title banner and `Generated by TDL Equity Analyzer` footer.
- Email content uses black Calibri 11-point styling with bold section headings.
- Existing Summary content prompts were not intentionally changed by this formatting work.

### Recent Summary Lab usability work

- `516be90`: fixed accordion state so sections expand/collapse reliably.
- `360d0b4`: added document, audio, and YouTube intake; converted raw Markdown-looking output into sanitized, readable HTML; improved section controls and mobile readability.
- `212208f`: added professional document formatting, individual section sharing, and previewed email-all-sections behavior.
- `8ea4e4c`: introduced Summary Lab as an isolated parallel experiment using connected iCloud documents, checkpointed long-source review, and five familiar sections: Executive Brief, Key Takeaways, Meeting Summary, Follow-up Questions, and Overall Assessment.

Summary Lab deliberately remains separate from the original Summary workflow so the user can compare output quality before deciding whether to replace anything.

### T77 — catalyst synthesis upgrade

Commit: `7b67700` — `Ship catalyst investor notes, event synthesis and Q&A sharing in T77`

Catalyst synthesis now distinguishes source shapes:

- Transcript/fireside-chat workflow: concise brief, detailed note, Q&A when a real question-and-answer structure exists, and shareable output.
- The Q&A view can hide/show asker and answerer identities; email/save follows the visible choice.
- Multi-document event workflow: reviews the folder's primary and broker materials, then writes one investor-facing event note in the user's voice. It does not narrate which broker said what and does not add BUY/HOLD/SELL labels.
- The event note centers on: My takeaway, What happened, Why it matters, What remains unproven, and What I'm watching next.
- Generated review assets and local comparison tools exist, but some remain untracked local development material; preserve them unless the user decides to formalize or remove them.

### Other important recent capabilities

- Editable earnings recap decks and guided research starters (`73382a3`).
- Versioned investment-case signals, evidence half-life doctrine, falsification/variant/position-divergence views (`4a7805d`).
- Evidence proposal repair with source re-reading, retained checkpoints, concise proposals, and acceptance gates.
- Command Charlie favorites and guided multi-company meeting preparation.
- Managed AlphaSense refresh policies, source preferences by stock/subsector/analyst, explicit restricted-source handling, durable collection ledgers, and bounded recovery.
- UI release audit across primary routes, themes, and responsive widths, followed by readability and pool-capacity fixes. See `docs/ui-release-audit.md` for proof boundaries.

## Current workflows and boundaries

### Original Summary

The established Summary workflow is still active and remains the comparison baseline. It supports saved documents/audio/YouTube, Brief, Key Takeaways, Meeting Summary, Follow-up Questions, Assessment, transcript access, saving/export, and email. Earlier character clipping was removed. Its prompts were deliberately changed in T94: see that entry. The earlier instruction not to touch them has been superseded by the user's convergence decision.

### Summary Lab

Summary Lab performs a more rigorous, checkpointed full-source review and produces the same recognizable backbone in a separate workspace. It supports saved Summary sources, connected documents, audio, YouTube, output-language modes, collapsible HTML sections, copy/save/email controls, and automatic dual routing from the `SUMMARIES` folder.

Automatic fan-out is scoped to the folder watcher only. Audio uploaded inside Summary Lab
starts exactly one experiment, using the title, emphasis and language the user chose. If a
recording was already fanned out automatically, the workspace opens that experiment rather
than paying for a second review of the same transcript.

Open question: after several real comparisons, decide which Lab prompt/format improvements should migrate into original Summary. Preserve the original until the user explicitly makes that decision.

### Catalyst synthesis

The upgraded code is deployed. The user has reviewed MMM and ELV transcript examples plus a multi-document MRK event example. Further work should focus on output quality, document-shape classification, analyst voice, and repeatable live comparisons rather than merging it with the unrelated Summary workflow.

### Investment thesis lifecycle

Charlie can store cases, compare new evidence, propose source-backed revisions, repair unsupported proposals, discuss interpretations, show case signals/evolution, and retain guarded revision history. The investor remains the approval authority. Evidence checks reduce risk but do not independently certify management claims or complete factual accuracy.

### AlphaSense automation

The scheduled collection worker is active, but a saved policy or queued request is not proof of completed downloads. The September 26 inspection found queued work and several requests paused for browser control; see the T111 operational notes. Full unattended coverage across all tickers has not been proven end to end.

Collection requires:

- This Mac to be awake and connected.
- A signed-in Chrome AlphaSense session.
- The scheduled browser worker.
- Explicit verification of company, date range, source type, usage restriction, downloaded originals, hashes, destination, and handoff.

Do not invent observed URLs, counts, downloads, or completion. Never pass provider-restricted originals into model workflows.

## Known proof gaps and next priorities

1. **Run a real dual-summary audio comparison.** Add one new representative audio file to the root `SUMMARIES` folder and confirm that original Summary and `Auto from SUMMARIES` Lab outputs both complete, are readable, and can be emailed/saved. This incurs real model usage and should be user-driven, not launched merely for QA. T82 changed the code paths this exercises, so it is still the live end-to-end proof: confirm exactly one Lab experiment per recording, that the Telegram message reports the correct Lab state, and that the file moves to `SUMMARIES/Processed` once.
2. **Evaluate Summary Lab quality across several source types.** Compare earnings calls, investor meetings, noisy audio, long YouTube transcripts, and non-earnings documents. Capture which sections are materially better or worse than original Summary.
3. **Validate Lab v4 and decide the long-term pipeline shape.** The original and Lab now
share one research doctrine, including the anchored 1–5 credibility scale and the ban on
unsupported interior-state claims. Lab v4 adds the newer quotation and transcript-repair
discipline. On the next user-driven real source, compare Original and Lab for factual
coverage, useful judgment, quotation density, transcript-repair noise, speaker attribution,
date handling, and PM readability. Then decide whether to promote specific proven Lab
rules into Original, retain both pipelines, or retire the older `summary_comparison`
workflow. Do not remove saved notes or merge workflows before the user makes that choice.
4. **Validate catalyst synthesis on more real folders.** Include single transcript, transcript plus presentation, and multi-broker event folders; score concision, factual attribution, analyst voice, unresolved issues, and PM usefulness.
5. **Prove a complete managed AlphaSense assignment.** Demonstrate browser discovery, source restrictions, original download, iCloud handoff, recap, thesis proposal, and recovery for a real user-selected ticker without overstating unattended coverage.
6. **Improve real-source quality benchmarks.** Current automated checks are useful regressions, not expert certification. Add frozen real-source packs and investor-scored outputs without committing licensed source bodies.
7. **Continue UI simplification.** Navigation and complex evidence workflows have improved but remain dense. Any redesign must be inspected at desktop and mobile widths with real long content. T83 did this for Catalyst synthesis. The same pattern is worth auditing elsewhere: sub-views held in unrouted local state have no URL, no back-button behavior and no way for an alert or sidebar entry to link into them. `agentView`'s remaining panels and the Research agents heading are the obvious next candidates.
8. **Broaden recovery cautiously.** Long-running Summary Lab and several research jobs have bounded recovery; audit remaining model-backed jobs for durable identity, checkpointing, ownership fencing, duplicate prevention, and visible failure. T82 fixed the Summary Lab recovery sweep and the audio completion mirror. T111 closes the saved-Summary-to-Lab creation gap with an atomic save for new opted-in recordings; the live restart scenario remains unproven. T125 resolves the server key or existing saved Settings key for Summary Lab and Improved-note recovery; remaining workers still need a credential/recovery audit.

## Safe commands

Never run `pytest`.

```sh
.venv/bin/python -m unittest discover -s tests/unit
npm run test:frontend
.venv/bin/python scripts/evaluate-research-quality.py --self-test
npm run build
```

For focused Summary Lab work, the most recent safe subset was:

```sh
.venv/bin/python -m unittest \
  tests.unit.test_summary_lab \
  tests.unit.test_summary_lab_recovery \
  tests.unit.test_summary_lab_enqueue \
  tests.unit.test_summary_lab_email \
  tests.unit.test_summary_lab_fanout \
  tests.unit.test_summary_bulk \
  tests.unit.test_summary_job_status \
  tests.unit.test_research_email_format
```

Use `py_compile` for every touched Python module. Do not start paid research, send emails, or approve research to prove a code path.

## Deployment and operational checks

Current release markers must stay synchronized:

- `worker.js`: `2026-10-09T131`
- `service-worker.js`: `20261009-131`
- `src/app.jsx`: `2026-10-09T131`

After an application change:

```sh
npm run build
git push origin main
npx wrangler deploy
curl -fsS https://equity-analyzer-backend.onrender.com/health
```

If the local agent changes:

```sh
launchctl kickstart -k gui/$(id -u)/com.charlie.local-agent
launchctl print gui/$(id -u)/com.charlie.local-agent
tail -80 /tmp/charlie-agent.stderr.log
```

Render may return transient 502 responses while rolling forward. Wait for `/health` to report the exact new commit before treating deployment as complete.

## Repository state warning

At this handoff, T107 is the intended release. The checkout also contains unrelated
local/runtime state. Preserve it. In particular, do not blanket-stage, stash, restore,
or delete:

- `.claude/settings.local.json`
- `.omc/**`
- `nohup.out`
- `.DS_Store`
- untracked generated files under `build/`
- `charlie_investment_research_handoff/`
- local catalyst review scripts/assets unless the assigned task explicitly owns them

Always inspect `git status --short`, stage an explicit allowlist, and review `git diff --cached` before committing.

## Suggested first Claude Code instruction

> Continue Charlie from release T107. Read `AGENTS.md`, `CLAUDE.md`, and `docs/AI_HANDOFF.md` before acting, and use `git log -1` for the exact release commit. Preserve every unrelated dirty or untracked file; do not reset, clean, stash, restore broadly, or stage by directory. T107 broadens catalyst discovery to eleven event families and holds likely duplicate headlines for review. The post-T106 backend changes cover Summary Lab model/cost tracking, Opus 5 token headroom, quotation and transcript-repair discipline, transcription benchmarking, and failed-call usage accounting. Do not replace Gemini transcription with the rejected OpenAI diarization candidate. First inspect `git status --short` and recent history without changing anything, then tell me what you believe is live, what remains unproven, and the exact next item you recommend. Do not launch a paid model run, send email, approve research, modify iCloud originals, or deploy merely for validation. Once we agree on the task, implement it end to end, use only the safe test commands in `AGENTS.md`, stage an explicit file allowlist, update this handoff, and deploy only when the change is complete and no audio job is active.

## Relevant deeper documentation

- `docs/summary-lab.md`
- `docs/catalyst-workflow.md`
- `docs/catalyst-release-T77.md`
- `docs/alphasense-refresh-worker.md`
- `docs/alphasense-collector.md`
- `docs/charlie-roadmap.md`
- `docs/charlie-command-build.md`
- `docs/evidence-workspace.md`
- `docs/earnings-workspace.md`
- `docs/ui-release-audit.md`

Some roadmap/status documents describe earlier releases. Treat this handoff and Git history as the current production baseline, then use older documents for design rationale and proof boundaries.
