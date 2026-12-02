# Charlie model routing and meeting-reader review — December 2, 2026

Scope: active backend, extracted research/meeting modules, Mac agent, model registry, model pickers and meeting-output UI. Static call-site review plus provider documentation; this is not a paid model benchmark or an audit of every historical bill. Backups and the untracked handoff prototype are excluded. Saved job selections and environment overrides can differ from defaults below. No research defaults were changed and no model calls were launched for this review. An authenticated read of production `/api/models` confirmed the research picker default `opus-4-6`, recap default `claude-sonnet-5-5`, direct-analysis `claude-sonnet-5-5` with high effort/between-tools thinking, and registry revision `e372116305335f31`. Other environment overrides and historical job selections were not independently verified.

## Findings, ranked

1. **High — audio's requested model no longer identifies the effective model reliably.** `app_v3.py::_transcribe_audio_content` and `media_trackers/transcribe.py::_gemini_transcribe_audio` request `gemini-2.5-flash`. Google's current lifecycle page says those requests automatically route to Gemini 3.5 Flash-Lite starting December 1. Charlie's audio rates and labels still describe the older model. Reconcile returned model identity, current audio pricing and compatibility, then explicitly pin a tested replacement. Do not assume a redirect is an equivalent transcription service. [Google lifecycle documentation](https://aistudio.google.com/docs/deprecations).
2. **High — dead defaults remain reachable.** `app_v3.py::VALIDATION_MODELS` hardcodes Gemini 2.0 Flash, listed as shut down June 1. The OpenAI poster role still points to GPT Image 1, retired October 23. Its `ensure_active` guard correctly blocks spending, but the option remains configured and cannot produce an image. Replace or explicitly mark unavailable in the UI, using account availability and request compatibility checks. Do not silently choose a more expensive image model. [Google lifecycle](https://aistudio.google.com/docs/deprecations); [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations).
3. **High — legacy retry behavior can multiply ambiguous spending.** `app_v3.py::_is_retryable`, `call_llm_stream` and `_call_llm_stream_with_retry` can combine provider fallback with up to five outer attempts. A network timeout does not prove the first provider did no work. The newer investor/consolidated workflow has durable submission intent and stops ambiguous retries; older paths do not provide the same protection. Extend that existing mechanism to legacy paid workflows before optimizing throughput. Do not rerun failed historical jobs as a test.
4. **High — price/name selection is not a quality policy.** Standard and advanced fallback chains both end at GPT-4o. Advanced starts at Opus 4.6, then Gemini 2.5 Pro; these are not interchangeable quality contracts. Return/store both requested and effective model, disclose fallback on the output, and distinguish an explicitly authorized downgrade from a transport retry. `resolve_picker_spec` also substitutes the default for unknown keys: require an explicit selection for stale paid-job requests instead.
5. **Medium — writer and checker configuration is misleading for the new note modes.** `summary_lab.py::run` freezes `checkModel`, but investor and consolidated generation receive only `ask`, using the selected writer model for inventory, drafting and audit. Ordinary Lab receives a separate `check` callable. A Sonnet checker setting therefore does not lower audit cost for investor/consolidated notes. Introduce frozen per-stage routing, retaining the selected premium writer for final synthesis. Test whether a distinct checker actually detects more errors; different models alone do not establish factual independence.
6. **Medium — usage is insufficiently granular for optimization.** Lab's ledger labels all writer calls `generate` and separate checker calls `check`. Investor and consolidated already maintain named durable stages, but those names are not forwarded to the cost ledger. Record stage, requested/effective model, request-options revision, retry reason and usage together. Then measure cost per accepted note, not cost per API call. Unknown prices must remain unknown, never zero.
7. **Medium — repeated long context is not explicitly cached in Lab.** `ask_with_recovery` sends plain system/prompt strings; it does not declare cacheable source blocks. Several views and reviews reuse substantial source material. The Mac research/recap paths already use cache-control blocks. Reuse that pattern with stable source/inventory prefixes, account for cache-write premiums and expiration, and confirm actual cache-hit usage before claiming savings. Do not cache credentials or blend sources between meetings.
8. **Medium — registry maintenance and runtime reporting are incomplete.** Registry verification date is October 5. `public_status` reports configured roles, while runtime constants can be overridden by environment variables; direct literals also escape the registry. Sonnet 5.5 cache-hit price is stored as $0.20/M versus $0.10/M in current published pricing. Correct rates with targeted estimation tests and expose resolved server/agent roles separately. One verification date should not imply every model was recently checked. [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing).
9. **Medium — legacy resumed checks can be permanently blocked.** Lab chooses retired Sonnet 4.5 when a checkpoint contains old part checks. Preserving identity is correct, but a stopped run needs an explicit replacement proposal with the original frozen record retained. Never silently reinterpret an old approval as authorization for a new model.
10. **Product quality — many similarly styled outputs obscure their purpose.** Twelve retained views are useful for completeness, but duplicative prose and inconsistent reading surfaces make them difficult to evaluate. This release unifies section presentation and adds navigation; it does not remove sections, change prompts, relax source checks or treat a polished layout as proof of note quality.

## Actual routing in active code

| Workflow / code | Default or path | Implication |
|---|---|---|
| Automatic text/audio summaries; podcast full summaries; Meeting Notes (`app_v3.py::_run_auto_process_text`, `_meeting_notes_html`, `_run_podcast_fullsummary_job`) | Standard Sonnet 5.5 for most generation; fast Haiku 4.5 for selected short stages; shared fallback chain | Different outputs from one meeting can use different tiers. |
| Legacy detailed-summary and assessment endpoints (`generate_summary`, `generate_assessment`) | Direct Gemini 2.5 Flash with Haiku 4.5 fallback | These nested helpers bypass the shared standard routing; not equivalent to automatic summaries. |
| Audio transcription; tracked media | Gemini 2.5 Flash, audio fallback 2.5 Flash-Lite | Provider redirect makes effective identity important. |
| Transcript terminology cleanup | `long_form`: Sonnet 5.5; up to 64K output | Full transcript rewriting is potentially expensive and needs strict fidelity checks. |
| Summary Lab | `summary`: Opus 4.6, selectable/persisted; `summary_check`: Sonnet 5.5 | Environment overrides supported. |
| Investor Meeting Note and consolidated views | Saved Lab writer model, usually Opus 4.6, for all stages | Separate checker setting currently unused in these branches. |
| Summary comparison; meeting-question generation modules | `comparison`, `questions`: Opus 4.6 | Premium routing even for bounded questions/comparison. |
| Research Pipeline / one-pager picker | Research default Opus 4.6; one-pager inherits it | Protected choice. Individual saved selections may differ. |
| Decipher; meeting-prep picker | Opus 4.7; Sonnet 5.5 respectively | Separate defaults, not the research role. |
| Direct stock analysis, chat, research analysis, catalyst backend synthesis and audits | Sonnet 5.5 / standard | Source quality and approved context still govern useful output. |
| Meeting-prep document analysis, synthesis, questions | Standard tier | Different from the standalone question-generation module. |
| Research web search (`deepdive.py`) | Sonnet 5.5 | Search/tool charges are additional to text-token estimates. |
| Mac notes | `note`: Sonnet 5.5 | `CHARLIE_NOTE_MODEL` override; local deployment independent of server. |
| Mac recaps | Sonnet 5.5, GPT-4.1 or Gemini 2.5 Pro by provider | Provider selection changes both model and cost. |
| Mac provenance and catalyst audit | Direct Haiku 4.5 literals | Central fast-role changes do not reach these calls. |
| Validation | Sonnet 5.5, GPT-6 Luna, Gemini 2.0 Flash | Third configured validator is obsolete. |
| General fast/standard/advanced OpenAI fallback | GPT-6 Luna / GPT-4o / GPT-4o | No distinction between standard and advanced fallback. |
| Posters, slides, infographics | GPT Image 1 or Gemini 3 Pro Image Preview; outlines Sonnet 5.5 | Text-model quality/cost rules do not cover generated images. |

Source of role names: `model_registry.json`. Routing implementations: `app_v3.py`, `summary_lab.py`, `summary_comparison.py`, `meeting_question_generation.py`, `deepdive.py`, `charlie_local_agent.py`, `media_trackers/transcribe.py`. This map describes configured paths, not a claim that every path ran successfully in production today.

## Recommended target policy

| Task | Recommendation | Gate before switching |
|---|---|---|
| Final investor note / thesis synthesis | Evaluate Opus 5.5 against pinned Opus 4.6, with Sonnet 5.5 as a cost baseline | Blind review against edited UNH and a different meeting; factual and voice parity, complete Q&A, proper estimate attribution. |
| Structured source inventory and factual review | Sonnet 5.5 candidate; retain exact source passages and deterministic validation | No lost questions, qualifiers, nonanswers, dates or units. Premium escalation only for identified ambiguity. |
| Classification, metadata and short formatting | Haiku 5.5 candidate instead of direct Haiku 4.5 literals | Valid schema, exact identifiers, no invented facts; verify account access and context-tier pricing. |
| Second-provider adjudication | Evaluate a current OpenAI reasoning model only on disputed material claims | Compatible adapter and effective reasoning budget; do not invoke three validators routinely. |
| Audio | Explicitly supported Gemini audio model after redirect/format audit | Speaker, names, numbers and meeting completeness on authorized samples; current audio-specific cost. |
| Q&A preservation and numeric checks | Deterministic code first; model review for semantics | Exact exchange IDs/order, conditional language and ranges preserved. |
| Meeting Assessment | Keep separate from summary and thesis synthesis | Assess question quality, evasions and conduct without inventing intent or merging into investment facts. |
| Image production | Restore a supported selectable provider separately | Size/quality parameter compatibility, per-image estimate, explicit choice. |

Published Opus 5.5 token rates are $4 input/$20 output per million versus Charlie's stored Opus 4.6 rates of $5/$25. At identical uncached token counts, this is a 20% rate reduction, not a guarantee of a 20% cheaper or better note. Sonnet 5.5 is $2/$10. Haiku 5.5 starts at $0.10/$0.50 with a higher tier above 100K prompt tokens. These are evaluation candidates; this release makes no provider/model switch. [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing).

## Evaluation and rollout order

1. Fix model lifecycle visibility, effective identity and per-stage cost reporting. Preserve frozen jobs and original documents.
2. Move remaining literals into explicit registry roles, with adapter-level synthetic tests for request options, retirement, missing access and partial responses.
3. Freeze candidate stage policies on new jobs. Compare unedited outputs using the user's approved UNH note and complete original Q&A; use CP as an out-of-sample check. Keep investor estimates separate from management statements.
4. Judge material factual errors, coverage, unsupported precision, quote density, reading length, source/recording leakage and time/cost per acceptable note. A model's own score is not investor acceptance.
5. Switch one bounded role at a time after evidence. Keep old outputs accessible. No automatic reprocessing, acceptance or emails.

## UI implementation and validation

Shared `meeting-reader.jsx` scopes neutral section cards, black Calibri reading surfaces, spacing, tables, focus indicators and responsive controls to meeting outputs. Legacy Summaries cards, Summary Lab, consolidated views, Investor Meeting Note and Q&A Working Notes share that presentation. Summary Lab and consolidated notes have a section index that opens and focuses the chosen section without changing the app route. Copy, Email, Email with Options and Save to iCloud remain in supported section headers while collapsed.

Validation: 307 existing frontend tests and 24 model-policy/registry tests pass. Synthetic rendered production components were checked at 390, 768 and 1440 pixels for horizontal overflow, section navigation, collapse and visible header actions. This is layout/interaction evidence, not a live email/export or model-generation test. Existing content, private review records and approval requirements are retained.
