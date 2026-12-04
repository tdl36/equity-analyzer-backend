# Charlie testing cost policy

## Default sequence

1. Run the relevant safe local tests. No provider calls.
2. Replay received immutable model responses through the changed workflow. Network
   access and paid fallback must be disabled. Missing responses stop the replay.
3. Inspect the actual source, failed responses and output differences in the existing
   signed-in ChatGPT/Codex session. Use small source-backed cases for wording, attribution,
   units, qualifications, nonanswers and question coverage. Keep the generation inputs
   separate from the edited reference answer so the comparison is not contaminated.
4. If model behavior changed, test the affected prompt/stage on a small case first.
   Subscription-backed OpenAI evaluation is a prototype/review, not validation of Claude.
5. Only then run an explicitly authorized, budgeted production-provider check. Reuse
   unchanged stages, reserve worst-case cost before submission, stop on unknown billing,
   retain original outputs and log model/version/settings, input hashes, usage and cost.
   Full end-to-end model runs are release-level evidence, not the default debugging loop.

## Existing tools and observed proof

- `scripts/check_investor_note_benchmark.py`: source-bound deterministic checks; passing
  patterns are not a semantic quality certificate.
- `scripts/benchmark_investor_note.py`: explicit execution and conservative spend reservation;
  supports matching claim-checkpoint reuse for writer-only comparisons.
- `scripts/benchmark_meeting_models.py`: targeted model tasks with immutable call receipts.
- A private offline controlled-workflow replay helper is installed at
  `/Users/tonydlee/.codex/private/charlie-cost-controls/replay_controlled_meeting.py`.
  It rebuilds state from raw received responses, blocks socket connections and rejects
  missing calls instead of falling back to an API. HUM replay reproduced the recorded
  sections, canonical Q&A and blocked writing gate in approximately 0.3 seconds,
  with zero API calls. A missing-response test also stopped without paid fallback.
  This is local development tooling, not a deployed Charlie feature or fresh quality proof.

## Subscription-backed testing setup

ChatGPT sign-in is a supported Codex access route; API-key sessions are separately
billed. Official non-interactive Codex supports saved authentication, final JSON schemas
and file outputs. The private subscription-backed test runner explicitly verifies
ChatGPT sign-in, prohibits API-key fallback, and uses the supported Codex CLI. It still
consumes plan allowance. Do not scrape sessions or proxy hidden endpoints.

Both local CLI installations were repaired to 0.174.0. ChatGPT authentication and a
single synthetic subscription-backed generation were verified on December 4, 2026.

Use `/Users/tonydlee/.codex/private/charlie-cost-controls/charlie-test`:

- Default: `--recording <saved-response-directory> --output <new-private-directory>`.
  This runs offline replay, never a live model. HUM replay completed in 0.248 seconds,
  retaining 26 Q&A entries and the blocked writing gate with zero API calls.
- For small fresh model tests: `--mode pro --prompt <text-file> --output <new-private-directory>`.
  Uses normal ChatGPT authentication, rejects API-key login, removes inherited provider
  credentials and endpoint overrides, ignores user configuration, disables shell/apps/browser
  tools and web search, and never falls back to an API. Default inputs are capped at 16,000 characters. An explicitly requested full-meeting
  comparison can opt into `--full-source` (300,000-character ceiling, 15-minute deadline);
  this consumes subscription allowance and is not the default debugging loop.
  Saves frozen prompts, final answer, event usage and a receipt. Existing output directories
  are rejected; failed/ambiguous runs are not automatically resubmitted by the launcher.
- There is no paid API mode. Before any separate paid test, explain the affected stage,
  provider/model, estimated cost and conservative maximum, then obtain explicit authorization.
  A previous run authorization is not an unlimited allowance for follow-up testing.

The synthetic test preserved attribution, approximation, timing and qualification.
Its CLI overhead was 17,125 input tokens (10,368 cached), with 21 output tokens: subscription
usage is not free or unlimited. Prefer replay and review in the existing conversation;
combine related small assertions into a single bounded case when a fresh CLI test is needed.
This proves the access path and one small behavior, not HUM quality or Claude equivalence.
Production generation routing and existing outputs are unchanged.

Eligible subscription API-credit benefits are separate from included Codex usage and
must be activated for the correct API organization. They cover eligible OpenAI API
usage, not Anthropic charges. Do not switch production models merely to consume credits
without quality validation. Account-specific offers and organization IDs remain private.

## Limits of the policy

This document is an engineering operating rule, not an application-wide billing cap.
The private replay helper enforces zero network/model calls. Budgeted live scripts
provide their own reservation controls; no new production-wide spend gate was installed.
Do not claim any percent savings or model equivalence without measured evidence.
