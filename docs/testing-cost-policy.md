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

## Subscription use and remaining setup

ChatGPT sign-in is a supported Codex access route; API-key sessions are separately
billed. Official non-interactive Codex supports saved authentication, final JSON schemas
and file outputs. Any future subscription-backed test runner must explicitly verify
ChatGPT sign-in, prohibit API-key fallback, and use normal supported clients. It still
consumes plan allowance. Do not scrape sessions or proxy hidden endpoints.

The local globally installed Codex CLI currently fails before starting due to a missing
native executable. No CLI model run was attempted. Existing interactive review can be
used immediately; batch CLI setup remains unimplemented until repaired and verified.

Eligible subscription API-credit benefits are separate from included Codex usage and
must be activated for the correct API organization. They cover eligible OpenAI API
usage, not Anthropic charges. Do not switch production models merely to consume credits
without quality validation. Account-specific offers and organization IDs remain private.

## Limits of the policy

This document is an engineering operating rule, not an application-wide billing cap.
The private replay helper enforces zero network/model calls. Budgeted live scripts
provide their own reservation controls; no new production-wide spend gate was installed.
Do not claim any percent savings or model equivalence without measured evidence.
