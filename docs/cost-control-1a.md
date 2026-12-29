# Charlie 2.0 Phase 1A

## Reading the dashboard

Settings → API usage shows recorded estimates for a rolling 7, 30 or 90 days. The cap panel always uses the current database calendar month. The provider, feature, model and stage panels are different groupings of the same cost. Never add them together. Provider purchases, subscriptions, credits, taxes and actual invoiced totals require separate reconciliation. The chart uses active dates. The feature, model and stage tables show up to 25, 15 and 60 rows respectively. Prior records are left intact.

No amount is assigned on installation. A previously configured monthly setting remains in effect. Saving a positive USD cap turns on price checks for covered calls. Removing it requires explicit confirmation in the UI. API clients must submit an explicit numeric zero to clear. The dashboard flags 80% committed. These are on-screen warnings only.

## Admission and receipts

The server uses PostgreSQL transaction advisory lock 462184033 for cap changes, admission and settlement. A pending llm_usage row commits before a provider call. The provider runs outside that transaction. Concurrent callers see the hold. Settlement updates the same row only while pending. A known provider rejection releases the hold. Unknown outcomes retain a hold until month rollover or administrative reconciliation. Logging a stage against an existing receipt annotates it without adding another charge. The ledger stores metadata only for new reservations. The Summary Lab experiment ID supports comparison with its saved call history.

Allowances use the configured price registry, the serialized input size with overhead, and the requested output ceiling. Audio uses a size allowance. These are estimates. Actual tokenization, cached prices, audio duration, tool fees, model substitutions by a provider and pricing changes can cause differences. Unknown model prices and unpriced image requests stop when a cap is active. Jobs already in progress when a cap changes may settle above it. No automatic downgrade or replay is introduced. Existing job-level and individual meeting approvals still apply.

Covered server paths include the shared provider adapters, streaming tier calls, Summary Lab generation and checking, validation repairs, comparisons, meeting questions, multi-analysis, document streaming proxy, transcript cleanup, cloud and media audio, slide outlines, selected image generation and deep-dive message calls. The local Mac process, external integrations, subscription calls, third-party web tools and provider accounts are outside this server guard. For account-wide protection use provider controls as well.

## Handling a hold

1. Check the period, stage, model, provider and timestamp. A pending job can still be running. Avoid resubmission.
2. Match provider usage with the job's saved receipts and call journal. Do not treat an interrupted stream as free. No automatic hold expiry within the month or user-facing manual release is provided.
3. If reconciliation requires correcting the ledger, review it separately with the owner. No retroactive corrections occur during deployment.

## Verification and rollback

Use the repository's safe unittest and frontend commands. The focused suite is python -m unittest tests.unit.test_cost_control. Install pgserver only in an isolated test environment to enable the disposable PostgreSQL cases. Never point fixtures at a production database. Verify invalid budgets, a simultaneous burst, provider rejection, partial streaming, an unpriced call and a month boundary. Use a signed-in owner session for final display checks. Do not generate a paid analysis for a smoke test.

Release the backend and Worker together after access is verified. Check Render /health against the intended revision and Worker /version against the build marker. If rollback is needed, pause new paid work, drain active calls and restore both prior versions. Preserve the ledger. The previous build does not subtract new holds when admitting jobs, so reconcile them before reopening paid work.
