# Subscription meeting pilot

This is an explicit local pilot of Charlie's existing controlled meeting workflow.
It does not change production audio-folder routing. Production transcription and
existing automatic text generation retain their current providers until a separate
cutover is verified.

Use the signed-in Codex CLI on the Mac. The runner checks for ChatGPT login, ignores
user configuration and rules, strips API credentials and endpoint overrides, disables
tools, and forces ChatGPT authentication. There is no API fallback. Subscription
allowance is consumed; this is not unlimited or zero-resource generation. The Mac
must remain awake, online and signed in for new stages to finish.

From the main checkout:

```sh
.venv/bin/python scripts/run_subscription_meeting.py prepare --workspace /private/path/new-pilot --summary-id SAVED_SUMMARY_ID
.venv/bin/python scripts/run_subscription_meeting.py run --workspace /private/path/new-pilot --max-calls 20
.venv/bin/python scripts/run_subscription_meeting.py status --workspace /private/path/new-pilot
.venv/bin/python scripts/run_subscription_meeting.py publish --workspace /private/path/new-pilot
```

Use a private directory outside the repository and watched iCloud folders. Preparation
freezes the saved original and existing versions. Generation reuses the same source
inventory, complete Q&A, separate Meeting Assessment, automatic corrections and
Investor Note claim checks as the controlled workflow. It is source-only: it does
not invent approved thesis or estimate context.

Each attempted stage has a private prompt, receipt, output and usage journal.
Completed output can be recovered after interruption without another model call.
An uncertain submission is never retried automatically. The process stops for
sign-in, allowance exhaustion, malformed output, invalid anchors or failed gates.
An explicit call-count ceiling bounds each pilot; it is not a token-cost estimate.
Source or implementation changes freeze recovery rather than silently mixing recipes.
Do not delete receipts to force retries. Investigate saved state before any new run.

Publication requires a completed Investor Note and all required views. It imports a
separate unaccepted review using the existing idempotent import endpoint, verifies
the exact stored state and checks the original row against its frozen snapshot.
An uncertain import stops for read-only reconciliation. Publication never applies
thesis changes, accepts notes, sends mail or starts model generation on the server.

Before automatic production cutover: complete a fresh unedited pilot and substantive
comparison, then integrate the existing Mac agent with queued text-generation work,
visible dependency/status reporting and explicit handling of subscription limits.
Do not enable silent paid fallback or duplicate legacy generation as a side effect.
