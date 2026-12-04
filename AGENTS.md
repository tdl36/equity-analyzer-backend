# Charlie engineering contract

This file is the shared operating contract for any coding agent working on Charlie. Read `docs/AI_HANDOFF.md` next for the current production state and active priorities. Provider-specific files may add guidance, but they must not weaken these rules.

## Product standard

Charlie is a decision-support platform for professional equity analysts and portfolio managers. Preserve source fidelity, distinguish fact from interpretation, keep uncertainty visible, and require the investor to approve research or thesis changes. Never fabricate sources, completed collection, portfolio data, or successful validation. Never place or recommend trades automatically.

## Architecture

- `app_v3.py`: principal Flask API and older workflows.
- Extracted backend modules such as `summary_lab.py`, `catalyst_comparison.py`, `earnings_decks.py`, `investment_case.py`, and `case_signals.py`: newer bounded workflows.
- `src/app.jsx`: principal React application and routing. Larger newer workspaces live in separate `src/*.jsx` modules.
- `build-frontend.sh`: required frontend build. It compiles React with Babel block-scoping transformation before bundling with esbuild.
- `worker.js`: Cloudflare Worker, static frontend host, and production `/api/*` proxy.
- `charlie_local_agent.py`: Mac agent for iCloud, audio, catalyst, collection, and local processing. It normally talks to production.
- Production backend: Render/PostgreSQL. Production frontend: Cloudflare Workers.

## Protect user data and local state

- Preserve originals in iCloud `STOCKS`, `CATALYSTS`, and `SUMMARIES` folders.
- Do not delete, rename, redirect, or mass reprocess originals unless the user explicitly requests it.
- Do not apply thesis proposals, accept notes, approve recaps, send email, or launch paid research merely for testing.
- AlphaSense authentication and MFA are completed directly in AlphaSense. Never request credentials in chat or bypass authentication.
- The repository may contain unrelated dirty and untracked runtime state. Never run `git reset --hard`, `git clean`, blanket checkout/restore, or broad staging. Stage only files intentionally changed for the assigned task.
- Never expose `.env`, API keys, app passwords, cookies, private headers, licensed source bodies, or private research in commits or logs.

## Safe development and testing

- Never run `pytest`. Repository fixtures can truncate the local database.
- Backend tests: `.venv/bin/python -m unittest discover -s tests/unit`
- Frontend tests: `npm run test:frontend`
- Compile touched Python files with `.venv/bin/python -m py_compile ...`.
- Build production frontend with `npm run build` or `./build-frontend.sh`.
- Use local preview at `http://127.0.0.1:3000/?local=1`; `?local=0` uses production APIs.
- Agent-driven iCloud, audio, catalyst, and collection features normally execute against production even when the UI is local.
- Avoid paid/model-backed production runs solely for QA. Use existing safe unit tests and synthetic fixtures; label mock validation accurately.

## Cost-aware model testing

- Default development/testing spend is zero additional model API calls. Use safe unit
  tests and offline replay of existing immutable provider receipts first. Never use a
  live end-to-end generation merely to retest parsing, validation, rendering or recovery.
- Use the investor's existing signed-in ChatGPT/Codex workflow for source review,
  prompt design and small quality experiments where appropriate. That consumes plan
  allowance; it is not proof that a different production provider/model will behave identically.
- A replay is old recorded output processed by new code, not fresh model generation
  or evidence that a changed prompt improved quality. Label it accordingly.
- Paid benchmarks must target changed stages with frozen inputs, preserve reusable
  upstream results, and have an explicit scope and maximum spend authorized by the user.
  A request to fix code does not authorize a paid rerun. Do not bypass existing budgeted
  benchmark tools with ad hoc unbounded provider scripts; no fallback from replay or
  subscription access to billed API access. Never retry ambiguous submissions.
- Preserve source bytes and all original output versions. Private research, receipts,
  rubrics and generated comparison artifacts stay outside the repository.
- See `docs/testing-cost-policy.md` for the agreed testing sequence and current tooling.

## Release procedure

1. Inspect `git status` and preserve unrelated files.
2. Run focused tests, then the relevant broader safe suites.
3. Build the frontend.
4. Bump all three release markers together:
   - `worker.js`: `BUILD_VERSION`
   - `service-worker.js`: `BUILD_VERSION`
   - `src/app.jsx`: `BUILD_VERSION`
5. Commit source plus generated `build/` and `dist/` artifacts required by the change.
6. Push `main`; Render deploys the backend automatically.
7. Deploy the frontend with `npx wrangler deploy`.
8. Wait until `https://equity-analyzer-backend.onrender.com/health` reports the committed revision.
9. If `charlie_local_agent.py` changed, restart it with `launchctl kickstart -k gui/$(id -u)/com.charlie.local-agent` and inspect `/tmp/charlie-agent.stderr.log`.
10. Verify the hosted release and report what was actually tested.

Documentation-only commits do not require a release bump or deployment.

## Definition of done

- The requested behavior is implemented end to end.
- Failures and partial progress remain visible and recoverable.
- Duplicate submission and restart behavior are considered for long-running jobs.
- Desktop and mobile layouts remain readable for affected screens.
- Tests and build pass without destructive fixtures.
- Only intended files are committed.
- `docs/AI_HANDOFF.md` is updated when production state, major behavior, known risks, or the next priority changes.

## Assistant-assisted thesis handoff

When the user asks to draft a thesis from an accessible source folder and send it to
Charlie for review, use `thesis_handoff.py` and `docs/thesis-imports.md`. Prepare before
research to freeze the live baseline, read selected originals, write the compatible
draft privately, then submit and return its specific review link. Never approve it.
Keep private workspaces outside this repository and watched source folders. The helper
uses existing Mac credentials and no model API; folder inventory is not evidence of
review. Chats without local access must use the manual file workflow.

### Local testing entry point

Use `/Users/tonydlee/.codex/private/charlie-cost-controls/charlie-test` for model-workflow testing. Default mode is offline replay; explicit `--mode pro` is the default fresh-model route and requires verified ChatGPT authentication. Never silently fall back to API billing. Before any paid API test, tell the user its estimated cost and conservative maximum and obtain explicit authorization. See `docs/testing-cost-policy.md`.
