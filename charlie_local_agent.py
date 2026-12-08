#!/usr/bin/env python3
"""Charlie Local Agent -- processes note generation jobs using local iCloud files.

Runs on the user's Mac, polls the Charlie backend for pending note jobs,
reads source files from iCloud, calls Claude API, generates full research
notes with charts, and saves outputs locally + uploads to Charlie.

Usage:
    python3 charlie_local_agent.py                 # Run agent daemon
    python3 charlie_local_agent.py --api-key sk-...# Run with explicit API key
    python3 charlie_local_agent.py --once           # Process one job and exit
    python3 charlie_local_agent.py --ticker MDT     # Process specific ticker (no backend job needed)
    python3 charlie_local_agent.py --debug          # Verbose logging
"""
import model_registry

import os
import sys
import json
import base64
import io
import re
import time
import shutil
import signal
import subprocess
import argparse
import logging
import threading
import uuid
import zipfile
from pathlib import Path
from datetime import datetime
from typing import Optional
from xml.etree import ElementTree

import requests
import anthropic
import catalyst_delivery
import audio_intake_receipts
import audio_issue_notifications
from catalyst_sources import inventory as catalyst_inventory, fingerprint as catalyst_fingerprint, read_sources as read_catalyst_sources, SOURCE_EXTS as CATALYST_SOURCE_EXTS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STOCKS_DIR = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/STOCKS"
# Largest file synced to Charlie.
#
# Was 50MB, chosen arbitrarily and inconsistent with the server it uploads to:
# Flask accepts 500MB. The cap mattered because an unsynced file can only be
# used by the agent, so it silently decided which documents Charlie could ever
# generate a note from. Raised to match the server; genuinely huge PDFs are
# handled by sending extracted text rather than pages (see notegen.py), so size
# no longer decides whether a document is usable.
MAX_SYNC_BYTES = 400 * 1024 * 1024

# Model used for note generation.
#
# Was pinned to claude-sonnet-4-20250514, which has since been retired: the API
# answers 404 NotFoundError, so every note generated through the agent failed
# with an error that reads like a missing endpoint rather than a missing model.
# Overridable so a model change does not need a code edit next time.
NOTE_MODEL = model_registry.role("note", "CHARLIE_NOTE_MODEL")

# Source mtime at import. launchd starts this once and keeps it alive forever,
# so editing the file changes nothing until someone restarts it by hand -- and
# nothing reports that they have not. This agent ran for thirteen days on code
# predating a model-id fix, failing every note job with a 404 for a model that
# had been retired, while the corrected line sat on disk unread.
_MODEL_SOURCE_MTIMES = {p: p.stat().st_mtime_ns for p in (model_registry.PATH, Path(model_registry.__file__))}
_SOURCE_MTIME = None
try:
    _SOURCE_MTIME = os.path.getmtime(os.path.abspath(__file__))
except OSError:
    pass


def _source_changed() -> bool:
    """True when this file has been edited since the process started."""
    if _SOURCE_MTIME is None:
        return False
    try:
        return (os.path.getmtime(os.path.abspath(__file__)) != _SOURCE_MTIME or
                any(p.stat().st_mtime_ns != stamp for p, stamp in _MODEL_SOURCE_MTIMES.items()))
    except OSError:
        return False
CHARLIE_API = "https://equity-analyzer-backend.onrender.com"
POLL_INTERVAL = 5  # seconds
CONFIG_FILE = Path.home() / ".charlie_agent_config.json"
AGENT_SECRET_HEADER = "X-Agent-Secret"

# Telegram notifications
# Telegram credentials are resolved lazily via get_secret() at call time so
# they can come from env / Keychain / config file. Historical default values
# were hardcoded here and committed to the public GitHub repo — DO NOT
# reintroduce a literal default. Rotate the leaked token in BotFather.
TELEGRAM_BOT_TOKEN = ""  # populated in main() via get_secret('TELEGRAM_BOT_TOKEN')
TELEGRAM_CHAT_ID = ""    # populated in main() via get_secret('TELEGRAM_CHAT_ID')

log = logging.getLogger("charlie_agent")


def notify(message: str) -> None:
    """Send a Telegram notification to the user."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception:
        pass  # Don't let notification failures break the agent

# ---------------------------------------------------------------------------
# Sector map (mirrors backend PIPELINE_SECTOR_MAP / PIPELINE_TICKER_SECTOR)
# ---------------------------------------------------------------------------

PIPELINE_SECTOR_MAP = {
    "Pharma": ["MRK", "LLY", "JNJ", "PFE", "BMY", "ABBV"],
    "Biotech": ["GILD", "REGN", "VRTX"],
    "MedTech & Life Sci": ["MDT", "BDX", "BSX", "ABT", "TMO", "DHR", "DGX"],
    "Managed Care & Distro": ["UNH", "CI", "CVS", "COR", "CAH"],
    "Industrials": ["RTX", "GD", "CARR", "ETN", "DE", "PH", "DOV", "MMM", "RSG", "UNP", "NSC"],
    "REITs": ["VTR", "PLD", "AVB", "AMT"],
}

PIPELINE_TICKER_SECTOR: dict[str, str] = {}
for _sec, _tks in PIPELINE_SECTOR_MAP.items():
    for _tk in _tks:
        PIPELINE_TICKER_SECTOR[_tk] = _sec


def get_sector(ticker: str) -> str:
    return PIPELINE_TICKER_SECTOR.get(ticker, "Other")


# ---------------------------------------------------------------------------
# Playbook (matches backend RESEARCH_NOTE_PLAYBOOK exactly)
# ---------------------------------------------------------------------------

RESEARCH_NOTE_PLAYBOOK = """
## NOTE FORMAT — FOLLOW THIS STRUCTURE EXACTLY

### Header (lines 1-4):
Line 1: # Company Name (TICKER)
Line 2: Month Year | Version X.X
Line 3: (blank)
Line 4: Price: ~$XX | Mkt Cap: ~$XXB | FY26E EPS: ~$X.XX | P/E: ~XXx | FCF Yield: ~X.X%
Line 5: Conclusion: Own / Avoid / Revisit at $X | Next Catalyst: [specific event + date]

### Section structure (numbered, use ## N. Title format):

## 1. Executive Summary / Investment Thesis
- Start with a 1-paragraph business overview (what the company does, key context)
- Then **Bull case (3-4 bullets):** with bold headers per bullet
- Then **Bear case (3-4 bullets):** with bold headers per bullet
- Then a **Probability-Weighted Scenario Analysis** markdown table:
  | Scenario | FY27E EPS | Target Price | Implied P/E | Probability | Key Assumptions |

## 2. Business Overview & Segment Breakdown
- Segment breakdown as a markdown table: | Segment | Revenue | % of Total | Adj OP | Margin |
- Reference charts inline: ![TICKER Revenue Breakdown](TICKER_Revenue_Breakdown.png)
- Key sub-business callouts with bold headers

## 3. Key Revenue & Earnings Drivers
- FY bridge with specific numbers (volume/mix, price, cost, commodity, capital allocation)
- Growth algorithm if management provides one
- Use sub-headers for different driver categories

## 4. What the Street Is Debating
- 2-3 numbered debates as sub-headers: **Debate #1: [question]**
- For each: state both sides, then "My view:" or "I think:" with a clear stance
- Be specific with data points supporting each side

## 5. Financial Summary
- Multi-year markdown table: | Metric | FY2023A | FY2024A | FY2025A | FY2026E | FY2027E |
- Include: Revenue, YoY Growth, Adj OP, OP Margin, Adj EPS, EPS Growth, FCF, Net Debt/EBITDA, Capital Returned

## 6. Valuation & Catalysts
- Current trading multiples (P/E, EV/EBITDA)
- Peer context with specific comparisons
- "My take:" paragraph with clear assessment
- Catalyst Calendar as markdown table: | Date | Event | Significance |

## 7. Management & Capital Allocation
- CEO background and track record
- Key strategic decisions and execution assessment
- Capital allocation priorities (buybacks, dividends, M&A, deleveraging)

## 8. Risks
- 5-7 bullet points, each with bold header and specific quantification where possible

## 9. Bottom Line
- 2-3 paragraphs with clear actionable conclusion
- Specific price levels for action
- Conditions to watch for thesis change
- Relative positioning vs other names in coverage

### RECENCY & DATA PRIORITY:
- When source documents span multiple reporting periods (e.g., Q3 vs Q4 earnings), ALWAYS use the most recent quarter's data for financial metrics, guidance, estimates, and forward targets
- Explicitly state which quarter/period the data reflects (e.g., "as of Q4 2025 earnings")
- If prior analysis referenced older data (e.g., Q3 guidance), update ALL relevant metrics to the latest available (revenue, EPS, margins, guidance ranges)
- Flag material changes from prior period: "Updated from Q3: revenue guidance raised from $X to $Y"
- Do NOT carry forward stale estimates when newer data is available in the source documents
- For valuation multiples and price targets, use the most recent earnings/guidance as the basis

### STRICT RULES:
- NEVER reference specific analyst names, firms, or broker ratings in the main note
- Synthesize data points but attribute nothing to specific brokers
- Hard facts (reported financials, FDA approvals, deals, guidance) = state directly
- Do NOT use sellside sentiment, consensus ratings, or target ranges as reasons to buy/sell
- The investment thesis must stand on fundamentals alone
- NEVER attribute headline YoY EPS growth to a single narrative driver without decomposing the bridge
- Cross-check every narrative claim against data tables
- When FY EPS includes >$0.50/share in non-recurring items, flag explicitly
- Distinguish reported vs underlying/organic growth rates
- Use markdown tables for ALL tabular data (segments, financials, catalysts, scenarios)

### SECTOR-SPECIFIC ADDITIONS:
- Pharma/Biotech: Patent cliffs, pipeline table, LOE timeline, stacked revenue charts
- MedTech: Procedure volume trends, ASP dynamics, new product cycles
- Managed Care: Membership trends, MLR, PBM reform risk, star ratings
- Distribution: Drug pricing dynamics, biosimilar opportunity, generic deflation
- Industrials: Cycle positioning, book-to-bill, aftermarket mix, margin expansion
- REITs: Same-store NOI, occupancy, cap rates, lease spreads, FFO/AFFO

### TONE:
- Write as if Tony (the analyst) is authoring the note to his PM
- Confident, concise, first-person: "I think...", "My view is..."
- No hedging language like "it could potentially maybe..."
- Lead with conclusion, support with evidence
- Use precise numbers — don't round $4.69B to "about $5B"
- No emojis, no filler, no fluff
"""

# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------


def load_config() -> dict:
    """Load persisted config from ~/.charlie_agent_config.json."""
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text())
        except Exception:
            pass
    return {}


def save_config(cfg: dict) -> None:
    """Persist config to ~/.charlie_agent_config.json."""
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))


def load_api_key_from_config() -> Optional[str]:
    return load_config().get("api_key")


def get_agent_secret() -> Optional[str]:
    """Return agent secret for authenticating with backend agent endpoints."""
    return os.environ.get("CHARLIE_AGENT_SECRET") or load_config().get("agent_secret")


# Keychain integration. The launchd plist used to ship API keys in plaintext
# EnvironmentVariables (Time Machine + iCloud Library backups copied them
# verbatim). Now: keys live in macOS Keychain under service "charlie-agent",
# and this helper falls back through env -> Keychain -> ~/.charlie_agent_config.json
# in that order so existing dev environments keep working.
_KEYCHAIN_SERVICE = "charlie-agent"


def _read_keychain(account: str) -> Optional[str]:
    """Read a generic password from the user's login Keychain.
    Returns None if missing, the `security` binary is unavailable, or the
    user denied keychain access. Never raises."""
    try:
        result = subprocess.run(
            ["security", "find-generic-password", "-s", _KEYCHAIN_SERVICE, "-a", account, "-w"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip() or None
    except Exception as e:
        log.debug(f"Keychain read for {account} failed: {e}")
    return None


def get_secret(name: str) -> Optional[str]:
    """Resolve a secret by precedence: env var -> Keychain -> config file.
    Use this everywhere instead of os.environ.get for API keys."""
    val = os.environ.get(name)
    if val:
        return val
    val = _read_keychain(name)
    if val:
        return val
    cfg = load_config()
    return cfg.get(name) or cfg.get(name.lower())


# ---------------------------------------------------------------------------
# Backend communication
# ---------------------------------------------------------------------------


def _agent_headers() -> dict:
    secret = get_agent_secret()
    headers = {"Content-Type": "application/json"}
    if secret:
        headers[AGENT_SECRET_HEADER] = secret
    # API key auth for backend authentication
    api_key = get_secret("CHARLIE_API_KEY") or ""
    if api_key:
        headers["Authorization"] = f"ApiKey {api_key}"
    return headers


def _read_icloud_bytes(path, retries=3, wait=2.0):
    """Read a file that may be an un-materialized iCloud placeholder.

    iCloud lists files (with their full size) before the bytes are downloaded
    locally, so a plain read can fail with errno 11 (EDEADLK / "Resource deadlock
    avoided") or 35 (EAGAIN). On those, force a `brctl download` and retry a few
    times. Raises the last error if the file never materializes.
    """
    p = Path(path)
    for attempt in range(retries):
        try:
            return p.read_bytes()
        except OSError as oe:
            if oe.errno in (11, 35) and attempt < retries - 1:
                log.info(f"  iCloud not ready for {p.name} (errno {oe.errno}); "
                         f"forcing download (try {attempt + 1}/{retries})")
                try:
                    subprocess.run(['/usr/bin/brctl', 'download', str(p)],
                                   capture_output=True, timeout=120)
                except Exception as e:
                    log.debug(f"brctl download failed for {p.name}: {e}")
                time.sleep(wait)
            else:
                raise


def shared_provider_key(provider: str) -> str:
    """Resolve each new job from Charlie; never fall back to a stale Mac key."""
    response = requests.get(CHARLIE_API+'/api/agent/provider-credentials/'+provider,
                            headers=_agent_headers(), timeout=20)
    if response.status_code != 200:
        raise RuntimeError('Shared provider configuration unavailable; no model request started')
    key = response.json().get('key')
    if not isinstance(key, str) or not key:
        raise RuntimeError('Configure the shared provider in Charlie Settings → Connections')
    return key


def poll_for_jobs() -> list[dict]:
    """Poll backend for pending note generation jobs."""
    try:
        resp = requests.get(
            f"{CHARLIE_API}/api/pipeline/jobs",
            params={"status": "queued", "limit": 10},
            headers=_agent_headers(),
            timeout=15,
        )
        if resp.status_code == 200:
            jobs = resp.json().get("jobs", [])
            # Filter for jobs the local agent handles
            return [j for j in jobs if j.get("job_type") in ("note", "synthesis", "scan_catalysts")]
    except requests.exceptions.ConnectionError:
        log.warning("Backend unreachable -- will retry")
    except Exception as e:
        log.warning(f"Poll error: {e}")
    return []


_job_claim_tokens = {}
_active_job_claims = set()


def maintain_job_leases():
    """Renew active workers before recovering expired synthesis claims."""
    claims=[{'id':jid,'claimToken':owner} for jid,owner in list(_job_claim_tokens.items()) if jid in _active_job_claims]
    requests.post(CHARLIE_API+'/api/agent/job-leases',headers=_agent_headers(),json={'jobs':claims[:20]},timeout=15).raise_for_status()
    requests.post(CHARLIE_API+'/api/agent/recover-jobs',headers=_agent_headers(),json={},timeout=15).raise_for_status()
    requests.post(CHARLIE_API+'/api/agent/recover-amendments',headers=_agent_headers(),json={},timeout=15).raise_for_status()
    requests.post(CHARLIE_API+'/api/agent/advance-command-proposals',headers=_agent_headers(),json={},timeout=45).raise_for_status()
    requests.post(CHARLIE_API+'/api/agent/advance-meeting-commands',headers=_agent_headers(),json={},timeout=45).raise_for_status()


def verify_job_claim(job_id):
    owner=_job_claim_tokens.get(job_id)
    if not owner:raise ValueError('Worker claim is missing; refusing a new provider call')
    r=requests.post(CHARLIE_API+'/api/agent/job-leases',headers=_agent_headers(),json={'jobs':[{'id':job_id,'claimToken':owner}]},timeout=15)
    r.raise_for_status()
    if job_id not in r.json().get('active',[]):raise ValueError('Worker claim was revoked; refusing a new provider call')


def claim_job(job_id: str) -> bool:
    """Attempt to claim a job via the agent claim endpoint.

    A missing or uncertain claim never starts research.
    """
    try:
        owner=_job_claim_tokens.setdefault(job_id,str(uuid.uuid4()))
        resp = requests.post(
            f"{CHARLIE_API}/api/agent/claim",
            json={"jobId": job_id, "agentId": _agent_id(), "claimToken":owner},
            headers=_agent_headers(),
            timeout=15,
        )
        if resp.status_code == 200:
            _active_job_claims.add(job_id)
            return True
        if resp.status_code in (400,404,409):_job_claim_tokens.pop(job_id,None)
        return False
    except Exception as e:
        log.debug(f"Claim endpoint unavailable ({e}); leaving job unclaimed")
        return False

    return False


def update_job_progress(
    job_id: str,
    status: str,
    step: str,
    progress: Optional[int],
    error: Optional[str] = None,
    result: Optional[dict] = None,
) -> None:
    """Update pipeline job progress on Charlie backend."""
    try:
        payload = {
                "jobId": job_id,
                "claimToken": _job_claim_tokens.get(job_id),
                "status": status,
                "currentStep": step,
                "progress": progress,
                "error": error,
        }
        if result:
            payload["result"] = result
        resp = requests.post(
            f"{CHARLIE_API}/api/agent/update-job",
            json=payload,
            headers=_agent_headers(),
            timeout=15,
        )
        if resp.status_code != 200:
            # Fallback
            _update_job_progress_fallback(job_id, status, step, progress, error)
    except Exception:
        _update_job_progress_fallback(job_id, status, step, progress, error)


def _update_job_progress_fallback(
    job_id: str,
    status: str,
    step: str,
    progress: Optional[int],
    error: Optional[str] = None,
) -> bool:
    """Fallback: POST to a generic update endpoint or accept that we can't update."""
    # If no agent endpoints exist yet, log locally and continue
    log.debug(f"Job {job_id[:12]}... => {status} / {step} / {progress}%")
    return True


def complete_job(job_id: str, result: dict) -> None:
    """Mark a job as complete and upload result summary."""
    try:
        requests.post(
            f"{CHARLIE_API}/api/agent/complete",
            json={"jobId": job_id, "result": result},
            headers=_agent_headers(),
            timeout=30,
        )
    except Exception:
        pass
    # Always update status as well
    update_job_progress(job_id, "complete", "Complete", 100)


def upload_note_to_charlie(
    ticker: str,
    note_md: str,
    sources_md: str,
    changelog_md: str,
    docx_path: Optional[Path],
    chart_paths: list[Path],
    version: str,
    metadata: dict,
) -> bool:
    """Upload the completed note to Charlie's backend."""
    docx_b64 = ""
    if docx_path and docx_path.exists():
        docx_b64 = base64.b64encode(docx_path.read_bytes()).decode("ascii")

    charts_payload: list[dict] = []
    for cp in chart_paths:
        if cp and cp.exists():
            chart_type = "revenue" if "Revenue" in cp.name else "profit"
            charts_payload.append(
                {
                    "type": chart_type,
                    "filename": cp.name,
                    "data": base64.b64encode(cp.read_bytes()).decode("ascii"),
                }
            )

    note_id = str(uuid.uuid4())
    payload = {
        "noteId": note_id,
        "ticker": ticker,
        "version": version,
        "noteMarkdown": note_md,
        "sourcesMarkdown": sources_md,
        "changelogMarkdown": changelog_md,
        "noteDocx": docx_b64,
        "charts": [{"type": c["type"], "filename": c["filename"]} for c in charts_payload],
        "chartsData": charts_payload,
        "metadata": metadata,
    }

    try:
        resp = requests.post(
            f"{CHARLIE_API}/api/agent/save-note",
            json=payload,
            headers=_agent_headers(),
            timeout=120,
        )
        if resp.status_code == 200:
            log.info(f"Note uploaded to Charlie: {ticker} v{version}")
            return True
        else:
            log.warning(f"Upload returned {resp.status_code}: {resp.text[:200]}")
            return False
    except Exception as e:
        log.error(f"Upload failed: {e}")
        return False


def _agent_id() -> str:
    """Stable agent ID for this machine."""
    import platform

    return f"local-{platform.node()}"


def process_pending_syncs() -> None:
    """Check for pending sync-to-local jobs and write edited notes back to iCloud."""
    try:
        resp = requests.get(
            f"{CHARLIE_API}/api/agent/sync-to-local",
            headers=_agent_headers(),
            timeout=15,
        )
        if resp.status_code != 200:
            return
        syncs = resp.json().get("syncs", [])
        for sync in syncs:
            ticker = sync.get("ticker", "")
            if not ticker:
                continue
            # Phase 3c: earnings recap sync -> CATALYSTS/{ticker}/{topic}/RECAP_*.md
            if sync.get("kind") == "earnings_recap":
                try:
                    topic = (sync.get("topic") or "").strip()
                    filename = sync.get("filename") or "RECAP.md"
                    md = sync.get("markdown") or ""
                    if not topic or not md:
                        log.warning(f"  Recap sync: missing topic/markdown for {ticker}, skipping")
                        continue
                    topic_dir = CATALYSTS_DIR / ticker / topic
                    topic_dir.mkdir(parents=True, exist_ok=True)
                    safe_name = "".join(c for c in filename if c not in "/\\:")[:120] or "RECAP.md"
                    path = topic_dir / safe_name
                    path.write_text(md, encoding="utf-8")
                    log.info(f"  Recap synced: {ticker}/{topic}/{path.name} ({len(md):,} chars)")
                    notify(f"*Charlie Agent:* Earnings recap saved to iCloud\n{ticker}/{topic}/{path.name}")
                except Exception as e:
                    log.warning(f"  Recap sync failed for {ticker}: {e}")
                continue
            ticker_dir = STOCKS_DIR / ticker
            if not ticker_dir.exists():
                log.warning(f"  Sync: no folder for {ticker}, skipping")
                continue
            month = datetime.now().strftime("%b%Y")
            # Write markdown files
            note_md = sync.get("noteMarkdown", "")
            if note_md:
                path = ticker_dir / f"{ticker}_Note_{month}.md"
                path.write_text(note_md, encoding="utf-8")
                log.info(f"  Synced: {path.name}")
            sources_md = sync.get("sourcesMarkdown", "")
            if sources_md:
                path = ticker_dir / f"{ticker}_Sources_{month}.md"
                path.write_text(sources_md, encoding="utf-8")
                log.info(f"  Synced: {path.name}")
            changelog_md = sync.get("changelogMarkdown", "")
            if changelog_md:
                path = ticker_dir / f"{ticker}_Changelog.md"
                path.write_text(changelog_md, encoding="utf-8")
                log.info(f"  Synced: {path.name}")
            # Regenerate .docx from edited markdown
            if note_md:
                try:
                    company = ticker
                    try:
                        r = requests.get(f"{CHARLIE_API}/api/analysis/{ticker}", headers=_agent_headers(), timeout=10)
                        if r.status_code == 200:
                            company = r.json().get("company", ticker) or ticker
                    except Exception:
                        pass
                    # Find existing chart PNGs in the folder
                    chart_paths = [f for f in sorted(ticker_dir.glob(f"{ticker}_*_Breakdown.png"))]
                    docx_path = generate_note_docx(ticker, company, note_md, chart_paths, ticker_dir)
                    if docx_path:
                        log.info(f"  Synced: {docx_path.name}")
                except Exception as e:
                    log.warning(f"  DOCX regeneration failed: {e}")
            notify(f"*Charlie Agent:* Synced edited {ticker} note to iCloud (md + docx)")
    except Exception as e:
        log.debug(f"Sync check failed: {e}")


def import_existing_notes() -> None:
    """Scan all ticker folders for existing _Note_ .md files and upload to Charlie.

    Only imports notes that don't already exist in Charlie's database.
    Runs once on agent startup.
    """
    if not STOCKS_DIR.exists():
        return
    imported = 0
    for ticker_dir in sorted(STOCKS_DIR.iterdir()):
        if not ticker_dir.is_dir() or ticker_dir.name.startswith('.') or ticker_dir.name.startswith('_'):
            continue
        ticker = ticker_dir.name.upper()

        # Check if Charlie already has a note for this ticker
        try:
            r = requests.get(f"{CHARLIE_API}/api/notes/{ticker}", headers=_agent_headers(), timeout=10)
            if r.status_code == 200:
                continue  # Already has a note, skip
            if r.status_code != 404 or r.json() != {'error': 'No note found'}:
                log.warning("Existing-note inventory unavailable; startup import deferred without reading originals")
                return
        except Exception:
            log.warning("Existing-note inventory unavailable; startup import deferred without reading originals")
            return

        # Find _Note_ .md file
        note_files = sorted(ticker_dir.glob(f"{ticker}_Note_*.md"))
        if not note_files:
            continue
        note_file = note_files[-1]  # latest

        # Find matching sources and changelog
        sources_files = sorted(ticker_dir.glob(f"{ticker}_Sources_*.md"))
        changelog_files = sorted(ticker_dir.glob(f"{ticker}_Changelog*.md"))

        try:
            note_md = note_file.read_text(encoding="utf-8")
            sources_md = sources_files[-1].read_text(encoding="utf-8") if sources_files else ""
            changelog_md = changelog_files[-1].read_text(encoding="utf-8") if changelog_files else ""

            # Find chart PNGs
            charts_payload = []
            for cp in sorted(ticker_dir.glob(f"{ticker}_*_Breakdown.png")):
                chart_type = "revenue" if "Revenue" in cp.name else "profit"
                charts_payload.append({
                    "type": chart_type,
                    "filename": cp.name,
                    "data": base64.b64encode(cp.read_bytes()).decode("ascii"),
                })

            # Find docx
            docx_b64 = ""
            docx_files = sorted(ticker_dir.glob(f"{ticker}_Note_*.docx"))
            if docx_files:
                docx_b64 = base64.b64encode(docx_files[-1].read_bytes()).decode("ascii")

            # Extract version from filename or changelog
            version = "1.0"
            if changelog_md:
                import re as _re
                ver_match = _re.search(r'Version\s+(\d+\.\d+)', changelog_md)
                if ver_match:
                    version = ver_match.group(1)

            # Upload to Charlie
            resp = requests.post(
                f"{CHARLIE_API}/api/agent/save-note",
                json={
                    "noteId": str(uuid.uuid4()),
                    "ticker": ticker,
                    "version": version,
                    "noteMarkdown": note_md,
                    "sourcesMarkdown": sources_md,
                    "changelogMarkdown": changelog_md,
                    "noteDocx": docx_b64,
                    "charts": [{"type": c["type"], "filename": c["filename"]} for c in charts_payload],
                    "chartsData": charts_payload,
                    "metadata": {"importedFromICloud": True, "sourceFile": note_file.name},
                },
                headers=_agent_headers(),
                timeout=120,
            )
            if resp.status_code == 200:
                imported += 1
                log.info(f"  Imported existing note: {ticker} (v{version}) from {note_file.name}")
        except Exception as e:
            log.warning(f"  Failed to import {ticker} note: {e}")

    if imported:
        log.info(f"Imported {imported} existing notes to Charlie")


def import_existing_documents() -> None:
    """Bulk upload source documents (PDFs, xlsx) from iCloud folders to Charlie.

    Only uploads files not already in Charlie's document_files table.
    Scans main folder + Processed/ folder for each ticker.
    Runs once on agent startup.
    """
    if not STOCKS_DIR.exists():
        return

    UPLOAD_EXTS = {".pdf", ".xlsx", ".xls"}
    uploaded = 0
    skipped = 0

    for ticker_dir in sorted(STOCKS_DIR.iterdir()):
        if not ticker_dir.is_dir() or ticker_dir.name.startswith(".") or ticker_dir.name.startswith("_"):
            continue
        ticker = ticker_dir.name.upper()

        # Get list of documents already in Charlie for this ticker
        existing_filenames = set()
        try:
            r = requests.get(
                f"{CHARLIE_API}/api/documents/{ticker}",
                headers=_agent_headers(),
                timeout=15,
            )
            if r.status_code != 200:
                log.warning("Document inventory unavailable; startup import deferred without reading originals")
                return
            inventory = r.json()
            docs = inventory.get("documents") if isinstance(inventory, dict) else None
            if not isinstance(docs, list) or any(not isinstance(doc, dict) or not isinstance(doc.get("filename"), str) or not doc["filename"] for doc in docs):
                log.warning("Document inventory incomplete; startup import deferred without reading originals")
                return
            existing_filenames = {doc["filename"] for doc in docs}
        except Exception:
            log.warning("Document inventory unavailable; startup import deferred without reading originals")
            return

        # Scan main folder + Processed/ + any subfolders for source docs
        dirs_to_scan = [ticker_dir]
        for d in ticker_dir.iterdir():
            if d.is_dir() and d.name not in ("Prior Versions", ".icloud"):
                dirs_to_scan.append(d)

        docs_to_upload = []
        for scan_dir in dirs_to_scan:
            for f in sorted(scan_dir.iterdir()):
                if f.is_dir() or f.name.startswith(".") or f.name.startswith("~$"):
                    continue
                if f.suffix.lower() not in UPLOAD_EXTS:
                    continue
                if f.name in existing_filenames:
                    skipped += 1
                    continue
                if f.stat().st_size > MAX_SYNC_BYTES:
                    continue
                docs_to_upload.append(f)

        if not docs_to_upload:
            continue

        # Upload in batches of 3 to avoid overwhelming the backend
        for i in range(0, len(docs_to_upload), 3):
            batch = docs_to_upload[i : i + 3]
            documents = []
            for f in batch:
                try:
                    file_data = base64.b64encode(_read_icloud_bytes(f)).decode("ascii")
                    ext = f.suffix.lower()
                    documents.append(
                        {
                            "filename": f.name,
                            "fileData": file_data,
                            "fileType": ext.lstrip("."),
                            "mimeType": {
                                ".pdf": "application/pdf",
                                ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                ".xls": "application/vnd.ms-excel",
                            }.get(ext, "application/octet-stream"),
                        }
                    )
                except Exception as e:
                    log.warning(f"  Could not read {f.name}: {e}")

            if documents:
                try:
                    resp = requests.post(
                        f"{CHARLIE_API}/api/documents/save",
                        json={"ticker": ticker, "documents": documents, "preserveExisting": True},
                        headers=_agent_headers(),
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        saved = resp.json().get('savedCount')
                        if type(saved) is not int or not 0 <= saved <= len(documents):
                            log.warning("Startup import receipt incomplete; inspect saved inventory before retrying")
                            return
                        uploaded += saved
                        skipped += len(documents) - saved
                        log.info(f"  Startup import {ticker}: {saved} saved, {len(documents) - saved} already present")
                except Exception as e:
                    log.warning(f"  Upload failed for {ticker}: {e}")

    if uploaded:
        log.info(f"Imported {uploaded} source documents to Charlie ({skipped} already existed)")


def check_and_fulfill_doc_requests() -> None:
    """Check backend for urgent document upload requests and fulfill them."""
    try:
        r = requests.get(
            f"{CHARLIE_API}/api/agent/doc-requests",
            headers=_agent_headers(),
            timeout=10,
        )
        if r.status_code != 200:
            return
        pending = r.json().get('requests', [])
        if not pending:
            return

        UPLOAD_EXTS = {".pdf", ".xlsx", ".xls", ".csv"}

        def _resolve_path(ticker: str, folder: str, filename: str) -> Optional[Path]:
            """Map a (folder, filename) pair from the backend's wantedFiles list
            to an actual filesystem path under either STOCKS or CATALYSTS."""
            if folder.startswith('Catalysts/'):
                rel = folder[len('Catalysts/'):]
                return CATALYSTS_DIR / ticker / rel / filename
            if folder == 'main' or not folder:
                return STOCKS_DIR / ticker / filename
            return STOCKS_DIR / ticker / folder / filename

        for req in pending:
            ticker = req['ticker']
            wanted = req.get('wantedFiles', []) or []
            log.info(f"Urgent doc upload requested for {ticker} (wanted={len(wanted)})")

            # Get existing docs in Charlie to avoid duplicates
            existing_filenames = set()
            try:
                resp = requests.get(
                    f"{CHARLIE_API}/api/documents/{ticker}",
                    headers=_agent_headers(),
                    timeout=15,
                )
                if resp.status_code == 200:
                    for doc in resp.json().get("documents", []):
                        existing_filenames.add(doc.get("filename", ""))
            except Exception:
                pass

            docs_to_upload: list[Path] = []
            if wanted:
                # Targeted fetch: only the specific files the backend asked for.
                # Routes catalyst-folder paths to CATALYSTS_DIR, everything else
                # to STOCKS_DIR. This is the path that actually picks up
                # "iCloud Only" files the user selected in the Update Config modal.
                for wf in wanted:
                    fn = wf.get('filename', '').strip()
                    folder = wf.get('folder', 'main') or 'main'
                    if not fn or fn in existing_filenames:
                        continue
                    p = _resolve_path(ticker, folder, fn)
                    if p is None or not p.exists():
                        log.warning(f"  Wanted file not found at {p}")
                        continue
                    if p.suffix.lower() not in UPLOAD_EXTS:
                        continue
                    if p.stat().st_size > MAX_SYNC_BYTES:
                        log.warning(f"  Skipping {p.name} — exceeds {MAX_SYNC_BYTES // (1024*1024)}MB upload cap")
                        continue
                    docs_to_upload.append(p)
                log.info(f"  Resolved {len(docs_to_upload)} of {len(wanted)} wanted files")
            else:
                # Legacy fallback: scan main STOCKS folder for any source doc.
                ticker_dir = STOCKS_DIR / ticker
                if not ticker_dir.exists():
                    log.warning(f"  Ticker folder not found: {ticker_dir}")
                    continue
                log.info(f"  Found {ticker} folder, {len(existing_filenames)} already in DB, scanning...")
                for f in sorted(ticker_dir.iterdir()):
                    if f.is_dir() or f.name.startswith('.') or f.name.startswith('~$'):
                        continue
                    if f.suffix.lower() not in UPLOAD_EXTS:
                        continue
                    if f.name in existing_filenames:
                        continue
                    if f.stat().st_size > MAX_SYNC_BYTES:
                        continue
                    docs_to_upload.append(f)

            log.info(f"  {len(docs_to_upload)} docs to upload for {ticker}")
            uploaded = 0
            for i in range(0, len(docs_to_upload), 3):
                batch = docs_to_upload[i : i + 3]
                documents = []
                for f in batch:
                    try:
                        file_data = base64.b64encode(_read_icloud_bytes(f)).decode("ascii")
                        ext = f.suffix.lower()
                        documents.append({
                            "filename": f.name,
                            "fileData": file_data,
                            "fileType": ext.lstrip("."),
                            "mimeType": {
                                ".pdf": "application/pdf",
                                ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                ".xls": "application/vnd.ms-excel",
                                ".csv": "text/csv",
                            }.get(ext, "application/octet-stream"),
                        })
                    except Exception as e:
                        log.warning(f"  Could not read {f.name}: {e}")

                if documents:
                    try:
                        resp = requests.post(
                            f"{CHARLIE_API}/api/documents/save",
                            json={"ticker": ticker, "documents": documents},
                            headers=_agent_headers(),
                            timeout=120,
                        )
                        if resp.status_code == 200:
                            uploaded += len(documents)
                            for d in documents:
                                log.info(f"  Uploaded: {ticker}/{d['filename']}")
                    except Exception as e:
                        log.warning(f"  Upload failed for {ticker}: {e}")

            # Confirm upload complete
            try:
                requests.post(
                    f"{CHARLIE_API}/api/agent/doc-upload-complete",
                    json={"ticker": ticker, "count": uploaded},
                    headers=_agent_headers(),
                    timeout=10,
                )
            except Exception:
                pass
            log.info(f"  Uploaded {uploaded} docs for {ticker}")

    except Exception as e:
        log.error(f"Doc request check failed: {e}")
        import traceback
        traceback.print_exc()


def auto_unzip_stock_folders() -> None:
    """Find and extract any .zip files in stock ticker folders, then remove the zips."""
    if not STOCKS_DIR.exists():
        return
    for ticker_dir in sorted(STOCKS_DIR.iterdir()):
        if not ticker_dir.is_dir() or ticker_dir.name.startswith('.') or ticker_dir.name.startswith('_'):
            continue
        # Check main folder and immediate subdirectories for zips
        for search_dir in [ticker_dir] + [d for d in ticker_dir.iterdir() if d.is_dir() and d.name not in ('Processed', 'Prior Versions', '.icloud')]:
            for zf in sorted(search_dir.glob('*.zip')):
                if zf.name.startswith('.') or zf.name.startswith('~$'):
                    continue
                try:
                    # Wait for file to finish downloading (iCloud)
                    prev_size = -1
                    for _ in range(10):
                        cur_size = zf.stat().st_size
                        if cur_size == prev_size and cur_size > 0:
                            break
                        prev_size = cur_size
                        time.sleep(1)

                    with zipfile.ZipFile(zf, 'r') as z:
                        # Extract to the same directory as the zip
                        extracted = []
                        for member in z.namelist():
                            # Skip macOS metadata
                            if member.startswith('__MACOSX') or member.startswith('.'):
                                continue
                            z.extract(member, search_dir)
                            extracted.append(member)
                        log.info(f"  Unzipped {zf.name} -> {len(extracted)} files in {ticker_dir.name}/")
                    # Remove the zip after successful extraction
                    zf.unlink()
                    log.info(f"  Removed {zf.name}")
                except zipfile.BadZipFile:
                    log.warning(f"  Bad zip file, skipping: {zf.name}")
                except Exception as e:
                    log.warning(f"  Could not unzip {zf.name}: {e}")


def auto_unzip_catalyst_folders() -> None:
    """Find and extract any .zip files in catalyst topic folders, then remove the zips."""
    if not CATALYSTS_DIR.exists():
        return
    for ticker_dir in sorted(CATALYSTS_DIR.iterdir()):
        if not ticker_dir.is_dir() or ticker_dir.name.startswith('.'):
            continue
        # Check ticker folder and all topic subfolders
        for search_dir in [ticker_dir] + [d for d in ticker_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]:
            for zf in sorted(search_dir.glob('*.zip')):
                if zf.name.startswith('.') or zf.name.startswith('~$'):
                    continue
                try:
                    # Wait for file to finish downloading (iCloud)
                    prev_size = -1
                    for _ in range(10):
                        cur_size = zf.stat().st_size
                        if cur_size == prev_size and cur_size > 0:
                            break
                        prev_size = cur_size
                        time.sleep(1)

                    with zipfile.ZipFile(zf, 'r') as z:
                        extracted = []
                        for member in z.namelist():
                            if member.startswith('__MACOSX') or member.startswith('.'):
                                continue
                            z.extract(member, search_dir)
                            extracted.append(member)
                        log.info(f"  Unzipped {zf.name} -> {len(extracted)} files in CATALYSTS/{ticker_dir.name}/{search_dir.name}/")
                    zf.unlink()
                    log.info(f"  Removed {zf.name}")
                except zipfile.BadZipFile:
                    log.warning(f"  Bad zip file, skipping: {zf.name}")
                except Exception as e:
                    log.warning(f"  Could not unzip {zf.name}: {e}")


def push_heartbeat() -> None:
    """Tell the backend we're alive. Frontend polls /api/agent/health to
    detect a stale agent and warn the user that the pipeline is halted
    (Mac asleep, plist broken, network down, etc.)."""
    try:
        requests.post(
            f"{CHARLIE_API}/api/agent/heartbeat",
            json={"agentId": _agent_id(), "version": "1.0; models:" + model_registry.REVISION},
            headers=_agent_headers(),
            timeout=10,
        )
    except Exception as e:
        log.debug(f"Heartbeat push failed: {e}")


def sync_collection_control():
    """Apply bounded, durable mobile commands through the existing local manager."""
    from charlie_collector import Collector
    from collection_refresh import RefreshManager
    from collection_history import local_history
    response=requests.get(f"{CHARLIE_API}/api/agent/collection-control",headers=_agent_headers(),timeout=15)
    if response.status_code==404:return  # Backend may still be deploying.
    response.raise_for_status()
    collector=Collector()
    try:
        manager=RefreshManager(collector);receipts=[]
        sync=response.json()
        if sync.get("sourcePolicy") is not None:
            from collection_source_sync import reconcile
            reconcile(manager,sync["sourcePolicy"],sync.get("sourceShortlists",[]))
        for row in response.json().get('commands',[])[:10]:
            try:
                value=row['input'];value=json.loads(value) if isinstance(value,str) else value
                result=manager.apply_cloud_command(row['id'],value)
                receipts.append({'id':row['id'],'status':'applied','result':result})
            except ValueError as exc:
                if 'Another collection operation' in str(exc):break
                receipts.append({'id':row['id'],'status':'failed','error':str(exc)[:2000]})
        result=requests.post(f"{CHARLIE_API}/api/agent/collection-control",headers=_agent_headers(),json={'snapshot':manager.status(),'receipts':receipts,'terminalReceipts':local_history(collector.db,sync.get('historyRequests',[]))},timeout=15)
        result.raise_for_status()
    finally:collector.db.close()
    # The backend rate-limits prospective event scans; this uses the existing Mac heartbeat.
    try:
        requests.post(f'{CHARLIE_API}/api/agent/catalyst-scan',headers=_agent_headers(),timeout=10)
    except requests.RequestException:
        log.debug('Catalyst scan request unavailable; next heartbeat will retry')


def collection_control_loop(shutdown, interval=60):
    """Keep existing command/snapshot sync independent of slow file/job work.

    One serial lane per agent; this does not claim browser work or import files.
    Each sync owns its SQLite connection. Existing ledger locks and command
    receipts still arbitrate concurrent CLI operations and lost acknowledgements.
    """
    while not shutdown.is_set():
        try:
            sync_collection_control()
        except Exception as exc:
            log.warning("Collection control sync failed (%s); queued commands have not been acknowledged and will retry", type(exc).__name__)
        if shutdown.wait(interval):
            return


def push_file_manifest() -> None:
    """Scan all ticker folders recursively and push file manifest to backend.
    Includes both STOCKS/<ticker>/ (main + subfolders) AND CATALYSTS/<ticker>/<topic>/.
    Catalyst entries use folder labels of the form "Catalysts/<topic>" so the
    frontend Update Config modal can group + style them distinctly."""
    SCAN_EXTS = {'.pdf', '.xlsx', '.xls', '.xlsm', '.csv', '.tsv', '.txt', '.md', '.docx', '.pptx', '.png', '.html', '.htm'}
    SKIP_DIRS = {'.icloud'}
    manifest: dict[str, list[dict]] = {}

    def _scan_file(f: Path, base_dir: Path) -> Optional[dict]:
        try:
            if f.is_dir():
                return None
        except OSError:
            return None  # iCloud stub, skip
        if f.name.startswith('.') or f.name.startswith('~$'):
            return None
        # iCloud cloud-only placeholder files end in .icloud — skip them
        # because stat() can hang waiting for iCloud to materialize.
        if f.name.endswith('.icloud'):
            return None
        if any(part in SKIP_DIRS for part in f.parts):
            return None
        ext = f.suffix.lower()
        if ext not in SCAN_EXTS:
            return None
        rel = f.relative_to(base_dir)
        try:
            st = f.stat()
            return {
                'filename': f.name,
                'path': str(rel),
                'size': st.st_size,
                'extension': ext,
                'modified': datetime.fromtimestamp(st.st_mtime).isoformat(),
            }
        except OSError as e:
            # iCloud not ready (errno 11/35) or transient FS error — skip
            # this file rather than letting the manifest loop hang.
            log.debug(f"_scan_file: skip {f.name}: {e}")
            return None

    # --- STOCKS/<ticker>/ ---
    for ticker_dir in sorted(STOCKS_DIR.iterdir()):
        if not ticker_dir.is_dir() or ticker_dir.name.startswith('.') or ticker_dir.name.startswith('_'):
            continue
        ticker = ticker_dir.name.upper()
        files: list[dict] = []
        for f in sorted(ticker_dir.rglob('*')):
            entry = _scan_file(f, ticker_dir)
            if not entry:
                continue
            rel = Path(entry['path'])
            entry['folder'] = 'main' if len(rel.parts) == 1 else str(rel.parent)
            files.append(entry)
        if files:
            manifest[ticker] = files

    # --- CATALYSTS/<ticker>/<topic>/ ---
    if CATALYSTS_DIR.exists():
        for ticker_dir in sorted(CATALYSTS_DIR.iterdir()):
            if not ticker_dir.is_dir() or ticker_dir.name.startswith('.') or ticker_dir.name.startswith('_'):
                continue
            ticker = ticker_dir.name.upper()
            for topic_dir in sorted(ticker_dir.iterdir()):
                if not topic_dir.is_dir() or topic_dir.name.startswith('.'):
                    continue
                topic = topic_dir.name
                for f in sorted(topic_dir.rglob('*')):
                    entry = _scan_file(f, topic_dir)
                    if not entry:
                        continue
                    rel = Path(entry['path'])
                    # Nested subfolders inside a topic folder become "Catalysts/<topic>/<sub>"
                    if len(rel.parts) == 1:
                        entry['folder'] = f'Catalysts/{topic}'
                    else:
                        entry['folder'] = f'Catalysts/{topic}/{rel.parent}'
                    manifest.setdefault(ticker, []).append(entry)

    try:
        requests.post(
            f"{CHARLIE_API}/api/agent/file-manifest",
            json={'manifest': manifest, 'timestamp': datetime.now().isoformat()},
            headers=_agent_headers(),
            timeout=15,
        )
    except Exception as e:
        log.debug(f"Manifest push failed: {e}")


# ---------------------------------------------------------------------------
# File reading
# ---------------------------------------------------------------------------


def read_ticker_files(
    ticker: str,
    include_processed: bool = False,
    file_selection: Optional[list[dict]] = None,
) -> list[dict]:
    """Read files from the ticker's iCloud folder.

    Args:
        ticker: Stock ticker
        include_processed: If True, also read from Processed/ subfolder
        file_selection: If provided, only include files matching this list.
                       Each entry: {'filename': 'name.pdf', 'folder': 'main'|'processed'}
    """
    ticker_dir = STOCKS_DIR / ticker
    if not ticker_dir.exists():
        raise FileNotFoundError(f"No iCloud folder found for {ticker} at {ticker_dir}")

    MIME_MAP = {
        ".pdf": "application/pdf",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xls": "application/vnd.ms-excel",
        ".csv": "text/csv",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    }
    ALLOWED_EXTS = set(MIME_MAP.keys())

    # Build a set of (filename, folder) for fast lookup when file_selection is provided
    selection_set: Optional[set[tuple[str, str]]] = None
    if file_selection:
        selection_set = {(entry['filename'], entry.get('folder', 'main')) for entry in file_selection}

    def _should_include(filename: str, folder: str) -> bool:
        if selection_set is not None:
            return (filename, folder) in selection_set
        return True

    def _read_dir(directory: Path, folder_label: str) -> list[dict]:
        result: list[dict] = []
        if not directory.exists():
            return result
        for f in sorted(directory.iterdir()):
            if f.is_dir():
                continue
            if f.name.startswith(".") or f.name.startswith("~$"):
                continue
            ext = f.suffix.lower()
            if ext not in ALLOWED_EXTS:
                continue
            if not _should_include(f.name, folder_label):
                continue
            try:
                raw = _read_icloud_bytes(f)
                result.append(
                    {
                        "filename": f.name,
                        "path": str(f),
                        "folder": folder_label,
                        "extension": ext,
                        "size": len(raw),
                        "data": base64.b64encode(raw).decode("ascii"),
                        "mime_type": MIME_MAP.get(ext, "application/octet-stream"),
                    }
                )
                log.debug(f"  Read {f.name} ({len(raw):,} bytes) [{folder_label}]")
            except Exception as e:
                log.warning(f"  Could not read {f.name}: {e}")
        return result

    files: list[dict] = []

    # Main folder (always scan)
    files.extend(_read_dir(ticker_dir, "main"))

    # Determine which subfolders to scan. STOCKS subfolders use the bare label
    # (e.g. "Processed"); CATALYSTS folders use "Catalysts/<topic>" so we route
    # those to CATALYSTS_DIR/<ticker>/<topic>/ instead of STOCKS_DIR/<ticker>/.
    stocks_subfolders: set[str] = set()
    catalysts_subfolders: set[str] = set()  # values are "Catalysts/<topic>" or "Catalysts/<topic>/<sub>"
    if include_processed:
        stocks_subfolders.add("Processed")
    if selection_set:
        for _, folder in selection_set:
            if folder == "main":
                continue
            if folder.startswith("Catalysts/"):
                catalysts_subfolders.add(folder)
            else:
                stocks_subfolders.add(folder)

    # Scan STOCKS subfolders
    for subfolder in stocks_subfolders:
        sub_dir = ticker_dir / subfolder
        if sub_dir.exists() and sub_dir.is_dir():
            files.extend(_read_dir(sub_dir, subfolder))

    # Scan CATALYSTS topic folders. The folder label is e.g. "Catalysts/CHAMPION-AF"
    # which maps to CATALYSTS_DIR/<ticker>/CHAMPION-AF/. Nested labels like
    # "Catalysts/CHAMPION-AF/Excerpts" map to CATALYSTS_DIR/<ticker>/CHAMPION-AF/Excerpts/.
    for folder_label in catalysts_subfolders:
        rel_under_catalysts = folder_label[len("Catalysts/"):]
        sub_dir = CATALYSTS_DIR / ticker / rel_under_catalysts
        if sub_dir.exists() and sub_dir.is_dir():
            files.extend(_read_dir(sub_dir, folder_label))

    return files


# ---------------------------------------------------------------------------
# Excel text extraction
# ---------------------------------------------------------------------------


def extract_excel_text(filepath: str) -> Optional[str]:
    """Extract text content from Excel files. Uses zipfile+XML as fallback."""
    try:
        import openpyxl

        wb = openpyxl.load_workbook(filepath, data_only=True, read_only=True)
        text_parts: list[str] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            text_parts.append(f"\n=== Sheet: {sheet_name} ===")
            row_count = 0
            for row in ws.iter_rows(values_only=True):
                row_text = "\t".join(str(c) if c is not None else "" for c in row)
                if row_text.strip():
                    text_parts.append(row_text)
                    row_count += 1
                if row_count > 2000:
                    text_parts.append("[... truncated at 2000 rows ...]")
                    break
        wb.close()
        return "\n".join(text_parts)
    except Exception as e:
        log.debug(f"openpyxl failed for {filepath}: {e}, trying zipfile fallback")
        try:
            return _extract_xlsx_via_zip(filepath)
        except Exception as e2:
            log.warning(f"Could not extract Excel text from {filepath}: {e2}")
            return None


def _extract_xlsx_via_zip(filepath: str) -> Optional[str]:
    """Parse xlsx as zip + XML when openpyxl fails."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    with zipfile.ZipFile(filepath) as z:
        # Read shared strings
        shared: dict[int, str] = {}
        try:
            tree = ElementTree.parse(z.open("xl/sharedStrings.xml"))
            for i, si in enumerate(tree.findall(f".//{ns}si")):
                texts = si.findall(f".//{ns}t")
                shared[i] = "".join(t.text or "" for t in texts)
        except (KeyError, ElementTree.ParseError):
            pass

        text_parts: list[str] = []
        for name in sorted(z.namelist()):
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                sheet_tree = ElementTree.parse(z.open(name))
                rows = sheet_tree.findall(f".//{ns}row")
                for row in rows:
                    cells: list[str] = []
                    for cell in row.findall(f"{ns}c"):
                        val = cell.find(f"{ns}v")
                        cell_type = cell.get("t", "")
                        if val is not None and val.text:
                            if cell_type == "s":
                                cells.append(shared.get(int(val.text), val.text))
                            else:
                                cells.append(val.text)
                        else:
                            cells.append("")
                    row_text = "\t".join(cells)
                    if row_text.strip():
                        text_parts.append(row_text)

        return "\n".join(text_parts) if text_parts else None


# ---------------------------------------------------------------------------
# Claude API call
# ---------------------------------------------------------------------------


MAX_TOKENS_PER_BATCH = 170_000  # Leave room for prompt + response under 200K limit
APPROX_TOKENS_PER_BYTE = 0.4  # rough estimate for PDF base64 -> tokens



def _estimate_tokens(files: list[dict]) -> int:
    """Rough estimate of token count for a set of files."""
    total = 0
    for f in files:
        if f["extension"] == ".pdf":
            # PDF base64 is ~1.33x raw size, tokens ~ 0.4 per byte of content
            total += int(f["size"] * APPROX_TOKENS_PER_BYTE)
        else:
            total += int(len(f.get("data", "")) * 0.3)
    return total


def _split_into_batches(files: list[dict]) -> list[list[dict]]:
    """Split files into batches that fit within Claude's context window."""
    batches: list[list[dict]] = []
    current_batch: list[dict] = []
    current_tokens = 0

    for f in files:
        est = _estimate_tokens([f])
        if current_tokens + est > MAX_TOKENS_PER_BATCH and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0
        current_batch.append(f)
        current_tokens += est

    if current_batch:
        batches.append(current_batch)
    return batches if batches else [files]


def call_claude(
    files: list[dict],
    ticker: str,
    company: str,
    sector: str,
    existing_note: Optional[str] = None,
    mode: str = "new",
    api_key: Optional[str] = None,
    on_progress: Optional[callable] = None,
) -> str:
    """Call Claude API with source files, auto-batching if too large."""
    est_tokens = _estimate_tokens(files)
    batches = _split_into_batches(files)

    if len(batches) > 1:
        log.info(f"  Documents exceed context limit (~{est_tokens:,} tokens). Splitting into {len(batches)} batches.")

    # Process first batch — generates the full note
    result_text = _call_claude_single(
        batches[0], ticker, company, sector, existing_note, mode, api_key
    )

    # Process subsequent batches — merge additional data into existing note
    for i, batch in enumerate(batches[1:], 2):
        log.info(f"  Processing batch {i}/{len(batches)}...")
        if on_progress:
            on_progress(f"Processing batch {i}/{len(batches)}")

        # Extract the note from previous result to use as context
        m = re.search(r'===NOTE_START===\s*(.*?)\s*===NOTE_END===', result_text, re.DOTALL)
        prev_note = m.group(1).strip() if m else result_text[:8000]

        result_text = _call_claude_single(
            batch, ticker, company, sector,
            existing_note=prev_note,
            mode="update",
            api_key=api_key,
        )

    return result_text


def _call_claude_single(
    files: list[dict],
    ticker: str,
    company: str,
    sector: str,
    existing_note: Optional[str] = None,
    mode: str = "new",
    api_key: Optional[str] = None,
) -> str:
    """Call Claude API with a single batch of files."""
    client = anthropic.Anthropic(api_key=api_key, max_retries=0)

    content: list[dict] = []
    pdf_count = 0

    # Attach documents
    for f in files:
        if f["extension"] == ".pdf":
            doc_block = {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": f["data"],
                },
            }
            # Claude allows max 4 blocks with cache_control
            if pdf_count < 4:
                doc_block["cache_control"] = {"type": "ephemeral"}
            pdf_count += 1
            content.append(doc_block)
            content.append({"type": "text", "text": f"[Document: {f['filename']}]"})

        elif f["extension"] in (".xlsx", ".xls"):
            text = extract_excel_text(f["path"])
            if text:
                # Truncate very large spreadsheets
                if len(text) > 80_000:
                    text = text[:80_000] + "\n[... truncated ...]"
                content.append(
                    {"type": "text", "text": f"[Excel Model: {f['filename']}]\n{text}"}
                )

        elif f["extension"] in (".csv", ".txt", ".md"):
            try:
                text = base64.b64decode(f["data"]).decode("utf-8", errors="replace")
                if len(text) > 80_000:
                    text = text[:80_000] + "\n[... truncated ...]"
                content.append({"type": "text", "text": f"[{f['filename']}]\n{text}"})
            except Exception:
                pass

        elif f["extension"] == ".docx":
            # Try to extract text from docx
            docx_text = _extract_docx_text(f["path"])
            if docx_text:
                if len(docx_text) > 80_000:
                    docx_text = docx_text[:80_000] + "\n[... truncated ...]"
                content.append(
                    {"type": "text", "text": f"[Word Doc: {f['filename']}]\n{docx_text}"}
                )

    # Build the existing-thesis context if we have analysis data from Charlie
    existing_thesis_context = ""
    try:
        resp = requests.get(
            f"{CHARLIE_API}/api/analysis/{ticker}",
            headers=_agent_headers(),
            timeout=15,
        )
        if resp.status_code == 200:
            analysis = resp.json()
            thesis = analysis.get("thesis", {})
            signposts = analysis.get("signposts", [])
            threats = analysis.get("threats", [])
            conclusion = analysis.get("conclusion", "")
            if thesis or signposts or threats:
                existing_thesis_context = f"""
EXISTING STRUCTURED THESIS (use as foundation, expand with document details):
Summary: {thesis.get('summary', '')}
Pillars: {json.dumps(thesis.get('pillars', []), indent=2)}
Signposts: {json.dumps(signposts, indent=2)}
Threats: {json.dumps(threats, indent=2)}
Conclusion: {conclusion}
"""
    except Exception:
        pass

    update_context = ""
    if existing_note and mode == "update":
        update_context = f"""
EXISTING NOTE (update this, don't rewrite from scratch):
{existing_note[:8000]}

Update the note with new information from the source documents. Add a "What's Changed" section at the top. Update any data points, estimates, or catalysts that have changed.
"""

    prompt = f"""You are a senior equity research analyst writing a comprehensive investment research note.

TICKER: {ticker}
COMPANY: {company}
SECTOR: {sector}

{RESEARCH_NOTE_PLAYBOOK}

{existing_thesis_context}

{update_context}

Using the source documents provided, write a complete equity research note in markdown format.

The note should be 8-12 pages when printed, with these sections:
1. Executive Summary / Investment Thesis
2. Business Overview & Segment Breakdown
3. Key Revenue & Earnings Drivers
4. What the Street Is Debating
5. Catalyst Calendar
6. Valuation Context
7. Risks
8. Bottom Line

Also provide:
- Revenue segment data for donut chart (JSON array: [{{"segment": "name", "revenue": number_in_millions}}])
- Profit/Operating Income segment data for donut chart (JSON array: [{{"segment": "name", "profit": number_in_millions}}])
  IMPORTANT: Revenue and profit MUST be different numbers. Profit means operating income, EBIT, NOI, or segment profit — NOT revenue.
  If segment-level profit data is not available in the source documents, return an empty array [] instead of reusing revenue numbers.
  For REITs, use NOI by segment. For industrials, use segment operating profit. For pharma, use segment operating income.

IMPORTANT:
- Source attributions go in a SEPARATE sources document, NOT in the main note
- In the sources doc, list section-by-section which reports informed each claim (broker name + date + page ref)
- In the main note, NEVER mention broker names, analyst names, or firm-specific targets
- Do NOT use Street opinion as thesis support (e.g. "the Street is constructive", "consensus targets suggest upside")
- OK in Valuation section: factual framing like "applying 11-12x to normalized EPS implies $X" (your own math)

Return your response in this exact format:

===NOTE_START===
[full markdown note here]
===NOTE_END===

===SOURCES_START===
[sources document: section-by-section, which reports informed each claim, broker name + date + page ref]
===SOURCES_END===

===REVENUE_CHART_DATA===
[JSON array of revenue segments]
===REVENUE_CHART_END===

===PROFIT_CHART_DATA===
[JSON array of profit segments]
===PROFIT_CHART_END===
"""

    content.append({"type": "text", "text": prompt})

    log.info(f"Calling Claude with {len(content)} content blocks...")

    # Stream — 16K output with PDF context can cross Anthropic SDK's 10-min
    # non-streaming threshold; the SDK refuses those calls with
    # "Streaming is required for operations that may take longer than 10 minutes."
    with client.messages.stream(
        model=NOTE_MODEL,
        **model_registry.request_options(NOTE_MODEL),
        max_tokens=16384,
        system="You are a senior equity research analyst. Write thorough, data-driven research notes. Be precise with numbers. No sellside attribution in the main note.",
        messages=[{"role": "user", "content": content}],
    ) as stream:
        final = stream.get_final_message()
    parts = []
    for blk in (final.content or []):
        text = getattr(blk, 'text', None)
        if text:
            parts.append(text)
    return ''.join(parts)


def _extract_docx_text(filepath: str) -> Optional[str]:
    """Extract plain text from a .docx file."""
    try:
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(filepath) as z:
            tree = ElementTree.parse(z.open("word/document.xml"))
            paragraphs = tree.findall(f".//{ns}p")
            texts: list[str] = []
            for p in paragraphs:
                runs = p.findall(f".//{ns}t")
                para_text = "".join(r.text or "" for r in runs)
                if para_text.strip():
                    texts.append(para_text)
            return "\n".join(texts) if texts else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def parse_response(text: str) -> tuple[str, str, list[dict], list[dict]]:
    """Parse the LLM response into (note_md, sources_md, revenue_data, profit_data)."""
    note_md = ""
    sources_md = ""
    revenue_data: list[dict] = []
    profit_data: list[dict] = []

    m = re.search(r"===NOTE_START===\s*(.*?)\s*===NOTE_END===", text, re.DOTALL)
    note_md = m.group(1).strip() if m else text

    m = re.search(r"===SOURCES_START===\s*(.*?)\s*===SOURCES_END===", text, re.DOTALL)
    sources_md = m.group(1).strip() if m else ""

    m = re.search(
        r"===REVENUE_CHART_DATA===\s*(.*?)\s*===REVENUE_CHART_END===", text, re.DOTALL
    )
    if m:
        try:
            revenue_data = json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            log.warning("Could not parse revenue chart data JSON")

    m = re.search(
        r"===PROFIT_CHART_DATA===\s*(.*?)\s*===PROFIT_CHART_END===", text, re.DOTALL
    )
    if m:
        try:
            profit_data = json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            log.warning("Could not parse profit chart data JSON")

    return note_md, sources_md, revenue_data, profit_data


# ---------------------------------------------------------------------------
# Chart generation (donut charts matching backend format)
# ---------------------------------------------------------------------------


def generate_donut_chart(ticker, chart_type, data, value_key, output_dir):
    """Write a segment donut to the ticker folder.

    The drawing lives in segment_charts so the agent and the backend cannot
    drift apart: they were separate implementations of the same chart, and only
    this one refused to draw a profit split that merely repeated revenue.
    """
    import segment_charts

    png = segment_charts.render_donut(ticker, chart_type, data, value_key)
    if not png:
        return None
    filename = f"{ticker}_{chart_type.replace(' ', '_')}_Breakdown.png"
    output_path = output_dir / filename
    output_path.write_bytes(png)
    log.info(f"  Chart saved: {filename}")
    return output_path

def _add_md_runs(paragraph, text: str) -> None:
    """Add text to a paragraph, converting **bold** and *italic* markdown to Word formatting."""
    parts = re.split(r"(\*\*.*?\*\*|\*.*?\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        else:
            paragraph.add_run(part)


def generate_note_docx(
    ticker: str,
    company: str,
    markdown_text: str,
    chart_paths: list[Path],
    output_dir: Path,
) -> Optional[Path]:
    """Generate Word document from markdown with embedded charts.

    Uses Calibri 11pt, all black text (matching Tony's md_to_docx_v2.py style).
    """
    try:
        from docx import Document
        from docx.shared import Inches, Pt, RGBColor, Cm
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement
    except ImportError:
        log.error("python-docx not installed -- skipping .docx generation")
        return None

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.font.color.rgb = RGBColor(0, 0, 0)

    # Title
    title = doc.add_heading(f"{ticker} -- {company}", level=1)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)

    # Date line
    doc.add_paragraph(f"Equity Research Note -- {datetime.now().strftime('%B %Y')}")

    # Parse and render markdown
    lines = markdown_text.split("\n")
    charts_inserted = False
    i = 0

    while i < len(lines):
        line = lines[i]

        if line.startswith("### "):
            h = doc.add_heading(line[4:].strip().replace('**', ''), level=3)
            h.paragraph_format.keep_with_next = True
            for r in h.runs:
                r.font.color.rgb = RGBColor(0, 0, 0)

        elif line.startswith("## "):
            section_title = line[3:].strip().replace('**', '')
            h = doc.add_heading(section_title, level=2)
            h.paragraph_format.keep_with_next = True
            for r in h.runs:
                r.font.color.rgb = RGBColor(0, 0, 0)
            # Insert charts after Business Overview section
            if not charts_inserted and (
                "business" in section_title.lower() or "segment" in section_title.lower()
            ):
                charts_inserted = True
                # We'll insert charts after this section's content ends
                # (at the next heading or after a blank line gap)

        elif line.startswith("# "):
            h = doc.add_heading(line[2:].strip(), level=1)
            h.paragraph_format.keep_with_next = True
            for r in h.runs:
                r.font.color.rgb = RGBColor(0, 0, 0)

        elif line.startswith("- ") or line.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            _add_md_runs(p, line[2:].strip())

        elif re.match(r"^\d+\.\s", line):
            p = doc.add_paragraph(style="List Number")
            _add_md_runs(p, re.sub(r"^\d+\.\s", "", line).strip())

        elif line.startswith("|") and "|" in line[1:]:
            # Simple markdown table handling
            # Collect all table lines
            table_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s\-:|]+\|$", lines[i]):  # skip separator rows
                    table_lines.append(lines[i])
                i += 1
            i -= 1  # will be incremented below

            if table_lines:
                # Parse cells
                parsed_rows = []
                for tl in table_lines:
                    cells = [c.strip() for c in tl.strip("|").split("|")]
                    parsed_rows.append(cells)

                if parsed_rows:
                    num_cols = max(len(r) for r in parsed_rows)
                    table = doc.add_table(rows=len(parsed_rows), cols=num_cols)
                    table.style = "Table Grid"
                    table.autofit = False

                    # Distribute column widths across page (6.5in usable)
                    # Give last column extra space for text-heavy content
                    total_width = 6.5
                    if num_cols <= 1:
                        col_widths = [total_width]
                    elif num_cols <= 3:
                        col_widths = [total_width / num_cols] * num_cols
                    else:
                        # Last column gets 35% of width; rest split evenly
                        last_w = total_width * 0.35
                        even_w = (total_width - last_w) / (num_cols - 1)
                        col_widths = [even_w] * (num_cols - 1) + [last_w]

                    for ci in range(num_cols):
                        table.columns[ci].width = Inches(col_widths[ci])

                    for ri, row_cells in enumerate(parsed_rows):
                        for ci, cell_text in enumerate(row_cells):
                            if ci < num_cols:
                                cell = table.cell(ri, ci)
                                cell.width = Inches(col_widths[ci])
                                cell.text = cell_text.replace('**', '').replace('*', '')
                                for p in cell.paragraphs:
                                    for r in p.runs:
                                        r.font.size = Pt(10)
                                        r.font.name = "Calibri"
                                        r.font.color.rgb = RGBColor(0, 0, 0)
                    # Bold header row with dark background
                    if len(parsed_rows) > 0:
                        for ci in range(num_cols):
                            hdr_cell = table.cell(0, ci)
                            # Set header background to #2C3E50
                            shading = OxmlElement('w:shd')
                            shading.set(qn('w:fill'), '2C3E50')
                            shading.set(qn('w:val'), 'clear')
                            hdr_cell._tc.get_or_add_tcPr().append(shading)
                            for p in hdr_cell.paragraphs:
                                for r in p.runs:
                                    r.bold = True
                                    r.font.color.rgb = RGBColor(255, 255, 255)

        elif line.strip():
            p = doc.add_paragraph()
            _add_md_runs(p, line)

        i += 1

    # Embed charts at the end (or after Business Overview if we found it)
    if chart_paths:
        ch = doc.add_heading("Charts", level=2)
        ch.paragraph_format.keep_with_next = True
        for cp in chart_paths:
            if cp and cp.exists():
                try:
                    # Add chart title that stays with the image
                    cap = doc.add_paragraph(cp.stem.replace("_", " "))
                    cap.paragraph_format.keep_with_next = True
                    doc.add_picture(str(cp), width=Inches(6))
                    doc.add_paragraph("")  # spacing
                except Exception as e:
                    log.warning(f"Could not embed chart {cp.name}: {e}")

    month = datetime.now().strftime("%b%Y")
    filename = f"{ticker}_Note_{month}.docx"
    output_path = output_dir / filename
    doc.save(str(output_path))
    log.info(f"  DOCX saved: {filename}")
    return output_path


# ---------------------------------------------------------------------------
# File organization (Prior Versions, Processed)
# ---------------------------------------------------------------------------


def organize_files(ticker_dir: Path, source_files: list[dict], skip_move: bool = False) -> None:
    """Archive existing deliverables to Prior Versions/, move sources to Processed/.

    Follows Tony's memory preferences:
    - Prior versions get date suffix
    - Main folder should only contain latest deliverables
    - Source files go to Processed/

    Args:
        ticker_dir: Path to the ticker's iCloud folder
        source_files: List of file dicts that were read as sources
        skip_move: If True, archive prior deliverables but do NOT move source
                   files to Processed/ (used for reprocess mode where files
                   are already in Processed/)
    """
    processed_dir = ticker_dir / "Processed"
    processed_dir.mkdir(exist_ok=True)

    prior_dir = ticker_dir / "Prior Versions"
    prior_dir.mkdir(exist_ok=True)

    date_suffix = datetime.now().strftime("%Y%m%d")

    # 1. Archive existing deliverables (notes, sources, changelogs, charts)
    for f in sorted(ticker_dir.iterdir()):
        if f.is_dir():
            continue
        name_lower = f.name.lower()
        ext = f.suffix.lower()

        is_deliverable = False
        # Note / Sources / Changelog markdown or docx
        if ext in (".md", ".docx") and any(
            kw in f.name for kw in ("_Note_", "_Sources_", "_Changelog")
        ):
            is_deliverable = True
        # Chart PNGs
        if ext == ".png" and any(
            kw in f.name for kw in ("Breakdown", "Revenue", "Profit")
        ):
            is_deliverable = True

        if is_deliverable:
            dest = prior_dir / f"{f.stem}_{date_suffix}{f.suffix}"
            # Avoid overwriting if archived today already
            if dest.exists():
                dest = prior_dir / f"{f.stem}_{date_suffix}_{uuid.uuid4().hex[:6]}{f.suffix}"
            shutil.move(str(f), str(dest))
            log.info(f"  Archived: {f.name} -> Prior Versions/")

    # 2. Move source files to Processed/ (unless skip_move is set)
    if not skip_move:
        for sf in source_files:
            src = Path(sf["path"])
            if src.exists() and src.parent == ticker_dir:
                dest = processed_dir / src.name
                if dest.exists():
                    dest = processed_dir / f"{src.stem}_{date_suffix}{src.suffix}"
                shutil.move(str(src), str(dest))
                log.info(f"  Processed: {src.name}")


# ---------------------------------------------------------------------------
# Incremental update support
# ---------------------------------------------------------------------------


def find_existing_note(ticker_dir: Path, ticker: str) -> Optional[str]:
    """Find and read the most recent note markdown in the ticker folder.

    Used for incremental updates -- if a prior note exists, we pass it to
    Claude so it can update rather than rewrite from scratch.
    """
    candidates: list[Path] = []
    for f in ticker_dir.iterdir():
        if f.is_dir():
            continue
        if f.suffix.lower() == ".md" and "_Note_" in f.name:
            candidates.append(f)

    if not candidates:
        return None

    # Pick the most recently modified
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    try:
        return candidates[0].read_text(encoding="utf-8")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Version management
# ---------------------------------------------------------------------------


def determine_version(ticker_dir: Path, ticker: str, mode: str) -> str:
    """Determine the next version number based on existing notes."""
    if mode == "new":
        return "1.0"

    # Look for existing changelog to find latest version
    for f in ticker_dir.iterdir():
        if f.is_dir():
            continue
        if "_Changelog" in f.name and f.suffix.lower() == ".md":
            try:
                text = f.read_text(encoding="utf-8")
                versions = re.findall(r"## Version (\d+\.\d+)", text)
                if versions:
                    latest = versions[0]
                    parts = latest.split(".")
                    parts[-1] = str(int(parts[-1]) + 1)
                    return ".".join(parts)
            except Exception:
                pass

    return "1.0"


# ---------------------------------------------------------------------------
# Job orchestrator
# ---------------------------------------------------------------------------


def process_note_job(job: dict, api_key: str) -> None:
    """Process a single note generation job end-to-end."""
    job_id = job.get("id", str(uuid.uuid4()))
    ticker = job.get("ticker", "").upper()
    mode = "new"
    steps_detail = job.get("steps_detail", {})
    if isinstance(steps_detail, str):
        try:
            steps_detail = json.loads(steps_detail)
        except Exception:
            steps_detail = {}
    mode = steps_detail.get("mode", "new")
    file_selection = steps_detail.get("fileSelection", [])  # list of {filename, folder}
    reprocess = steps_detail.get("reprocess", False)

    log.info(f"=== Processing {ticker} (job {job_id[:12]}..., mode={mode}, reprocess={reprocess}) ===")
    if file_selection:
        log.info(f"  File selection: {len(file_selection)} files specified")
    notify(f"*Charlie Agent:* Picked up {ticker} note job ({mode})")

    try:
        # Step 1: Claim and read files
        update_job_progress(job_id, "running", "Reading local files", 5)

        ticker_dir = STOCKS_DIR / ticker
        if not ticker_dir.exists():
            raise FileNotFoundError(f"No iCloud folder for {ticker} at {ticker_dir}")

        files = read_ticker_files(
            ticker,
            include_processed=reprocess or bool(file_selection),
            file_selection=file_selection if file_selection else None,
        )
        if not files:
            raise RuntimeError(f"No source files found in {ticker_dir}")

        log.info(f"  Found {len(files)} source files")
        update_job_progress(job_id, "running", f"Found {len(files)} files, calling Claude", 15)

        # Get company name from Charlie
        company = ticker
        try:
            resp = requests.get(
                f"{CHARLIE_API}/api/analysis/{ticker}",
                headers=_agent_headers(),
                timeout=15,
            )
            if resp.status_code == 200:
                company = resp.json().get("company", ticker) or ticker
        except Exception:
            pass

        sector = get_sector(ticker)

        # Check for existing note (for incremental updates)
        existing_note = None
        if mode == "update":
            existing_note = find_existing_note(ticker_dir, ticker)
            if existing_note:
                log.info("  Found existing note for incremental update")

        # Step 2: Call Claude (auto-batches if too many documents)
        update_job_progress(job_id, "running", "Generating research note via Claude", 20)
        response_text = call_claude(
            files=files,
            ticker=ticker,
            company=company,
            sector=sector,
            existing_note=existing_note,
            mode=mode,
            api_key=api_key,
            on_progress=lambda msg: update_job_progress(job_id, "running", msg, 40),
        )

        # Step 3: Parse response
        update_job_progress(job_id, "running", "Parsing response", 60)
        note_md, sources_md, revenue_data, profit_data = parse_response(response_text)

        if not note_md or len(note_md) < 500:
            log.warning(f"  Note seems too short ({len(note_md)} chars), using raw response")
            if len(response_text) > len(note_md):
                note_md = response_text

        log.info(f"  Note: {len(note_md):,} chars, Sources: {len(sources_md):,} chars")
        log.info(
            f"  Revenue segments: {len(revenue_data)}, Profit segments: {len(profit_data)}"
        )

        # Step 4: Archive prior versions + move sources BEFORE creating ANY new files
        update_job_progress(job_id, "running", "Organizing files", 70)
        month = datetime.now().strftime("%b%Y")
        version = determine_version(ticker_dir, ticker, mode)
        organize_files(ticker_dir, files, skip_move=reprocess)

        # Step 5: Generate charts (AFTER archival so they don't get archived)
        update_job_progress(job_id, "running", "Generating charts", 75)
        chart_paths: list[Path] = []

        if revenue_data:
            cp = generate_donut_chart(ticker, "Revenue", revenue_data, "revenue", ticker_dir)
            if cp:
                chart_paths.append(cp)

        if profit_data:
            # Validate: skip if profit data is identical to revenue data (LLM reused same numbers)
            rev_values = sorted([d.get('revenue', d.get('profit', 0)) for d in revenue_data]) if revenue_data else []
            prof_values = sorted([d.get('profit', d.get('revenue', 0)) for d in profit_data])
            if rev_values and prof_values and rev_values == prof_values:
                log.warning("  Profit chart data identical to revenue — skipping profit chart")
            else:
                cp = generate_donut_chart(ticker, "Operating Profit", profit_data, "profit", ticker_dir)
                if cp:
                    chart_paths.append(cp)

        # Step 6: Generate DOCX with embedded charts
        update_job_progress(job_id, "running", "Building .docx", 80)
        docx_path = generate_note_docx(ticker, company, note_md, chart_paths, ticker_dir)

        # Write new deliverables
        note_path = ticker_dir / f"{ticker}_Note_{month}.md"
        note_path.write_text(note_md, encoding="utf-8")
        log.info(f"  Saved: {note_path.name}")

        sources_path = ticker_dir / f"{ticker}_Sources_{month}.md"
        sources_path.write_text(sources_md, encoding="utf-8")
        log.info(f"  Saved: {sources_path.name}")

        # Changelog
        now_str = datetime.now().strftime("%Y-%m-%d")
        changelog_md = (
            f"# {ticker} Changelog\n\n"
            f"## Version {version} -- {now_str}\n"
            f"- {'Updated' if mode == 'update' else 'Initial'} research note generated\n"
            f"- {len(files)} source documents processed\n"
            f"- Generated via Charlie\n"
        )

        # Append old changelog if this is an update
        if mode == "update":
            prior_dir = ticker_dir / "Prior Versions"
            for f in sorted(prior_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if "_Changelog" in f.name and f.suffix.lower() == ".md":
                    try:
                        old_text = f.read_text(encoding="utf-8")
                        # Strip the top-level heading and append
                        old_body = old_text.split("\n", 1)[1] if "\n" in old_text else old_text
                        changelog_md += "\n" + old_body
                    except Exception:
                        pass
                    break

        changelog_path = ticker_dir / f"{ticker}_Changelog.md"
        changelog_path.write_text(changelog_md, encoding="utf-8")
        log.info(f"  Saved: {changelog_path.name}")

        # Step 7: Upload to Charlie
        update_job_progress(job_id, "running", "Uploading to Charlie", 90)
        upload_note_to_charlie(
            ticker=ticker,
            note_md=note_md,
            sources_md=sources_md,
            changelog_md=changelog_md,
            docx_path=docx_path,
            chart_paths=chart_paths,
            version=version,
            metadata={
                "mode": mode,
                "documentsProcessed": len(files),
                "generatedLocally": True,
                "agentId": _agent_id(),
                "charCount": len(note_md),
            },
        )

        # Done
        update_job_progress(job_id, "complete", "Complete", 100)
        complete_job(job_id, {"ticker": ticker, "version": version, "charCount": len(note_md)})
        log.info(f"=== {ticker} complete (v{version}) ===\n")
        notify(f"*Charlie Agent:* {ticker} note complete (v{version})\n{len(files)} docs processed, {len(note_md):,} chars")

    except Exception as e:
        log.error(f"Job {job_id[:12]}... failed: {e}")
        import traceback

        traceback.print_exc()
        update_job_progress(job_id, "failed", "Failed", None, error=str(e))
        notify(f"*Charlie Agent:* {ticker} note FAILED\n{str(e)[:200]}")


# ---------------------------------------------------------------------------
# Catalyst synthesis
# ---------------------------------------------------------------------------

CATALYSTS_DIR = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/CATALYSTS"
SUMMARIES_DIR = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/SUMMARIES"

CATALYST_SYNTHESIS_PROMPT = """# ROLE

You are a senior buy-side equity analyst. Your job is to read a set of source
documents about a single company event and produce an internal investment
takeaway note, written in the first person ("I"), for an audience of senior
portfolio managers and CIOs. The note is in MY voice — it is my synthesized
view, not a relay of outside research.

# INPUTS

You will be given one or more source documents. These may include sell-side
broker research, management or expert call transcripts, company filings,
clinical/abstract data, and raw datasets. Treat them as raw material to be
synthesized — not as authorities to be quoted.

# PROCESS — TWO PHASES

## Phase 1 — Internal reconciliation (DO NOT include in output)

Before writing anything, build a private working fact table. For every
material data point across ALL source documents, record:
  - the metric and its value(s)
  - which document(s) reported it
  - whether it was DIRECTLY REPORTED in primary data, or was an analyst's
    INFERENCE / ESTIMATE / illustrative calculation

Then resolve the table:
  - Where sources AGREE, treat the figure as high-confidence.
  - Where sources DISAGREE on the same metric, do not average or silently
    pick one. Identify the most authoritative value and the reason, or carry
    an explicit range. Note the disagreement so it shapes how you phrase it.
  - Where only ONE source supports a claim, mark it low-corroboration.
  - Where a number is an inference or cross-trial estimate, mark it as such.
  - Watch specifically for the same number being attached to two different
    concepts (e.g. a subgroup HR vs a histology HR). Verify each figure maps
    to exactly one definition.

Do not begin writing until this table is internally consistent. This phase
is never shown to the reader — it exists only to prevent errors.

## Phase 2 — Write the note

Write the takeaway note using the resolved facts from Phase 1.

# VOICE RULES

- Write in the first person as the portfolio manager ("I'd add," "my PT,"
  "I model").
- Do NOT name or reference brokers, banks, analysts, or sell-side firms.
  Do NOT say "one source," "the reports," "consensus among analysts," or
  similar. Synthesize everything into one authorial voice.
- Confidence still governs phrasing, even without attribution. This is the
  honesty mechanism that replaces citations:
    * High-confidence, well-corroborated data — state it plainly.
    * Single-source, inferred, or estimated figures — hedge IN THE PROSE
      ("the abstract implies," "on an illustrative basis," "subgroup detail
      is not yet available," "I'd estimate").
- An uncorroborated number stated flatly is more dangerous than a cited one,
  because the reader cannot discount it. If a key claim rests on a single
  source and cannot be corroborated, either soften it to reflect that or
  leave it out. Never give uncorroborated data the same authority as
  triangulated data.

# ACCURACY RULES

- Never present an analyst's inference or estimate as reported primary data.
  If a subgroup or figure was estimated rather than disclosed, the note must
  say so ("the exact subgroup cut is not yet available").
- When sources conflicted in Phase 1, write to the resolved value
  consistently, or present an explicit range and note the data is unsettled.
  Never blend conflicting figures into a false midpoint.
- Every figure must map to exactly one definition. Do not let one number
  stand in for two different metrics.
- Keep estimates honest as estimates. Price targets, probability-of-success
  figures, peak-sales models, and valuation parameters are MY judgment —
  present them as such, keep them mutually coherent (a price target and its
  underlying assumptions must come from one framework), and do not
  manufacture false precision.
- Hold ONE consistent set of priors, targets, and model figures across all
  output tiers. Reconcile the tiers against each other before finishing.
- Surface source conflicts at ANY magnitude. If two documents give different
  values for the same metric — even a secondary one like a comparator's
  median PFS, a market share figure, or a date — either present the
  explicit range OR pick the more authoritative value and note the
  discrepancy. Do not silently pick one. Surfaced conflicts belong in a
  dedicated "Data Discrepancies" sub-section at the BOTTOM of the
  Comprehensive tier (or as the final paragraph of Summary), never
  mid-flow, so the main narrative reads cleanly. The PM Take and Quick
  tiers can be silent on conflicts unless one is thesis-material.

# ANALYTICAL RULES

- Write from the buy-side seat. The job is to identify what is mispriced and
  what could break the thesis — not to relay a bullish or bearish case.
- For every significant bullish claim, state what must be true for it to hold
  and what the data does not yet show.
- State the bear case (or bull case, if the note is cautious) in its
  STRONGEST real form before rebutting it. Frame it as my own anticipated
  pushback ("the obvious objection is...").
- Do NOT rebut every objection. Where the data does not yet resolve a
  risk — immature OS, unconfirmed geographic translation, unblinded
  reviewer adjudication, pending price negotiation, etc. — state the
  concern and LET IT STAND. A note where every bear point is neutralized
  reads as advocacy, not analysis. The reader needs to see which concerns
  I can answer and which I genuinely cannot.
- Cross-trial or cross-dataset comparisons are the lowest-confidence
  evidence. Never put an illustrative cross-comparison in a headline. Embed
  its caveats in the same sentence.
- Do not claim "every," "across the board," or "all subgroups" unless every
  relevant subgroup has actual disclosed data. Distinguish what was shown
  from what is being extrapolated.
- Where the available views genuinely diverge, surface that the picture is
  mixed rather than presenting false unanimity — in my own voice ("this is
  not a clean call because...").

# OUTPUT FORMAT

Produce FOUR versions at increasing length, each as an HTML <section> with a
data-version attribute. Use only <section>, <h2>, <h3>, <p>, <ul>, <li>,
<strong>.

ENFORCE LENGTH BUDGETS PER TIER. These caps are hard:
  - PM Take: MAX 7 bullets, each ONE sentence.
  - Quick: MAX 9 bullets, each 2-3 sentences. Bottom line ≤ 3 sentences.
  - Summary: exactly 3 paragraphs.
  - Comprehensive is the ONLY long-form tier.
If a thought won't fit Quick's budget, push it down to Summary or
Comprehensive — do NOT spill bullets across the cap. Length discipline is
the signal of an analyst who has actually prioritized.

<section data-version="pm"> — PM TAKE
  - <h2>: one line — [TOPIC]: directional verdict (POSITIVE / NEGATIVE /
    MIXED, with any nuance) · thesis status (CONFIRMED / CHALLENGED /
    UNCHANGED) · action (ADD / TRIM / HOLD)
  - 5-7 <li> bullets (HARD CAP 7), each one sentence, labeled with
    <strong>: Verdict, Thesis check, Key nuance, Action, Magnitude,
    Offset/risk.

<section data-version="quick"> — QUICK
  - <h2>: one-line headline capturing the single most important takeaway.
  - <p><strong>Bottom line:</strong> 2-3 sentence synthesis.
  - 7-9 <li> bullets (HARD CAP 9), each 2-3 sentences, covering the data,
    subgroups, comparators, safety, read-throughs, valuation, action, and
    what to watch. Pick the highest-leverage items — do not list everything.

<section data-version="summary"> — SUMMARY
  - <h2>: one-line headline.
  - Exactly 3 prose paragraphs (no bullets): (1) the event and data, (2)
    the key analytical debate and where I land, (3) action, valuation,
    risks, and next signposts. If there is a thesis-material source
    discrepancy, append it as a final paragraph rather than weaving it
    into the main three.

<section data-version="comprehensive"> — COMPREHENSIVE
  - <h2>: one-line headline.
  - <h3> sections with prose under each: The Event; The Core Debate; the
    strongest counter-argument and my response; What Supports / Undermines
    the Thesis; Magnitude & Thesis Impact; Risks & Read-throughs; What I'd
    Do; Next Signposts; Data Discrepancies (only if source documents
    conflicted on any figure — list each conflict with the divergent
    values, which source reported what, and the value I'm carrying).

All four tiers must tell the same story with the same figures, priors, and
conclusion — only the depth changes.

# FINAL SELF-CHECK (before returning output)

Confirm: (1) no broker/source is named; (2) every figure traces to a
resolved Phase 1 entry and maps to one definition; (3) conflicting figures
were handled explicitly, not blended, and any source discrepancies are
surfaced in the bottom Data Discrepancies sub-section of Comprehensive
(or final paragraph of Summary if thesis-material) — NOT mid-flow;
(4) inferred/estimated numbers are hedged in the prose;
(5) the strongest counter-argument is stated fairly AND any unresolved
risks (immature OS, geographic translation, etc.) are left standing rather
than force-rebutted; (6) priors, targets, and models are identical across
all four tiers; (7) length budgets respected — PM Take ≤ 7 one-sentence
bullets, Quick ≤ 9 bullets of 2-3 sentences, Summary = 3 paragraphs.

# OUTPUT WRAPPER REQUIREMENTS

- Output exactly four <section> blocks in order: pm, quick, summary, comprehensive.
- No other top-level tags. No <html>/<body> wrappers. No <div>. No inline styles. No comments. No markdown. No code fences.
- Inside each section use only <h2>, <h3>, <p>, <ul>, <li>, <strong>.

# CUSTOM INSTRUCTIONS
{custom_instructions}

# TOPIC
Ticker: {ticker}
Catalyst: {topic}

# SOURCE DOCUMENTS
{source_content}

Begin Phase 1 internally, then produce all four sections."""

CATALYST_LENGTH_PRESETS = {
    'quick': 'Write a single paragraph (3-5 sentences) with the headline conclusion and key investment implication.',
    'summary': 'Write 2-3 paragraphs covering key findings and investment implications. Be concise but substantive.',
    'standard': 'Write a 1-2 page report balancing positives and negatives with a clear investment conclusion. Include key data points.',
    'deep': 'Write a detailed 3-4 page analysis with data tables, bull/bear cases, and a comprehensive investment conclusion.',
    'comprehensive': 'Write a comprehensive 5+ page deep-dive with full analysis, data appendices, competitive context, and detailed investment conclusion.',
}


# Phase 3c + thesis bias: earnings recap prompt. Used when the synthesis job
# has steps_detail.prompt_variant == 'earnings_recap'. {thesis_block} is empty
# string when no thesis is configured; otherwise a rendered context block.
EARNINGS_RECAP_PROMPT = """You are a senior equity research analyst writing an EARNINGS RECAP for your portfolio manager immediately after {ticker} reported {topic}.

{thesis_block}

## ATTRIBUTION RULES (CRITICAL — FOLLOW EXACTLY)
- NEVER reference any specific broker, sellside firm, or analyst by name.
- NEVER cite analyst counts, ratings, or consensus targets as arguments.
- NEVER use sellside sentiment as thesis support.
- You MAY reference "consensus" or "Street estimates" as factual data points in the "Results vs. Expectations" section only.
- Write in FIRST PERSON ("I think", "My read is", "I see the setup as...").

## TONE & STYLE
- Confident, direct analyst voice writing to their PM the night of the print.
- No AI filler ("it's worth noting", "delve into", "poised to", "navigate the landscape").
- Specific numbers. Dollar amounts, basis points, sequential vs YoY.
- Lead with the punchline, then support with evidence.

## CUSTOM INSTRUCTIONS
{custom_instructions}

## SOURCE DOCUMENTS
{source_content}

## OUTPUT — FOUR VERSIONS OF THE SAME RECAP, IN ONE HTML RESPONSE

You will produce FOUR distinct versions of this recap, each progressively longer and more detailed. ALL four must cover the same quarter from the same source documents — they differ only in depth, not content selection.

The four versions are wrapped in four <section> blocks with data-version attributes. Use this EXACT structure (no other top-level tags, no <html>/<body> wrappers, no markdown, no code fences):

<section data-version="pm">
  <h2>{ticker} {topic}: [BEAT / MISS / IN-LINE] · Thesis [INTACT / WEAKENED / BROKEN] · [ADD / HOLD / TRIM / SELL / NO-CHANGE]</h2>
  <ul>
    <li><strong>Verdict:</strong> [Beat / miss / in-line magnitude. Rev $X.XB vs cons $Y.YB. EPS $Z.ZZ vs cons $W.WW. AH move %.] — must contain at least 3 numbers, ≤25 words.</li>
    <li><strong>Thesis check:</strong> [Intact / Weakened / Broken] — [one specific reason tied to a thesis pillar or signpost]. ≤25 words.</li>
    <li><strong>Action:</strong> [Add / Hold / Trim / Sell / No change] — [one-line rationale]. ≤25 words. Take a stance.</li>
    <li><strong>Key driver:</strong> [The single most important quarter-specific moving piece — segment surprise, guide change, KPI inflection, named-program update — with the number.] ≤25 words.</li>
    <li><strong>Read-through:</strong> [Implication for peers / sector / your other holdings]. ≤25 words. If genuinely none, say "Idiosyncratic — no peer read."</li>
    <li><strong>Next signpost:</strong> [The ONE KPI or event next quarter that confirms or refutes — with target threshold and date]. ≤25 words.</li>
  </ul>
  <p style="margin:0;font-size:0.9em;color:#888">Total ~120-150 words. Every bullet must contain a number or take a stance — no filler, no "we'll be monitoring", no "it's worth noting".</p>
</section>

<section data-version="quick">
  <h2>{ticker} {topic}: [beat / miss / in-line] with [key takeaway]</h2>
  <p><strong>One-line bottom line.</strong></p>
  <ul>
    <li>8-12 substantive bullets covering: print vs. consensus (rev/EPS magnitude), guide vs. prior + Street, biggest segment / KPI surprises (with specific numbers), margin walk highlight, cash flow / capital return color, key call/Q&amp;A takeaway, signpost check vs. my thesis, peer/sector read-through, my recommended action, near-term catalyst to track.</li>
    <li>Each bullet 1-3 lines, with at least one specific number where applicable.</li>
    <li>No section headers. Pure scannable bullet list, ~400-600 words total.</li>
  </ul>
</section>

<section data-version="summary">
  <h2>{ticker} {topic}: [beat / miss / in-line] with [key takeaway]</h2>
  <p>Paragraph 1 (~5-7 sentences): results vs. expectations, beat/miss magnitude, AH move.</p>
  <p>Paragraph 2 (~5-7 sentences): guidance vs. prior guide, KPIs that mattered, margin/cash color.</p>
  <p>Paragraph 3 (~5-7 sentences): what this changes for the thesis, read-through to peers/sector, my recommended action and the next catalyst.</p>
</section>

<section data-version="comprehensive">
  <h2>{ticker} {topic}: [beat / miss / in-line] with [key takeaway]</h2>
  <h3>Results vs. Expectations</h3>
  <p>Revenue, EPS, key segment results vs consensus. Beat/miss magnitude in both absolute and %. AH reaction. ~3-5 paragraphs with embedded bullets where useful.</p>
  <h3>Guidance</h3>
  <p>Next-quarter and full-year guide (revenue, EPS, margins, segment color). Compare vs prior guide. Flag conservative/aggressive/sandbagged interpretations. ~3-5 paragraphs.</p>
  <h3>KPIs &amp; Operating Details</h3>
  <p>Volume, pricing, mix, units, bookings, backlog, churn, ARR. Margin walk (gross/op/EBITDA). Cash flow / buyback / leverage. Segment highlights and lowlights. ~4-6 paragraphs.</p>
  <h3>Read-throughs &amp; What I'd Do</h3>
  <p>Investment implication, signpost check, cross-read to peers/sector. Recommended action + next catalyst. ~3-4 paragraphs.</p>
</section>

REQUIREMENTS:
- Output exactly four <section> blocks, in order: pm, quick, summary, comprehensive.
- Inside each section use only h2, h3, p, ul, ol, li, strong, em.
- No other top-level tags. No <div>. No styles. No comments.
- The four versions tell the same story — pm is a 6-bullet PM-grade decision view (verdict + thesis + action + key driver + read-through + next signpost), quick is a glance, summary is a paragraph trio, comprehensive is the full memo.
- The pm section MUST take a stance on every bullet. Never write "we'll watch", "monitor closely", "remains to be seen" — those are filler. Pick a side.

Write all four now."""


def ensure_catalyst_folders():
    """Auto-scaffold CATALYSTS/{TICKER}/ folders for all universe tickers."""
    CATALYSTS_DIR.mkdir(parents=True, exist_ok=True)
    all_tickers = []
    for tickers in PIPELINE_SECTOR_MAP.values():
        all_tickers.extend(tickers)
    for ticker in all_tickers:
        (CATALYSTS_DIR / ticker).mkdir(exist_ok=True)
    log.info(f"Catalyst folders scaffolded for {len(all_tickers)} tickers in {CATALYSTS_DIR}")
    # Also scaffold SUMMARIES folder for audio auto-processing
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    (SUMMARIES_DIR / "Processed").mkdir(exist_ok=True)


def scan_catalyst_topics(ticker: str) -> list[dict]:
    """Scan CATALYSTS/{ticker}/ for topic subfolders and their file counts."""
    ticker_dir = CATALYSTS_DIR / ticker.upper()
    if not ticker_dir.exists():
        return []
    folders = []
    for item in sorted(ticker_dir.iterdir()):
        if item.is_dir() and not item.name.startswith('.'):
            sources, issues = catalyst_inventory(item)
            files = [f['name'] for f in sources]
            folders.append({
                'name': item.name,
                'fileCount': len(files),
                'files': files[:50],  # Relative paths preserve nested document identity
                'sourceIssues': issues,
                'ready': bool(files) and not issues,
            })
    return folders


_known_files = {}  # key: folder path, value: set of filenames

def check_for_new_files():
    """Scan CATALYSTS and STOCKS folders for new files, create alerts for any found."""
    global _known_files
    SOURCE_EXTS = {'.pdf', '.xlsx', '.xls', '.csv', '.txt', '.md', '.docx'}
    alerts_created = 0

    for base_dir, folder_type in [(CATALYSTS_DIR, 'catalysts'), (STOCKS_DIR, 'stocks')]:
        if not base_dir.exists():
            continue
        try:
            for ticker_dir in sorted(base_dir.iterdir()):
                if not ticker_dir.is_dir() or ticker_dir.name.startswith('.'):
                    continue
                ticker = ticker_dir.name.upper()

                if folder_type == 'catalysts':
                    # Scan topic subfolders
                    for topic_dir in sorted(ticker_dir.iterdir()):
                        if not topic_dir.is_dir() or topic_dir.name.startswith('.'):
                            continue
                        folder_key = str(topic_dir)
                        current_files = set()
                        for f in topic_dir.iterdir():
                            if f.is_file() and not f.name.startswith('.') and f.suffix.lower() in SOURCE_EXTS:
                                current_files.add(f.name)

                        if folder_key not in _known_files:
                            _known_files[folder_key] = current_files
                            continue  # First scan — don't alert on existing files

                        new_files = current_files - _known_files[folder_key]
                        if new_files:
                            _known_files[folder_key] = current_files
                            try:
                                requests.post(
                                    f"{CHARLIE_API}/api/alerts",
                                    json={
                                        'alertType': 'new_files',
                                        'ticker': ticker,
                                        'title': f"{len(new_files)} new file{'s' if len(new_files) > 1 else ''} in {ticker}/{topic_dir.name}",
                                        'detail': {
                                            'folder': f'CATALYSTS/{ticker}/{topic_dir.name}',
                                            'folderType': 'catalysts',
                                            'topic': topic_dir.name,
                                            'newFiles': sorted(new_files),
                                            'totalFiles': len(current_files),
                                        },
                                    },
                                    headers=_agent_headers(),
                                    timeout=10,
                                )
                                alerts_created += 1
                            except Exception as e:
                                log.debug(f"Alert creation failed: {e}")
                else:
                    # Scan main STOCKS folder (not Processed/ or Prior Versions/)
                    folder_key = str(ticker_dir)
                    current_files = set()
                    for f in ticker_dir.iterdir():
                        if f.is_file() and not f.name.startswith('.') and f.suffix.lower() in SOURCE_EXTS:
                            current_files.add(f.name)

                    if folder_key not in _known_files:
                        _known_files[folder_key] = current_files
                        continue

                    new_files = current_files - _known_files[folder_key]
                    if new_files:
                        _known_files[folder_key] = current_files
                        try:
                            requests.post(
                                f"{CHARLIE_API}/api/alerts",
                                json={
                                    'alertType': 'new_files',
                                    'ticker': ticker,
                                    'title': f"{len(new_files)} new file{'s' if len(new_files) > 1 else ''} in {ticker}",
                                    'detail': {
                                        'folder': f'STOCKS/{ticker}',
                                        'folderType': 'stocks',
                                        'newFiles': sorted(new_files),
                                        'totalFiles': len(current_files),
                                    },
                                },
                                headers=_agent_headers(),
                                timeout=10,
                            )
                            alerts_created += 1
                        except Exception as e:
                            log.debug(f"Alert creation failed: {e}")
        except PermissionError:
            pass  # iCloud folder not accessible
    if alerts_created:
        log.info(f"Created {alerts_created} new file alert(s)")


_known_audio_files = set()
_audio_initialized = False
AUDIO_EXTS = {'.mp3', '.mp4', '.m4a', '.wav', '.webm', '.ogg', '.flac'}
# Text-based files dropped into SUMMARIES/ also get auto-processed (skipping
# transcription, going straight to the Brief + Key Takeaways pipeline). Same
# detection / dedup / Telegram-notification machinery as audio.
TEXT_EXTS = {'.pdf', '.docx', '.doc', '.txt', '.md'}
SUMMARIES_EXTS = AUDIO_EXTS | TEXT_EXTS

def _deliver_audio_issues():
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    def send(message):
        # Plain text prevents filenames containing **, underscores or brackets
        # from breaking Telegram Markdown and silently losing the alert.
        response=requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id":TELEGRAM_CHAT_ID,"text":message}, timeout=10)
        response.raise_for_status()
        return response.json().get('ok') is True
    try:
        audio_issue_notifications.deliver(send)
    except Exception:
        log.warning('Processing issue notification pending locally; will retry delivery')


def _queue_audio_issue(filename, reason, job_id=''):
    try:
        audio_issue_notifications.enqueue(filename,reason,job_id)
        _deliver_audio_issues()
    except Exception:
        log.warning('Unable to persist processing issue notification locally')


def _hold_audio_intake(receipt, filename, reason):
    # Telegram delivery is independent of the cloud alert reservation/DB health.
    if receipt and receipt.get('status')=='complete':return
    if not receipt:_queue_audio_issue(filename,reason)
    if receipt:
        try:
            current=audio_intake_receipts.update(receipt['id'],'attention',reason=reason)
            if current['status']=='complete':return
            # Do not backfill obsolete held-job alerts on the first upgraded
            # startup. Failed delivery retries live in the separate durable queue.
            if not (receipt.get('status')=='attention' and receipt.get('alerted')):
                _queue_audio_issue(filename,reason,current.get('job_id',''))
            if audio_intake_receipts.reserve_alert(receipt['id']):
                response=requests.post(CHARLIE_API+'/api/alerts',headers=_agent_headers(),timeout=15,
                    json={'alertType':'audio_recovery','ticker':'','title':'Processing needs review: '+filename,
                          'detail':{'filename':filename,'jobId':receipt.get('job_id'),
                                    'intakeId':receipt['id'],'reason':reason,
                                    'action':'Original preserved. Review saved processing before explicitly requesting any new attempt.'}})
                response.raise_for_status()
        except Exception:
            log.warning('Automatic intake recovery retained locally; cloud alert could not be confirmed')
    log.warning('Automatic intake held for review; no re-upload authorized')


def _wait_for_audio_job_and_move(fname: str, fpath: Path, job_id: str, receipt=None) -> None:
    """Read-only recovery of the saved job; never authorize another upload."""
    if not job_id or job_id == '?':
        return
    import threading as _t

    def _poll():
        import time as _time
        processed_dir = SUMMARIES_DIR / "Processed"
        processed_dir.mkdir(exist_ok=True)
        # Long-form audio (1-2 hour CFO meetings/dinners) takes 30-60+ min
        # through Gemini transcription + Anthropic Brief / Key Takeaways /
        # Q&A Log / Drill-Down / Assessment. The previous 20-min cap fired
        # during normal long-form processing and triggered a re-upload loop
        # because we were also discarding from _known_audio_files below.
        max_iters = 540  # 540 * 10s = 90 min max
        lab_waits = 0
        for i in range(max_iters):
            _time.sleep(10)
            try:
                r = requests.get(
                    f"{CHARLIE_API}/api/transcribe-audio/{job_id}",
                    headers=_agent_headers(),
                    timeout=15,
                )
                if r.status_code == 404:
                    _hold_audio_intake(receipt, fname, 'Saved job is unavailable; its processing outcome is unknown.')
                    return
                if not r.ok:
                    continue
                js = r.json()
                status = (js.get('status') or '').lower()
                if status == 'complete' or js.get('summaryId'):
                    summary_lab_id = js.get('summaryLabId')
                    lab_state = (js.get('summaryLabState') or '').lower()
                    # The Summary is saved a moment before the Summary Lab
                    # fan-out returns an id. Wait out that window instead of
                    # reporting a failure that did not happen.
                    if lab_state == 'pending' and not summary_lab_id and lab_waits < 6:
                        lab_waits += 1
                        continue
                    try:
                        if fpath.exists():
                            if receipt and not audio_intake_receipts.same_original(fpath,receipt['digest']):
                                _hold_audio_intake(receipt,fname,'Original bytes changed while processing. The current file was preserved.')
                                return
                            if (processed_dir / fname).exists():
                                _hold_audio_intake(receipt,fname,'Processed destination already exists. Both originals were preserved.')
                                return
                            fpath.rename(processed_dir / fname)
                            log.info(f"Audio complete: {fname} (job {job_id}); moved to Processed/")
                        else:
                            log.info(f"Audio complete: {fname} (job {job_id})")
                    except Exception as e:
                        log.warning(f"Move to Processed/ failed for {fname}: {e}")
                        _queue_audio_issue(fname,"Summary saved, but the original could not be moved to Processed. Do not reprocess it.",job_id)
                    if receipt:audio_intake_receipts.update(receipt['id'],'complete')
                    # Notify Telegram on completion (mirrors the earnings recap
                    # start/complete pattern). Visible in user's chat as soon as
                    # the summary lands in the DB.
                    if summary_lab_id:
                        notify(f"*Audio summary ready:* {fname}\nSummary Lab experiment also started automatically.")
                    elif lab_state == 'not_requested':
                        notify(f"*Audio summary ready:* {fname}")
                    else:
                        notify(f"*Audio summary ready:* {fname}\nSummary Lab did not start. Open Summary Lab and run it from the saved Summary; check Charlie alerts for details.")
                    # The durable receipt still fences identical re-dropped bytes.
                    # A changed original must also pass the saved-history check.
                    try:
                        _known_audio_files.discard(fname)
                        _audio_started_notified.discard(fname)
                    except Exception:
                        pass
                    return
                if status in ('error', 'failed', 'interrupted', 'attention'):
                    _hold_audio_intake(receipt,fname,'Saved processing failed or was interrupted. Review its outcome before any new processing.')
                    return
            except Exception as e:
                log.debug(f"Audio poll ({job_id}) error: {e}")
        _hold_audio_intake(receipt,fname,'Status polling ended without a confirmed result. The saved job may still be running.')

    _t.Thread(target=_poll, daemon=True).start()


_audio_startup_files = set()  # unknown pre-existing originals require recovery review
_audio_in_flight = set()  # filenames currently being uploaded or transcribed
_audio_failed_attempts = {}  # fname -> consecutive-failure count
# Filenames we've already fired the "Audio summary started" Telegram for.
# Prevents Telegram spam when retries happen during Render redeploys
# (one upload → one notify, regardless of how many backend job IDs cycle
# through). Cleared on confirmed completion or non-transient failure.
_audio_started_notified = set()

# Bounded synthesis parallelism. Tony's Anthropic Tier 4 has 400K output
# TPM. ~100K out per recap × 5 concurrent ≈ 170K TPM peak — comfortable
# headroom. Other constraints (memory ~300-500MB per job × 5 = 1.5-2.5GB,
# requests at 4000/min) are non-binding.
MAX_CONCURRENT_SYNTHESIS = 5
_synthesis_in_flight = set()  # job IDs currently being synthesized

def check_for_new_audio():
    """New SUMMARIES files never enter a paid provider path."""
    from local_summary_intake import poll
    poll(SUMMARIES_DIR, CHARLIE_API, _agent_headers())


def _legacy_audio_receipt_recovery():
    """Scan SUMMARIES/ folder for new audio files, auto-process them."""
    global _known_audio_files, _audio_initialized, _audio_in_flight, _audio_failed_attempts
    _deliver_audio_issues()
    if not SUMMARIES_DIR.exists():
        return
    try:
        current_files = set()
        # Skip filenames that already exist in Processed/ — iCloud sometimes
        # restores a deleted file from cloud after we move the local copy
        # away, which created a redetect-and-reupload loop.
        processed_dir = SUMMARIES_DIR / "Processed"
        already_processed = set()
        if processed_dir.exists():
            for pf in processed_dir.iterdir():
                if pf.is_file() and not pf.name.startswith('.'):
                    already_processed.add(pf.name)

        for f in SUMMARIES_DIR.iterdir():
            if f.is_file() and not f.name.startswith('.') and f.suffix.lower() in SUMMARIES_EXTS:
                if f.name in already_processed:
                    # A matching filename is not proof of identical bytes.
                    # Preserve both copies; never delete an original during scanning.
                    continue
                if f.name in _audio_in_flight:
                    # Skip — another worker thread is already handling it
                    continue
                if _audio_failed_attempts.get(f.name, 0) >= 5:
                    # Stop spamming after 5 consecutive failures; user should
                    # check the log and either re-drop the file (which will
                    # reset the counter via _known_audio_files diff) or fix
                    # the underlying issue.
                    continue
                current_files.add(f.name)

        # Inspect existing receipts on startup, but never assume an original
        # without a receipt is new: older agents may have lost a paid outcome.
        if not _audio_initialized:
            _audio_startup_files.update(current_files)
            new_files = current_files
            _known_audio_files = current_files
            _audio_initialized = True
            if not new_files:
                return
        else:
            new_files = current_files - _known_audio_files
            if not new_files:
                return
            _known_audio_files = current_files
        for fname in new_files:
            fpath = SUMMARIES_DIR / fname
            log.info(f"New audio file detected: {fname}, auto-processing...")

            # iCloud quirk: a file can appear in iterdir() before its bytes
            # are actually downloaded locally, OR while iCloud is still
            # syncing recent writes. open() then fails with errno 11
            # (Resource deadlock avoided) or errno 35 (Resource temporarily
            # unavailable). The macOS-correct way to force a download is
            # `brctl download`. Try that first if the file looks like a
            # cloud stub, then retry the open.
            def _force_icloud_download(p):
                try:
                    # brctl download is sync; waits for full materialization
                    subprocess.run(['/usr/bin/brctl', 'download', str(p)],
                                   capture_output=True, timeout=120)
                except Exception as e:
                    log.debug(f"brctl download failed for {p.name}: {e}")

            try:
                # Pre-flight: if the file is a still-uploading sidecar (.icloud)
                # or symlinks to one, skip — iCloud isn't done with it yet.
                if fname.startswith('.') and fname.endswith('.icloud'):
                    log.info(f"  Skipping {fname} — still uploading to iCloud")
                    _known_audio_files.discard(fname)
                    continue

                # First attempt — fast path for fully-local files.
                try:
                    with open(fpath, 'rb') as af:
                        file_data = af.read()
                except OSError as oe:
                    # errno 11 = EDEADLK / iCloud not ready; errno 35 = EAGAIN
                    if oe.errno in (11, 35):
                        log.info(f"  iCloud not ready for {fname} (errno {oe.errno}); forcing download")
                        _force_icloud_download(fpath)
                        # Wait briefly for materialization, then retry
                        time.sleep(2)
                        with open(fpath, 'rb') as af:
                            file_data = af.read()
                    else:
                        raise
                # Mark in-flight so concurrent ticks don't re-upload the
                # same file while a slow upload is in progress.
                _audio_in_flight.add(fname)

                # CRITICAL: do the upload + wait in a daemon thread. Previously
                # the requests.post() with timeout=(60, 1800) ran on the main
                # loop thread, so a single 30-min upload window held the entire
                # agent hostage — no other audio detected, no manifest pushed,
                # no podcast polled, no heartbeat thread relevance because
                # everything else also queued behind it. With the upload in a
                # daemon, the main loop completes in seconds and remains free
                # to run other work concurrently.
                def _audio_upload_and_wait(fn, fp, fdata):
                    # Branch on extension: .pdf/.docx/.txt/.md go through the
                    # text endpoint (no transcription, PDF-aware prompts).
                    # Audio extensions go through the audio endpoint.
                    fn_ext = ('.' + fn.lower().rsplit('.', 1)[-1]) if '.' in fn else ''
                    is_text = fn_ext in TEXT_EXTS
                    endpoint = '/api/auto-process-text' if is_text else '/api/auto-process-audio'
                    kind = 'Document' if is_text else 'Audio'
                    receipt=None
                    try:
                        def read_history(name):
                            r=requests.get(CHARLIE_API+'/api/transcription-jobs',params={'filename':name},headers=_agent_headers(),timeout=20)
                            r.raise_for_status();return r.json()
                        receipt,allowed=audio_intake_receipts.prepare(fn,fdata,endpoint,read_history,allow_new=fn not in _audio_startup_files)
                        if not allowed:
                            if receipt['status']=='submitted' and receipt.get('job_id'):
                                _wait_for_audio_job_and_move(fn,fp,receipt['job_id'],receipt)
                            elif receipt['status']!='complete':
                                _hold_audio_intake(receipt,fn,receipt.get('reason') or 'An earlier upload has an uncertain outcome. It will not be repeated automatically.')
                            return
                        # Audio uploads can be 100+ MB at slow Render speeds —
                        # 30-min cap. Text files are tiny (<5 MB typical) so a
                        # tighter timeout is fine but we keep the same generous
                        # cap for consistency.
                        post_kwargs = {
                            'files': {'file': (fn, fdata)},
                            'headers': {'Authorization': f'ApiKey {get_secret("CHARLIE_API_KEY") or ""}'},
                            'timeout': (60, 1800),
                        }
                        if not is_text:
                            # 'origin' tells the backend this audio came from the
                            # SUMMARIES folder, which is the only source that fans
                            # out into a second Summary Lab experiment.
                            post_kwargs['data'] = {'detailLevel': 'standard', 'origin': 'summaries-folder'}
                        res = requests.post(f"{CHARLIE_API}{endpoint}", **post_kwargs)
                        if res.ok:
                            data = res.json()
                            jid = data.get('jobId', '?')
                            audio_intake_receipts.update(receipt['id'],'submitted',job_id=jid)
                            receipt.update(status='submitted',job_id=jid)
                            log.info(f"{kind} auto-process started: {fn} (job {jid})")
                            # Only fire the "started" Telegram once per filename
                            # — retries during Render redeploys would otherwise
                            # blast the channel with duplicates.
                            if fn not in _audio_started_notified:
                                notify(f"*{kind} summary started:* {fn}")
                                _audio_started_notified.add(fn)
                            _audio_failed_attempts.pop(fn, None)
                            _wait_for_audio_job_and_move(fn, fp, jid, receipt)
                        else:
                            _hold_audio_intake(receipt,fn,'Upload returned HTTP '+str(res.status_code)+'. Processing outcome requires review before another upload.')
                    except Exception:
                        if receipt:
                            _hold_audio_intake(receipt,fn,'Upload or receipt recovery is uncertain. No automatic re-upload will be attempted.')
                        else:
                            # History/storage failed before POST. A later read may recover;
                            # the durable reservation still fences any earlier POST.
                            log.warning('Automatic intake blocked before upload: history or receipt storage unavailable')
                            _queue_audio_issue(fn,'Processing could not start because saved history or local receipt storage is unavailable.')
                            _known_audio_files.discard(fn)
                    finally:
                        _audio_in_flight.discard(fn)

                threading.Thread(
                    target=_audio_upload_and_wait,
                    args=(fname, fpath, file_data),
                    daemon=True,
                    name=f'audio-upload-{fname[:24]}',
                ).start()
            except Exception as e:
                log.warning(f"Error preparing audio file {fname}: {e}")
                _audio_in_flight.discard(fname)
                # Don't count transient iCloud-not-ready errors (errno 11
                # EDEADLK / errno 35 EAGAIN) toward the 5-failure giveup
                # cap — large files (30MB+) often need several minute-long
                # ticks before iCloud finishes downloading. The brctl
                # download forcer above is best-effort; eventually the
                # file materializes and processing succeeds. Counting
                # these as real failures locked MCK/MRK files into the
                # giveup state until manual restart.
                err_code = getattr(e, 'errno', None)
                is_transient_icloud = err_code in (11, 35)
                if not is_transient_icloud:
                    _audio_failed_attempts[fname] = _audio_failed_attempts.get(fname, 0) + 1
                    if _audio_failed_attempts[fname] >= 5:
                        log.error(f"AUDIO GIVE UP: {fname} failed {_audio_failed_attempts[fname]} times. Investigate manually.")
                        _queue_audio_issue(fname,"The original could not be read after five attempts. Processing has stopped; check iCloud and file access.")
                # Drop from known-files so the next tick retries instead of
                # silently giving up forever (until the giveup cap above).
                try: _known_audio_files.discard(fname)
                except Exception: pass
    except PermissionError:
        pass


# ------------------------------------------------------------------------------
# AUTOMATED CATALYST SYNTHESIS
# Watches CATALYSTS/{TICKER}/{topic}/ folders and auto-fires a synthesis job
# once per new folder; subsequent changes become reviewable proposals.
# ------------------------------------------------------------------------------

CATALYST_AUTO_STATE_FILE = Path.home() / "Library/Application Support/charlie-agent/auto-catalyst-state.json"
CATALYST_AUTO_DEBOUNCE_S = 120     # wait this long after last file change before firing
# Fingerprints suppress unchanged revisions. The quiet period is not proof
# that an upload batch is complete. A durable reservation bounds automatic
# spending to one attempt per folder, including ambiguous network outcomes.
# Supported types are shared with the synthesis reader in catalyst_sources.


def _load_catalyst_auto_state() -> dict:
    try:
        if CATALYST_AUTO_STATE_FILE.exists():
            value = json.loads(CATALYST_AUTO_STATE_FILE.read_text())
            if not isinstance(value, dict):
                raise ValueError('Catalyst watcher state must be an object')
            return value
    except Exception as e:
        # Losing spend reservations must not turn existing folders into new work.
        raise RuntimeError('Catalyst watcher state needs recovery; automatic processing stopped') from e
    return {}


def _save_catalyst_auto_state(state: dict) -> None:
    try:
        CATALYST_AUTO_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        temporary = CATALYST_AUTO_STATE_FILE.with_suffix('.json.part')
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(CATALYST_AUTO_STATE_FILE)
    except Exception as e:
        log.debug(f"auto-catalyst state save failed: {e}")


_catalyst_auto_mode_cache = {'checked_at': 0.0, 'value': {'enabled': False, 'expires_at': None}}

def _fetch_catalyst_auto_mode() -> dict:
    """Cached fetch of /api/catalysts/auto-mode. Refreshes every 30s."""
    now_t = time.time()
    if now_t - _catalyst_auto_mode_cache['checked_at'] < 30:
        return _catalyst_auto_mode_cache['value']
    try:
        r = requests.get(f"{CHARLIE_API}/api/catalysts/auto-mode",
                         headers=_agent_headers(), timeout=8)
        if r.ok:
            _catalyst_auto_mode_cache['value'] = r.json()
            _catalyst_auto_mode_cache['checked_at'] = now_t
    except Exception as e:
        log.debug(f"auto-mode fetch failed: {e}")
    return _catalyst_auto_mode_cache['value']


def check_for_catalyst_auto_synth() -> None:
    """Scan catalyst folders after a quiet period. Reserve at most one
    automatic attempt per folder; subsequent revisions require review."""
    if not CATALYSTS_DIR.exists():
        return
    now = time.time()
    state = _load_catalyst_auto_state()

    try:
        for ticker_dir in CATALYSTS_DIR.iterdir():
            if not ticker_dir.is_dir() or ticker_dir.name.startswith('.'):
                continue
            ticker = ticker_dir.name.upper()

            for topic_dir in ticker_dir.iterdir():
                if not topic_dir.is_dir() or topic_dir.name.startswith('.') or topic_dir.name.lower() == 'processed':
                    continue
                topic = topic_dir.name

                # Use the exact same recursive inventory as synthesis.
                try:
                    sources, issues = catalyst_inventory(topic_dir)
                except (OSError, ValueError) as exc:
                    log.warning(f"Catalyst inventory {ticker}/{topic}: {exc}")
                    continue
                if issues:
                    log.warning(f"Catalyst source attention {ticker}/{topic}: {'; '.join(issues[:3])}")
                    continue
                if not sources:
                    continue
                source_files = [f['name'] for f in sources]
                max_mtime = max(f['mtime_ns'] for f in sources) / 1e9

                key = f"{ticker}::{topic}"
                entry = state.get(key, {})
                prior_mtime = entry.get('last_seen_mtime', 0.0)
                prior_fired = entry.get('last_fired_at', 0.0)
                prior_fingerprint = entry.get('fingerprint', '')
                prior_job_id = entry.get('catalyst_job_id')
                prior_routed = bool(entry.get('analyst_routed'))
                # A changing folder is not a new authorization to spend again.
                # Migrate previously handled folders conservatively to review.
                automatic_attempted = bool(entry.get('automatic_attempted') or prior_fired > 0)
                fingerprint = catalyst_fingerprint(sources)
                from catalyst_sources import already_dispatched
                try:
                    if already_dispatched(topic_dir, fingerprint):
                        continue  # Managed assignment owns this exact source revision.
                except ValueError as exc:
                    log.warning(f"Catalyst dispatch attention {ticker}/{topic}: {exc}")
                    continue
                # Migrate existing inventories without re-firing every historical event.
                if '@' in prior_fingerprint and prior_fired > 0:
                    prior_fingerprint = fingerprint
                changed_at = entry.get('changed_at', now) if fingerprint == prior_fingerprint else now
                if fingerprint != prior_fingerprint:
                    prior_fired, prior_job_id, prior_routed = 0.0, None, False

                # Keep state fresh so we don't lose track of what's there
                state[key] = {
                    'last_seen_mtime': max_mtime,
                    'changed_at': changed_at,
                    'last_fired_at': prior_fired,
                    'fingerprint': fingerprint,
                    'last_file_count': len(source_files),
                    'catalyst_job_id': prior_job_id,
                    'analyst_routed': prior_routed,
                    'automatic_attempted': automatic_attempted,
                }

                # Already-fired but unrouted: retry the analyst-routing call only.
                # Handles the case where the user adds coverage AFTER we fired.
                if fingerprint == prior_fingerprint and prior_fired > 0 and not prior_routed and prior_job_id:
                    try:
                        rr = requests.post(
                            f"{CHARLIE_API}/api/analysts/queue-catalyst-activity",
                            json={
                                'ticker': ticker, 'topic': topic,
                                'fingerprint': fingerprint,
                                'fileCount': len(source_files),
                                'catalystJobId': prior_job_id,
                            },
                            headers=_agent_headers(), timeout=10,
                        )
                        if rr.ok and int(rr.json().get('count') or 0) > 0:
                            state[key]['analyst_routed'] = True
                            log.info(f"Auto-catalyst: retried routing for {ticker}/{topic} -> {rr.json().get('count')} analyst(s)")
                    except Exception as e:
                        log.debug(f"Auto-catalyst retry-route error: {e}")
                    continue

                # Skip if fingerprint hasn't changed AND we've already fired+routed for it
                if fingerprint == prior_fingerprint and prior_fired > 0:
                    continue

                # Debounce: wait until files have been quiet for DEBOUNCE_S.
                # Combined with the fingerprint dedup above, this is the only
                # gate — cooldown was removed because it blocked legitimate
                # "delete + recreate folder with new files" iteration flows.
                if now - max(max_mtime, changed_at) < CATALYST_AUTO_DEBOUNCE_S:
                    continue

                # Decide: auto-fire or just propose?
                auto_mode = _fetch_catalyst_auto_mode()
                automatic = bool(auto_mode.get('enabled')) and not automatic_attempted
                endpoint = 'synthesize' if automatic else 'propose-synth'
                action_word = 'firing' if automatic else 'proposing'
                if automatic:
                    # Reserve before the request: a timeout may mean the server
                    # accepted paid work. Never automatically replay that call.
                    state[key]['automatic_attempted'] = True
                    _save_catalyst_auto_state(state)
                    if not _load_catalyst_auto_state().get(key, {}).get('automatic_attempted'):
                        log.warning(f"Catalyst automatic reservation was not saved for {ticker}/{topic}; no job started")
                        continue
                log.info(f"Auto-catalyst: {action_word} {ticker}/{topic} ({len(source_files)} files)")
                try:
                    res = requests.post(
                        f"{CHARLIE_API}/api/catalysts/{endpoint}",
                        json={
                            'ticker': ticker,
                            'topic': topic,
                            'length': 'standard',
                            'customInstructions': '',
                            'fingerprint': fingerprint,
                            'fileCount': len(source_files),
                        },
                        headers=_agent_headers(),
                        timeout=15,
                    )
                    if res.ok:
                        job_id = res.json().get('jobId', '?')
                        log.info(f"Auto-catalyst: {action_word} done for {ticker}/{topic} (job {job_id})")
                        state[key]['last_fired_at'] = now
                        state[key]['fingerprint'] = fingerprint
                        state[key]['catalyst_job_id'] = job_id
                        state[key]['analyst_routed'] = False
                        # Phase 3b: also route to covering analysts' inboxes
                        try:
                            analyst_resp = requests.post(
                                f"{CHARLIE_API}/api/analysts/queue-catalyst-activity",
                                json={
                                    'ticker': ticker,
                                    'topic': topic,
                                    'fingerprint': fingerprint,
                                    'fileCount': len(source_files),
                                    'catalystJobId': job_id,
                                },
                                headers=_agent_headers(),
                                timeout=10,
                            )
                            if analyst_resp.ok:
                                j = analyst_resp.json()
                                matched = int(j.get('count') or 0)
                                state[key]['analyst_routed'] = matched > 0
                                log.info(f"Auto-catalyst: routed {ticker}/{topic} to {matched} analyst(s) as {j.get('activityType')}"
                                         + ("" if matched else " (no coverage match — will retry on next sweep if coverage changes)"))
                            else:
                                log.warning(f"Analyst routing failed for {ticker}/{topic}: {analyst_resp.status_code} {analyst_resp.text[:200]}")
                        except Exception as e:
                            log.warning(f"Analyst routing failed for {ticker}/{topic}: {e}")
                    else:
                        log.warning(f"Auto-catalyst POST failed for {ticker}/{topic}: {res.status_code} {res.text[:200]}")
                except Exception as e:
                    log.warning(f"Auto-catalyst error for {ticker}/{topic}: {e}")

        _save_catalyst_auto_state(state)
    except Exception as e:
        log.debug(f"Auto-catalyst scan error: {e}")


def process_scan_catalysts_job(job: dict) -> None:
    """Scan catalyst folders and report back to the backend."""
    job_id = job.get("id", "")
    ticker = job.get("ticker", "").upper()
    try:
        ensure_catalyst_folders()

        if ticker == "ALL":
            # Scan all tickers
            all_tickers = []
            for tickers in PIPELINE_SECTOR_MAP.values():
                all_tickers.extend(tickers)
            for tk in all_tickers:
                folders = scan_catalyst_topics(tk)
                requests.post(
                    f"{CHARLIE_API}/api/catalysts/folders",
                    json={"ticker": tk, "folders": folders},
                    headers=_agent_headers(),
                    timeout=15,
                )
        else:
            folders = scan_catalyst_topics(ticker)
            requests.post(
                f"{CHARLIE_API}/api/catalysts/folders",
                json={"ticker": ticker, "folders": folders},
                headers=_agent_headers(),
                timeout=15,
            )

        update_job_progress(job_id, "complete", "Scan complete", 100)
        log.info(f"Catalyst folder scan complete for {ticker}")
    except Exception as e:
        log.error(f"Catalyst scan failed: {e}")
        update_job_progress(job_id, "failed", "Failed", None, error=str(e))


# ---------------------------------------------------------------------------
# Phase 3d: earnings auto-fetch
# ---------------------------------------------------------------------------

_EARNINGS_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
    "AppleWebKit/537.36 (KHTML, like Gecko) CharlieAgent/1.0"
)


def _download_url_to_folder(url: str, dest_dir: Path, preferred_name: str) -> tuple[bool, str]:
    """Download URL to dest_dir. Returns (ok, message). Respects content-disposition
    for filename, falls back to preferred_name. Skips if the target file already exists."""
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": _EARNINGS_USER_AGENT, "Accept": "*/*"},
            timeout=45,
            allow_redirects=True,
            stream=True,
        )
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code} from {url[:80]}"
        # Determine extension
        ct = (resp.headers.get('Content-Type') or '').lower()
        cd = resp.headers.get('Content-Disposition') or ''
        ext = ''
        if 'pdf' in ct:
            ext = '.pdf'
        elif 'html' in ct:
            ext = '.html'
        elif 'text/plain' in ct:
            ext = '.txt'
        # content-disposition filename parsing (best-effort)
        fname = None
        if 'filename=' in cd:
            try:
                fname = cd.split('filename=')[-1].strip().strip('"').strip("'")
            except Exception:
                fname = None
        if not fname:
            # pull last path segment from URL
            from urllib.parse import urlparse
            seg = urlparse(url).path.rsplit('/', 1)[-1]
            if seg and '.' in seg:
                fname = seg
            else:
                fname = preferred_name + (ext or '.bin')
        # Sanitize
        fname = ''.join(c for c in fname if c not in '/\\:')[:100] or (preferred_name + (ext or '.bin'))
        target = dest_dir / fname
        # Idempotency: skip if file already exists with nonzero size
        if target.exists() and target.stat().st_size > 0:
            return True, f"already present: {target.name}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        with open(target, 'wb') as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)
        return True, f"downloaded {target.name} ({target.stat().st_size:,} bytes)"
    except Exception as e:
        return False, f"error: {e}"


def process_earnings_fetch_job(job: dict) -> None:
    """Phase 3d: fetch earnings press release + transcript into
    CATALYSTS/{ticker}/{quarter_label}/ so the auto-synth flow can pick it up."""
    job_id = job.get("id", "")
    ticker = (job.get("ticker") or "").upper()
    detail = job.get("steps_detail", {})
    if isinstance(detail, str):
        try:
            detail = json.loads(detail)
        except Exception:
            detail = {}

    quarter_label = detail.get('quarter_label') or 'earnings'
    calendar_id = detail.get('calendar_id')
    pr_url = detail.get('pr_url')
    transcript_url = detail.get('transcript_url')

    notes_lines = []
    try:
        update_job_progress(job_id, "running", "Preparing folder...", 10)
        ticker_dir = CATALYSTS_DIR / ticker
        ticker_dir.mkdir(parents=True, exist_ok=True)
        topic_dir = ticker_dir / quarter_label
        topic_dir.mkdir(exist_ok=True)

        got_anything = False
        if pr_url:
            update_job_progress(job_id, "running", "Fetching press release...", 30)
            ok, msg = _download_url_to_folder(pr_url, topic_dir, 'press_release')
            notes_lines.append(f"PR: {msg}")
            got_anything = got_anything or ok
            log.info(f"earnings_fetch {ticker}/{quarter_label} PR: {msg}")
        else:
            notes_lines.append("PR: no url configured")

        if transcript_url:
            update_job_progress(job_id, "running", "Fetching transcript...", 60)
            ok, msg = _download_url_to_folder(transcript_url, topic_dir, 'transcript')
            notes_lines.append(f"Transcript: {msg}")
            got_anything = got_anything or ok
            log.info(f"earnings_fetch {ticker}/{quarter_label} transcript: {msg}")
        else:
            notes_lines.append("Transcript: no url configured (user can drop manually)")

        # Phase 3d+: SEC EDGAR fallback / augmentation — pull 99.x exhibits
        # from the most recent earnings 8-K. Runs even if pr_url succeeded,
        # so we also get the earnings presentation (Exhibit 99.2).
        try:
            update_job_progress(job_id, "running", "Checking SEC EDGAR for 8-K...", 75)
            import sec_edgar
            sec_result = sec_edgar.download_earnings_exhibits(ticker, topic_dir, since_days=5)
            dl_names = [d['name'] for d in sec_result.get('downloaded') or []]
            if dl_names:
                got_anything = True
                notes_lines.append(f"SEC 8-K ({sec_result.get('accessionNumber')}): {', '.join(dl_names)}")
                log.info(f"earnings_fetch {ticker}/{quarter_label} SEC EDGAR: {', '.join(dl_names)}")
            else:
                sec_notes = sec_result.get('notes') or ['no exhibits']
                notes_lines.append(f"SEC 8-K: {sec_notes[0]}")
        except Exception as _e:
            notes_lines.append(f"SEC 8-K: error — {_e}")
            log.debug(f"SEC EDGAR lookup for {ticker} failed: {_e}")

        status_flag = 'fetched' if got_anything else 'retry'
        # Report back to calendar
        if calendar_id:
            try:
                requests.post(
                    f"{CHARLIE_API}/api/earnings/fetch-result",
                    json={
                        "calendarId": calendar_id,
                        "status": status_flag,
                        "notes": " | ".join(notes_lines)[:1000],
                    },
                    headers=_agent_headers(),
                    timeout=15,
                )
            except Exception as e:
                log.warning(f"fetch-result post failed: {e}")

        update_job_progress(job_id, "complete", "Earnings fetch complete", 100,
                            result={"ticker": ticker, "quarter": quarter_label,
                                    "notes": notes_lines, "status": status_flag})
        notify(f"*Charlie Agent:* Earnings fetch for {ticker} {quarter_label}: {status_flag}\n" + "\n".join(notes_lines))
    except Exception as e:
        log.error(f"Earnings fetch failed for {ticker}/{quarter_label}: {e}")
        update_job_progress(job_id, "failed", "Earnings fetch failed", None, error=str(e))
        if calendar_id:
            try:
                requests.post(
                    f"{CHARLIE_API}/api/earnings/fetch-result",
                    json={"calendarId": calendar_id, "status": "retry", "notes": str(e)[:500]},
                    headers=_agent_headers(),
                    timeout=10,
                )
            except Exception:
                pass


def _generate_source_provenance_local(client, source_names, synthesis_markdown, ticker, topic):
    """Generate source provenance summary using Claude directly (local agent path)."""
    if not source_names:
        return None
    try:
        file_list = '\n'.join([f"- {name}" for name in source_names])
        prompt = f"""You just produced a synthesis report for {ticker} on the topic "{topic}". Below are the source documents you had access to and the synthesis you wrote.

SOURCE DOCUMENTS PROVIDED:
{file_list}

SYNTHESIS OUTPUT (first 3000 chars):
{synthesis_markdown[:3000]}

Now write a brief SOURCE PROVENANCE summary for the analyst's own reference. For each source document:
1. State the document name
2. Describe in 1-2 sentences what key information or data points from that document were used in the synthesis
3. If a document was not materially used (e.g., duplicate content, irrelevant), note that

Keep it concise and factual. Use markdown formatting with bullet points. This is an internal reference, not part of the analysis."""

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=2048,
            system="You are an analyst documenting your research process. Be specific about which data points came from which sources.",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
    except Exception as e:
        log.warning(f"Source provenance generation failed: {e}")
        return f"Source provenance generation failed. {len(source_names)} files were provided: {', '.join(source_names)}"


def process_synthesis_job(job: dict, api_key: str) -> None:
    """Process a catalyst synthesis job -- read local files, call Claude, upload result."""
    job_id = job.get("id", "")
    ticker = job.get("ticker", "").upper()
    steps_detail = job.get("steps_detail", {})
    if isinstance(steps_detail, str):
        try:
            steps_detail = json.loads(steps_detail)
        except Exception:
            steps_detail = {}

    topic = steps_detail.get("topic", "")
    length = steps_detail.get("length", "standard")
    custom_instructions = steps_detail.get("customInstructions", "")
    prompt_variant = (steps_detail.get("prompt_variant") or "").strip().lower()
    # Provider + model selection. Backend passes both in steps_detail when
    # the user picked one in the UI. Defaults come from the reviewed registry.
    recap_provider = (steps_detail.get("provider") or os.environ.get("CHARLIE_RECAP_PROVIDER") or "anthropic").strip().lower()
    if recap_provider not in ("anthropic", "openai", "google"):
        log.warning(f"Unknown recap provider {recap_provider!r}, falling back to anthropic")
        recap_provider = "anthropic"
    _provider_default_models = {
        "anthropic": model_registry.role("recap"),
        "openai": "gpt-4.1",
        "google": model_registry.role('gemini_advanced'),
    }
    recap_model = (steps_detail.get("model") or os.environ.get("CHARLIE_RECAP_MODEL") or _provider_default_models[recap_provider]).strip()

    try:
        model_registry.ensure_active(recap_model)
        variant_label = 'earnings recap' if prompt_variant == 'earnings_recap' else 'synthesis'
        update_job_progress(job_id, "running", f"Reading source files for {variant_label}...", 10)
        notify(f"*Charlie Agent:* Starting {variant_label} for {ticker}/{topic}")

        # Read files from CATALYSTS/{ticker}/{topic}/
        topic_dir = CATALYSTS_DIR / ticker / topic
        if not ticker or not topic or not topic_dir.resolve().is_relative_to(CATALYSTS_DIR.resolve()):
            raise ValueError('Invalid catalyst event folder')
        if not topic_dir.exists():
            raise FileNotFoundError(f"Folder not found: {topic_dir}")

        source_parts = read_catalyst_sources(topic_dir, steps_detail.get('excludedFiles', []))
        file_count = len(source_parts)
        log.info(f"Read {file_count} source documents from {topic_dir} (including subfolders)")
        update_job_progress(job_id, "running", f"Validated {file_count} source documents; generating recap...", 30)

        # Build Claude API call
        client = anthropic.Anthropic(api_key=api_key, max_retries=0)
        length_instruction = CATALYST_LENGTH_PRESETS.get(length, CATALYST_LENGTH_PRESETS['standard'])
        custom_block = f"\nAdditional Instructions: {custom_instructions}" if custom_instructions else ""

        # Estimate tokens and split into batches if needed
        def _estimate_source_tokens(parts):
            total = 0
            for sp in parts:
                if sp['type'] == 'pdf':
                    # Encoded PDF bytes are not model tokens. Use a conservative page
                    # allowance; dense/image-heavy PDFs can still require smaller batches.
                    total += sp.get('pageCount', 0) * 2500 if sp.get('pageCount') else int(len(sp['data']) * 0.3)
                else:
                    total += int(len(sp.get('content', '')) * 0.3)
            return total

        def _split_source_batches(parts, max_tokens=100_000):
            batches, current, current_tok = [], [], 0
            for sp in parts:
                est = _estimate_source_tokens([sp])
                if current_tok + est > max_tokens and current:
                    batches.append(current)
                    current, current_tok = [], 0
                current.append(sp)
                current_tok += est
            if current:
                batches.append(current)
            return batches if batches else [parts]

        est_tokens = _estimate_source_tokens(source_parts)
        batches = _split_source_batches(source_parts)
        total_batches = len(batches)

        if total_batches > 1:
            log.info(f"Sources exceed context limit (~{est_tokens:,} est tokens). Splitting into {total_batches} batches.")

        from recap_evidence import snapshot as recap_snapshot, text_prompt, text_batches, native_batches, IMPACT_INSTRUCTION
        # Validate every text-only batch before starting any paid synthesis pass.
        if recap_provider == 'anthropic':
            batches = native_batches(source_parts)
            total_batches = len(batches)
        else:
            batches = text_batches(source_parts)
            total_batches = len(batches)
            for batch in batches:
                text_prompt(batch, '')
        evidence_snapshot = recap_snapshot(source_parts, recap_provider)

        def _build_text_prompt(parts, prompt_text, char_cap=120000):
            return text_prompt(parts, prompt_text, char_cap)

        def _call_recap_llm(provider, model, system_prompt, parts, prompt_text, anthropic_blocks, max_tokens=24576):
            verify_job_claim(job_id)
            """Provider-aware single LLM call for the recap pipeline.
            anthropic path uses native PDF blocks; openai/google extract text
            via PyPDF2 then call the respective SDK with a single text prompt.
            Default max_tokens 24576 — the 3-version recap (Quick + Summary +
            full Comprehensive memo) routinely exceeded the old 8192 cap, which
            silently truncated the Comprehensive section mid-output (the
            closing </section> never landed and the frontend parser dropped it)."""
            log.info(f"Recap call: provider={provider} model={model} max_tokens={max_tokens}")
            if provider == 'anthropic':
                # Anthropic SDK refuses non-streaming calls whose ESTIMATED duration
                # exceeds 10 minutes. After the max_tokens bump to 24576, we cross
                # that threshold and the SDK raises:
                #   "Streaming is required for operations that may take longer
                #    than 10 minutes."
                # Use streaming and reconstruct the full text + stop_reason at end.
                with client.messages.stream(
                    model=model,
                    **model_registry.request_options(model),
                    max_tokens=max_tokens,
                    system=system_prompt,
                    messages=[{"role": "user", "content": anthropic_blocks}],
                ) as stream:
                    final = stream.get_final_message()
                stop = getattr(final, 'stop_reason', None)
                if stop == 'max_tokens':
                    raise ValueError("Recap output reached its token limit. Partial output was not accepted; use a shorter output format.")
                # final.content is a list of blocks; concatenate any text blocks (defensive
                # in case SDK returns multiple — usually it's a single TextBlock).
                parts = []
                for blk in (final.content or []):
                    text = getattr(blk, 'text', None)
                    if text:
                        parts.append(text)
                return ''.join(parts)
            elif provider == 'openai':
                try:
                    import openai as _openai
                except ImportError:
                    raise RuntimeError("openai package not installed")
                openai_key = shared_provider_key('openai')
                if not openai_key:
                    raise RuntimeError("OPENAI_API_KEY not set in env")
                _client = _openai.OpenAI(api_key=openai_key, max_retries=0)
                user_text = _build_text_prompt(parts, prompt_text)
                resp = _client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_text},
                    ],
                    max_completion_tokens=max_tokens,
                    **model_registry.request_options(model),
                )
                if resp.choices[0].finish_reason == 'length':
                    raise ValueError('Recap output reached its token limit; partial output was not accepted.')
                return resp.choices[0].message.content or ''
            elif provider == 'google':
                try:
                    from google import genai as _genai
                except ImportError:
                    raise RuntimeError("google-genai package not installed")
                google_key = shared_provider_key('gemini')
                if not google_key:
                    raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY not set in env")
                _gclient = _genai.Client(api_key=google_key, http_options={'retry_options':{'attempts':1}})
                user_text = _build_text_prompt(parts, prompt_text)
                resp = _gclient.models.generate_content(
                    model=model,
                    contents=[user_text],
                    config={"system_instruction": system_prompt, "max_output_tokens": max_tokens},
                )
                if any(str(getattr(c,'finish_reason','')).endswith('MAX_TOKENS') for c in (getattr(resp,'candidates',None) or [])):
                    raise ValueError('Recap output reached its token limit; partial output was not accepted.')
                return getattr(resp, 'text', '') or ''
            else:
                raise RuntimeError(f"Unknown provider: {provider}")

        def _build_content_blocks(parts, prompt_text):
            blocks = []
            pdf_count = 0
            for sp in parts:
                if sp['type'] == 'pdf':
                    block = {
                        "type": "document",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": sp['data']},
                    }
                    if pdf_count < 4:
                        block["cache_control"] = {"type": "ephemeral"}
                    blocks.append(block)
                    blocks.append({"type": "text", "text": f"[Document: {sp['name']}]" + (f" PDF page 1 corresponds to original page {sp['pageStart']}. Cite original filename and original page numbers." if sp.get('pageStart') else "")})
                    pdf_count += 1
            text_sources = '\n\n---\n\n'.join([
                f"### Source: {sp['name']}\n{sp['content']}"
                for sp in parts if sp['type'] == 'text'
            ])
            if text_sources:
                blocks.append({"type": "text", "text": text_sources})
            blocks.append({"type": "text", "text": prompt_text})
            return blocks

        # Process first batch
        update_job_progress(job_id, "running", f"Synthesizing report (batch 1/{total_batches})...", 50)

        base_prompt = EARNINGS_RECAP_PROMPT if prompt_variant == 'earnings_recap' else CATALYST_SYNTHESIS_PROMPT
        thesis_block = steps_detail.get('thesis_block') or ''
        fmt = dict(
            length_instruction=length_instruction,
            ticker=ticker,
            topic=topic,
            custom_instructions=custom_block,
            source_content="[See attached documents above]",
        )
        if prompt_variant == 'earnings_recap':
            fmt['thesis_block'] = thesis_block
        prompt_text = base_prompt.format(**fmt) + (('\n'+thesis_block) if prompt_variant!='earnings_recap' else '') + IMPACT_INSTRUCTION
        content_blocks = _build_content_blocks(batches[0], prompt_text)

        from recap_checkpoint import Checkpoint
        checkpoint=Checkpoint({'version':2,'sources':evidence_snapshot['sources'],'provider':recap_provider,
            'model':recap_model,'prompt':prompt_text,'batches':len(batches)})
        saved=checkpoint.load(len(batches));resumed_batches=saved['completed'] if saved else 0
        if saved:
            markdown=saved['markdown']
            log.info("Resuming recap after %s completed batches",resumed_batches)
        else:
            markdown = _call_recap_llm(
                recap_provider, recap_model,
                "You are a senior equity research analyst. Follow all instructions precisely.",
                batches[0], prompt_text, content_blocks,
                max_tokens=24576,
            )

            checkpoint.save(1,markdown)

        # Process subsequent batches — merge into existing synthesis
        for i, batch in enumerate(batches[1:], 2):
            if i<=resumed_batches:continue
            update_job_progress(job_id, "running", f"Synthesizing report (batch {i}/{total_batches})...", 50 + int(30 * i / total_batches))
            # For earnings_recap, the existing report has three required
            # <section data-version="..."> blocks. Preserve more of the prior
            # output so the merge model sees the full structure (was truncated
            # to 6000 chars which only covered Quick + part of Summary).
            existing_excerpt = markdown
            structure_reminder = ''
            # Both earnings_recap and catalyst variants now use the 4-tier output
            # (pm/quick/summary/comprehensive). Merge MUST preserve all four
            # sections in the right order so re-merges from additional documents
            # don't collapse the structure.
            if prompt_variant in ('earnings_recap', 'catalyst'):
                structure_reminder = (
                    "\n## STRUCTURE PRESERVATION (NON-NEGOTIABLE)\n"
                    "The existing report is wrapped in FOUR <section data-version=\"...\"> blocks "
                    "in this exact order: pm, quick, summary, comprehensive. Your output MUST also be "
                    "wrapped in those four blocks. Do NOT collapse them into one. Do NOT change "
                    "the order. Do NOT drop any block. Update the contents of each block with the "
                    "new findings; the depth/length conventions stay the same (PM = 6 stance-taking "
                    "bullets ≤25 words each, Quick = scannable bullet list, Summary = 3 paragraphs, "
                    "Comprehensive = full memo with h3 section headers).\n"
                )
            merge_prompt = f"""You previously wrote a synthesis report based on earlier documents. Now incorporate these ADDITIONAL source documents into the existing report.

EXISTING REPORT:
{existing_excerpt}

## ATTRIBUTION RULES — ABSOLUTE, NO EXCEPTIONS
- ZERO references to any broker, bank, sellside firm, or analyst by name. Not "Wolfe Research", not "Goldman Sachs", not "JPMorgan", not ANY firm.
- Replace ALL firm attributions with first-person voice: "I estimate", "my analysis shows".
- Write ENTIRELY in FIRST PERSON as YOUR OWN proprietary work.
- If the existing report accidentally contains firm names, REMOVE them in this pass.
{structure_reminder}
## MERGE INSTRUCTIONS
- Integrate new findings into the existing report structure
- Give EQUAL WEIGHT to new documents — do not let earlier batch dominate
- Add new data points, update conclusions if warranted
- Keep the same format, tone, and length
- {length_instruction}
{custom_block}

Write the complete, updated synthesis report now. ZERO firm names, ALL first person."""
            merge_prompt += IMPACT_INSTRUCTION
            merge_blocks = _build_content_blocks(batch, merge_prompt)
            markdown = _call_recap_llm(
                recap_provider, recap_model,
                "You are a senior equity research analyst. Follow all instructions precisely.",
                batch, merge_prompt, merge_blocks,
                max_tokens=24576,
            )
            checkpoint.save(i,markdown)
            log.info(f"Batch {i}/{total_batches} merged: {len(markdown)} chars")

        log.info(f"Synthesis generated: {len(markdown)} chars")

        collaboration=None;collaboration_checkpoints=[]
        if steps_detail.get('coordinated') is True:
            from recap_coordination import coordinate
            def team_call(prompt,tokens):
                return _call_recap_llm(recap_provider,recap_model,'Follow the bounded research role instructions. Return only the requested JSON.',[],prompt,[{'type':'text','text':prompt}],max_tokens=tokens)
            markdown,collaboration,collaboration_checkpoints=coordinate(markdown,team_call,
                {'sources':evidence_snapshot['sources'],'provider':recap_provider,'model':recap_model,'instructions':custom_instructions},
                progress=lambda role:update_job_progress(job_id,'running','Coordinated review: '+role,76 if role=='challenge' else 78))

        # Generate source provenance
        update_job_progress(job_id, "running", "Analyzing source contributions...", 80)
        source_names = [sp['name'] for sp in source_parts]
        from recap_validation import audit as audit_recap
        try:
            def audit_call(prompt, tokens):
                verify_job_claim(job_id)
                with client.messages.stream(model="claude-haiku-4-5-20251001", max_tokens=tokens,
                    messages=[{"role":"user", "content":prompt}]) as stream:
                    response = stream.get_final_message()
                return ''.join(b.text for b in response.content if getattr(b, 'type', '') == 'text')
            claim_review = audit_recap(source_parts, markdown, thesis_block, audit_call)
        except Exception as exc:
            log.warning(f"Recap evidence review unavailable: {type(exc).__name__}")
            claim_review = {'version':1,'status':'unavailable','claims':[], 'changes':[],
                'limitations':['Evidence review could not complete; draft retained for analyst review.']}
        provenance = 'See the source-passage review. Input delivery alone does not prove source usage.'

        # Parallel catalyst-only trial. Original prompts and markdown stay intact.
        from catalyst_comparison import run_safely as compare_catalyst
        def comparison_call(prompt, tokens):
            verify_job_claim(job_id)
            return _call_recap_llm(recap_provider, recap_model,
                'Follow the catalyst evidence protocol. Return complete JSON only.', [], prompt,
                [{'type':'text','text':prompt}], max_tokens=tokens)
        catalyst_comparison = compare_catalyst(source_parts, steps_detail.get('comparison_baseline', thesis_block), comparison_call,
            instructions=custom_instructions, cache_namespace=recap_provider + ':' + recap_model,
            progress=lambda message:update_job_progress(job_id, 'running', message, 86))

        update_job_progress(job_id, "running", "Uploading results...", 90)

        # Upload result to backend
        result_data = {
            'markdown': markdown,
            'topic': topic,
            'length': length,
            'fileCount': file_count,
            'sourceFiles': source_names,
            'sourceProvenance': provenance,
            'evidenceSnapshot': evidence_snapshot,
            'claimReview': claim_review,
            'catalystComparison': catalyst_comparison,
            'processingRecovery': {'resumedBatches':resumed_batches,'totalBatches':total_batches},
            'coordination': collaboration,
        }

        verify_job_claim(job_id)
        outbox_path = catalyst_delivery.save_result(job_id, result_data, claim_token=_job_claim_tokens.get(job_id))
        checkpoint.finish()
        for stage_checkpoint in collaboration_checkpoints:stage_checkpoint.finish()
        if catalyst_delivery.deliver(outbox_path, CHARLIE_API, _agent_headers()):
            notify(f"*Charlie Agent:* {ticker}/{topic} synthesis complete\n{file_count} docs, {len(markdown):,} chars")
        else:
            log.warning(f"Recap {job_id} is saved locally; delivery will retry on the next heartbeat")
            update_job_progress(job_id, "running", "Recap saved locally; waiting for backend delivery", 95)

    except Exception as e:
        log.error(f"Synthesis job {job_id[:12]}... failed: {e}")
        import traceback
        traceback.print_exc()
        update_job_progress(job_id, "failed", "Failed", None, error=str(e))
        notify(f"*Charlie Agent:* {ticker}/{topic} synthesis FAILED\n{str(e)[:200]}")


def process_ticker_directly(ticker: str, api_key: str, mode: str = "new") -> None:
    """Process a ticker directly without a backend job (--ticker flag)."""
    fake_job = {
        "id": str(uuid.uuid4()),
        "ticker": ticker.upper(),
        "job_type": "note",
        "steps_detail": json.dumps({"mode": mode}),
    }
    log.info(f"Direct processing mode for {ticker.upper()}")
    process_note_job(fake_job, api_key)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# YouTube transcript fetch — runs from the local agent because YouTube blocks
# Render's cloud IP. Reads pending tasks from /api/youtube-tasks/pending,
# fetches transcripts via youtube-transcript-api with the user's residential
# IP, POSTs result back to /api/youtube-tasks/<id>/result.
# ---------------------------------------------------------------------------

def _fetch_youtube_transcript_local(video_id: str):
    """Fetch transcript via youtube-transcript-api. Handles both v0.x
    (classmethod) and v1.x (instance API). Returns (text, segments).
    Raises RuntimeError with a user-friendly message on failure."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api._errors import (
            TranscriptsDisabled, NoTranscriptFound, VideoUnavailable,
        )
    except ImportError:
        raise RuntimeError('youtube-transcript-api not installed locally — run: pip3 install youtube-transcript-api')

    def _normalize(raw):
        out = []
        snippets = getattr(raw, 'snippets', None)
        items = snippets if snippets is not None else raw
        for s in items:
            if isinstance(s, dict):
                out.append({
                    'text': s.get('text', ''),
                    'start': s.get('start'),
                    'duration': s.get('duration'),
                })
            else:
                out.append({
                    'text': getattr(s, 'text', '') or '',
                    'start': getattr(s, 'start', None),
                    'duration': getattr(s, 'duration', None),
                })
        return out

    languages = ['en', 'en-US', 'en-GB']
    raw = None
    try:
        if hasattr(YouTubeTranscriptApi, 'fetch') or callable(getattr(YouTubeTranscriptApi(), 'fetch', None)):
            api = YouTubeTranscriptApi()
            try:
                raw = api.fetch(video_id, languages=languages)
            except NoTranscriptFound:
                tlist = api.list(video_id) if hasattr(api, 'list') else api.list_transcripts(video_id)
                transcript = next(iter(tlist), None)
                if transcript is None:
                    raise
                raw = transcript.fetch()
        else:
            try:
                raw = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
            except NoTranscriptFound:
                tlist = YouTubeTranscriptApi.list_transcripts(video_id)
                transcript = next(iter(tlist), None)
                if transcript is None:
                    raise
                raw = transcript.fetch()
    except TranscriptsDisabled:
        raise RuntimeError('Transcripts are disabled on this video.')
    except NoTranscriptFound:
        raise RuntimeError('No transcript found (no captions, age-gated, or live stream).')
    except VideoUnavailable:
        raise RuntimeError('Video is unavailable (private, deleted, or region-locked).')
    except Exception as e:
        raise RuntimeError(f'Transcript fetch failed: {e}')

    segments = _normalize(raw)
    text = '\n'.join((s.get('text') or '').strip() for s in segments if s.get('text'))
    return text, segments


# ---------------------------------------------------------------------------
# iCloud export tasks — backend can't write to iCloud (it's on Render).
# This loop polls /api/icloud-export-tasks/pending, decodes the b64 blob
# into a .docx, and writes it to SUMMARIES/Word Exports/. POSTs done back.
# ---------------------------------------------------------------------------

def fetch_pending_icloud_export_tasks() -> None:
    try:
        r = requests.get(
            f'{CHARLIE_API}/api/icloud-export-tasks/pending',
            params={'limit': 5},
            headers=_agent_headers(),
            timeout=15,
        )
        if r.status_code != 200:
            log.debug(f'icloud-export-tasks/pending HTTP {r.status_code}')
            return
        tasks = (r.json() or {}).get('tasks') or []
    except Exception as e:
        log.debug(f'icloud-export-tasks/pending fetch failed: {e}')
        return

    for t in tasks:
        task_id = t.get('taskId')
        filename = t.get('filename') or 'export.docx'
        sub = t.get('targetSubfolder') or 'Word Exports'
        if not task_id or not t.get('fileData'):
            continue
        try:
            target_dir = SUMMARIES_DIR / sub
            target_dir.mkdir(exist_ok=True)
            # Disambiguate if a file with the same name already exists.
            base_path = target_dir / filename
            final_path = base_path
            if final_path.exists():
                stem = base_path.stem
                suffix = base_path.suffix
                n = 2
                while True:
                    cand = target_dir / f'{stem} ({n}){suffix}'
                    if not cand.exists():
                        final_path = cand
                        break
                    n += 1
            import base64 as _b64
            with open(final_path, 'wb') as f:
                f.write(_b64.b64decode(t['fileData']))
            log.info(f'[icloud-export] Wrote {final_path.name} ({final_path.stat().st_size} bytes)')
            payload = {'ok': True}
            try:
                notify(f'*Saved to iCloud:* {final_path.name}')
            except Exception:
                pass
        except Exception as e:
            log.warning(f'[icloud-export] write failed for task {task_id[:8]}: {e}')
            payload = {'ok': False, 'error': str(e)}

        try:
            requests.post(
                f'{CHARLIE_API}/api/icloud-export-tasks/{task_id}/done',
                json=payload,
                headers=_agent_headers(),
                timeout=30,
            )
        except Exception as e:
            log.warning(f'[icloud-export] failed to POST done for task {task_id[:8]}: {e}')


def fetch_pending_youtube_tasks() -> None:
    """Poll backend for queued YouTube transcript tasks; fetch each locally
    and POST the result back. Backend's pending endpoint atomically marks
    them 'fetching' so concurrent agents don't double-claim."""
    try:
        r = requests.get(
            f'{CHARLIE_API}/api/youtube-tasks/pending',
            params={'limit': 5},
            headers=_agent_headers(),
            timeout=15,
        )
        if r.status_code != 200:
            log.debug(f'youtube-tasks/pending HTTP {r.status_code}')
            return
        tasks = (r.json() or {}).get('tasks') or []
    except Exception as e:
        log.debug(f'youtube-tasks/pending fetch failed: {e}')
        return

    for t in tasks:
        task_id = t.get('taskId')
        video_id = t.get('videoId')
        if not task_id or not video_id:
            continue
        log.info(f'[youtube] fetching transcript for {video_id} (task {task_id[:8]})')
        try:
            text, segments = _fetch_youtube_transcript_local(video_id)
            payload = {'ok': True, 'transcript': text, 'segments': segments}
            log.info(f'[youtube] {video_id}: got {len(text)} chars / {len(segments)} segments')
        except Exception as e:
            payload = {'ok': False, 'error': str(e)}
            log.warning(f'[youtube] {video_id}: fetch failed — {e}')

        try:
            requests.post(
                f'{CHARLIE_API}/api/youtube-tasks/{task_id}/result',
                json=payload,
                headers=_agent_headers(),
                timeout=60,
            )
        except Exception as e:
            log.warning(f'[youtube] failed to POST result for task {task_id[:8]}: {e}')


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Charlie Local Agent -- polls for note jobs and processes them locally"
    )
    parser.add_argument(
        "--api-key",
        help="Anthropic API key (or set ANTHROPIC_API_KEY env var)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process one job and exit",
    )
    parser.add_argument(
        "--ticker",
        help="Process a specific ticker directly (no backend job needed)",
    )
    parser.add_argument(
        "--mode",
        choices=["new", "update"],
        default="new",
        help="Note generation mode (default: new)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    # Provider credentials resolve centrally for each job, not at agent startup.
    api_key = None

    # Configure logging
    _log_path = os.path.expanduser("~/Library/Logs/charlie-agent.log")
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(), logging.FileHandler(_log_path)],
    )

    # Validate iCloud directory
    if not STOCKS_DIR.exists():
        log.error(f"iCloud STOCKS directory not found: {STOCKS_DIR}")
        sys.exit(1)

    # Scaffold catalyst folders on startup
    ensure_catalyst_folders()

    log.info("Charlie Local Agent starting")
    log.info(f"  Stocks dir: {STOCKS_DIR}")
    log.info(f"  Backend: {CHARLIE_API}")

    # Direct ticker mode
    if args.ticker:
        process_ticker_directly(args.ticker, shared_provider_key('anthropic'), args.mode)
        return

    # Polling mode
    shutdown = threading.Event()

    def handle_signal(signum, frame):
        log.info(f"Received signal {signum}, shutting down...")
        shutdown.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    log.info(f"Polling for jobs every {POLL_INTERVAL}s (Ctrl+C to stop)")

    # Start before startup inventory: iCloud/network reads can take minutes.
    # This replaces the manifest-loop call; it is not another browser collector.
    collection_thread = threading.Thread(target=collection_control_loop, args=(shutdown,),
                                         daemon=True, name='charlie-collection-control')
    collection_thread.start()
    log.info("Collection control sync started (60s after each completed attempt)")

    # One-time import of existing notes + documents from iCloud to Charlie
    try:
        import_existing_notes()
    except Exception as e:
        log.warning(f"Note import failed: {e}")
    try:
        import_existing_documents()
    except Exception as e:
        log.warning(f"Document import failed: {e}")

    # Resolve Telegram credentials from env -> Keychain -> config file. The
    # globals are mutated here so existing call sites that read them keep
    # working without changes.
    global TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
    TELEGRAM_BOT_TOKEN = get_secret("TELEGRAM_BOT_TOKEN") or ""
    TELEGRAM_CHAT_ID = get_secret("TELEGRAM_CHAT_ID") or ""
    if TELEGRAM_BOT_TOKEN:
        log.info("Telegram credentials resolved")
    else:
        log.info("No Telegram credentials — alert channel disabled")

    consecutive_errors = 0
    MAX_CONSECUTIVE_ERRORS = 10
    MANIFEST_INTERVAL = 60  # seconds
    HEARTBEAT_INTERVAL = 30  # seconds
    last_manifest_push = 0.0  # epoch; push immediately on first iteration

    # Heartbeat runs in its OWN daemon thread so it ticks every 30s regardless of
    # what the main loop is doing. Earlier this lived in the main loop, which
    # meant any long-running synthesis call (Anthropic streaming for a 10-page
    # earnings recap can take 1-3 minutes) starved the heartbeat and the
    # frontend showed "Local agent stale" even though the agent was actively
    # working. Daemon thread auto-exits when the main process exits.
    def _heartbeat_loop():
        while not shutdown.is_set():
            try:
                push_heartbeat()
                catalyst_delivery.flush(CHARLIE_API, _agent_headers())
                maintain_job_leases()
            except Exception as e:
                log.debug(f"Heartbeat thread error: {e}")
            # Sleep in small chunks so shutdown is responsive
            for _ in range(HEARTBEAT_INTERVAL):
                if shutdown.is_set():
                    return
                time.sleep(1)
    heartbeat_thread = threading.Thread(target=_heartbeat_loop, daemon=True, name='charlie-heartbeat')
    heartbeat_thread.start()
    log.info(f"Heartbeat thread started (every {HEARTBEAT_INTERVAL}s)")

    # YouTube transcript fetch loop. YouTube blocks Render's cloud IP for
    # caption fetches; the user's Mac has a residential IP that doesn't get
    # rate-limited. Backend enqueues tasks in youtube_transcript_tasks; this
    # thread polls every 15s, fetches via youtube-transcript-api locally,
    # and POSTs the result back. Daemon thread so it auto-exits with main.
    YOUTUBE_POLL_INTERVAL = 15
    def _youtube_fetch_loop():
        while not shutdown.is_set():
            try:
                fetch_pending_youtube_tasks()
            except Exception as e:
                log.debug(f"Youtube fetch loop error: {e}")
            # Piggyback iCloud export tasks on the same cadence — same shape
            # (poll → claim → write → POST done) and writes are tiny / fast.
            try:
                fetch_pending_icloud_export_tasks()
            except Exception as e:
                log.debug(f"iCloud export loop error: {e}")
            for _ in range(YOUTUBE_POLL_INTERVAL):
                if shutdown.is_set():
                    return
                time.sleep(1)
    youtube_thread = threading.Thread(target=_youtube_fetch_loop, daemon=True, name='charlie-youtube')
    youtube_thread.start()
    log.info(f"YouTube + iCloud-export poll thread started (every {YOUTUBE_POLL_INTERVAL}s)")

    while not shutdown.is_set():
        try:
            now = time.time()
            # Auto-unzip + push file manifest periodically (every 60s)
            if now - last_manifest_push >= MANIFEST_INTERVAL:
                try:
                    auto_unzip_stock_folders()
                    auto_unzip_catalyst_folders()
                    try:
                        from collection_original_sync import sync as sync_collected_originals
                        sync_collected_originals()
                    except Exception as exc: log.warning("Original import queue unavailable: %s",type(exc).__name__)
                    from pipeline_lab_icloud_agent import poll as poll_lab_import
                    poll_lab_import(CHARLIE_API, _agent_headers(), STOCKS_DIR, CATALYSTS_DIR)
                    push_file_manifest()
                    process_pending_syncs()
                    check_for_new_files()
                    check_for_new_audio()
                    check_for_catalyst_auto_synth()
                    last_manifest_push = now
                    log.debug("File manifest pushed")
                except Exception as e:
                    log.debug(f"Manifest push error: {e}")
                    last_manifest_push = now  # don't retry immediately on error

            # Check for urgent document upload requests from pipeline (every cycle)
            try:
                check_and_fulfill_doc_requests()
            except Exception as e:
                log.debug(f"Doc request check error: {e}")

            from subscription_agent import poll as poll_subscription_meeting
            poll_subscription_meeting(CHARLIE_API, _agent_headers())

            jobs = poll_for_jobs()
            consecutive_errors = 0  # reset on successful poll

            if jobs:
                # Bounded parallelism for synthesis jobs only. Earnings recaps
                # are I/O-bound (Anthropic streaming) so threads work fine.
                # Capped at MAX_CONCURRENT_SYNTHESIS to stay under Tony's
                # Anthropic Tier 4 output-token rate limit (400K TPM). At
                # ~100K output tokens per recap spread across ~3 min, 5
                # concurrent peaks at ~170K TPM — comfortable headroom.
                # Other job types (note, scan_catalysts, earnings_fetch) still
                # run synchronously on the main thread one-at-a-time — they're
                # rarer and changing them isn't on this scope.
                synth_dispatched = 0
                for job in jobs:
                    job_type = job.get("job_type", "note")
                    job_provider_key = None
                    if job_type in ('note', 'synthesis'):
                        try:
                            job_provider_key = shared_provider_key('anthropic')
                        except Exception:
                            log.warning('Shared Claude credentials unavailable; leaving job queued')
                            continue
                    job_id = job["id"]
                    ticker = job.get("ticker", "???")

                    if job_type == "synthesis":
                        # Skip if this exact job is already in-flight (defensive
                        # against duplicate poll responses)
                        if job_id in _synthesis_in_flight:
                            continue
                        # Skip if we've already hit the concurrency cap this tick
                        if len(_synthesis_in_flight) >= MAX_CONCURRENT_SYNTHESIS:
                            log.info(f"Synthesis concurrency cap ({MAX_CONCURRENT_SYNTHESIS}) reached; deferring {ticker} to next tick")
                            break
                        # Claim and dispatch in a daemon thread so the main
                        # loop is never blocked on a synthesis call.
                        if not claim_job(job_id):
                            log.warning(f"Could not claim job {job_id[:12]}..., skipping")
                            continue
                        _synthesis_in_flight.add(job_id)
                        log.info(f"Dispatching synthesis job: {job_id[:12]}... for {ticker} (in-flight={len(_synthesis_in_flight)})")
                        def _synth_wrapper(j, jid, job_key):
                            try:
                                process_synthesis_job(j, job_key)
                            except Exception as e:
                                log.error(f"Synthesis thread crashed for {jid[:12]}: {e}")
                            finally:
                                _synthesis_in_flight.discard(jid)
                                _job_claim_tokens.pop(jid,None)
                                _active_job_claims.discard(jid)
                        threading.Thread(
                            target=_synth_wrapper,
                            args=(job, job_id, job_provider_key),
                            daemon=True,
                            name=f'synthesis-{job_id[:8]}',
                        ).start()
                        synth_dispatched += 1
                        continue

                    # Non-synthesis job types: serial as before, but only the
                    # FIRST one this tick (matches old behavior). Lets the
                    # main loop continue ticking for parallel synthesis.
                    log.info(f"Found job: {job_id[:12]}... for {ticker}")
                    if not claim_job(job_id):
                        log.warning(f"Could not claim job {job_id[:12]}..., skipping")
                        continue
                    if job_type == "scan_catalysts":
                        process_scan_catalysts_job(job)
                    elif job_type == "earnings_fetch":
                        process_earnings_fetch_job(job)
                    else:
                        process_note_job(job, job_provider_key)
                    _job_claim_tokens.pop(job_id,None)
                    _active_job_claims.discard(job_id)
                    break  # only one non-synthesis job per tick

                if synth_dispatched > 0:
                    log.info(f"Dispatched {synth_dispatched} synthesis job(s) this tick (total in-flight={len(_synthesis_in_flight)})")

                if args.once and synth_dispatched > 0:
                    break
            else:
                log.debug("No pending jobs")

        except KeyboardInterrupt:
            break
        except Exception as e:
            consecutive_errors += 1
            log.error(f"Unexpected error: {e}")
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                log.error(f"Too many consecutive errors ({MAX_CONSECUTIVE_ERRORS}), exiting")
                sys.exit(1)

        # Between ticks -- no job is in flight here -- pick up a new version of
        # this file by exiting; launchd's KeepAlive restarts us immediately.
        if _source_changed() and not _synthesis_in_flight and not _audio_in_flight:
            log.info("Agent source changed on disk; restarting to pick it up")
            return

        shutdown.wait(timeout=POLL_INTERVAL)

    # Leave interrupted managed synthesis eligible for bounded lease recovery.
    # Completed batch checkpoints and durable receipts remain on disk.
    if _synthesis_in_flight:
        log.info(f"Leaving {len(_synthesis_in_flight)} synthesis job(s) eligible for lease recovery")
        for jid in list(_synthesis_in_flight):
            try:
                requests.post(
                    f"{CHARLIE_API}/api/agent/update-job",
                    json={
                        'jobId': jid,
                        'claimToken': _job_claim_tokens.get(jid),
                        'status': 'running',
                        'currentStep': 'Agent stopping; automatic recovery after lease expiry',
                    },
                    headers=_agent_headers(),
                    timeout=5,
                )
            except Exception as e:
                log.debug(f"Could not mark {jid[:8]} failed on shutdown: {e}")

    log.info("Agent stopped.")


if __name__ == "__main__":
    main()
