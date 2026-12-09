# Automatic SUMMARIES intake without paid model APIs

New files in the Mac's iCloud SUMMARIES root are processed by the existing Charlie
Mac agent. The new path is local extraction/transcription, an atomic transcript-save
and subscription-queue transaction, and the existing Codex subscription worker.
It does not call legacy audio/text generation, Improved summaries, or paid Summary
Lab generation. Existing outputs and previously started jobs are not rewritten.

Audio uses locally installed MLX Whisper large-v3 weights. Audio decoding requires
ffmpeg. One-time setup: `python3 scripts/setup_local_audio.py`. This installs an
isolated runtime and public model weights under Library/Application Support/Charlie/
local-audio. Transcription uses the local model path with Hub offline mode and no
provider credentials. txt/md/doc/docx and text PDFs are extracted locally. Scanned
or partially unreadable PDFs stop for review rather than losing pages or calling a
paid OCR service. No speaker identity is inferred by the speech recognizer.

The Mac must be awake/online, iCloud files fully downloaded, the agent running, and
Codex signed into ChatGPT. Transcription itself is local; saving outputs and
subscription generation need connectivity. Subscription usage consumes plan allowance.
A failed quality check may withhold an Investor Note; saved Q&A and other completed
views remain available. Failed or ambiguous model calls are not blindly retried.

Private intake state lives in ~/.codex/private/charlie-folder-intake. A persistent
first-run inventory protects pre-existing originals; new arrivals while the agent is
offline are discovered on its next run. Files must have stable size/mtime across
scans before extraction. Previously processed filenames are held for review. Byte
hashes deduplicate new local originals across renames and restarts. Audio and text
originals remain in place; private snapshots and extraction results are retained.

A lost HTTP response after subscription intake is reconciled with the same source
hash and payload. The server transaction cannot enqueue a second model job or mutate
a different saved transcript. Only this storage/queue transaction is transport-
retryable, never an ambiguous paid or subscription model call. Starts, completion
and failures appear in Charlie alerts; job-level generation progress appears in the
saved subscription draft. No legacy outputs are retired.

The generated package includes Investor Meeting Note, all three complete Q&A views,
and a separate Meeting Assessment. Investor review is still required; transcription
and model checks are not guarantees of factual truth. Uncertain recordings, names,
figures and speaker attribution still need review before sharing.

## English speech and transcription quality (T461)

Automatic audio intake now explicitly transcribes English instead of guessing the
language from opening room noise. Other-language meetings require a deliberately
selected extraction language; do not use the English folder route for them. The
local extractor accepts an optional language argument for explicit recovery.

Before generation, both fresh and cached audio extractions must pass the language,
local repeated-token/phrase, excessive repeated-sentence and sustained low-confidence
checks. A blocked extraction is retained privately, along with the original audio,
and appears as needs-attention; it is never silently cleaned, truncated or sent to
paid fallback. These checks detect known failure patterns, not every transcription
error. Industry-term review remains a separate later step. Failed CVX versions are
preserved; corrected transcripts must use a new saved version.
