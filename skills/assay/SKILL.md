---
name: assay
description: >
  Anti-slop job due diligence and post-interview debrief skill (works standalone with zero install,
  or backed by the local assay CLI for deterministic checks and SQLite compounding memory).
  Use when a user shares a job URL (Ashby, Greenhouse, Lever, or career page) or pasted job description
  to check for red flags, posting age, compensation traps, remote contradictions, or CV alignment;
  when converting a RenderCV, JSON Resume, or PDF resume into cv.yaml; when debriefing an interview
  transcript (.vtt/.srt/.txt) or Wispr Flow voice recap; when generating a 60-second pre-call brief;
  or when reviewing recurring interview patterns and logging round outcomes.
license: MIT
compatibility: >
  Works standalone in any coding agent with zero install or extra API keys. Optionally uses the local
  assay CLI (Python 3.11+) when installed for deterministic ATS fetching, quote/timestamp verification,
  and SQLite interview compounding.
metadata:
  author: ruizhengu
  version: "0.2.0"
  repository: https://github.com/ruizhengu/assay
---

# assay: Grounded Job Diligence & Interview Compounding

Treat job hunting like due diligence: blunt `GO` / `MAYBE` / `SKIP` verdicts backed by verbatim
quotes, real posting age, compensation math, and anti-sycophancy interview debriefs.

## 1. Execution Mode (Progressive / Hybrid)

This skill works in two modes. Pick whichever fits the user's environment without blocking them:

1. **CLI-Backed Mode (preferred when `assay` is installed)**:
   Check local status if shell access is available:
   ```bash
   assay doctor
   ```
   - **No separate LLM key configured (recommended for coding agents)**: Run deterministic commands
     (`assay check ... --no-llm --json` and `assay brief ... --no-llm --json`) and apply **your own
     (host agent) reasoning** over `assay`'s grounded JSON. No second API key is needed.
   - **BYO LLM key configured**: You can run full `assay check`, `assay debrief`, and `assay brief`
     with `--json` or `--md`.
2. **Standalone Mode (when `assay` is not installed or user prefers zero setup)**:
   Do **not** block the user or force an installation. Run the exact `assay` audit rules below
   using your own reasoning, web fetch or pasted text, and optional local Markdown notes under
   `.assay/`.
   Mention installing the local CLI once at the end *only* when the user would benefit from
   deterministic ATS sibling-role discovery, offline RenderCV conversion, strict quote/timestamp
   verification, or SQLite compounding across multiple interviews (and always ask before installing):
   ```bash
   uv tool install git+https://github.com/ruizhengu/assay.git
   ```
   (Fallback if `uv` is unavailable: `pip install git+https://github.com/ruizhengu/assay.git`.)

**Privacy rule**: Never read, print, or echo `.env`, `~/.assay/.env`, or API keys. Keep CVs,
salary constraints, and interview transcripts local to the user's machine.

## 2. Workflows

For CLI-backed `check`, `debrief`, and `brief`, prefer `--json` when inspecting structured fields
or `--md` when the user wants copy-pasteable Markdown (spinners and warnings go to stderr). All
three accept `--cv <path>`, `--provider <name>`, `--model <id>`, and `--no-save`.
(`doctor`, `history`, `patterns`, and `outcome` do not accept `--json` or `--md`.)

### A. Pre-Apply Job Diligence (`check`)

**CLI-backed:**
```bash
# Grounded deterministic ATS/red-flag JSON (zero second API key; host agent writes verdict)
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --no-llm --json

# Full CLI triage or deep prep (when BYO LLM is configured; --deep adds talking points & siblings)
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --json
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --deep --json

# Login-walled portals (LinkedIn, Workday, recruiter DMs) or local JD files
assay check path/to/jd.txt --json
assay check - --json < path/to/jd.txt
```
Additional `check` flag: `--out <path>` (`-o`).

**Standalone (no CLI):**
- When given an ATS URL, inspect its public JSON API if reachable (Ashby:
  `https://api.ashbyhq.com/posting-api/job-board/<org>?includeCompensation=true`, Greenhouse:
  `https://boards-api.greenhouse.io/v1/boards/<board>/jobs/<id>`, Lever:
  `https://api.lever.co/v0/postings/<company>/<id>?mode=json` or `api.eu.lever.co`); otherwise read
  the job page or ask the user to paste the JD if blocked.
- Audit hard facts before giving an opinion:
  - **Comp**: flag missing salary (`WARN`), wide spread `>= 1.45x` (`WARN`), or band max below the
    user's `min_base` (`RED`, comparing only within the same currency and yearly interval).
  - **Staleness**: flag posting age `>= 45` days (`WARN`) and `>= 90` days or expired
    `validThrough` (`RED`).
  - **Traps**: flag `"Remote"` listings hiding onsite/hybrid clauses, geo/timezone locks,
    no-sponsorship clauses, or clearance/citizenship requirements, always with a **verbatim quote**.
- Output a blunt `GO` / `MAYBE` / `SKIP` verdict, **Role Reality** (actual day-to-day scope),
  **Red Flags** with verbatim quotes, and (when a CV is provided) a compact **CV Fit Matrix**
  (`strong` / `partial` / `gap`). Add grounded talking points and recruiter questions only for
  `GO` roles or when asked.

### B. CV Profile Setup (`init` / `--cv`)

**CLI-backed** (or pass `--cv <path>` directly to `check`, `debrief`, or `brief`):
```bash
# Deterministic offline conversion for RenderCV YAML or JSON Resume (zero LLM)
assay init --from path/to/rendercv.yaml

# LLM-assisted extraction from PDF, Markdown, or TXT (verify extracted metrics after)
assay init --from path/to/resume.pdf

# Blank starter template (add --global for ~/.assay/cv.yaml, --force to overwrite)
assay init
```
After creating `cv.yaml`, suggest reviewing `constraints` (`min_base`, `remote_preference`,
`requires_visa_sponsorship`, `dealbreakers`) and `voice.banned_phrases`.

**Standalone (no CLI):** Read the user's local CV file directly (YAML, JSON, Markdown, TXT, or
PDF) and ask for any missing constraints (`min_base`, `currency`, `remote_preference`,
`requires_visa_sponsorship`, `dealbreakers`). Never invent metrics.

### C. Post-Interview Debrief (`debrief`)

Classify input into 3 fidelity tiers and keep claims strictly within what the input supports:
1. `timestamped_transcript`: `.vtt`, `.srt`, Granola, Zoom, or Meet exports (cite verbatim quotes
   and exact timestamps).
2. `plain_transcript`: speaker-labeled dialogue without timestamps (cite verbatim quotes; **never
   fabricate timestamps**).
3. `recap_or_summary`: Wispr Flow voice recaps, pasted notes, or rejection emails (state an
   explicit `confidence_caveat`; never invent quotes or timestamps).

**CLI-backed** (requires a configured BYO LLM; auto-links the latest saved `check` for that company
in local SQLite memory):
```bash
assay debrief path/to/call.vtt --company "Acme" --round auto --me "Candidate Name" --json
assay debrief - --company "Acme" --round hiring_manager --json < path/to/recap.txt
```
Valid `--round` values: `auto`, `recruiter`, `coding`, `system_design`, `hiring_manager`,
`behavioral`, `general`. Additional `debrief` flags: `--role "<title>"`, `--deep`.

**Standalone (no CLI or no separate BYO key):** Produce an honest hiring-committee scorecard
(`STRONG_HIRE` / `HIRE` / `LEAN_HIRE` / `LEAN_NO_HIRE` / `NO_HIRE`), calibrated level, pass-odds
range, round-specific rubric scores, interviewer intel (team pain, stack, next-round clues, hidden
priorities), CV story performance, and recurring failure patterns with concrete fix cues.

### D. 60-Second Pre-Call Brief (`brief`) & Compounding Memory

**CLI-backed:**
```bash
# Instant offline brief from local SQLite memory (zero second API key)
assay brief "Acme" --no-llm --json

# LLM-synthesized 60-second brief (optional --interviewer "<name>")
assay brief "Acme" --round system_design --json

# Recurring interview blind spots and CV story hit-rates (--all includes resolved/improving)
assay patterns

# Log the real outcome to calibrate future debriefs
assay outcome "Acme" passed --round coding --note "Moving to final panel"

# List previously saved job diligence checks
assay history --limit 20
```
Valid `outcome` statuses: `passed`, `rejected`, `ghosted`, `pending`.
For `outcome --round`, pass one of the 6 concrete round types (`recruiter`, `coding`,
`system_design`, `hiring_manager`, `behavioral`, `general`) or omit `--round` (do not pass `auto`).
Use `--debrief-id <id>` to target a specific debrief record.

**Standalone (no CLI):** Synthesize a 1-page cheat sheet (top 3 personal traps, company/JD
context, prior-round clues, best CV stories to deploy, sharp questions) from prior checks or
debriefs in the conversation or local `.assay/` notes.

## 3. Grounding & Anti-Slop Contract

1. **Stay blunt and concrete.** Lead with the verdict, red flags, and verbatim quotes
   (`evidence_quote`, `timestamp`). Skip flattery, filler, em-dash chains, and banned AI clichés
   (`passionate about`, `thrilled to`, `leverage`, `synergy`, `results-driven`, `spearheaded`,
   `delve`, `cutting-edge`, `game-changer`).
2. **Never fabricate evidence.** Only cite `cited_evidence_ids` / `evidence_id`, metrics, quotes,
   timestamps, or salary numbers present in the source input or `assay` output.
3. **Report caveats and audit failures honestly.** If `slop_audit.passed` is `false`,
   `verification.passed` is `false`, or `confidence_caveat` is present, surface it directly.
4. **Never auto-apply or generate application spam.** Do not use this skill to mass-apply, fill
   external application forms, or write generic AI cover letters.

## 4. Handling Common Errors

- **Exit code 2 (`NoProviderConfiguredError`)**: Use `--no-llm --json` for `check` / `brief` (so
  the host agent reasons over grounded JSON with no second API key), or use Standalone Mode for
  `debrief` until a BYO key is configured in `./.env` or `~/.assay/.env`.
- **Fetch blocked (HTTP 403 / login wall)**: Ask the user to copy the job description text and
  paste it or pipe it into `assay check - --json`.
- **Empty `brief` or `patterns`**: Tell the user that local memory starts empty and compounds as
  they run `assay check` and `assay debrief`.
