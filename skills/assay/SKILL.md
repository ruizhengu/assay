---
name: assay
description: >
  Run grounded, local-first job due diligence and post-interview debriefs through the assay CLI.
  Use when a user shares a job URL (Ashby, Greenhouse, Lever, or career page) or pasted job description
  to check for red flags, real posting age, compensation traps, remote contradictions, or CV alignment;
  when converting a RenderCV, JSON Resume, or PDF resume into cv.yaml; when debriefing an interview
  transcript (.vtt/.srt/.txt) or Wispr Flow voice recap; when generating a 60-second pre-call brief;
  or when reviewing recurring interview patterns and logging round outcomes.
license: MIT
compatibility: >
  Requires Python 3.11+ and uv (or pip) to run the local assay CLI. Works offline with --no-llm for
  deterministic job scans and memory briefs, or with a user-configured BYO LLM API key.
metadata:
  author: ruizhengu
  version: "0.2.0"
  repository: https://github.com/ruizhengu/assay
---

# assay — Grounded Job Diligence & Interview Compounding

Use the local `assay` CLI as the source of truth for job due diligence and interview debriefs.
Do **not** eyeball a job posting or transcript and invent verdicts, salary bands, timestamps, or
CV citations yourself. Always execute `assay` so its deterministic ATS fetchers, red-flag checks,
anti-slop linter, quote/timestamp verifier, and local SQLite memory do the grounding.

## 1. Prerequisite Check

Before running any workflow, verify that `assay` is installed and inspect local status:

```bash
assay doctor
```

- **If `assay` is not installed**: Ask the user for confirmation before installing, then run:
  ```bash
  uv tool install git+https://github.com/ruizhengu/assay.git
  ```
  (Fallback if `uv` is unavailable: `pip install git+https://github.com/ruizhengu/assay.git`.)
- **If `assay doctor` reports no LLM configured**:
  - For `check` and `brief`, offer `--no-llm` immediately for deterministic offline results.
  - For LLM-backed runs (`check`, `debrief`, `brief`, or PDF/Markdown/TXT `init --from`), tell the
    user to configure a key in their shell, `./.env`, or `~/.assay/.env` (`ANTHROPIC_API_KEY`,
    `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ZAI_API_KEY`, `OPENROUTER_API_KEY`,
    `LLM_API_KEY` + `LLM_BASE_URL`, or local `OLLAMA_HOST`).
- **Privacy rule**: Never read, print, or echo `.env`, `~/.assay/.env`, or API keys. Keep CVs,
  salary constraints, and transcripts local to the user's machine.

## 2. Workflows

For `check`, `debrief`, and `brief`, prefer `--json` when inspecting structured fields or `--md`
when the user wants copy-pasteable Markdown (spinners and warnings go to stderr, so stdout stays
clean). All three also accept `--cv <path>`, `--provider <name>`, `--model <id>`, and `--no-save`.
(`doctor`, `history`, `patterns`, and `outcome` do not accept `--json` or `--md`.)

### A. Set Up or Reuse a CV Profile (`init`)

Run `init` once, or pass `--cv <path>` directly to `check`, `debrief`, or `brief`:

```bash
# Deterministic offline conversion (RenderCV YAML or JSON Resume — zero LLM, zero hallucination)
assay init --from path/to/rendercv.yaml

# LLM-assisted extraction from PDF, Markdown, or TXT (remind user to verify extracted metrics)
assay init --from path/to/resume.pdf

# Blank starter template (add --global for ~/.assay/cv.yaml, --force to overwrite)
assay init
```

After creating `cv.yaml`, suggest reviewing `constraints` (`min_base`, `remote_preference`,
`requires_visa_sponsorship`, `dealbreakers`) and `voice.banned_phrases`.

### B. Pre-Apply Job Diligence (`check`)

```bash
# Fast triage (default): GO/MAYBE/SKIP verdict, role reality, red flags, compact CV fit matrix
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --json

# Full prep for GO roles: adds grounded anti-slop talking points, recruiter questions & sibling roles
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --deep --json

# Offline deterministic BS scan (comp, staleness, remote/visa traps — no API key needed)
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --no-llm --json

# Login-walled portals (LinkedIn, Workday, recruiter DMs) or local JD text files
assay check path/to/jd.txt --json
assay check - --json < path/to/jd.txt
```

Additional `check` flag: `--out <path>` (`-o`) to write Markdown (or JSON with `--json`) to a file.

### C. Post-Interview Debrief (`debrief`)

`debrief` auto-detects 3 input fidelity tiers:
1. `timestamped_transcript` — `.vtt`, `.srt`, Granola, Zoom, or Meet exports (strict quote + timestamp verification).
2. `plain_transcript` — speaker-labeled dialogue without timestamps (verbatim quote verification; no timestamps invented).
3. `recap_or_summary` — Wispr Flow voice recaps, pasted notes, or rejection emails (adds an honest `confidence_caveat`).

```bash
# Recorded transcript file
assay debrief path/to/call.vtt --company "Acme" --round auto --me "Candidate Name" --json

# Pasted Wispr Flow recap or summary via stdin
assay debrief - --company "Acme" --round hiring_manager --json < path/to/recap.txt
```

Valid `--round` values: `auto`, `recruiter`, `coding`, `system_design`, `hiring_manager`,
`behavioral`, `general`.
Additional `debrief` flags: `--role "<title>"`, `--deep` (higher reasoning effort).
`debrief` requires a configured BYO LLM and automatically links the latest saved `check` for that
company in local SQLite memory.

### D. 60-Second Pre-Call Brief (`brief`)

Synthesizes recurring blind spots, prior JD diligence, earlier-round interviewer clues, and
high-hit-rate CV stories before an upcoming call:

```bash
# LLM-synthesized 60-second cheat sheet
assay brief "Acme" --round system_design --json

# Instant offline brief directly from local SQLite memory
assay brief "Acme" --no-llm --json
```

Additional `brief` flag: `--interviewer "<name>"`.

### E. Compounding Memory, Outcomes & History

```bash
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

## 3. Grounding & Anti-Slop Contract

When presenting `assay` output to the user:

1. **Stay blunt and concrete.** Lead with the verdict, deterministic red flags, and verbatim
   quotes (`evidence_quote`, `timestamp`). Skip flattery, filler, and generic interview pep talks.
2. **Never fabricate evidence.** Only cite `cited_evidence_ids` / `evidence_id`, metrics, quotes,
   timestamps, or salary numbers returned by `assay`.
3. **Report caveats and audit failures honestly.** If `slop_audit.passed` is `false`,
   `verification.passed` is `false`, or `confidence_caveat` is present, surface it directly.
4. **Never auto-apply or generate application spam.** Do not use this skill to mass-apply, fill
   external application forms, or write generic AI cover letters.

## 4. Handling Common Errors

- **Exit code 2 (`NoProviderConfiguredError`)**: Suggest `--no-llm` for `check` / `brief`, or
  guide the user to configure a BYO LLM key and re-run `assay doctor`.
- **Fetch blocked (HTTP 403 / login wall)**: Ask the user to copy the job description text and
  pass it via a local file or stdin (`assay check - --json`).
- **Empty `brief` or `patterns`**: Tell the user that local memory starts empty and compounds as
  they run `assay check` and `assay debrief`.
