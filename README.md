<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img alt="assay" src="assets/logo-dark.svg" width="320">
  </picture>
</p>

<p align="center">
  <strong>Anti-slop job diligence &amp; interview compounding CLI.</strong><br/>
  Filter out disguised roles, ghost reqs, and comp/visa traps <em>before</em> you apply — strictly local-first, BYO API key.
</p>

<p align="center">
  <a href="https://github.com/ruizhengu/assay/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB.svg?style=flat-square" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/local--first-BYO%20API%20key-10B981.svg?style=flat-square" alt="Local-first BYO API key">
</p>

Job boards are flooded with AI auto-apply spam. **`assay`** does the opposite: it treats job hunting like due diligence. Point it at a job URL and get a blunt **GO / MAYBE / SKIP** card, hidden alternative roles on the same board, an honest CV gap matrix, and voice-locked talking points grounded in your real shipped work.

---

## Why `assay` (not another ChatGPT prompt wrapper)

- **Structured ATS APIs + 3-layer fallback**: Queries official public JSON boards for **Ashby**, **Greenhouse**, and **Lever** (pulling structured comp tiers, real `publishedAt` dates, and **hidden sibling roles** on the same board in one call), falls back seamlessly to universal `schema.org/JobPosting` JSON-LD + HTML for any other career page, and accepts `pbpaste | assay check -` for login-walled portals.
- **Deterministic BS checks before the LLM**: Catches missing comp, wide pay-band spreads (`>=1.45x`), 45d/90d ghost-job staleness, `"Remote"` listings hiding 4-day onsite clauses (with verbatim quotes), and visa/clearance traps — even offline with `--no-llm`.
- **Zero-friction CV import**: Native, **deterministic offline conversion** for **RenderCV YAML** and **JSON Resume** (no LLM needed, zero hallucinated metrics), plus PDF/Markdown/TXT extraction via `assay init --from`.
- **Anti-slop enforcement**: Every talking point is audited by a deterministic linter for banned AI clichés, em-dash spam, and hallucinated project citations — with an automatic repair pass if any rule fails.
- **Strictly local-first**: Your CV, salary constraints, and saved checks never leave your machine (except direct calls to your chosen BYO LLM API).

---

## Quickstart (30 seconds)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
# Install locally from source (or via uv tool install)
uv tool install git+https://github.com/ruizhengu/assay.git

# Or run from a cloned repo
uv sync
```

### 1. Try it immediately — zero config

```bash
# Deterministic scan (no API key required)
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --no-llm

# Fast triage (default): verdict, role reality, top red flags, and compact CV fit
assay check "https://jobs.ashbyhq.com/<company>/<job-id>"

# Full prep for GO roles: adds grounded anti-slop talking points, recruiter questions & sibling roles
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --deep
```

### 2. Unlock CV alignment & grounded anti-slop talking points

```bash
# Convert RenderCV YAML or JSON Resume offline (instant, zero hallucination)
assay init --from path/to/your_cv.yaml

# Or extract from PDF / Markdown / TXT
assay init --from path/to/resume.pdf

# Or skip `init` completely and pass a RenderCV file directly
assay check "https://jobs.ashbyhq.com/<company>/<job-id>" --cv path/to/your_cv.yaml
```

### 3. Login-walled portals (LinkedIn, Workday, recruiter DMs)

```bash
pbpaste | assay check -
```

### 4. Post-interview debrief & compounding loop (`v0.2`)

Works with **timestamped `.vtt`/`.srt`/Granola/Zoom transcripts**, **plain pasted transcripts**, or **Wispr Flow voice recaps / meeting summaries / rejection emails** (auto-detected):

```bash
# Debrief a recorded call (.vtt / .srt / .txt)
assay debrief call.vtt --company Archways --round coding --me "Ruizhen"

# Or dictate a 60-second recap via Wispr Flow and pipe straight in
pbpaste | assay debrief - --company Archways --round hiring_manager

# Generate a 60-second pre-call cheat sheet before your next round
assay brief Archways --round system_design

# Inspect your recurring blind spots & CV story hit-rates across all interviews
assay patterns

# Close the calibration loop when you hear back
assay outcome Archways passed --note "Moving to final panel"
```

### 5. Inspect history & config

```bash
assay history          # table of saved checks in .assay/checks/ or ~/.assay/checks/
assay doctor           # verify detected cv.yaml, storage dir, and active LLM provider
assay check <url> --md # pipe clean Markdown straight to Obsidian / Notion / pbcopy
```

### 6. Use as an AI Agent Skill (`SKILL.md`)

A portable [`skills/assay/SKILL.md`](skills/assay/SKILL.md) (conforming to the [Agent Skills](https://agentskills.io) format for Claude Code, Cursor, Codex, Antigravity, and [Agensi.io](https://www.agensi.io)) is included. It works standalone with zero setup on your agent's own LLM and automatically upgrades to the local `assay` CLI (`--no-llm --json` or full SQLite mode) when installed.

---

## Example Output (`assay check <url> --deep`)

*(Default `assay check <url>` shows the compact fast-triage card: Verdict, Role Reality, Red Flags, and CV Fit Matrix; add `--deep` for Grounded Talking Points, Recruiter Questions, and Hidden Sibling Roles.)*

```text
╭──────────────────────────────────────────────────────────────────────────────╮
│  MAYBE   Acme AI — Senior AI Product Engineer (Remote)                       │
│  Comp: £90,000 – £145,000/yr   |   London · Remote   |   ashby (52d old)     │
│                                                                              │
│  Solid eval/agent scope matching your LangGraph work, but the "Remote" tag   │
│  hides a 3-day London hybrid clause and a wide 1.61x leveling spread.        │
╰──────────────────────────────────────────────────────────────────────────────╯
╭───────────────────────────── Red Flags & Traps ──────────────────────────────╮
│  WARN Comp Wide Spread — Wide pay band (1.61x spread) — confirm leveling.    │
│  RED  Remote Contradiction — Labelled Remote, but JD requires hybrid office. │
│       "Engineers collaborate in our London office 3 days per week."          │
╰──────────────────────────────────────────────────────────────────────────────╯
╭──────────────────── Grounded Talking Points (Anti-Slop: PASS) ───────────────╮
│  Eval cost & benchmarking [synthesized-ai-engineer]                          │
│    Cut cross-provider LLM eval runs from $28 to $8 (~70%) and shipped a      │
│    pre-execution validation UI surfacing rule & DB failures before commit.   │
╰──────────────────────────────────────────────────────────────────────────────╯
╭──────────────────── Hidden Sibling Roles on This Board ──────────────────────╮
│  • Staff AI Engineer, Agents (£120K–£150K · higher comp · fresh 4d old)      │
╰──────────────────────────────────────────────────────────────────────────────╯
```

---

## Supported BYO LLM Providers

`assay` auto-detects whichever key is set in your shell, `./.env`, or `~/.assay/.env` (copy [`.env.example`](.env.example) to `.env` to get started; shell env always wins). Override anytime with `--provider` / `--model` / `ASSAY_PROVIDER` / `ASSAY_MODEL`:

| Provider | Environment Variable | Default Model |
| :--- | :--- | :--- |
| Custom (OpenAI-compat) | `LLM_API_KEY` + `LLM_BASE_URL` (+ optional `LLM_MODEL`) | `LLM_MODEL` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` |
| OpenAI | `OPENAI_API_KEY` | `gpt-4.1-mini` |
| Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini-2.5-flash` |
| Z.AI | `ZAI_API_KEY` (+ optional `ZAI_BASE_URL`) | `glm-4.7` |
| OpenRouter | `OPENROUTER_API_KEY` | `anthropic/claude-sonnet-4.5` |
| Ollama (local) | `OLLAMA_HOST` or `--provider ollama` | `llama3.1:8b` |

No API key? Pass `--no-llm` for instant deterministic comp, staleness, trap, and sibling-role checks.

---

## Roadmap

- **v0.1 (`check` + `init` + `history`)** — *Shipped*: Pre-apply BS check, Ashby/Greenhouse/Lever + universal HTML/JSON-LD + stdin, deterministic RenderCV/JSON Resume import, fast triage + `--deep` prep, anti-slop talking points.
- **v0.2 (`debrief` + `brief` + `patterns` + `outcome`)** — *Shipped*: 3-tier transcript / Wispr Flow recap ingestion, citation-verified Hiring Committee Scorecards, SQLite + FTS5 compounding memory, CV story hit-rates, and 60-second pre-call briefs.
- **v0.3 (`status` + `assay ui`)** — *Next*: Stage-weighted pipeline odds with silence decay + thin local FastAPI drag-and-drop web UI over the exact same SQLite engine.
- **v0.4 (Open-Core Hosted Web App)** — Optional hosted Docker + Stripe one-time 90-Day Pass for non-CLI users.

---

## License

MIT
