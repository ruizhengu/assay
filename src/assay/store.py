"""Local persistence for checked diligence reports (.json + .md) and history listing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from assay.models import DebriefReport, DiligenceReport, PreCallBrief
from assay.render import render_brief_markdown, render_debrief_markdown, render_markdown

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug(text: str, max_len: int = 36) -> str:
    val = _SLUG_RE.sub("-", text.lower()).strip("-")
    return (val[:max_len].rstrip("-")) or "unknown"


@dataclass(frozen=True)
class SavedCheck:
    json_path: Path
    md_path: Path


def save_report(report: DiligenceReport, checks_dir: Path) -> SavedCheck:
    """Persist a DiligenceReport as both structured JSON and Markdown under checks_dir."""
    checks_dir.mkdir(parents=True, exist_ok=True)
    date_part = report.checked_at.strftime("%Y-%m-%d")
    base_name = f"{date_part}_{_slug(report.job.company, 28)}_{_slug(report.job.title, 36)}"

    json_path = checks_dir / f"{base_name}.json"
    md_path = checks_dir / f"{base_name}.md"

    # Avoid clobbering same-day re-checks of the same role by suffixing -2, -3...
    counter = 2
    while json_path.exists() or md_path.exists():
        json_path = checks_dir / f"{base_name}-{counter}.json"
        md_path = checks_dir / f"{base_name}-{counter}.md"
        counter += 1

    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return SavedCheck(json_path=json_path, md_path=md_path)


def _write_unique_markdown(directory: Path, base_name: str, content: str) -> Path:
    """Atomically create a unique Markdown file using exclusive open ('x') to prevent races."""
    directory.mkdir(parents=True, exist_ok=True)
    counter = 1
    while True:
        name = f"{base_name}.md" if counter == 1 else f"{base_name}-{counter}.md"
        md_path = directory / name
        try:
            with md_path.open("x", encoding="utf-8") as fh:
                fh.write(content)
            return md_path
        except FileExistsError:
            counter += 1


def save_debrief_markdown(report: DebriefReport, debriefs_dir: Path) -> Path:
    """Save a portable Markdown debrief card under debriefs_dir."""
    date_part = report.debriefed_at.strftime("%Y-%m-%d")
    base = f"{date_part}_{_slug(report.company, 28)}_{_slug(report.round_type, 20)}"
    return _write_unique_markdown(debriefs_dir, base, render_debrief_markdown(report))


def save_brief_markdown(brief: PreCallBrief, briefs_dir: Path) -> Path:
    """Save a portable Markdown 60-second pre-call brief under briefs_dir."""
    date_part = brief.generated_at.strftime("%Y-%m-%d")
    base = f"{date_part}_{_slug(brief.company, 28)}_{_slug(brief.round_type, 20)}_brief"
    return _write_unique_markdown(briefs_dir, base, render_brief_markdown(brief))


def list_saved_reports(checks_dir: Path, limit: int = 20) -> list[tuple[Path, DiligenceReport]]:
    """Read saved DiligenceReport JSON files in reverse chronological order."""
    if not checks_dir.exists():
        return []

    files = sorted(
        checks_dir.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    results: list[tuple[Path, DiligenceReport]] = []
    for path in files:
        if len(results) >= limit:
            break
        try:
            report = DiligenceReport.model_validate_json(path.read_text(encoding="utf-8"))
            results.append((path, report))
        except Exception:
            continue
    return results
