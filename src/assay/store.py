"""Local persistence for checked diligence reports (.json + .md) and history listing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from assay.models import DiligenceReport
from assay.render import render_markdown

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
