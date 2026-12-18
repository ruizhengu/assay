"""Local SQLite + FTS5 repository for compounding checks, debriefs, patterns, and story hit-rates."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from assay.models import (
    DebriefReport,
    DiligenceReport,
    OutcomeStatus,
    PatternCategory,
    StoredPattern,
    StoryStatSummary,
)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify_key(text: str, max_len: int = 48) -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return (slug[:max_len].rstrip("-")) or "unknown"


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS checks (
    id TEXT PRIMARY KEY,
    company TEXT NOT NULL,
    company_slug TEXT NOT NULL,
    role_title TEXT NOT NULL,
    verdict TEXT NOT NULL,
    checked_at TEXT NOT NULL,
    source_path TEXT,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checks_company_slug ON checks(company_slug, checked_at DESC);

CREATE TABLE IF NOT EXISTS debriefs (
    id TEXT PRIMARY KEY,
    company TEXT NOT NULL,
    company_slug TEXT NOT NULL,
    role_title TEXT,
    round_type TEXT NOT NULL,
    input_tier TEXT NOT NULL,
    debriefed_at TEXT NOT NULL,
    check_id TEXT,
    verdict TEXT NOT NULL,
    pass_odds_low INTEGER NOT NULL,
    pass_odds_high INTEGER NOT NULL,
    outcome TEXT NOT NULL DEFAULT 'pending',
    outcome_note TEXT,
    report_json TEXT NOT NULL,
    FOREIGN KEY (check_id) REFERENCES checks(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_debriefs_company_slug ON debriefs(company_slug, debriefed_at DESC);

CREATE TABLE IF NOT EXISTS patterns (
    slug TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    occurrences INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'active',
    last_seen_at TEXT NOT NULL,
    fix_cue TEXT NOT NULL,
    debrief_ids_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS story_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    evidence_id TEXT NOT NULL,
    debrief_id TEXT NOT NULL,
    company TEXT NOT NULL,
    result TEXT NOT NULL,
    note TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    FOREIGN KEY (debrief_id) REFERENCES debriefs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_story_stats_evidence_id ON story_stats(evidence_id);

CREATE VIRTUAL TABLE IF NOT EXISTS debriefs_fts USING fts5(
    debrief_id UNINDEXED,
    company,
    committee_summary,
    intel_text,
    critiques_text
);
"""


def _fts_quote(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_+#.-]+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens[:8])


class AssayRepository(Protocol):
    """Persistence contract shared between CLI v0.2 (SQLite) and hosted FastAPI v0.3+/v0.4."""

    def upsert_check(
        self,
        check_id: str,
        report: DiligenceReport,
        *,
        source_path: str | None = None,
    ) -> None: ...
    def find_latest_check(self, company: str) -> tuple[str, DiligenceReport] | None: ...
    def save_debrief(self, report: DebriefReport) -> str: ...
    def list_debriefs(self, *, company: str | None = None, limit: int = 20) -> list[DebriefReport]: ...
    def search_debriefs(self, query: str, *, limit: int = 5) -> list[DebriefReport]: ...
    def list_patterns(self, *, active_only: bool = False, limit: int = 25) -> list[StoredPattern]: ...
    def list_story_stats(self) -> list[StoryStatSummary]: ...
    def record_outcome(
        self,
        company: str,
        outcome: OutcomeStatus,
        *,
        debrief_id: str | None = None,
        round_type: str | None = None,
        note: str | None = None,
    ) -> DebriefReport | None: ...


class AssayDB:
    """UI-agnostic SQLite + FTS5 repository powering CLI v0.2 and FastAPI v0.3+."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Checks (v0.1 bridge)
    # ------------------------------------------------------------------
    def upsert_check(
        self,
        check_id: str,
        report: DiligenceReport,
        *,
        source_path: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checks (
                    id, company, company_slug, role_title, verdict, checked_at, source_path, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    company=excluded.company,
                    company_slug=excluded.company_slug,
                    role_title=excluded.role_title,
                    verdict=excluded.verdict,
                    checked_at=excluded.checked_at,
                    source_path=excluded.source_path,
                    report_json=excluded.report_json
                """,
                (
                    check_id,
                    report.job.company,
                    slugify_key(report.job.company),
                    report.job.title,
                    report.verdict,
                    report.checked_at.isoformat(),
                    source_path,
                    report.model_dump_json(),
                ),
            )

    def sync_legacy_checks(self, checks_dir: Path) -> int:
        """Import any existing v0.1 .assay/checks/*.json files not yet indexed in SQLite."""
        if not checks_dir.exists():
            return 0
        imported = 0
        with self._connect() as conn:
            existing = {row["id"] for row in conn.execute("SELECT id FROM checks").fetchall()}
        for path in sorted(checks_dir.glob("*.json")):
            check_id = path.stem
            if check_id in existing:
                continue
            try:
                report = DiligenceReport.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            self.upsert_check(check_id, report, source_path=str(path))
            imported += 1
        return imported

    def find_latest_check(self, company: str) -> tuple[str, DiligenceReport] | None:
        slug = slugify_key(company)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, report_json FROM checks
                WHERE company_slug = ? OR company_slug LIKE ?
                ORDER BY (company_slug = ?) DESC, checked_at DESC
                LIMIT 1
                """,
                (slug, f"%{slug}%", slug),
            ).fetchone()
        if row is None:
            return None
        return str(row["id"]), DiligenceReport.model_validate_json(row["report_json"])

    # ------------------------------------------------------------------
    # Debriefs, Patterns & Story Stats
    # ------------------------------------------------------------------
    def save_debrief(self, report: DebriefReport) -> str:
        """Persist a debrief, update FTS5 index, and compound patterns + CV story hit-rates."""
        debrief_id = report.id or f"deb_{report.debriefed_at.strftime('%Y%m%d')}_{uuid.uuid4().hex[:8]}"
        stored = report.model_copy(update={"id": debrief_id})
        company_slug = slugify_key(stored.company)

        intel_bits = [
            *stored.interviewer_intel.team_pain,
            *stored.interviewer_intel.tech_stack,
            *stored.interviewer_intel.next_round_clues,
            *stored.interviewer_intel.hidden_priorities,
            *stored.interviewer_intel.comp_or_level_clues,
        ]
        critiques_text = " ".join(c.point for c in stored.critiques)

        with self._connect() as conn:
            # Verify linked_check_id exists before inserting FK (or null out cleanly)
            linked_check_id = stored.linked_check_id
            if linked_check_id is not None:
                exists = conn.execute("SELECT 1 FROM checks WHERE id = ?", (linked_check_id,)).fetchone()
                if exists is None:
                    linked_check_id = None
                    stored = stored.model_copy(update={"linked_check_id": None})

            conn.execute(
                """
                INSERT INTO debriefs (
                    id, company, company_slug, role_title, round_type, input_tier, debriefed_at,
                    check_id, verdict, pass_odds_low, pass_odds_high, outcome, outcome_note, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    debrief_id,
                    stored.company,
                    company_slug,
                    stored.role_title,
                    stored.round_type,
                    stored.input_tier,
                    stored.debriefed_at.isoformat(),
                    linked_check_id,
                    stored.verdict,
                    stored.pass_odds_low,
                    stored.pass_odds_high,
                    stored.outcome,
                    stored.outcome_note,
                    stored.model_dump_json(),
                ),
            )
            conn.execute(
                """
                INSERT INTO debriefs_fts (debrief_id, company, committee_summary, intel_text, critiques_text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    debrief_id,
                    stored.company,
                    stored.committee_summary,
                    " ".join(intel_bits),
                    critiques_text,
                ),
            )

            # Compound recurring blind spots / patterns
            for sig in stored.pattern_signals:
                p_slug = slugify_key(sig.slug or sig.title, max_len=48)
                existing_p = conn.execute(
                    "SELECT occurrences, debrief_ids_json FROM patterns WHERE slug = ?",
                    (p_slug,),
                ).fetchone()
                if existing_p is None:
                    conn.execute(
                        """
                        INSERT INTO patterns (
                            slug, title, category, occurrences, status, last_seen_at, fix_cue, debrief_ids_json
                        ) VALUES (?, ?, ?, 1, 'active', ?, ?, ?)
                        """,
                        (
                            p_slug,
                            sig.title.strip(),
                            sig.category,
                            stored.debriefed_at.isoformat(),
                            sig.fix_cue.strip(),
                            json.dumps([debrief_id]),
                        ),
                    )
                else:
                    ids = json.loads(existing_p["debrief_ids_json"])
                    if debrief_id not in ids:
                        ids.append(debrief_id)
                    conn.execute(
                        """
                        UPDATE patterns
                        SET title = ?, category = ?, occurrences = ?, status = 'active',
                            last_seen_at = ?, fix_cue = ?, debrief_ids_json = ?
                        WHERE slug = ?
                        """,
                        (
                            sig.title.strip(),
                            sig.category,
                            len(ids),
                            stored.debriefed_at.isoformat(),
                            sig.fix_cue.strip(),
                            json.dumps(ids),
                            p_slug,
                        ),
                    )

            # Record CV story hit-rate events
            for story in stored.story_performance:
                conn.execute(
                    """
                    INSERT INTO story_stats (evidence_id, debrief_id, company, result, note, recorded_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        story.evidence_id.strip(),
                        debrief_id,
                        stored.company,
                        story.result,
                        story.note.strip(),
                        stored.debriefed_at.isoformat(),
                    ),
                )

        return debrief_id

    def list_debriefs(
        self,
        *,
        company: str | None = None,
        limit: int = 20,
    ) -> list[DebriefReport]:
        with self._connect() as conn:
            if company:
                slug = slugify_key(company)
                rows = conn.execute(
                    """
                    SELECT report_json FROM debriefs
                    WHERE company_slug = ? OR company_slug LIKE ?
                    ORDER BY debriefed_at DESC
                    LIMIT ?
                    """,
                    (slug, f"%{slug}%", limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT report_json FROM debriefs ORDER BY debriefed_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [DebriefReport.model_validate_json(r["report_json"]) for r in rows]

    def search_debriefs(self, query: str, *, limit: int = 5) -> list[DebriefReport]:
        fts_q = _fts_quote(query)
        if not fts_q:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.report_json
                FROM debriefs_fts f
                JOIN debriefs d ON d.id = f.debrief_id
                WHERE debriefs_fts MATCH ?
                ORDER BY bm25(debriefs_fts), d.debriefed_at DESC
                LIMIT ?
                """,
                (fts_q, limit),
            ).fetchall()
        return [DebriefReport.model_validate_json(r["report_json"]) for r in rows]

    def list_patterns(self, *, active_only: bool = False, limit: int = 25) -> list[StoredPattern]:
        with self._connect() as conn:
            if active_only:
                rows = conn.execute(
                    """
                    SELECT * FROM patterns
                    WHERE status = 'active'
                    ORDER BY occurrences DESC, last_seen_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM patterns ORDER BY occurrences DESC, last_seen_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()

        results: list[StoredPattern] = []
        for r in rows:
            cat: PatternCategory = r["category"]
            dt = datetime.fromisoformat(r["last_seen_at"])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            results.append(
                StoredPattern(
                    slug=str(r["slug"]),
                    title=str(r["title"]),
                    category=cat,
                    occurrences=int(r["occurrences"]),
                    status=r["status"],
                    last_seen_at=dt,
                    fix_cue=str(r["fix_cue"]),
                    debrief_ids=list(json.loads(r["debrief_ids_json"])),
                )
            )
        return results

    def list_story_stats(self) -> list[StoryStatSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    evidence_id,
                    COUNT(*) AS total,
                    SUM(CASE WHEN result = 'landed' THEN 1 ELSE 0 END) AS landed,
                    SUM(CASE WHEN result = 'mixed' THEN 1 ELSE 0 END) AS mixed,
                    SUM(CASE WHEN result = 'flat' THEN 1 ELSE 0 END) AS flat
                FROM story_stats
                GROUP BY evidence_id
                ORDER BY total DESC, landed DESC, evidence_id ASC
                """
            ).fetchall()
        return [
            StoryStatSummary(
                evidence_id=str(r["evidence_id"]),
                total=int(r["total"]),
                landed=int(r["landed"] or 0),
                mixed=int(r["mixed"] or 0),
                flat=int(r["flat"] or 0),
            )
            for r in rows
        ]

    def record_outcome(
        self,
        company: str,
        outcome: OutcomeStatus,
        *,
        debrief_id: str | None = None,
        round_type: str | None = None,
        note: str | None = None,
    ) -> DebriefReport | None:
        """Update the outcome on a specific debrief or the latest debrief for a company."""
        slug = slugify_key(company)
        with self._connect() as conn:
            if debrief_id:
                row = conn.execute(
                    "SELECT id, report_json FROM debriefs WHERE id = ?",
                    (debrief_id,),
                ).fetchone()
            elif round_type:
                row = conn.execute(
                    """
                    SELECT id, report_json FROM debriefs
                    WHERE (company_slug = ? OR company_slug LIKE ?) AND round_type = ?
                    ORDER BY (company_slug = ?) DESC, debriefed_at DESC
                    LIMIT 1
                    """,
                    (slug, f"%{slug}%", round_type, slug),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, report_json FROM debriefs
                    WHERE company_slug = ? OR company_slug LIKE ?
                    ORDER BY (company_slug = ?) DESC, debriefed_at DESC
                    LIMIT 1
                    """,
                    (slug, f"%{slug}%", slug),
                ).fetchone()

            if row is None:
                return None

            report = DebriefReport.model_validate_json(row["report_json"])
            updated = report.model_copy(
                update={
                    "outcome": outcome,
                    "outcome_note": note if note is not None else report.outcome_note,
                }
            )
            conn.execute(
                "UPDATE debriefs SET outcome = ?, outcome_note = ?, report_json = ? WHERE id = ?",
                (outcome, updated.outcome_note, updated.model_dump_json(), row["id"]),
            )
            return updated
