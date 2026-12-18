"""Local SQLite + FTS5 repository for compounding checks, debriefs, patterns, and story hit-rates."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from assay.models import (
    DebriefReport,
    DiligenceReport,
    OutcomeStatus,
    PatternCategory,
    StoredPattern,
    StoryPerformanceItem,
    StoryStatSummary,
)

_SCHEMA_VERSION = 1

_ASCII_SLUG_RE = re.compile(r"[^a-z0-9]+")
_UNICODE_SEP_RE = re.compile(r"[^\w]+", re.UNICODE)


def slugify_key(text: str, max_len: int = 48) -> str:
    """Lossy ASCII slug suitable for pattern slugs and filenames."""
    slug = _ASCII_SLUG_RE.sub("-", text.lower()).strip("-")
    return (slug[:max_len].rstrip("-")) or "unknown"


def normalize_company_key(text: str) -> str:
    """Unicode-aware, non-truncated company identity key (preserves e.g. 東京 vs 大阪)."""
    norm = unicodedata.normalize("NFKC", text).casefold().strip()
    key = _UNICODE_SEP_RE.sub("-", norm).strip("-")
    return key or norm or "unknown"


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
    UNIQUE(debrief_id, evidence_id),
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
    """Safely quote Unicode search tokens for FTS5 MATCH."""
    tokens = re.findall(r"[\w+#.-]+", query, flags=re.UNICODE)
    if not tokens:
        return ""
    return " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens[:8])


def _dedup_story_performance(items: list[StoryPerformanceItem]) -> list[StoryPerformanceItem]:
    """Collapse repeated mentions of the same CV evidence_id within one debrief to a single vote."""
    grouped: dict[str, tuple[set[str], list[str]]] = {}
    for item in items:
        eid = item.evidence_id.strip()
        if not eid:
            continue
        results, notes = grouped.setdefault(eid, (set(), []))
        results.add(item.result)
        cleaned_note = item.note.strip()
        if cleaned_note and cleaned_note not in notes:
            notes.append(cleaned_note)

    collapsed: list[StoryPerformanceItem] = []
    for eid, (results, notes) in grouped.items():
        if len(results) == 1:
            only = next(iter(results))
            final_res: Literal["landed", "mixed", "flat"] = (
                "landed" if only == "landed" else ("flat" if only == "flat" else "mixed")
            )
        elif results == {"mixed", "flat"}:
            final_res = "flat"
        else:
            final_res = "mixed"
        collapsed.append(StoryPerformanceItem(evidence_id=eid, result=final_res, note="; ".join(notes)))
    return collapsed


def _check_row_tuple(
    check_id: str,
    report: DiligenceReport,
    source_path: str | None,
) -> tuple[str, str, str, str, str, str, str | None, str]:
    return (
        check_id,
        report.job.company,
        normalize_company_key(report.job.company),
        report.job.title,
        report.verdict,
        report.checked_at.isoformat(),
        source_path,
        report.model_dump_json(),
    )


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

    @contextmanager
    def _session(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """Manage transaction and guaranteed connection closure (even on PRAGMA/commit error)."""
        conn = sqlite3.connect(self.db_path, isolation_level=None if immediate else "")
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            if immediate:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if immediate or conn.in_transaction:
                conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.executescript(_SCHEMA_SQL)
            cur_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if cur_ver < _SCHEMA_VERSION:
                # 1. Rebuild any legacy ASCII company_slug keys from stored company names
                for table in ("checks", "debriefs"):
                    rows = conn.execute(f"SELECT id, company, company_slug FROM {table}").fetchall()
                    for row in rows:
                        expected = normalize_company_key(str(row["company"]))
                        if row["company_slug"] != expected:
                            conn.execute(
                                f"UPDATE {table} SET company_slug = ? WHERE id = ?",
                                (expected, row["id"]),
                            )
                # 2. Deduplicate legacy story_stats rows & enforce UNIQUE index on existing DBs
                conn.execute(
                    """
                    DELETE FROM story_stats
                    WHERE id NOT IN (
                        SELECT MIN(id) FROM story_stats GROUP BY debrief_id, evidence_id
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_story_stats_debrief_evidence
                    ON story_stats(debrief_id, evidence_id)
                    """
                )
                conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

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
        with self._session() as conn:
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
                _check_row_tuple(check_id, report, source_path),
            )

    def sync_legacy_checks(self, checks_dir: Path) -> int:
        """Idempotently insert v0.1 .assay/checks/*.json files not yet in SQLite."""
        if not checks_dir.exists():
            return 0
        imported = 0
        with self._session() as conn:
            for path in sorted(checks_dir.glob("*.json")):
                check_id = path.stem
                try:
                    report = DiligenceReport.model_validate_json(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                cur = conn.execute(
                    """
                    INSERT INTO checks (
                        id, company, company_slug, role_title, verdict, checked_at, source_path, report_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO NOTHING
                    """,
                    _check_row_tuple(check_id, report, str(path)),
                )
                if cur.rowcount == 1:
                    imported += 1
        return imported

    def find_latest_check(self, company: str) -> tuple[str, DiligenceReport] | None:
        key = normalize_company_key(company)
        with self._session() as conn:
            row = conn.execute(
                """
                SELECT id, report_json FROM checks
                WHERE company_slug = ? OR company_slug LIKE ?
                ORDER BY (company_slug = ?) DESC, checked_at DESC
                LIMIT 1
                """,
                (key, f"%{key}%", key),
            ).fetchone()
        if row is None:
            return None
        return str(row["id"]), DiligenceReport.model_validate_json(row["report_json"])

    # ------------------------------------------------------------------
    # Debriefs, Patterns & Story Stats
    # ------------------------------------------------------------------
    def save_debrief(self, report: DebriefReport) -> str:
        """Persist a debrief, update FTS5 index, and compound verified patterns + story stats."""
        debrief_id = report.id or f"deb_{report.debriefed_at.strftime('%Y%m%d')}_{uuid.uuid4().hex[:8]}"
        stored = report.model_copy(update={"id": debrief_id})
        company_key = normalize_company_key(stored.company)

        intel_bits = [
            *stored.interviewer_intel.team_pain,
            *stored.interviewer_intel.tech_stack,
            *stored.interviewer_intel.next_round_clues,
            *stored.interviewer_intel.hidden_priorities,
            *stored.interviewer_intel.comp_or_level_clues,
        ]
        critiques_text = " ".join(c.point for c in stored.critiques)

        with self._session(immediate=True) as conn:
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
                    company_key,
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

            # Only compound patterns into active memory when citation verification passed
            if stored.verification.passed:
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

            # Deduplicate per-debrief story mentions so each debrief gets at most 1 vote per story
            for story in _dedup_story_performance(stored.story_performance):
                conn.execute(
                    """
                    INSERT INTO story_stats (evidence_id, debrief_id, company, result, note, recorded_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(debrief_id, evidence_id) DO UPDATE SET
                        result = excluded.result,
                        note = excluded.note
                    """,
                    (
                        story.evidence_id,
                        debrief_id,
                        stored.company,
                        story.result,
                        story.note,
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
        with self._session() as conn:
            if company:
                key = normalize_company_key(company)
                rows = conn.execute(
                    """
                    SELECT report_json FROM debriefs
                    WHERE company_slug = ? OR company_slug LIKE ?
                    ORDER BY (company_slug = ?) DESC, debriefed_at DESC
                    LIMIT ?
                    """,
                    (key, f"%{key}%", key, limit),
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
        with self._session() as conn:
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
        with self._session() as conn:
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
        with self._session() as conn:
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
        """Atomically update outcome on a specific debrief or exact-match latest company debrief."""
        key = normalize_company_key(company)
        with self._session(immediate=True) as conn:
            if debrief_id:
                row = conn.execute(
                    "SELECT id, report_json FROM debriefs WHERE id = ?",
                    (debrief_id,),
                ).fetchone()
            elif round_type:
                row = conn.execute(
                    """
                    SELECT id, report_json FROM debriefs
                    WHERE company_slug = ? AND round_type = ?
                    ORDER BY debriefed_at DESC
                    LIMIT 1
                    """,
                    (key, round_type),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, report_json FROM debriefs
                    WHERE company_slug = ?
                    ORDER BY debriefed_at DESC
                    LIMIT 1
                    """,
                    (key,),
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
