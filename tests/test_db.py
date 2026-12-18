"""Tests for SQLite + FTS5 compounding repository (checks sync, patterns, story stats, outcomes)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from assay.db import AssayDB
from assay.models import (
    DebriefReport,
    DeterministicSignals,
    DiligenceReport,
    InterviewerIntel,
    JobPosting,
    PatternSignal,
    StoryPerformanceItem,
)
from assay.store import save_report


def _sample_debrief(
    company: str = "Faculty",
    round_type: str = "coding",
    *,
    pattern_slug: str = "edit-before-reading-traceback",
    story_result: str = "landed",
    intel_stack: list[str] | None = None,
) -> DebriefReport:
    return DebriefReport(
        debriefed_at=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        company=company,
        role_title="AI Engineer",
        round_type=round_type,  # type: ignore[arg-type]
        input_tier="timestamped_transcript",
        verdict="LEAN_HIRE",
        calibrated_level="Senior",
        pass_odds_low=55,
        pass_odds_high=70,
        committee_summary=f"Solid {round_type} round at {company}.",
        interviewer_intel=InterviewerIntel(tech_stack=intel_stack or ["Inspect AI"]),
        story_performance=[
            StoryPerformanceItem(
                evidence_id="synthesized-ai",
                result=story_result,  # type: ignore[arg-type]
                note="Discussed 70% eval cost drop.",
            )
        ],
        pattern_signals=[
            PatternSignal(
                slug=pattern_slug,
                title="Jumping to edits before reading full traceback",
                category="debugging",
                fix_cue="Read the entire stack trace aloud before touching code.",
            )
        ],
    )


def test_sync_legacy_checks_and_find_latest_check(tmp_path: Path) -> None:
    checks_dir = tmp_path / "checks"
    check_report = DiligenceReport(
        checked_at=datetime(2026, 12, 16, tzinfo=UTC),
        verdict="GO",
        tldr="Strong match.",
        role_reality="Real AI eval engineering.",
        job=JobPosting(company="Faculty AI", title="Applied AI Engineer", description_text="Python."),
        signals=DeterministicSignals(),
    )
    save_report(check_report, checks_dir)

    db = AssayDB(tmp_path / "assay.db")
    assert db.sync_legacy_checks(checks_dir) == 1
    assert db.sync_legacy_checks(checks_dir) == 0  # idempotent

    found = db.find_latest_check("Faculty")
    assert found is not None
    check_id, loaded = found
    assert "faculty-ai" in check_id
    assert loaded.job.title == "Applied AI Engineer"


def test_compounding_patterns_story_stats_fts_and_outcomes(tmp_path: Path) -> None:
    db = AssayDB(tmp_path / "assay.db")
    id1 = db.save_debrief(_sample_debrief(company="Faculty", round_type="coding", story_result="landed"))
    id2 = db.save_debrief(
        _sample_debrief(
            company="Archways",
            round_type="system_design",
            story_result="mixed",
            intel_stack=["LangGraph", "FastAPI"],
        )
    )

    # Pattern compounded across 2 calls under the same slug
    pats = db.list_patterns(active_only=True)
    assert len(pats) == 1
    assert pats[0].slug == "edit-before-reading-traceback"
    assert pats[0].occurrences == 2
    assert set(pats[0].debrief_ids) == {id1, id2}

    # Story stats aggregated accurately (1 landed + 1 mixed -> 1.5 / 2 = 0.75)
    stats = db.list_story_stats()
    assert len(stats) == 1
    assert stats[0].evidence_id == "synthesized-ai"
    assert stats[0].hit_rate == 0.75

    # FTS5 keyword search finds Inspect AI debrief
    hits = db.search_debriefs("Inspect AI")
    assert len(hits) == 1
    assert hits[0].company == "Faculty"

    # Record outcome updates DB record cleanly
    updated = db.record_outcome("Faculty", "passed", note="Advancing to final round")
    assert updated is not None
    assert updated.outcome == "passed"
    assert updated.outcome_note == "Advancing to final round"

    reloaded = db.list_debriefs(company="Faculty")
    assert reloaded[0].outcome == "passed"


def test_unicode_company_keys_fts_exact_outcome_and_unverified_pattern_guard(tmp_path: Path) -> None:
    from assay.models import DebriefVerification

    db = AssayDB(tmp_path / "assay.db")

    # #9 & #10: Unicode company names must stay distinct and searchable via FTS5
    db.save_debrief(_sample_debrief(company="東京AI", round_type="coding", intel_stack=["東京モデル"]))
    db.save_debrief(_sample_debrief(company="大阪Labs", round_type="coding", intel_stack=["大阪基盤"]))
    assert len(db.list_debriefs(company="東京AI")) == 1
    assert db.list_debriefs(company="東京AI")[0].company == "東京AI"
    assert len(db.search_debriefs("東京モデル")) == 1

    # #15: outcome update must require exact company match (Alpha must not update Alphabet)
    db.save_debrief(_sample_debrief(company="Alphabet", round_type="coding"))
    assert db.record_outcome("Alpha", "passed") is None
    assert db.list_debriefs(company="Alphabet")[0].outcome == "pending"

    # #13: failed verification must NOT compound patterns into active memory
    bad_verif_debrief = _sample_debrief(
        company="Gamma",
        pattern_slug="hallucinated-pattern",
    ).model_copy(
        update={
            "verification": DebriefVerification(
                passed=False,
                input_tier="timestamped_transcript",
                violations=["quote not found"],
            )
        }
    )
    db.save_debrief(bad_verif_debrief)
    assert "hallucinated-pattern" not in {p.slug for p in db.list_patterns()}

    # #14: duplicate story_performance entries in one debrief only count once
    dup_story = _sample_debrief(company="Delta").model_copy(
        update={
            "story_performance": [
                StoryPerformanceItem(evidence_id="dup-proj", result="landed", note="First mention"),
                StoryPerformanceItem(evidence_id="dup-proj", result="landed", note="Second mention"),
            ]
        }
    )
    db.save_debrief(dup_story)
    dup_stat = next(s for s in db.list_story_stats() if s.evidence_id == "dup-proj")
    assert dup_stat.total == 1
    assert dup_stat.landed == 1
