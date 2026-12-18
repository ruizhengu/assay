"""Tests for Debrief Engine repair loop, 60-second Pre-Call Brief, and UI-agnostic core seam."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from assay.brief import BriefContext, generate_brief
from assay.db import AssayDB
from assay.debrief import analyze_debrief
from assay.models import (
    CVProfile,
    DeterministicSignals,
    DiligenceReport,
    ExperienceEntry,
    FitRow,
    JobPosting,
)
from assay.transcript import ingest_interview_input


class _ScriptedLLM:
    provider = "fake"
    model = "fake-1"

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        reasoning_effort: str | None = None,
        on_progress=None,
    ) -> dict[str, Any]:
        del system, reasoning_effort, on_progress
        self.prompts.append(user)
        return self._responses[len(self.prompts) - 1]


def test_debrief_repairs_hallucinated_quote_and_bad_cv_id() -> None:
    vtt = (
        "WEBVTT\n\n"
        "00:02:10.000 --> 00:02:18.000\n"
        "<v Callum>We use Inspect AI and need better agent evals.</v>\n\n"
        "00:02:20.000 --> 00:02:28.000\n"
        "<v Ruizhen>At Synthesized I cut eval runs from $28 to $8.</v>\n"
    )
    profile = CVProfile(
        name="Ruizhen",
        experience=[ExperienceEntry(id="synthesized-ai", company="Synthesized", title="AI Engineer")],
    )
    ingested = ingest_interview_input(vtt, source_label="faculty.vtt", profile=profile)
    llm = _ScriptedLLM(
        [
            # First pass has fabricated quote + unknown CV ID -> triggers verification repair
            {
                "verdict": "HIRE",
                "round_type": "hiring_manager",
                "calibrated_level": "Senior",
                "pass_odds_low": 65,
                "pass_odds_high": 80,
                "committee_summary": "Strong eval track record.",
                "strengths": [
                    {"point": "Eval savings", "evidence_quote": "invented quote", "timestamp": "02:20"}
                ],
                "critiques": [
                    {"point": "Missed scale question", "evidence_quote": "cut eval runs from $28 to $8", "timestamp": "02:20"}
                ],
                "interviewer_intel": {"tech_stack": ["Inspect AI"]},
                "story_performance": [{"evidence_id": "bad-id", "result": "landed", "note": "Good"}],
                "pattern_signals": [],
            },
            # Repaired pass uses exact verbatim quote + valid CV ID
            {
                "verdict": "HIRE",
                "round_type": "hiring_manager",
                "calibrated_level": "Senior",
                "pass_odds_low": 65,
                "pass_odds_high": 80,
                "committee_summary": "Strong eval track record.",
                "strengths": [
                    {"point": "Eval savings", "evidence_quote": "cut eval runs from $28 to $8", "timestamp": "02:20"}
                ],
                "critiques": [
                    {"point": "Could probe team scale more", "evidence_quote": "need better agent evals", "timestamp": "02:10"}
                ],
                "interviewer_intel": {"tech_stack": ["Inspect AI"]},
                "story_performance": [{"evidence_id": "synthesized-ai", "result": "landed", "note": "Good"}],
                "pattern_signals": [
                    {
                        "slug": "probe-team-scale",
                        "title": "Under-probing team scale constraints",
                        "category": "preparation",
                        "fix_cue": "Ask about eval volume and CI cadence in the first 10 minutes.",
                    }
                ],
            },
        ]
    )

    report = analyze_debrief(ingested, company="Faculty", llm=llm, profile=profile)
    assert len(llm.prompts) == 2
    assert "Verification Repair" in llm.prompts[1]
    assert report.verification.repair_attempted is True
    assert report.verification.passed is True
    assert report.story_performance[0].evidence_id == "synthesized-ai"


def test_brief_synthesizes_check_debrief_and_patterns_offline_and_llm(tmp_path: Path) -> None:
    db = AssayDB(tmp_path / "assay.db")
    check = DiligenceReport(
        verdict="GO",
        tldr="Strong AI engineering fit.",
        role_reality="Own agent eval infra.",
        fit_matrix=[FitRow(requirement="Kubernetes", status="gap", evidence="Mostly Docker/EC2")],
        recruiter_questions=["What is the eval infra roadmap?"],
        job=JobPosting(company="Archways", title="AI Engineer", description_text="Python + LangGraph."),
        signals=DeterministicSignals(),
    )
    db.upsert_check("check_archways", check)

    profile = CVProfile(
        name="Ruizhen",
        experience=[ExperienceEntry(id="synthesized-ai", company="Synthesized", title="AI Engineer")],
    )
    ingested = ingest_interview_input(
        "Just finished Archways round 1. I jumped into edits before reading the full traceback. "
        "They use LangGraph and FastAPI and said round 2 is live coding.",
        source_label="stdin",
    )
    debrief_llm = _ScriptedLLM(
        [
            {
                "verdict": "LEAN_HIRE",
                "round_type": "hiring_manager",
                "calibrated_level": "Senior",
                "pass_odds_low": 55,
                "pass_odds_high": 70,
                "committee_summary": "Good LangGraph alignment; watch debugging haste.",
                "interviewer_intel": {
                    "tech_stack": ["LangGraph", "FastAPI"],
                    "next_round_clues": ["Live coding in round 2"],
                },
                "story_performance": [{"evidence_id": "synthesized-ai", "result": "landed", "note": "Resonated"}],
                "pattern_signals": [
                    {
                        "slug": "read-full-traceback",
                        "title": "Jumping into edits before reading traceback",
                        "category": "debugging",
                        "fix_cue": "Read the entire traceback before changing a single line.",
                    }
                ],
            }
        ]
    )
    deb = analyze_debrief(
        ingested,
        company="Archways",
        llm=debrief_llm,
        linked_check_id="check_archways",
        linked_check=check,
        profile=profile,
    )
    db.save_debrief(deb)

    # 1. Instant offline deterministic brief
    ctx = BriefContext(
        company="Archways",
        round_type="coding",
        linked_check_id="check_archways",
        linked_check=check,
        company_debriefs=db.list_debriefs(company="Archways"),
        active_patterns=db.list_patterns(active_only=True),
        story_stats=db.list_story_stats(),
        profile=profile,
    )
    det_brief = generate_brief(ctx, llm=None)
    assert det_brief.top_traps[0].pattern_slug == "read-full-traceback"
    assert any("Kubernetes" in c for c in det_brief.company_context)
    assert any("LangGraph" in i for i in det_brief.prior_round_intel)
    assert det_brief.stories_to_deploy[0].evidence_id == "synthesized-ai"

    # 2. LLM-backed brief filters any hallucinated story ID (both with and without CV)
    brief_response = {
        "headline": "Win Archways coding by debugging methodically.",
        "top_traps": [{"pattern_slug": "read-full-traceback", "trap": "Hasty edits", "fix_cue": "Read tracebacks first."}],
        "company_context": ["Bridge Kubernetes gap with Docker/EC2 depth."],
        "prior_round_intel": ["Round 2 is live coding on LangGraph/FastAPI."],
        "stories_to_deploy": [
            {"evidence_id": "synthesized-ai", "angle": "Eval cost drop", "why_now": "Directly matches role."},
            {"evidence_id": "hallucinated-id", "angle": "Fake", "why_now": "Should be filtered."},
        ],
        "questions_to_ask": ["How do you test LangGraph regressions in CI?"],
    }
    llm_brief = generate_brief(ctx, llm=_ScriptedLLM([brief_response]))
    assert [s.evidence_id for s in llm_brief.stories_to_deploy] == ["synthesized-ai"]

    no_cv_brief = generate_brief(
        BriefContext(company="Archways", round_type="coding", profile=None),
        llm=_ScriptedLLM([brief_response]),
    )
    assert no_cv_brief.stories_to_deploy == []


def test_v02_core_modules_have_no_cli_or_rich_imports() -> None:
    """Enforce UI-agnostic engine seam so FastAPI can wrap v0.2 directly in v0.3."""
    src_dir = Path(__file__).parent.parent / "src" / "assay"
    for name in ("db.py", "transcript.py", "verifier.py", "debrief.py", "brief.py"):
        tree = ast.parse((src_dir / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("typer", "rich")), f"{name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("typer", "rich")), f"{name} imports {node.module}"
