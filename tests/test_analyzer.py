"""Tests for analyzer orchestration, anti-slop repair retry, and --no-llm mode."""

from __future__ import annotations

from typing import Any

from assay.analyzer import analyze_job
from assay.models import CVProfile, ExperienceEntry, JobPosting, ProjectEntry
from assay.signals import analyze_signals


class RepairingFakeLLM:
    provider = "fake"
    model = "fake-1"

    def __init__(self) -> None:
        self.calls = 0

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        reasoning_effort: str | None = None,
        on_progress=None,
    ) -> dict[str, Any]:
        del reasoning_effort, on_progress
        self.calls += 1
        if self.calls == 1:
            return {
                "verdict": "GO",
                "confidence": "high",
                "tldr": "Strong technical overlap on agent evals; ask about equity.",
                "role_reality": "Hands-on AI product engineering owning eval harnesses and UI.",
                "comp_and_stage": "Transparent £100k-£120k band.",
                "red_flags": [],
                "dealbreaker_hits": [],
                "fit_matrix": [
                    {"requirement": "Agent evals", "status": "strong", "evidence": "Cut eval cost 70% at Synthesized."}
                ],
                "talking_points": [
                    {
                        "angle": "Agent evals",
                        "text": "I am passionate about leveraging cutting-edge evals.",
                        "cited_evidence_ids": ["nonexistent-id"],
                    }
                ],
                "recruiter_questions": ["What does the 90-day milestone look like?"],
            }
        # Repair call
        return {
            "talking_points": [
                {
                    "angle": "Eval cost & speed",
                    "text": "At Synthesized I cut cross-provider benchmark runs from $28 to $8 (~70%).",
                    "cited_evidence_ids": ["synthesized-ai"],
                }
            ]
        }


def test_analyzer_triggers_single_slop_repair_and_passes() -> None:
    profile = CVProfile(
        name="Ruizhen",
        experience=[ExperienceEntry(id="synthesized-ai", company="Synthesized", title="AI Engineer")],
        projects=[ProjectEntry(id="varenna-xr", name="Varenna XR")],
    )
    job = JobPosting(
        company="EvalCo",
        title="AI Engineer",
        description_text="Salary: £100,000 - £120,000. Build agent evaluation pipelines in Python.",
    )
    signals = analyze_signals(job, profile=profile)
    llm = RepairingFakeLLM()

    report = analyze_job(job, signals, profile=profile, llm=llm, deep=True)

    assert llm.calls == 2
    assert report.mode == "deep"
    assert report.verdict == "GO"
    assert report.personalized is True
    assert report.slop_audit.repair_attempted is True
    assert report.slop_audit.passed is True
    assert report.talking_points[0].cited_evidence_ids == ["synthesized-ai"]


def test_analyzer_fast_mode_is_lean_and_dedups_comp_missing() -> None:
    class FastFakeLLM:
        provider = "fake"
        model = "fake-fast"

        def __init__(self) -> None:
            self.last_effort: str | None = None

        def complete_json(
            self,
            system: str,
            user: str,
            *,
            reasoning_effort: str | None = None,
            on_progress=None,
        ) -> dict[str, Any]:
            self.last_effort = reasoning_effort
            return {
                "verdict": "SKIP",
                "confidence": "high",
                "tldr": "Disguised marketing seat.",
                "role_reality": "Copywriting and event ops, no codebase.",
                "comp_and_stage": "Should be stripped in fast mode.",
                "red_flags": [
                    {"severity": "warn", "title": "Compensation not disclosed", "detail": "No salary listed."},
                    {"severity": "red", "title": "Fake Engineer title", "detail": "No code ownership."},
                    {"severity": "warn", "title": "Flag 2", "detail": "Second."},
                    {"severity": "warn", "title": "Flag 3", "detail": "Third."},
                    {"severity": "warn", "title": "Flag 4", "detail": "Should be capped at 3."},
                ],
                "fit_matrix": [
                    {"requirement": f"Req {i}", "status": "gap", "evidence": "None"} for i in range(6)
                ],
                "talking_points": [
                    {"angle": "Unused", "text": "Should be omitted.", "cited_evidence_ids": ["synthesized-ai"]}
                ],
                "recruiter_questions": ["Should be omitted in fast mode"],
            }

    profile = CVProfile(
        name="Ruizhen",
        experience=[ExperienceEntry(id="synthesized-ai", company="Synthesized", title="AI Engineer")],
    )
    job = JobPosting(company="HRtechX", title="GTM Engineer", description_text="Marketing role.")
    signals = analyze_signals(job, profile=profile, include_siblings=False)
    llm = FastFakeLLM()

    report = analyze_job(job, signals, profile=profile, llm=llm, deep=False)

    assert llm.last_effort == "low"
    assert report.mode == "fast"
    assert report.comp_and_stage == ""
    assert report.talking_points == []
    assert report.recruiter_questions == []
    assert len(report.fit_matrix) == 4
    # 1 deterministic Comp Missing + 3 capped LLM flags (duplicate "Compensation not disclosed" dropped)
    assert len(report.red_flags) == 4
    assert not any(rf.title == "Compensation not disclosed" for rf in report.red_flags)


def test_analyzer_no_llm_mode_returns_scan_only() -> None:
    job = JobPosting(
        company="MysteryCo",
        title="Engineer",
        description_text="Great opportunity in London.",
    )
    signals = analyze_signals(job)
    report = analyze_job(job, signals, llm=None)

    assert report.verdict == "SCAN_ONLY"
    assert report.provider_used is None
    assert any("Comp Missing" in rf.title for rf in report.red_flags)
