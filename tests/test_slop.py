"""Tests for deterministic anti-slop linter and CV citation grounder."""

from __future__ import annotations

from assay.models import CVProfile, ExperienceEntry, ProjectEntry, TalkingPoint, VoiceConfig
from assay.slop import audit_talking_points


def _sample_profile() -> CVProfile:
    return CVProfile(
        experience=[ExperienceEntry(id="synthesized-ai", company="Synthesized", title="AI Engineer")],
        projects=[ProjectEntry(id="varenna-xr", name="Varenna XR")],
        voice=VoiceConfig(banned_phrases=["rock-solid execution"]),
    )


def test_clean_grounded_talking_points_pass() -> None:
    profile = _sample_profile()
    points = [
        TalkingPoint(
            angle="Eval cost reduction",
            text="At Synthesized I cut LLM eval runs from $28 to $8 (~70%) by benchmarking Anthropic and OpenAI models.",
            cited_evidence_ids=["synthesized-ai"],
        ),
        TalkingPoint(
            angle="Autonomous agent MVP",
            text="I built Varenna XR end to end for Unity QA, turning ambiguous user feedback into scoped releases.",
            cited_evidence_ids=["varenna-xr"],
        ),
    ]
    audit = audit_talking_points(points, profile)
    assert audit.passed is True
    assert audit.violations == []


def test_detects_builtin_and_custom_slop_em_dash_and_bad_citations() -> None:
    profile = _sample_profile()
    points = [
        TalkingPoint(
            angle="Why me",
            text="I am passionate about cutting-edge AI — bringing rock-solid execution — to hit the ground running.",
            cited_evidence_ids=["hallucinated-project"],
        ),
        TalkingPoint(
            angle="Uncited claim",
            text="I built distributed systems at scale.",
            cited_evidence_ids=[],
        ),
    ]
    audit = audit_talking_points(points, profile)
    assert audit.passed is False
    joined = "\n".join(audit.violations)
    assert "passionate about" in joined
    assert "cutting-edge" in joined
    assert "rock-solid execution" in joined
    assert "em-dash" in joined
    assert "hallucinated-project" in joined
    assert "missing cited_evidence_ids" in joined
