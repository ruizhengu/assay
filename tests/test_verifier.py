"""Tests for adaptive deterministic debrief quote, timestamp, odds, and CV-ID verification."""

from __future__ import annotations

from assay.models import (
    CitedObservation,
    CVProfile,
    ExperienceEntry,
    LLMDebriefPayload,
    StoryPerformanceItem,
)
from assay.transcript import ingest_interview_input
from assay.verifier import verify_debrief

VTT = """WEBVTT

00:01:00.000 --> 00:01:08.000
<v Callum>We rely heavily on Inspect AI for uplift evaluations.</v>

00:01:12.000 --> 00:01:20.000
<v Ruizhen>At Synthesized I cut eval cost from $28 to $8 per run.</v>

00:08:00.000 --> 00:08:10.000
<v Ruizhen>Let me just try changing line 42 before reading the error.</v>
"""


def _base_payload(**overrides) -> LLMDebriefPayload:
    data = {
        "verdict": "LEAN_HIRE",
        "round_type": "coding",
        "calibrated_level": "Senior",
        "pass_odds_low": 55,
        "pass_odds_high": 70,
        "committee_summary": "Strong eval cost story; jumped to edits once before reading error.",
        "strengths": [
            CitedObservation(
                point="Quantified eval cost drop",
                evidence_quote="cut eval cost from $28 to $8 per run",
                timestamp="01:12",
            )
        ],
        "critiques": [
            CitedObservation(
                point="Edited before reading full error",
                evidence_quote="changing line 42 before reading the error",
                timestamp="08:00",
            )
        ],
        "story_performance": [
            StoryPerformanceItem(
                evidence_id="synthesized-ai",
                result="landed",
                note="Interviewer followed up enthusiastically.",
            )
        ],
    }
    data.update(overrides)
    return LLMDebriefPayload.model_validate(data)


def test_tier1_valid_quotes_timestamps_and_cv_id_pass() -> None:
    profile = CVProfile(
        name="Ruizhen",
        experience=[ExperienceEntry(id="synthesized-ai", company="Synthesized", title="AI Engineer")],
    )
    ingested = ingest_interview_input(VTT, source_label="call.vtt", profile=profile)
    verif = verify_debrief(_base_payload(), ingested, profile=profile)

    assert verif.passed is True
    assert verif.checked_quotes == 2
    assert verif.verified_quotes == 2


def test_tier1_catches_hallucinated_quote_wrong_timestamp_and_unknown_cv_id() -> None:
    profile = CVProfile(
        name="Ruizhen",
        experience=[ExperienceEntry(id="synthesized-ai", company="Synthesized", title="AI Engineer")],
    )
    ingested = ingest_interview_input(VTT, source_label="call.vtt", profile=profile)
    bad = _base_payload(
        pass_odds_low=80,
        pass_odds_high=40,
        strengths=[
            CitedObservation(
                point="Claim",
                evidence_quote="I completely invented this quote out of thin air",
                timestamp="01:12",
            )
        ],
        critiques=[
            CitedObservation(
                point="Wrong timestamp",
                evidence_quote="changing line 42 before reading the error",
                timestamp="01:12",  # actual turn is at 08:00
            )
        ],
        story_performance=[
            StoryPerformanceItem(evidence_id="fake-project", result="landed", note="Nice")
        ],
    )
    verif = verify_debrief(bad, ingested, profile=profile)

    assert verif.passed is False
    joined = "\n".join(verif.violations)
    assert "Invalid pass_odds" in joined
    assert "not found in source text" in joined
    assert "timestamp '01:12' does not match" in joined
    assert "fake-project" in joined


def test_tier1_rejects_missing_timestamp_and_non_contiguous_quote() -> None:
    ingested = ingest_interview_input(VTT, source_label="call.vtt")
    bad = _base_payload(
        strengths=[
            CitedObservation(
                point="Missing ts",
                evidence_quote="cut eval cost from $28 to $8 per run",
                timestamp=None,
            )
        ],
        critiques=[
            CitedObservation(
                point="Cherry-picked words from different turns",
                evidence_quote="Inspect AI changing line 42 error",
                timestamp="01:00",
            )
        ],
        story_performance=[],
    )
    verif = verify_debrief(bad, ingested)
    assert verif.passed is False
    joined = "\n".join(verif.violations)
    assert "missing a timestamp" in joined
    assert "not found in source text" in joined


def test_tier3_wispr_flow_recap_rejects_fabricated_timestamps_and_allows_unquoted_notes() -> None:
    recap = (
        "Just got off a call with Archways. I stumbled explaining Postgres MVCC, "
        "but my LangGraph cost reduction story landed well."
    )
    ingested = ingest_interview_input(recap, source_label="stdin")

    clean = _base_payload(
        strengths=[CitedObservation(point="LangGraph story landed", evidence_quote=None, timestamp=None)],
        critiques=[
            CitedObservation(
                point="Weak MVCC explanation",
                evidence_quote="stumbled explaining Postgres MVCC",
                timestamp=None,
            )
        ],
        story_performance=[],
    )
    assert verify_debrief(clean, ingested).passed is True

    fake_ts = _base_payload(
        strengths=[CitedObservation(point="Good", evidence_quote="LangGraph cost reduction", timestamp="04:15")],
        critiques=[],
        story_performance=[],
    )
    verif = verify_debrief(fake_ts, ingested)
    assert verif.passed is False
    assert "has no timestamps" in "\n".join(verif.violations)


def test_verifier_preserves_meaningful_operators_and_merged_cue_timestamps() -> None:
    # 1. Punctuation/operator preservation (#24)
    plain = (
        "Interviewer: What did you return in the comparator?\n"
        "Me: Return x < y.\n"
        "Interviewer: Why?\n"
        "Me: Because ascending sort needs strict less-than.\n"
    )
    ing_plain = ingest_interview_input(plain, source_label="plain.txt")
    ok_payload = _base_payload(
        strengths=[CitedObservation(point="Correct comparator", evidence_quote="Return x < y.", timestamp=None)],
        critiques=[],
        story_performance=[],
    )
    bad_payload = _base_payload(
        strengths=[CitedObservation(point="Inverted comparator", evidence_quote="Return x > y.", timestamp=None)],
        critiques=[],
        story_performance=[],
    )
    assert verify_debrief(ok_payload, ing_plain).passed is True
    assert verify_debrief(bad_payload, ing_plain).passed is False

    # 2. Merged same-speaker cues at 00:00 and 00:40 must preserve 00:40 provenance (#22)
    vtt_two_cues = (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:05.000\n"
        "<v Ruizhen>First we set up the database schema.</v>\n\n"
        "00:00:40.000 --> 00:00:45.000\n"
        "<v Ruizhen>Then we tuned the Postgres index for p99 latency.</v>\n"
    )
    ing_vtt = ingest_interview_input(vtt_two_cues, source_label="call.vtt")
    ts_payload = _base_payload(
        strengths=[
            CitedObservation(
                point="Index tuning",
                evidence_quote="tuned the Postgres index for p99 latency",
                timestamp="00:40",
            )
        ],
        critiques=[],
        story_performance=[],
    )
    assert verify_debrief(ts_payload, ing_vtt).passed is True
