"""Tests for 3-tier interview input ingestion (VTT/SRT, plain dialogue, Wispr Flow recap)."""

from __future__ import annotations

from assay.models import CVProfile
from assay.transcript import ingest_interview_input, parse_timestamp_seconds

SAMPLE_VTT = """WEBVTT

1
00:00:05.100 --> 00:00:09.000
<v Callum>Thanks for joining. We use Inspect AI for uplift evals right now.</v>

2
00:00:09.500 --> 00:00:14.200
<v Callum>Can you walk me through a time you cut evaluation costs?</v>

3
00:00:16.000 --> 00:00:22.000
<v Ruizhen Gu>Sure, at Synthesized I cut benchmark cost from $28 to $8 per run.</v>

4
00:00:23.000 --> 00:00:28.000
<v Ruizhen Gu>We migrated across Anthropic and OpenAI models with rule checks.</v>
"""


def test_parse_timestamp_seconds() -> None:
    assert parse_timestamp_seconds("00:12:34.500") == 754
    assert parse_timestamp_seconds("[01:02:03]") == 3723
    assert parse_timestamp_seconds("05:10") == 310
    assert parse_timestamp_seconds("not-a-ts") is None


def test_ingest_vtt_merges_turns_and_detects_candidate() -> None:
    profile = CVProfile(name="Ruizhen Gu, PhD")
    # Also verify WebVTT works via stdin (no .vtt extension, relies on multiline cue regex)
    for label in ("faculty.vtt", "stdin"):
        ingested = ingest_interview_input(SAMPLE_VTT, source_label=label, profile=profile)

        assert ingested.input_tier == "timestamped_transcript"
        assert ingested.candidate_speaker == "Ruizhen Gu"
        assert ingested.confidence_caveat is None
        assert len(ingested.turns) == 2
        assert ingested.turns[0].timestamp_label == "00:05"
        assert ingested.turns[0].is_candidate is False
        assert ingested.turns[1].is_candidate is True
        assert "(Candidate)" in ingested.compacted_text
        assert ingested.compacted_chars < ingested.original_chars


def test_ingest_inline_timestamped_transcript() -> None:
    raw = (
        "[00:01:10] Alex: Tell me about your debugging workflow.\n"
        "[00:01:30] Me: I usually inspect the full traceback before changing code.\n"
    )
    ingested = ingest_interview_input(raw, source_label="zoom.txt")
    assert ingested.input_tier == "timestamped_transcript"
    assert ingested.candidate_speaker == "Me"
    assert len(ingested.turns) == 2


def test_ingest_plain_dialogue_without_timestamps() -> None:
    raw = (
        "Interviewer: How do you test multi-agent pipelines?\n"
        "Me: I write deterministic verifiers first and mock HTTP boundaries.\n"
        "Interviewer: What about latency on reasoning models?\n"
        "Me: We stream SSE chunks and default to low reasoning effort.\n"
    )
    ingested = ingest_interview_input(raw, source_label="notes.txt")
    assert ingested.input_tier == "plain_transcript"
    assert ingested.candidate_speaker == "Me"
    assert ingested.confidence_caveat is None
    assert len(ingested.turns) == 4


def test_ingest_wispr_flow_recap_detected_as_tier3_with_caveat() -> None:
    recap = (
        "Note: Just finished round 1 with Archways. The hiring manager asked about LangGraph evals "
        "and I think I jumped into fixing the prompt bug before reading the full traceback. "
        "Summary: They said round 2 is a 45-minute live Python pairing session next week."
    )
    ingested = ingest_interview_input(recap, source_label="stdin")
    assert ingested.input_tier == "recap_or_summary"
    assert ingested.confidence_caveat is not None
    assert "recap" in ingested.confidence_caveat.lower()
    assert "Archways" in ingested.compacted_text


def test_plain_dialogue_preserves_angle_brackets_and_oversized_first_turn() -> None:
    # #21: preserve literal code like x < 5 and vector<int> in plain dialogue
    raw = (
        "Interviewer: How did you guard the loop?\n"
        "Me: I checked x < 5 and stored results in vector<int>.\n"
        "Interviewer: Any overflow risk?\n"
        "Me: No, bounded by capacity.\n"
    )
    ingested = ingest_interview_input(raw, source_label="plain.txt")
    assert "x < 5" in ingested.compacted_text
    assert "vector<int>" in ingested.compacted_text

    # #23: oversized first turn must not produce empty compacted_text
    huge = (
        f"Interviewer: {'a' * 25000}\n"
        "Me: Short reply.\n"
        "Interviewer: Follow up.\n"
    )
    ing_huge = ingest_interview_input(huge, source_label="huge.txt", max_chars=500)
    assert len(ing_huge.compacted_text) > 0
    assert len(ing_huge.compacted_text) <= 500
