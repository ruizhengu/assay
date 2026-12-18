"""3-tier interview input ingestor: VTT/SRT compactor, plain transcripts, and Wispr Flow recaps."""

from __future__ import annotations

import re
from pathlib import Path

from assay.models import CVProfile, IngestedTranscript, InputTier, TranscriptTurn

# WebVTT / SRT cue line: "00:12:34.120 --> 00:12:38.450" or "12:34.120 --> 12:38.450" or comma ms
_CUE_TIME_RE = re.compile(
    r"^(?P<start>(?:\d{1,2}:)?\d{2}:\d{2})(?:[.,]\d{1,3})?\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}",
    re.MULTILINE,
)
_VTT_VOICE_TAG_RE = re.compile(r"<v(?:\.[^>\s]+)?\s+([^>]+)>(.*?)(?:</v>)?$", re.IGNORECASE)
_SUBTITLE_TAG_RE = re.compile(
    r"</?(?:v(?:\.[^>\s]+)?(?:\s+[^>]*)?|c(?:\.[^>\s]+)?|i|b|u|ruby|rt|lang(?:\s+[^>]*)?|font(?:\s+[^>]*)?)>",
    re.IGNORECASE,
)

# Inline timestamped formats:
#   "[00:12:34] Callum: text" | "12:34 - Callum: text" | "Callum (12:34): text" | "Callum [00:12:34] text"
_INLINE_TS_FIRST_RE = re.compile(
    r"^\[?(?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2})\]?\s*(?:[-–—|]\s*)?"
    r"(?:(?P<speaker>[A-Za-z][A-Za-z0-9 ._'()-]{0,34}):\s*)?(?P<text>.+)$"
)
_INLINE_SPEAKER_FIRST_RE = re.compile(
    r"^(?P<speaker>[A-Za-z][A-Za-z0-9 ._'()-]{0,34})\s*"
    r"[\[(](?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2})[\])]\s*:?\s*(?P<text>.+)$"
)

# Plain dialogue turn: "Speaker Name: utterance" (avoiding bullet/note prefixes like "Note:", "Summary:")
_PLAIN_TURN_RE = re.compile(r"^(?P<speaker>[A-Za-z][A-Za-z0-9 ._'-]{0,30}):\s+(?P<text>.+)$")
_NON_SPEAKER_PREFIXES = {
    "note", "notes", "summary", "action", "actions", "next", "todo", "date", "company",
    "role", "title", "link", "url", "subject", "from", "to", "cc", "sent", "re",
    "takeaway", "takeaways", "pros", "cons", "strengths", "weaknesses", "question", "questions",
    "follow-up", "followup", "feedback", "verdict", "result", "outcome", "context", "stack",
}

_RECAP_CAVEAT = (
    "Inferred from user recap/summary (not a raw recording) — "
    "blind spots may be under-reported and claims are not verbatim interview audio."
)


def parse_timestamp_seconds(ts: str) -> int | None:
    """Convert 'MM:SS' or 'HH:MM:SS' (with optional ms/brackets) into integer seconds."""
    cleaned = ts.strip().strip("[]()")
    cleaned = re.split(r"[.,]", cleaned, maxsplit=1)[0]
    parts = cleaned.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        m, s = nums
        return m * 60 + s
    if len(nums) == 3:
        h, m, s = nums
        return h * 3600 + m * 60 + s
    return None


def format_timestamp(seconds: int) -> str:
    h, rem = divmod(max(0, seconds), 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _clean_plain_text(text: str) -> str:
    """Normalize whitespace while preserving literal code/operators like x < 5 or vector<int>."""
    return re.sub(r"\s+", " ", text).strip()


def _clean_subtitle_text(text: str) -> str:
    """Strip only recognized WebVTT/SRT styling tags while keeping code/comparison operators intact."""
    return _clean_plain_text(_SUBTITLE_TAG_RE.sub("", text))


def _parse_vtt_or_srt(raw_text: str) -> list[TranscriptTurn]:
    turns: list[TranscriptTurn] = []
    lines = raw_text.replace("\r\n", "\n").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = _CUE_TIME_RE.match(line)
        if not m:
            i += 1
            continue
        sec = parse_timestamp_seconds(m.group("start"))
        i += 1
        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip() != "":
            if _CUE_TIME_RE.match(lines[i].strip()):
                break
            cue_lines.append(lines[i].strip())
            i += 1
        joined = " ".join(cue_lines).strip()
        if not joined:
            continue

        speaker: str | None = None
        text = joined
        if vm := _VTT_VOICE_TAG_RE.match(joined):
            speaker = vm.group(1).strip()
            text = _clean_subtitle_text(vm.group(2))
        else:
            cleaned = _clean_subtitle_text(joined)
            if pm := _PLAIN_TURN_RE.match(cleaned):
                cand = pm.group("speaker").strip()
                if cand.lower() not in _NON_SPEAKER_PREFIXES:
                    speaker = cand
                    text = pm.group("text").strip()
            else:
                text = cleaned

        if text:
            turns.append(
                TranscriptTurn(
                    timestamp_sec=sec,
                    timestamp_label=format_timestamp(sec) if sec is not None else None,
                    speaker=speaker,
                    text=text,
                )
            )
    return turns


def _parse_inline_timestamped(raw_text: str) -> list[TranscriptTurn]:
    turns: list[TranscriptTurn] = []
    for raw_line in raw_text.replace("\r\n", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _INLINE_SPEAKER_FIRST_RE.match(line) or _INLINE_TS_FIRST_RE.match(line)
        if m:
            sec = parse_timestamp_seconds(m.group("ts"))
            speaker = (m.group("speaker") or "").strip() or None
            text = _clean_plain_text(m.group("text"))
            if text:
                turns.append(
                    TranscriptTurn(
                        timestamp_sec=sec,
                        timestamp_label=format_timestamp(sec) if sec is not None else None,
                        speaker=speaker,
                        text=text,
                    )
                )
        elif turns:
            # Continuation line belonging to the current turn
            turns[-1].text = f"{turns[-1].text} {_clean_plain_text(line)}".strip()
    return turns


def _parse_plain_dialogue(raw_text: str) -> list[TranscriptTurn]:
    turns: list[TranscriptTurn] = []
    for raw_line in raw_text.replace("\r\n", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _PLAIN_TURN_RE.match(line)
        if m and m.group("speaker").strip().lower() not in _NON_SPEAKER_PREFIXES:
            speaker = m.group("speaker").strip()
            text = _clean_plain_text(m.group("text"))
            if text:
                turns.append(TranscriptTurn(speaker=speaker, text=text))
        elif turns:
            turns[-1].text = f"{turns[-1].text} {_clean_plain_text(line)}".strip()
    return turns


def _merge_consecutive_turns(turns: list[TranscriptTurn], max_gap_sec: int = 25) -> list[TranscriptTurn]:
    """Merge rapid consecutive turns from the same speaker within the verifier's ±30s window."""
    if not turns:
        return []
    merged: list[TranscriptTurn] = [turns[0].model_copy()]
    for turn in turns[1:]:
        prev = merged[-1]
        same_speaker = (prev.speaker or "").lower() == (turn.speaker or "").lower()
        within_gap = (
            prev.timestamp_sec is None
            or turn.timestamp_sec is None
            or (turn.timestamp_sec - prev.timestamp_sec) <= max_gap_sec
        )
        if same_speaker and within_gap and len(prev.text) + len(turn.text) < 900:
            prev.text = f"{prev.text} {turn.text}".strip()
        else:
            merged.append(turn.model_copy())
    return merged


def _identify_candidate_speaker(
    speakers: list[str],
    *,
    profile: CVProfile | None = None,
    me_speaker: str | None = None,
) -> str | None:
    if not speakers:
        return None
    if me_speaker:
        target = me_speaker.strip().lower()
        for sp in speakers:
            if sp.lower() == target or target in sp.lower():
                return sp

    # Match common self labels
    for sp in speakers:
        if sp.lower() in {"me", "candidate", "you", "myself"}:
            return sp

    # Match candidate name tokens from cv.yaml (ignoring titles like PhD)
    if profile and profile.name:
        clean_name = re.sub(r",?\s*(?:ph\.?d\.?|msc|bsc|dr\.?)\b", "", profile.name, flags=re.IGNORECASE)
        name_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z]{2,}", clean_name)]
        for sp in speakers:
            sp_low = sp.lower()
            if any(tok in sp_low for tok in name_tokens):
                return sp
    return None


def _render_turns(turns: list[TranscriptTurn], *, max_chars: int = 24000) -> str:
    lines: list[str] = []
    total = 0
    for turn in turns:
        prefix_parts: list[str] = []
        if turn.timestamp_label:
            prefix_parts.append(f"[{turn.timestamp_label}]")
        if turn.speaker:
            tag = f"{turn.speaker} (Candidate)" if turn.is_candidate else turn.speaker
            prefix_parts.append(f"{tag}:")
        line = f"{' '.join(prefix_parts)} {turn.text}".strip() if prefix_parts else turn.text
        sep = 1 if lines else 0
        remaining = max_chars - total - sep
        if remaining <= 0:
            break
        if len(line) > remaining:
            if not lines:
                lines.append(line[:remaining].rstrip())
            break
        lines.append(line)
        total += len(line) + sep
    return "\n".join(lines)


def ingest_interview_input(
    raw_text: str,
    *,
    source_label: str = "stdin",
    profile: CVProfile | None = None,
    me_speaker: str | None = None,
    max_chars: int = 24000,
) -> IngestedTranscript:
    """Auto-detect input tier (timestamped VTT/SRT, plain dialogue, or Wispr Flow recap) and compact."""
    cleaned_raw = raw_text.strip()
    if not cleaned_raw:
        raise ValueError("Interview input is empty.")

    original_chars = len(cleaned_raw)
    suffix = Path(source_label).suffix.lower() if source_label != "stdin" else ""

    # 1. Tier 1 — WebVTT / SRT or inline timestamped transcript
    vtt_turns = _parse_vtt_or_srt(cleaned_raw) if (suffix in {".vtt", ".srt"} or _CUE_TIME_RE.search(cleaned_raw)) else []
    inline_turns = [] if vtt_turns else _parse_inline_timestamped(cleaned_raw)

    tier: InputTier
    turns: list[TranscriptTurn] = []
    raw_turns: list[TranscriptTurn] = []
    confidence_caveat: str | None = None

    if len(vtt_turns) >= 2:
        tier = "timestamped_transcript"
        raw_turns = vtt_turns
        turns = _merge_consecutive_turns(vtt_turns)
    elif len(inline_turns) >= 2:
        tier = "timestamped_transcript"
        raw_turns = inline_turns
        turns = _merge_consecutive_turns(inline_turns)
    else:
        # 2. Tier 2 — Plain multi-speaker dialogue transcript (without timestamps)
        plain_turns = _parse_plain_dialogue(cleaned_raw)
        distinct_speakers = list(dict.fromkeys(t.speaker for t in plain_turns if t.speaker))
        if len(plain_turns) >= 3 and len(distinct_speakers) >= 2:
            tier = "plain_transcript"
            raw_turns = plain_turns
            turns = _merge_consecutive_turns(plain_turns)
        else:
            # 3. Tier 3 — Wispr Flow voice brain dump, AI summary, rough notes, or rejection email
            tier = "recap_or_summary"
            confidence_caveat = _RECAP_CAVEAT
            turns = [TranscriptTurn(text=cleaned_raw)]
            raw_turns = turns

    detected_speakers = list(dict.fromkeys(t.speaker for t in turns if t.speaker))
    candidate_speaker = _identify_candidate_speaker(
        detected_speakers,
        profile=profile,
        me_speaker=me_speaker,
    )
    if candidate_speaker:
        for turn in (*turns, *raw_turns):
            if turn.speaker:
                turn.is_candidate = turn.speaker == candidate_speaker

    if tier == "recap_or_summary":
        compacted = cleaned_raw[: min(max_chars, 12000)].strip()
    else:
        compacted = _render_turns(turns, max_chars=max_chars)

    return IngestedTranscript(
        input_tier=tier,
        source_label=source_label,
        turns=turns,
        raw_turns=raw_turns,
        compacted_text=compacted,
        original_chars=original_chars,
        compacted_chars=len(compacted),
        detected_speakers=detected_speakers,
        candidate_speaker=candidate_speaker,
        confidence_caveat=confidence_caveat,
    )
