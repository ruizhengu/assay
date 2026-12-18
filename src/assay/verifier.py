"""Adaptive deterministic verifier for debrief quotes, timestamps, odds, and CV story IDs."""

from __future__ import annotations

import re

from assay.models import (
    CVProfile,
    DebriefVerification,
    IngestedTranscript,
    LLMDebriefPayload,
)
from assay.transcript import parse_timestamp_seconds

_NORM_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def _normalize_for_match(text: str) -> str:
    s = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("…", " ").replace("...", " ")
    s = _PUNCT_RE.sub(" ", s.lower())
    return _NORM_WS_RE.sub(" ", s).strip()


def _quote_matches_text(quote: str, corpus_norm: str) -> bool:
    """Require strict contiguous normalized substring match (no cross-transcript word cherry-picking)."""
    q_norm = _normalize_for_match(quote)
    if not q_norm:
        return False
    return q_norm in corpus_norm


def _timestamp_matches_quote(
    quote: str,
    timestamp_str: str,
    ingested: IngestedTranscript,
    *,
    tolerance_sec: int = 30,
) -> bool:
    cited_sec = parse_timestamp_seconds(timestamp_str)
    if cited_sec is None:
        return False
    for turn in ingested.turns:
        if turn.timestamp_sec is None:
            continue
        if abs(turn.timestamp_sec - cited_sec) <= tolerance_sec:
            if _quote_matches_text(quote, _normalize_for_match(turn.text)):
                return True
    return False


def verify_debrief(
    payload: LLMDebriefPayload,
    ingested: IngestedTranscript,
    profile: CVProfile | None = None,
    *,
    repair_attempted: bool = False,
) -> DebriefVerification:
    """Deterministically verify debrief quotes, timestamps, odds bounds, and CV story citations."""
    violations: list[str] = []
    tier = ingested.input_tier
    corpus_norm = _normalize_for_match(
        " ".join(t.text for t in ingested.turns) if ingested.turns else ingested.compacted_text
    )

    if payload.pass_odds_low > payload.pass_odds_high:
        violations.append(
            f"Invalid pass_odds range: {payload.pass_odds_low} > {payload.pass_odds_high}."
        )

    # (label, evidence_quote, timestamp, require_quote_and_ts)
    items: list[tuple[str, str | None, str | None, bool]] = []
    for idx, r in enumerate(payload.rubric_scores, 1):
        items.append((f"rubric_scores[{idx}] ({r.dimension})", r.evidence_quote, r.timestamp, False))
    for idx, s in enumerate(payload.strengths, 1):
        items.append((f"strengths[{idx}]", s.evidence_quote, s.timestamp, tier == "timestamped_transcript"))
    for idx, c in enumerate(payload.critiques, 1):
        items.append((f"critiques[{idx}]", c.evidence_quote, c.timestamp, tier == "timestamped_transcript"))
    for idx, p in enumerate(payload.pattern_signals, 1):
        items.append((f"pattern_signals[{idx}] ({p.slug})", p.evidence_quote, None, False))

    checked_quotes = 0
    verified_quotes = 0

    for label, quote, ts, require_grounded in items:
        if tier in {"plain_transcript", "recap_or_summary"} and ts:
            violations.append(
                f"{label} cites timestamp '{ts}' but source tier '{tier}' has no timestamps."
            )

        has_quote = bool(quote and quote.strip())
        has_ts = bool(ts and ts.strip())

        if require_grounded and not has_quote:
            violations.append(
                f"{label} is missing an evidence_quote (required for timestamped transcripts)."
            )
            continue
        if require_grounded and not has_ts:
            violations.append(
                f"{label} is missing a timestamp (required for timestamped transcripts)."
            )
            continue

        if has_quote:
            assert quote is not None
            checked_quotes += 1
            if not _quote_matches_text(quote, corpus_norm):
                violations.append(
                    f"{label} quote not found in source text: \"{quote[:80]}\"."
                )
            elif tier == "timestamped_transcript" and has_ts:
                assert ts is not None
                if _timestamp_matches_quote(quote, ts, ingested):
                    verified_quotes += 1
                else:
                    violations.append(
                        f"{label} timestamp '{ts}' does not match any turn containing \"{quote[:60]}\"."
                    )
            else:
                verified_quotes += 1

    valid_ids = profile.evidence_ids if profile else set()
    for idx, sp in enumerate(payload.story_performance, 1):
        if sp.evidence_id not in valid_ids:
            violations.append(
                f"story_performance[{idx}] references unknown CV evidence_id '{sp.evidence_id}'; "
                f"valid IDs are {sorted(valid_ids)}."
            )

    return DebriefVerification(
        passed=len(violations) == 0,
        input_tier=tier,
        checked_quotes=checked_quotes,
        verified_quotes=verified_quotes,
        violations=violations,
        repair_attempted=repair_attempted,
    )
