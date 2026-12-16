"""Deterministic anti-slop linter and CV evidence citation grounder."""

from __future__ import annotations

import re

from assay.models import CVProfile, SlopAudit, TalkingPoint

BUILTIN_SLOP_PHRASES: tuple[str, ...] = (
    "passionate about",
    "thrilled to",
    "excited to apply",
    "excited about the opportunity",
    "deeply resonates",
    "fast-paced environment",
    "hit the ground running",
    "leverage",
    "synergy",
    "synergies",
    "results-driven",
    "proven track record",
    "spearheaded",
    "delve",
    "tapestry",
    "testament to",
    "game-changer",
    "cutting-edge",
    "wear many hats",
    "thought leader",
    "unique blend",
    "aligns seamlessly",
    "humbled to",
    "rockstar",
    "ninja",
    "guru",
    "dynamic team",
    "move the needle",
    "unlock value",
    "next-level",
    "world-class",
    "foster innovation",
)

STARTER_BANNED_PHRASES: tuple[str, ...] = (
    "passionate about",
    "thrilled to",
    "excited to apply",
    "fast-paced environment",
    "hit the ground running",
    "leverage",
    "synergy",
    "results-driven",
    "spearheaded",
    "delve",
    "cutting-edge",
    "game-changer",
)


def merged_banned_phrases(profile: CVProfile | None) -> list[str]:
    seen: set[str] = set()
    phrases: list[str] = []
    for raw in (*BUILTIN_SLOP_PHRASES, *(profile.voice.banned_phrases if profile else ())):
        norm = raw.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            phrases.append(norm)
    return phrases


def find_slop_phrases(text: str, banned: list[str]) -> list[str]:
    hits: list[str] = []
    for phrase in banned:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
        if pattern.search(text):
            hits.append(phrase)
    return hits


def audit_talking_points(
    talking_points: list[TalkingPoint],
    profile: CVProfile | None,
    *,
    repair_attempted: bool = False,
) -> SlopAudit:
    """Audit LLM-generated talking points for banned AI slop, em-dash spam, and hallucinated citations."""
    violations: list[str] = []
    banned = merged_banned_phrases(profile)
    valid_ids = profile.evidence_ids if profile else set()

    for idx, tp in enumerate(talking_points, start=1):
        combined = f"{tp.angle} {tp.text}"
        phrase_hits = find_slop_phrases(combined, banned)
        for hit in phrase_hits:
            violations.append(f"Point #{idx} contains banned slop phrase '{hit}'.")

        em_dash_count = tp.text.count("—") + tp.text.count(" -- ")
        if em_dash_count > 1:
            violations.append(f"Point #{idx} has excessive em-dash chaining ({em_dash_count} em-dashes).")

        if tp.cited_evidence_ids:
            unknown = [cid for cid in tp.cited_evidence_ids if cid not in valid_ids]
            if unknown:
                violations.append(
                    f"Point #{idx} cites unknown evidence ID(s) {unknown}; valid IDs are {sorted(valid_ids)}."
                )
        elif valid_ids:
            violations.append(
                f"Point #{idx} is missing cited_evidence_ids (must cite at least one real ID from cv.yaml)."
            )

    return SlopAudit(
        passed=len(violations) == 0,
        violations=violations,
        repair_attempted=repair_attempted,
    )
