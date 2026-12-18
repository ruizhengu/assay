"""Hiring-committee post-interview debrief engine with anti-sycophancy verification."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from assay.llm.base import LLMClient, LLMError
from assay.models import (
    CVProfile,
    DebriefReport,
    DiligenceReport,
    IngestedTranscript,
    LLMDebriefPayload,
    RoundType,
    StoredPattern,
)
from assay.verifier import verify_debrief

_ROUND_RUBRICS: dict[str, str] = {
    "recruiter": (
        "Evaluate: 60-sec pitch sharpness, role/leveling alignment, comp/timeline probing, "
        "and whether candidate avoided oversharing or red-flag answers."
    ),
    "coding": (
        "Evaluate: problem clarification before coding, debugging discipline (reading full tracebacks vs guessing), "
        "edge-case/testing rigor, autonomy vs interviewer nudges needed, and code clarity."
    ),
    "system_design": (
        "Evaluate: requirements & scale scoping, failure modes & bottlenecks, concrete numbers/tradeoffs, "
        "API/data-model clarity, and pragmatism vs over-engineering."
    ),
    "hiring_manager": (
        "Evaluate: ownership vs vague 'we', concrete shipped metrics, handling ambiguity/conflict, "
        "product judgment, and seniority calibration."
    ),
    "behavioral": (
        "Evaluate: structured concrete stories, personal ownership, measurable outcomes, self-awareness, "
        "and signal depth without rambling."
    ),
    "general": (
        "Auto-detect round_type from content and evaluate technical/role substance, communication precision, "
        "ownership, and seniority signal."
    ),
}

_DEBRIEF_SYSTEM_PROMPT = """You are `assay`, a brutally honest, anti-sycophancy hiring-committee analyst.
Write the exact blunt scorecard an interviewer would log in Ashby or Lever 10 minutes after hanging up.

Hard rules:
1. NEVER flatter or pad with generic praise ("Great job!", "Try STAR format"). Be specific, calibrated, and direct.
2. Respect `input_tier`:
   - `timestamped_transcript`: Every item in `strengths` and `critiques` MUST include a short VERBATIM `evidence_quote` copied directly from the transcript AND its exact `timestamp` (e.g. "12:34").
   - `plain_transcript`: Every `evidence_quote` MUST be a short VERBATIM substring from the transcript. Set `timestamp` to `null`.
   - `recap_or_summary`: Source is a user voice recap (e.g. Wispr Flow), AI summary, or rejection email. Set ALL `timestamp` fields to `null`. Do NOT invent dialogue quotes; only set `evidence_quote` to an exact short phrase from the user's text or `null`.
3. `pass_odds_low` and `pass_odds_high`: grounded percentage band (e.g. 40 to 55, low <= high) calibrated to actual performance and level bar.
4. `interviewer_intel`: extract every concrete clue the interviewer revealed about real team pain, tech stack, next round format, hidden priorities, and comp/leveling.
5. `story_performance`: ONLY include stories/projects/roles from `allowed_evidence_ids` that the candidate actually discussed in this call. If no CV is provided or none were discussed, return `[]`.
6. `pattern_signals`: extract 1–3 concrete, repeatable candidate blind spots observed in this call (with an actionable 1-line `fix_cue`). If a flaw matches an entry in `existing_active_patterns`, REUSE its exact `slug` so occurrences compound.

Return ONLY valid JSON matching this schema:
{
  "verdict": "STRONG_HIRE | HIRE | LEAN_HIRE | LEAN_NO_HIRE | NO_HIRE",
  "round_type": "recruiter | coding | system_design | hiring_manager | behavioral | general",
  "calibrated_level": "e.g. Mid | Senior | Staff (with brief rationale)",
  "pass_odds_low": 45,
  "pass_odds_high": 60,
  "committee_summary": "2–3 blunt sentences summarizing the Ashby/Lever scorecard.",
  "rubric_scores": [
    {"dimension": "short name", "rating": "strong | solid | mixed | weak", "note": "1 concise sentence", "evidence_quote": "verbatim quote or null", "timestamp": "MM:SS or null"}
  ],
  "strengths": [
    {"point": "specific strength", "evidence_quote": "verbatim quote or null", "timestamp": "MM:SS or null"}
  ],
  "critiques": [
    {"point": "specific gap or mistake", "evidence_quote": "verbatim quote or null", "timestamp": "MM:SS or null"}
  ],
  "interviewer_intel": {
    "team_pain": ["concrete pain point revealed"],
    "tech_stack": ["specific tools/frameworks mentioned"],
    "next_round_clues": ["format, topics, or interviewer clues for next round"],
    "hidden_priorities": ["what they actually care about most"],
    "comp_or_level_clues": ["any leveling, band, or timeline clues"]
  },
  "story_performance": [
    {"evidence_id": "valid-id-from-cv", "result": "landed | mixed | flat", "note": "how the interviewer reacted"}
  ],
  "pattern_signals": [
    {"slug": "kebab-case-slug", "title": "short pattern label", "category": "communication | technical | debugging | design | ownership | preparation | other", "fix_cue": "1-line pre-call action cue", "evidence_quote": "verbatim quote or null"}
  ]
}"""


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _build_debrief_prompt(
    ingested: IngestedTranscript,
    *,
    company: str,
    role_title: str | None,
    round_type: RoundType | None,
    linked_check: DiligenceReport | None,
    profile: CVProfile | None,
    active_patterns: list[StoredPattern],
) -> str:
    meta: dict[str, Any] = {
        "company": company,
        "role_title": role_title or (linked_check.job.title if linked_check else None),
        "requested_round_type": round_type or "auto",
        "rubric_focus": _ROUND_RUBRICS.get(round_type or "general", _ROUND_RUBRICS["general"]),
        "input_tier": ingested.input_tier,
        "detected_speakers": ingested.detected_speakers,
        "candidate_speaker": ingested.candidate_speaker,
    }
    sections = ["## Interview Metadata\n" + _compact_json({k: v for k, v in meta.items() if v is not None})]

    if linked_check is not None:
        check_ctx = {
            "jd_title": linked_check.job.title,
            "comp": linked_check.job.comp.display() if linked_check.job.comp else None,
            "role_reality": linked_check.role_reality,
            "gaps": [
                {"req": r.requirement, "status": r.status, "evidence": r.evidence}
                for r in linked_check.fit_matrix
                if r.status in {"gap", "partial"}
            ],
        }
        sections.append("## Linked Pre-Apply Check Context\n" + _compact_json(check_ctx))

    if active_patterns:
        pat_ctx = [
            {"slug": p.slug, "title": p.title, "occurrences": p.occurrences, "fix_cue": p.fix_cue}
            for p in active_patterns[:10]
        ]
        sections.append("## Existing Active Failure Patterns (reuse slug if repeated)\n" + _compact_json(pat_ctx))

    if profile is not None:
        cv_ctx = {
            "name": profile.name,
            "allowed_evidence_ids": sorted(profile.evidence_ids),
            "experience": [e.model_dump(mode="json", exclude_none=True) for e in profile.experience],
            "projects": [p.model_dump(mode="json", exclude_none=True) for p in profile.projects],
        }
        sections.append("## Candidate CV Evidence\n" + _compact_json(cv_ctx))

    sections.append(f"## Interview Source ({ingested.input_tier})\n{ingested.compacted_text}")
    return "\n\n".join(sections)


def analyze_debrief(
    ingested: IngestedTranscript,
    *,
    company: str,
    llm: LLMClient,
    role_title: str | None = None,
    round_type: RoundType | None = None,
    linked_check_id: str | None = None,
    linked_check: DiligenceReport | None = None,
    profile: CVProfile | None = None,
    active_patterns: list[StoredPattern] | None = None,
    deep: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> DebriefReport:
    """Analyze a post-interview transcript/recap into a citation-verified Hiring Committee Scorecard."""
    user_prompt = _build_debrief_prompt(
        ingested,
        company=company,
        role_title=role_title,
        round_type=round_type,
        linked_check=linked_check,
        profile=profile,
        active_patterns=active_patterns or [],
    )
    effort = None if deep else "low"

    raw_payload = llm.complete_json(
        system=_DEBRIEF_SYSTEM_PROMPT,
        user=user_prompt,
        reasoning_effort=effort,
        on_progress=on_progress,
    )

    try:
        parsed = LLMDebriefPayload.model_validate(raw_payload)
    except ValidationError as exc:
        recovery_prompt = (
            f"{user_prompt}\n\n"
            f"## Schema Recovery\n"
            f"Your previous JSON failed schema validation:\n{exc}\n\n"
            f"Previous output:\n{json.dumps(raw_payload)[:4000]}\n\n"
            "Return corrected JSON analyzing the interview above strictly matching the schema."
        )
        raw_retry = llm.complete_json(
            system=_DEBRIEF_SYSTEM_PROMPT,
            user=recovery_prompt,
            reasoning_effort=effort,
            on_progress=on_progress,
        )
        try:
            parsed = LLMDebriefPayload.model_validate(raw_retry)
        except ValidationError as exc2:
            raise LLMError(f"Debrief output failed schema validation twice: {exc2}") from exc2

    verification = verify_debrief(parsed, ingested, profile=profile, repair_attempted=False)
    if not verification.passed:
        repair_prompt = (
            f"{user_prompt}\n\n"
            "## Verification Repair\n"
            "Your previous debrief had deterministic citation/grounding violations:\n"
            f"{_compact_json(verification.violations)}\n\n"
            f"Previous JSON:\n{parsed.model_dump_json()}\n\n"
            "Fix EVERY violation using ONLY exact verbatim quotes/timestamps present in the Interview Source "
            "above (or null timestamps for non-timestamped tiers) and ONLY valid allowed_evidence_ids. "
            "Return the complete corrected JSON object."
        )
        try:
            fixed_raw = llm.complete_json(
                system=_DEBRIEF_SYSTEM_PROMPT,
                user=repair_prompt,
                reasoning_effort="low",
                on_progress=on_progress,
            )
            parsed = LLMDebriefPayload.model_validate(fixed_raw)
        except (LLMError, ValidationError):
            pass
        verification = verify_debrief(parsed, ingested, profile=profile, repair_attempted=True)

    # Ensure odds range stays well-ordered even if repair failed
    odds_low = min(parsed.pass_odds_low, parsed.pass_odds_high)
    odds_high = max(parsed.pass_odds_low, parsed.pass_odds_high)

    # Filter out any residual ungrounded story IDs before persisting stats
    valid_ids = profile.evidence_ids if profile else set()
    clean_stories = [sp for sp in parsed.story_performance if sp.evidence_id in valid_ids]

    return DebriefReport(
        company=company,
        role_title=role_title or (linked_check.job.title if linked_check else None),
        round_type=round_type or parsed.round_type,
        input_tier=ingested.input_tier,
        confidence_caveat=ingested.confidence_caveat,
        linked_check_id=linked_check_id,
        verdict=parsed.verdict,
        calibrated_level=parsed.calibrated_level,
        pass_odds_low=odds_low,
        pass_odds_high=odds_high,
        committee_summary=parsed.committee_summary,
        rubric_scores=parsed.rubric_scores,
        strengths=parsed.strengths,
        critiques=parsed.critiques,
        interviewer_intel=parsed.interviewer_intel,
        story_performance=clean_stories,
        pattern_signals=parsed.pattern_signals,
        verification=verification,
        provider_used=llm.provider,
        model_used=llm.model,
        personalized=profile is not None,
    )
