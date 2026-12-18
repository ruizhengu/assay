"""60-Second Pre-Call Brief synthesizer combining recurring patterns, JD check gaps, and prior rounds."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from assay.llm.base import LLMClient, LLMError
from assay.models import (
    BriefStory,
    BriefTrap,
    CVProfile,
    DebriefReport,
    DiligenceReport,
    LLMBriefPayload,
    PreCallBrief,
    RoundType,
    StoredPattern,
    StoryStatSummary,
)

_ROUND_PREFERRED_CATEGORIES: dict[str, set[str]] = {
    "coding": {"debugging", "technical"},
    "system_design": {"design", "technical"},
    "hiring_manager": {"ownership", "communication", "preparation"},
    "behavioral": {"ownership", "communication"},
    "recruiter": {"communication", "preparation"},
    "general": set(),
}

_BRIEF_SYSTEM_PROMPT = """You are `assay`, writing a 60-second pre-call cheat sheet for a senior engineer about to join an interview.
Be ultra-scannable, concrete, and anti-slop. No motivational fluff.

Rules:
1. `top_traps` (max 3): pick the highest-risk recurring blind spots from `active_patterns` relevant to this round, with crisp 1-line `fix_cue` reminders.
2. `company_context` (max 4 bullets): distill the real role scope, comp/red flags, and CV gaps from `linked_check` (if provided).
3. `prior_round_intel` (max 5 bullets): synthesize concrete clues from `company_debriefs` ONLY (stack, team pain, next-round hints, prior critiques to correct). If `related_other_company_debriefs` is present, label any reference with that other company's name and NEVER attribute its role or stack to the target company.
4. `stories_to_deploy` (max 3): recommend ONLY real `evidence_id`s from `allowed_evidence_ids`, prioritizing high hit-rate stories that fit this company/round. If no CV is provided, return `[]`.
5. `questions_to_ask` (3 sharp questions): target unresolved unknowns from the JD check and prior rounds.

Return ONLY valid JSON:
{
  "headline": "1 punchy sentence framing the win condition for this specific call.",
  "top_traps": [{"pattern_slug": "slug or null", "trap": "what goes wrong", "fix_cue": "1-line rule to follow live"}],
  "company_context": ["concise bullet"],
  "prior_round_intel": ["concise bullet"],
  "stories_to_deploy": [{"evidence_id": "valid-id", "angle": "2-4 word angle", "why_now": "1 sentence linking to this call"}],
  "questions_to_ask": ["sharp question 1", "sharp question 2", "sharp question 3"]
}"""


@dataclass(frozen=True)
class BriefContext:
    company: str
    round_type: RoundType = "general"
    interviewer: str | None = None
    linked_check_id: str | None = None
    linked_check: DiligenceReport | None = None
    company_debriefs: list[DebriefReport] = field(default_factory=list)
    related_debriefs: list[DebriefReport] = field(default_factory=list)
    active_patterns: list[StoredPattern] = field(default_factory=list)
    story_stats: list[StoryStatSummary] = field(default_factory=list)
    profile: CVProfile | None = None


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _rank_patterns_for_round(patterns: list[StoredPattern], round_type: RoundType) -> list[StoredPattern]:
    preferred = _ROUND_PREFERRED_CATEGORIES.get(round_type, set())
    return sorted(
        patterns,
        key=lambda p: (p.category in preferred, p.occurrences, p.last_seen_at),
        reverse=True,
    )


def _select_debrief_inputs(
    ctx: BriefContext,
    *,
    max_company: int,
) -> tuple[list[DebriefReport], list[DebriefReport], str | None, list[str]]:
    used_company = ctx.company_debriefs[:max_company]
    used_related = ctx.related_debriefs[:2] if not used_company else []
    role_title = (
        ctx.linked_check.job.title
        if ctx.linked_check is not None
        else (used_company[0].role_title if used_company else None)
    )
    used_ids = [d.id for d in (*used_company, *used_related) if d.id]
    return used_company, used_related, role_title, used_ids


def build_deterministic_brief(ctx: BriefContext) -> PreCallBrief:
    """Assemble an instant offline 60-second pre-call brief directly from SQLite memory."""
    ranked_patterns = _rank_patterns_for_round(ctx.active_patterns, ctx.round_type)
    traps = [
        BriefTrap(pattern_slug=p.slug, trap=f"{p.title} (seen {p.occurrences}x)", fix_cue=p.fix_cue)
        for p in ranked_patterns[:3]
    ]

    used_company_debriefs, used_related_debriefs, role_title, used_ids = _select_debrief_inputs(
        ctx, max_company=3
    )

    company_ctx: list[str] = []
    if ctx.linked_check is not None:
        comp = ctx.linked_check.job.comp.display() if ctx.linked_check.job.comp else "Not disclosed"
        company_ctx.append(
            f"Pre-apply check: [{ctx.linked_check.verdict}] {ctx.linked_check.job.title} (Comp: {comp})."
        )
        if ctx.linked_check.role_reality:
            company_ctx.append(f"Role reality: {ctx.linked_check.role_reality}")
        for rf in ctx.linked_check.red_flags[:2]:
            company_ctx.append(f"Red flag ({rf.severity.upper()}): {rf.title} — {rf.detail}")
        for row in ctx.linked_check.fit_matrix:
            if row.status in {"gap", "partial"}:
                company_ctx.append(f"CV {row.status.upper()}: {row.requirement} — {row.evidence}")

    intel_lines: list[str] = []
    for d in used_company_debriefs:
        intel_lines.append(
            f"Prior {d.round_type} ({d.verdict}, {d.pass_odds_low}–{d.pass_odds_high}%): {d.committee_summary}"
        )
        for item in d.interviewer_intel.tech_stack[:3]:
            intel_lines.append(f"Stack clue: {item}")
        for item in d.interviewer_intel.team_pain[:2]:
            intel_lines.append(f"Team pain: {item}")
        for item in d.interviewer_intel.next_round_clues[:2]:
            intel_lines.append(f"Next-round clue: {item}")

    for rel in used_related_debriefs:
        intel_lines.append(
            f"Related mention in {rel.company} ({rel.round_type}): {rel.committee_summary}"
        )

    stories: list[BriefStory] = []
    valid_ids = ctx.profile.evidence_ids if ctx.profile else set()
    for st in sorted(ctx.story_stats, key=lambda s: (s.hit_rate, s.total), reverse=True):
        if st.evidence_id not in valid_ids:
            continue
        stories.append(
            BriefStory(
                evidence_id=st.evidence_id,
                angle=f"Hit-rate {st.hit_rate:.0%} ({st.landed}L/{st.mixed}M/{st.flat}F)",
                why_now="Proven high-signal story from prior debriefs.",
            )
        )
        if len(stories) >= 3:
            break

    questions = list(ctx.linked_check.recruiter_questions[:3]) if ctx.linked_check else []

    headline = (
        f"60-second brief for {ctx.company}"
        + (f" ({role_title})" if role_title else "")
        + f" — {ctx.round_type} round"
        + (f" with {ctx.interviewer}" if ctx.interviewer else "")
        + "."
    )

    return PreCallBrief(
        company=ctx.company,
        role_title=role_title,
        round_type=ctx.round_type,
        interviewer=ctx.interviewer,
        headline=headline,
        top_traps=traps,
        company_context=company_ctx[:5],
        prior_round_intel=intel_lines[:6],
        stories_to_deploy=stories,
        questions_to_ask=questions,
        source_check_id=ctx.linked_check_id,
        source_debrief_ids=used_ids,
    )


def generate_brief(
    ctx: BriefContext,
    *,
    llm: LLMClient | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> PreCallBrief:
    """Generate a tailored 60-second pre-call brief (deterministic when llm is None)."""
    if llm is None:
        return build_deterministic_brief(ctx)

    used_company_debriefs, used_related_debriefs, role_title, used_ids = _select_debrief_inputs(
        ctx, max_company=4
    )

    payload_ctx: dict[str, Any] = {
        "company": ctx.company,
        "round_type": ctx.round_type,
        "interviewer": ctx.interviewer,
        "active_patterns": [
            {
                "slug": p.slug,
                "title": p.title,
                "category": p.category,
                "occurrences": p.occurrences,
                "fix_cue": p.fix_cue,
            }
            for p in _rank_patterns_for_round(ctx.active_patterns, ctx.round_type)[:8]
        ],
        "story_hit_rates": [s.model_dump(mode="json") for s in ctx.story_stats[:8]],
    }
    if ctx.linked_check is not None:
        payload_ctx["linked_check"] = {
            "role": ctx.linked_check.job.title,
            "verdict": ctx.linked_check.verdict,
            "comp": ctx.linked_check.job.comp.display() if ctx.linked_check.job.comp else None,
            "role_reality": ctx.linked_check.role_reality,
            "red_flags": [{"title": r.title, "detail": r.detail} for r in ctx.linked_check.red_flags[:4]],
            "fit_matrix": [r.model_dump(mode="json") for r in ctx.linked_check.fit_matrix[:5]],
        }
    if used_company_debriefs:
        payload_ctx["company_debriefs"] = [
            {
                "company": d.company,
                "round_type": d.round_type,
                "verdict": d.verdict,
                "outcome": d.outcome,
                "summary": d.committee_summary,
                "critiques": [c.point for c in d.critiques[:4]],
                "interviewer_intel": d.interviewer_intel.model_dump(mode="json"),
            }
            for d in used_company_debriefs
        ]
    if used_related_debriefs:
        payload_ctx["related_other_company_debriefs"] = [
            {
                "company": d.company,
                "round_type": d.round_type,
                "summary": d.committee_summary,
            }
            for d in used_related_debriefs
        ]
    if ctx.profile is not None:
        payload_ctx["allowed_evidence_ids"] = sorted(ctx.profile.evidence_ids)
        payload_ctx["experience"] = [e.model_dump(mode="json", exclude_none=True) for e in ctx.profile.experience]
        payload_ctx["projects"] = [p.model_dump(mode="json", exclude_none=True) for p in ctx.profile.projects]

    user_prompt = "## Pre-Call Memory Context\n" + _compact_json(payload_ctx)
    raw = llm.complete_json(
        system=_BRIEF_SYSTEM_PROMPT,
        user=user_prompt,
        reasoning_effort="low",
        on_progress=on_progress,
    )
    try:
        parsed = LLMBriefPayload.model_validate(raw)
    except ValidationError as exc:
        recovery = (
            f"{user_prompt}\n\n## Schema Recovery\nPrevious JSON failed validation:\n{exc}\n"
            f"Previous output:\n{json.dumps(raw)[:3000]}\nReturn valid JSON matching the schema."
        )
        raw_retry = llm.complete_json(
            system=_BRIEF_SYSTEM_PROMPT,
            user=recovery,
            reasoning_effort="low",
            on_progress=on_progress,
        )
        try:
            parsed = LLMBriefPayload.model_validate(raw_retry)
        except ValidationError as exc2:
            raise LLMError(f"Brief output failed schema validation twice: {exc2}") from exc2

    # Never emit hallucinated CV story IDs (when profile is None, valid_ids is empty -> [])
    valid_ids = ctx.profile.evidence_ids if ctx.profile else set()
    stories = [s for s in parsed.stories_to_deploy if s.evidence_id in valid_ids]

    return PreCallBrief(
        company=ctx.company,
        role_title=role_title,
        round_type=ctx.round_type,
        interviewer=ctx.interviewer,
        headline=parsed.headline,
        top_traps=parsed.top_traps[:3],
        company_context=parsed.company_context[:5],
        prior_round_intel=parsed.prior_round_intel[:6],
        stories_to_deploy=stories[:3],
        questions_to_ask=parsed.questions_to_ask[:3],
        source_check_id=ctx.linked_check_id,
        source_debrief_ids=used_ids,
        provider_used=llm.provider,
        model_used=llm.model,
    )
