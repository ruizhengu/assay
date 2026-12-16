"""Orchestrates JD distillation, deterministic BS signals, structured LLM diligence, and anti-slop repair."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from assay.distill import distill_jd
from assay.llm.base import LLMClient, LLMError
from assay.models import (
    CVProfile,
    DeterministicSignals,
    DiligenceReport,
    JobPosting,
    LLMAnalysisPayload,
    RedFlagItem,
    SlopAudit,
    TalkingPoint,
)
from assay.slop import audit_talking_points, merged_banned_phrases

_FAST_SYSTEM_PROMPT = """You are `assay`, a blunt, anti-slop pre-apply job diligence analyst for senior engineers.
Decide fast whether this posting is worth applying to. Be terse, concrete, and never flattering.

Rules:
1. Respect verified pre-computed signals; do NOT repeat a missing-comp flag if already listed.
2. `role_reality`: 1–2 blunt sentences on what the job actually is beneath the title (catch disguised marketing, support, glue, or maintenance roles).
3. `red_flags`: at most 3 highest-signal red flags, 1 sentence each, anchored to a short verbatim quote from the JD when possible.
4. When a candidate CV is provided:
   - Weigh BOTH role legitimacy and CV fit for `verdict` (`GO`, `MAYBE`, `SKIP`).
   - `fit_matrix`: up to 4 core requirements mapped to `strong` | `partial` | `gap` with crisp evidence or honest gaps.
5. When NO CV is provided: set `fit_matrix` to `[]` and judge `verdict` on posting legitimacy/quality.

Return ONLY valid JSON:
{
  "verdict": "GO | MAYBE | SKIP",
  "confidence": "high | medium | low",
  "tldr": "1–2 blunt sentences explaining the verdict.",
  "role_reality": "1–2 concrete sentences on the actual day-to-day work.",
  "red_flags": [
    {"severity": "warn | red", "title": "short label", "detail": "1 concise sentence", "evidence_quote": "short verbatim JD quote or null"}
  ],
  "dealbreaker_hits": ["candidate dealbreaker hit, if any"],
  "fit_matrix": [
    {"requirement": "core requirement", "status": "strong | partial | gap", "evidence": "short CV proof or gap"}
  ]
}"""


_DEEP_SYSTEM_PROMPT = """You are `assay`, a brutally honest, anti-slop career diligence analyst for senior engineers.
Your job is to protect the candidate's time: expose disguised roles, vague leveling, hidden traps, and mismatches BEFORE they apply.

Hard rules:
1. NEVER flatter the company or the candidate. Be direct, skeptical, and concrete.
2. Anchor every red flag to a SHORT VERBATIM QUOTE from the job description when possible. Do not invent complaints not supported by the JD or verified signals.
3. Respect verified pre-computed signals (posting age, comp band, flags) — do not contradict them or repeat missing-comp flags already listed.
4. For `role_reality`: translate marketing fluff into what the day-to-day job actually appears to be.
5. When a candidate CV is provided:
   - Evaluate BOTH role quality AND CV alignment honestly. A legit role that mismatches the candidate's experience or hits a hard dealbreaker should be `SKIP` or `MAYBE`.
   - `fit_matrix` (4–6 rows): map the JD's real requirements to `strong`, `partial`, or `gap` citing actual evidence from the CV — call out real gaps bluntly.
   - `talking_points` (3–4 items): write voice-locked, zero-slop talking points connecting specific shipped work/metrics in the CV to this role's real problems. EVERY talking point MUST cite one or more valid `cited_evidence_ids` from the candidate's CV. NEVER use any banned phrase, NEVER use more than 1 em-dash per point, and NEVER invent metrics.
6. When NO candidate CV is provided:
   - Set `fit_matrix` and `talking_points` to empty lists `[]`.
   - Judge `verdict` purely on posting quality/legitimacy.
7. `recruiter_questions` (3 sharp questions): ask about real unknowns (actual leveling, equity/funding runway, reporting line, day-to-day split, interview loop).

Return ONLY valid JSON matching this exact schema:
{
  "verdict": "GO | MAYBE | SKIP",
  "confidence": "high | medium | low",
  "tldr": "1–2 blunt sentences explaining the verdict.",
  "role_reality": "2–3 concrete sentences on what this job actually is beneath the title.",
  "comp_and_stage": "1–2 sentences on comp transparency, leveling spread, and company/stage clues.",
  "red_flags": [
    {"severity": "warn | red", "title": "short label", "detail": "why it matters", "evidence_quote": "verbatim JD quote or null"}
  ],
  "dealbreaker_hits": ["plain description of any candidate dealbreaker violated"],
  "fit_matrix": [
    {"requirement": "core JD requirement", "status": "strong | partial | gap", "evidence": "specific CV proof or honest gap"}
  ],
  "talking_points": [
    {"angle": "2–4 word topic", "text": "2–3 punchy anti-slop sentences with real numbers", "cited_evidence_ids": ["valid-id-from-cv"]}
  ],
  "recruiter_questions": ["sharp question 1", "sharp question 2", "sharp question 3"]
}"""


_REPAIR_SYSTEM_PROMPT = """You are fixing anti-slop or citation violations in candidate talking points.
Rewrite ONLY the `talking_points` array so every violation is resolved.
Rules:
- Keep each talking point concrete, plainspoken, and grounded in the candidate's real metrics.
- Use ZERO banned phrases.
- Use at most 1 em-dash (—) per talking point (prefer periods or commas).
- Every talking point MUST include at least one valid `cited_evidence_ids` from the allowed list.
Return ONLY valid JSON: {"talking_points": [{"angle": "...", "text": "...", "cited_evidence_ids": ["..."]}]}"""


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _serialize_cv_evidence(profile: CVProfile) -> dict[str, Any]:
    return {
        "experience": [e.model_dump(mode="json", exclude_none=True) for e in profile.experience],
        "projects": [p.model_dump(mode="json", exclude_none=True) for p in profile.projects],
    }


def _build_user_prompt(
    job: JobPosting,
    signals: DeterministicSignals,
    profile: CVProfile | None,
    *,
    deep: bool = False,
) -> str:
    sections: list[str] = []

    job_meta = {
        "company": job.company,
        "title": job.title,
        "source_ats": job.source_ats,
        "location": job.location,
        "workplace_type": job.workplace_type,
        "department": job.department,
        "employment_type": job.employment_type,
        "comp": job.comp.display() if job.comp else "Not disclosed",
        "age_days": signals.age_days,
    }
    if deep and job.raw_metadata.get("board_total_openings") is not None:
        job_meta["board_total_openings"] = job.raw_metadata["board_total_openings"]

    sections.append("## Job Metadata\n" + _compact_json({k: v for k, v in job_meta.items() if v is not None}))

    sig_payload: dict[str, Any] = {
        "flags": [f.model_dump(mode="json", exclude_none=True) for f in signals.flags],
    }
    if deep and signals.top_siblings:
        sig_payload["top_sibling_roles"] = [
            {"title": s.title, "comp": s.comp_summary, "reason": s.match_reason}
            for s in signals.top_siblings
        ]
    sections.append("## Verified Signals\n" + _compact_json(sig_payload))

    distilled = distill_jd(job.description_text, max_chars=12000 if deep else 4000)
    sections.append(f"## Job Description\n{distilled.text}")

    if profile is not None:
        cv_payload: dict[str, Any] = {
            "headline": profile.headline,
            "location": profile.location,
            "work_authorization": profile.work_authorization,
            "constraints": profile.constraints.model_dump(mode="json", exclude_none=True),
            "skills": profile.skills,
            **_serialize_cv_evidence(profile),
        }
        if deep:
            cv_payload["name"] = profile.name
            cv_payload["allowed_evidence_ids"] = sorted(profile.evidence_ids)
            cv_payload["voice"] = {
                "tone": profile.voice.tone,
                "style_rules": profile.voice.style_rules,
                "banned_phrases": merged_banned_phrases(profile),
            }
        sections.append("## Candidate CV\n" + _compact_json(cv_payload))
    else:
        sections.append("## Candidate CV\nNone (JD-only triage).")

    return "\n\n".join(sections)


def _signals_to_red_flags(signals: DeterministicSignals) -> tuple[list[RedFlagItem], set[str]]:
    items: list[RedFlagItem] = []
    seen_categories: set[str] = set()
    for f in signals.flags:
        if f.severity not in {"warn", "red"}:
            continue
        items.append(
            RedFlagItem(
                severity=f.severity,
                title=f.code.replace("_", " ").title(),
                detail=f.summary,
                evidence_quote=f.evidence_quote,
            )
        )
        seen_categories.add(f.category)
    return items, seen_categories


def _merge_red_flags(
    signals: DeterministicSignals,
    llm_flags: list[RedFlagItem],
    *,
    max_llm_flags: int | None = None,
) -> list[RedFlagItem]:
    merged, seen_categories = _signals_to_red_flags(signals)
    added = 0

    for lf in llm_flags:
        low = f"{lf.title} {lf.detail}".lower()
        if "comp" in seen_categories and any(
            k in low
            for k in (
                "no compensation",
                "compensation not disclosed",
                "comp not disclosed",
                "salary not disclosed",
                "missing compensation",
                "no salary",
            )
        ):
            continue
        merged.append(lf)
        added += 1
        if max_llm_flags is not None and added >= max_llm_flags:
            break

    return merged


def build_deterministic_report(
    job: JobPosting,
    signals: DeterministicSignals,
    profile: CVProfile | None = None,
    cv_source: str | None = None,
    *,
    deep: bool = False,
) -> DiligenceReport:
    """Build an offline/zero-LLM diligence report purely from deterministic signals."""
    red_flags, _ = _signals_to_red_flags(signals)
    dealbreakers = [f.summary for f in signals.flags if f.category == "dealbreaker"]

    red_count = sum(1 for f in red_flags if f.severity == "red")
    warn_count = sum(1 for f in red_flags if f.severity == "warn")
    comp_text = job.comp.display() if job.comp else "Not disclosed"
    age_text = f"{signals.age_days}d old" if signals.age_days is not None else "age unknown"

    tldr = (
        f"Deterministic scan complete ({red_count} red flag(s), {warn_count} warning(s); "
        f"comp: {comp_text}; posting: {age_text}). "
        "Run without --no-llm for full role-reality analysis and CV fit matrix."
    )

    return DiligenceReport(
        mode="deep" if deep else "fast",
        verdict="SCAN_ONLY",
        confidence="medium",
        tldr=tldr,
        comp_and_stage=f"Comp: {comp_text}. Source: {job.source_ats}." if deep else "",
        red_flags=red_flags,
        dealbreaker_hits=dealbreakers,
        slop_audit=SlopAudit(passed=True),
        job=job,
        signals=signals,
        personalized=profile is not None,
        cv_source=cv_source,
    )


def analyze_job(
    job: JobPosting,
    signals: DeterministicSignals,
    *,
    profile: CVProfile | None = None,
    llm: LLMClient | None = None,
    cv_source: str | None = None,
    deep: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> DiligenceReport:
    """Run fast triage (default) or deep prep (--deep) diligence analysis."""
    if llm is None:
        return build_deterministic_report(job, signals, profile=profile, cv_source=cv_source, deep=deep)

    system_prompt = _DEEP_SYSTEM_PROMPT if deep else _FAST_SYSTEM_PROMPT
    user_prompt = _build_user_prompt(job, signals, profile, deep=deep)
    effort = None if deep else "low"

    raw_payload = llm.complete_json(
        system=system_prompt,
        user=user_prompt,
        reasoning_effort=effort,
        on_progress=on_progress,
    )

    try:
        parsed = LLMAnalysisPayload.model_validate(raw_payload)
    except ValidationError as exc:
        repair_user = (
            f"{user_prompt}\n\n"
            f"## Schema Recovery\n"
            f"Your previous JSON failed schema validation:\n{exc}\n\n"
            f"Previous output:\n{json.dumps(raw_payload)[:4000]}\n\n"
            "Return corrected JSON analyzing the job posting and candidate above, matching the schema strictly."
        )
        raw_retry = llm.complete_json(
            system=system_prompt,
            user=repair_user,
            reasoning_effort=effort,
            on_progress=on_progress,
        )
        try:
            parsed = LLMAnalysisPayload.model_validate(raw_retry)
        except ValidationError as exc2:
            raise LLMError(f"LLM output failed schema validation twice: {exc2}") from exc2

    # Only run talking-point slop audit & repair in deep mode when talking points exist
    audit = SlopAudit(passed=True)
    talking_points = parsed.talking_points if (deep and profile is not None) else []
    if deep and profile is not None and talking_points:
        audit = audit_talking_points(talking_points, profile, repair_attempted=False)
        if not audit.passed:
            repair_prompt = _compact_json(
                {
                    "violations": audit.violations,
                    "job": {
                        "company": job.company,
                        "title": job.title,
                        "role_reality": parsed.role_reality,
                    },
                    "allowed_evidence_ids": sorted(profile.evidence_ids),
                    **_serialize_cv_evidence(profile),
                    "banned_phrases": merged_banned_phrases(profile),
                    "voice_tone": profile.voice.tone,
                    "voice_style_rules": profile.voice.style_rules,
                    "current_talking_points": [
                        tp.model_dump(mode="json") for tp in talking_points
                    ],
                }
            )
            try:
                fixed_raw = llm.complete_json(
                    system=_REPAIR_SYSTEM_PROMPT,
                    user=repair_prompt,
                    reasoning_effort="low",
                    on_progress=on_progress,
                )
                fixed_list = fixed_raw.get("talking_points")
                if isinstance(fixed_list, list):
                    talking_points = [TalkingPoint.model_validate(item) for item in fixed_list]
            except (LLMError, ValidationError):
                pass
            audit = audit_talking_points(talking_points, profile, repair_attempted=True)

    dealbreakers = list(
        dict.fromkeys(
            [
                *(f.summary for f in signals.flags if f.category == "dealbreaker"),
                *parsed.dealbreaker_hits,
            ]
        )
    )

    fit_rows = parsed.fit_matrix[:4] if (not deep and profile is not None) else (parsed.fit_matrix if profile is not None else [])

    return DiligenceReport(
        mode="deep" if deep else "fast",
        verdict=parsed.verdict,
        confidence=parsed.confidence,
        tldr=parsed.tldr,
        role_reality=parsed.role_reality,
        comp_and_stage=parsed.comp_and_stage if deep else "",
        red_flags=_merge_red_flags(signals, parsed.red_flags, max_llm_flags=None if deep else 3),
        dealbreaker_hits=dealbreakers,
        fit_matrix=fit_rows,
        talking_points=talking_points,
        recruiter_questions=parsed.recruiter_questions if deep else [],
        slop_audit=audit,
        job=job,
        signals=signals,
        provider_used=llm.provider,
        model_used=llm.model,
        personalized=profile is not None,
        cv_source=cv_source,
    )
