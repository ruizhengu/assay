"""Core Pydantic v2 domain models shared across fetchers, signals, LLM, storage, and rendering."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator


class CompBand(BaseModel):
    min_amount: float | None = None
    max_amount: float | None = None
    currency: str = "USD"
    interval: Literal["yearly", "hourly", "monthly", "unknown"] = "yearly"
    raw_summary: str | None = None
    source: Literal["ats_api", "json_ld", "jd_text"] = "jd_text"

    @computed_field
    @property
    def spread_ratio(self) -> float | None:
        if self.min_amount and self.max_amount and self.min_amount > 0:
            return round(self.max_amount / self.min_amount, 2)
        return None

    def display(self) -> str:
        if self.raw_summary:
            return self.raw_summary
        sym = {"USD": "$", "GBP": "£", "EUR": "€", "CAD": "CA$", "AUD": "A$"}.get(
            self.currency.upper(), f"{self.currency.upper()} "
        )
        suffix = {"yearly": "/yr", "hourly": "/hr", "monthly": "/mo"}.get(self.interval, "")
        if self.min_amount is not None and self.max_amount is not None:
            if self.min_amount == self.max_amount:
                return f"{sym}{self.min_amount:,.0f}{suffix}"
            return f"{sym}{self.min_amount:,.0f} – {sym}{self.max_amount:,.0f}{suffix}"
        if self.min_amount is not None:
            return f"{sym}{self.min_amount:,.0f}+{suffix}"
        if self.max_amount is not None:
            return f"Up to {sym}{self.max_amount:,.0f}{suffix}"
        return "Not disclosed"


class SiblingRole(BaseModel):
    title: str
    url: str | None = None
    department: str | None = None
    location: str | None = None
    workplace_type: str | None = None
    comp_summary: str | None = None
    comp_max: float | None = None
    comp_currency: str | None = None
    published_at: datetime | None = None
    match_reason: str | None = None
    relevance_score: float = 0.0


class JobPosting(BaseModel):
    source_ats: Literal["ashby", "greenhouse", "lever", "html", "file", "stdin"] = "html"
    company: str = "Unknown Company"
    title: str = "Unknown Role"
    url: str | None = None
    location: str | None = None
    workplace_type: str | None = None  # Remote | Hybrid | OnSite | Unknown
    department: str | None = None
    employment_type: str | None = None
    published_at: datetime | None = None
    updated_at: datetime | None = None
    comp: CompBand | None = None
    description_text: str = ""
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    sibling_roles: list[SiblingRole] = Field(default_factory=list)
    fetch_warnings: list[str] = Field(default_factory=list)


class CandidateConstraints(BaseModel):
    min_base: float | None = None
    currency: str = "USD"
    target_roles: list[str] = Field(default_factory=list)
    remote_preference: Literal["remote", "hybrid", "onsite", "any"] = "any"
    requires_visa_sponsorship: bool = False
    dealbreakers: list[str] = Field(default_factory=list)


class ExperienceEntry(BaseModel):
    id: str
    company: str
    title: str
    period: str | None = None
    highlights: list[str] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    id: str
    name: str
    role: str | None = None
    url: str | None = None
    summary: str | None = None
    metrics: list[str] = Field(default_factory=list)
    stack: list[str] = Field(default_factory=list)


class EducationEntry(BaseModel):
    institution: str
    degree: str | None = None
    area: str | None = None
    period: str | None = None
    summary: str | None = None


class VoiceConfig(BaseModel):
    tone: str = "Direct, concrete, grounded in shipped systems and real numbers. Zero hype."
    style_rules: list[str] = Field(
        default_factory=lambda: [
            "Lead with shipped systems, concrete tradeoffs, and verified metrics.",
            "Keep sentences plain and concise; never flatter the company.",
            "Avoid em-dash chains and generic AI clichés.",
        ]
    )
    banned_phrases: list[str] = Field(default_factory=list)


class CVProfile(BaseModel):
    name: str = ""
    headline: str = ""
    location: str | None = None
    work_authorization: str | None = None
    constraints: CandidateConstraints = Field(default_factory=CandidateConstraints)
    skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)

    @property
    def evidence_ids(self) -> set[str]:
        return {e.id for e in self.experience if e.id} | {p.id for p in self.projects if p.id}


class SignalFlag(BaseModel):
    code: str
    severity: Literal["info", "warn", "red"] = "warn"
    category: Literal["comp", "staleness", "location", "visa", "scope", "dealbreaker"] = "scope"
    summary: str
    evidence_quote: str | None = None


class DeterministicSignals(BaseModel):
    age_days: int | None = None
    comp_present: bool = False
    comp_spread_ratio: float | None = None
    flags: list[SignalFlag] = Field(default_factory=list)
    top_siblings: list[SiblingRole] = Field(default_factory=list)


class RedFlagItem(BaseModel):
    severity: Literal["warn", "red"] = "warn"
    title: str
    detail: str
    evidence_quote: str | None = None


class FitRow(BaseModel):
    requirement: str
    status: Literal["strong", "partial", "gap"] = "partial"
    evidence: str


class TalkingPoint(BaseModel):
    angle: str
    text: str
    cited_evidence_ids: list[str] = Field(default_factory=list)


class SlopAudit(BaseModel):
    passed: bool = True
    violations: list[str] = Field(default_factory=list)
    repair_attempted: bool = False


class LLMAnalysisPayload(BaseModel):
    verdict: Literal["GO", "MAYBE", "SKIP"]
    confidence: Literal["high", "medium", "low"]
    tldr: str
    role_reality: str
    comp_and_stage: str = ""
    red_flags: list[RedFlagItem] = Field(default_factory=list)
    dealbreaker_hits: list[str] = Field(default_factory=list)
    fit_matrix: list[FitRow] = Field(default_factory=list)
    talking_points: list[TalkingPoint] = Field(default_factory=list)
    recruiter_questions: list[str] = Field(default_factory=list)

    @field_validator("tldr", "role_reality")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty")
        return cleaned


class DiligenceReport(BaseModel):
    schema_version: str = "0.1"
    mode: Literal["fast", "deep"] = "fast"
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    verdict: Literal["GO", "MAYBE", "SKIP", "SCAN_ONLY"] = "SCAN_ONLY"
    confidence: Literal["high", "medium", "low"] = "medium"
    tldr: str = ""
    role_reality: str = ""
    comp_and_stage: str = ""
    red_flags: list[RedFlagItem] = Field(default_factory=list)
    dealbreaker_hits: list[str] = Field(default_factory=list)
    fit_matrix: list[FitRow] = Field(default_factory=list)
    talking_points: list[TalkingPoint] = Field(default_factory=list)
    recruiter_questions: list[str] = Field(default_factory=list)
    slop_audit: SlopAudit = Field(default_factory=SlopAudit)
    job: JobPosting
    signals: DeterministicSignals
    provider_used: str | None = None
    model_used: str | None = None
    personalized: bool = False
    cv_source: str | None = None


# ---------------------------------------------------------------------------
# v0.2 — Post-Interview Debrief, Compounding Memory & 60-Second Pre-Call Brief
# ---------------------------------------------------------------------------

InputTier = Literal["timestamped_transcript", "plain_transcript", "recap_or_summary"]
RoundType = Literal["recruiter", "coding", "system_design", "hiring_manager", "behavioral", "general"]
CommitteeVerdict = Literal["STRONG_HIRE", "HIRE", "LEAN_HIRE", "LEAN_NO_HIRE", "NO_HIRE"]
OutcomeStatus = Literal["pending", "passed", "rejected", "ghosted"]
PatternCategory = Literal[
    "communication", "technical", "debugging", "design", "ownership", "preparation", "other"
]


class TranscriptTurn(BaseModel):
    timestamp_sec: int | None = None
    timestamp_label: str | None = None
    speaker: str | None = None
    is_candidate: bool | None = None
    text: str


class IngestedTranscript(BaseModel):
    input_tier: InputTier
    source_label: str
    turns: list[TranscriptTurn] = Field(default_factory=list)
    raw_turns: list[TranscriptTurn] = Field(default_factory=list)
    compacted_text: str
    original_chars: int
    compacted_chars: int
    detected_speakers: list[str] = Field(default_factory=list)
    candidate_speaker: str | None = None
    confidence_caveat: str | None = None


class RubricItem(BaseModel):
    dimension: str
    rating: Literal["strong", "solid", "mixed", "weak"]
    note: str
    evidence_quote: str | None = None
    timestamp: str | None = None


class CitedObservation(BaseModel):
    point: str
    evidence_quote: str | None = None
    timestamp: str | None = None


class InterviewerIntel(BaseModel):
    team_pain: list[str] = Field(default_factory=list)
    tech_stack: list[str] = Field(default_factory=list)
    next_round_clues: list[str] = Field(default_factory=list)
    hidden_priorities: list[str] = Field(default_factory=list)
    comp_or_level_clues: list[str] = Field(default_factory=list)

    def has_any(self) -> bool:
        return bool(
            self.team_pain
            or self.tech_stack
            or self.next_round_clues
            or self.hidden_priorities
            or self.comp_or_level_clues
        )


class StoryPerformanceItem(BaseModel):
    evidence_id: str
    result: Literal["landed", "mixed", "flat"]
    note: str


class PatternSignal(BaseModel):
    slug: str
    title: str
    category: PatternCategory = "other"
    fix_cue: str
    evidence_quote: str | None = None


class DebriefVerification(BaseModel):
    passed: bool = True
    input_tier: InputTier = "recap_or_summary"
    checked_quotes: int = 0
    verified_quotes: int = 0
    violations: list[str] = Field(default_factory=list)
    repair_attempted: bool = False


class LLMDebriefPayload(BaseModel):
    verdict: CommitteeVerdict
    round_type: RoundType
    calibrated_level: str
    pass_odds_low: int = Field(ge=0, le=100)
    pass_odds_high: int = Field(ge=0, le=100)
    committee_summary: str
    rubric_scores: list[RubricItem] = Field(default_factory=list)
    strengths: list[CitedObservation] = Field(default_factory=list)
    critiques: list[CitedObservation] = Field(default_factory=list)
    interviewer_intel: InterviewerIntel = Field(default_factory=InterviewerIntel)
    story_performance: list[StoryPerformanceItem] = Field(default_factory=list)
    pattern_signals: list[PatternSignal] = Field(default_factory=list)

    @field_validator("calibrated_level", "committee_summary")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty")
        return cleaned


class DebriefReport(BaseModel):
    schema_version: str = "0.2"
    id: str | None = None
    debriefed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    company: str
    role_title: str | None = None
    round_type: RoundType = "general"
    input_tier: InputTier = "recap_or_summary"
    confidence_caveat: str | None = None
    linked_check_id: str | None = None
    verdict: CommitteeVerdict
    calibrated_level: str
    pass_odds_low: int = Field(ge=0, le=100)
    pass_odds_high: int = Field(ge=0, le=100)
    committee_summary: str
    rubric_scores: list[RubricItem] = Field(default_factory=list)
    strengths: list[CitedObservation] = Field(default_factory=list)
    critiques: list[CitedObservation] = Field(default_factory=list)
    interviewer_intel: InterviewerIntel = Field(default_factory=InterviewerIntel)
    story_performance: list[StoryPerformanceItem] = Field(default_factory=list)
    pattern_signals: list[PatternSignal] = Field(default_factory=list)
    verification: DebriefVerification = Field(default_factory=DebriefVerification)
    outcome: OutcomeStatus = "pending"
    outcome_note: str | None = None
    provider_used: str | None = None
    model_used: str | None = None
    personalized: bool = False


class StoredPattern(BaseModel):
    slug: str
    title: str
    category: PatternCategory = "other"
    occurrences: int = 1
    status: Literal["active", "improving", "resolved"] = "active"
    last_seen_at: datetime
    fix_cue: str
    debrief_ids: list[str] = Field(default_factory=list)


class StoryStatSummary(BaseModel):
    evidence_id: str
    total: int
    landed: int
    mixed: int
    flat: int

    @computed_field
    @property
    def hit_rate(self) -> float:
        if self.total <= 0:
            return 0.0
        return round((self.landed + 0.5 * self.mixed) / self.total, 2)


class BriefTrap(BaseModel):
    pattern_slug: str | None = None
    trap: str
    fix_cue: str


class BriefStory(BaseModel):
    evidence_id: str
    angle: str
    why_now: str


class LLMBriefPayload(BaseModel):
    headline: str
    top_traps: list[BriefTrap] = Field(default_factory=list)
    company_context: list[str] = Field(default_factory=list)
    prior_round_intel: list[str] = Field(default_factory=list)
    stories_to_deploy: list[BriefStory] = Field(default_factory=list)
    questions_to_ask: list[str] = Field(default_factory=list)

    @field_validator("headline")
    @classmethod
    def _non_empty_headline(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be non-empty")
        return cleaned


class PreCallBrief(BaseModel):
    schema_version: str = "0.2"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    company: str
    role_title: str | None = None
    round_type: RoundType = "general"
    interviewer: str | None = None
    headline: str
    top_traps: list[BriefTrap] = Field(default_factory=list)
    company_context: list[str] = Field(default_factory=list)
    prior_round_intel: list[str] = Field(default_factory=list)
    stories_to_deploy: list[BriefStory] = Field(default_factory=list)
    questions_to_ask: list[str] = Field(default_factory=list)
    source_check_id: str | None = None
    source_debrief_ids: list[str] = Field(default_factory=list)
    provider_used: str | None = None
    model_used: str | None = None
