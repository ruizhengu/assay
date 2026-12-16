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
