"""Tests for deterministic JD distillation (boilerplate removal + trap rescue)."""

from __future__ import annotations

from assay.distill import distill_jd

SAMPLE_BOILERPLATE_JD = """# About Us
Acme Corp is revolutionizing enterprise workflows globally with an inspiring mission. """ + (
    "We are building the future of work for everyone across industries. " * 25
) + """

## What You'll Do
- Build Python/LangGraph agent pipelines and evaluation harnesses.
- Own full-stack React/TypeScript UI for agent rule validation.

## Requirements
- 4+ years of experience shipping Python production systems.
- Strong SQL and PostgreSQL fundamentals.

## Benefits & Perks
- Comprehensive medical, dental, and vision insurance.
- Generous PTO, wellness stipend, commuter benefits, and free snacks in the office.
- Note: Base salary is £105,000 - £130,000 per year; hybrid 3 days a week in London.

## Equal Opportunity Employer
Acme Corp is an equal opportunity employer. All qualified applicants will receive consideration
for employment without regard to race, color, religion, sex, sexual orientation, gender identity,
national origin, disability, or protected veteran status.

## Applicant Privacy Notice
We process personal data in accordance with GDPR and our applicant privacy policy.
"""


def test_distill_strips_eeo_privacy_benefits_and_rescues_comp_and_hybrid() -> None:
    res = distill_jd(SAMPLE_BOILERPLATE_JD, max_chars=2500)

    assert res.distilled_chars < res.original_chars * 0.6
    assert "Benefits & Perks" in res.dropped_sections
    assert "Equal Opportunity Employer" in res.dropped_sections
    assert "Applicant Privacy Notice" in res.dropped_sections

    # High-signal content preserved
    assert "Python/LangGraph" in res.text
    assert "4+ years of experience" in res.text
    # Comp + hybrid line rescued from inside dropped Benefits section
    assert "£105,000 - £130,000" in res.text
    assert "hybrid 3 days a week" in res.text
    # Boilerplate removed
    assert "protected veteran" not in res.text.lower()
    assert "dental, and vision" not in res.text.lower()


def test_distill_keeps_compensation_and_benefits_heading() -> None:
    jd = (
        "## Role\nBuild backend APIs in Go and Postgres.\n\n"
        "## Compensation & Benefits\nSalary range: $170,000 - $200,000 plus equity.\n"
    )
    res = distill_jd(jd)
    assert "Compensation & Benefits" not in res.dropped_sections
    assert "$170,000 - $200,000" in res.text


def test_distill_enforces_hard_max_chars_cap() -> None:
    long_jd = "## Responsibilities\n" + ("Build distributed Python services and eval pipelines.\n" * 200)
    long_jd += "\nSalary: $185,000 - $220,000 per year.\n"
    res = distill_jd(long_jd, max_chars=800)
    assert res.distilled_chars <= 800
    assert "$185,000 - $220,000" in res.text


def test_distill_preserves_heading_free_jd_within_budget() -> None:
    plain_jd = (
        ("We build reliable agent evaluation pipelines for enterprise teams. " * 15)
        + "\nRequired skills: Python, LangGraph, FastAPI, PostgreSQL, and pytest.\n"
        + "Compensation is £115,000 - £135,000 per year.\n\n"
        + "## Equal Opportunity Employer\nWe are an equal opportunity employer.\n"
    )
    assert len(plain_jd) > 1000
    res = distill_jd(plain_jd, max_chars=4000)
    assert "LangGraph, FastAPI, PostgreSQL" in res.text
    assert "£115,000 - £135,000" in res.text
