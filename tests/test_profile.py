"""Tests for CV profile loading and deterministic RenderCV / JSON Resume / text importers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from assay.profile import (
    dump_profile_yaml,
    import_from_resume_text,
    import_rendercv,
    load_profile,
)

SAMPLE_RENDERCV = {
    "cv": {
        "name": "Ada Lovelace, PhD",
        "location": "London, UK",
        "sections": {
            "Professional Summary": [
                "AI engineer building LLM-powered agents and full-stack apps end to end.",
                "UK work authorisation: Global Talent visa; no sponsorship required.",
            ],
            "Technical Skills": [
                {"label": "AI Engineering", "details": "LangGraph, RAG, agent evaluation, Anthropic/OpenAI APIs"},
                {"label": "Languages", "details": "Python, TypeScript, SQL"},
            ],
            "Experience": [
                {
                    "company": "Synthesized",
                    "position": "AI Engineer",
                    "start_date": "2026-09",
                    "end_date": "2026-11",
                    "highlights": [
                        "Reduced eval cost from **$28 to $8 per run (~70%)** across providers.",
                        "Built **Python/LangGraph** workflows with **React/TypeScript** UIs.",
                    ],
                },
                {
                    "company": "Acme Robotics",
                    "position": "Software Engineer (Test Infrastructure)",
                    "start_date": "2023-01",
                    "end_date": "2025-06",
                    "highlights": ["Cut nightly regression time from **24h to 2h**."],
                },
            ],
            "Projects": [
                {
                    "name": "[Varenna XR](https://www.varennaxr.com/): Autonomous QA Agent",
                    "summary": "Autonomous QA agent MVP for Unity",
                    "highlights": ["Owned full product cycle from discovery to MVP."],
                }
            ],
            "Education": [
                {
                    "institution": "University of Sheffield",
                    "degree": "PhD",
                    "area": "Computer Science",
                    "start_date": "2022-09",
                    "end_date": "2026-02",
                    "highlights": ["Thesis: Automated Interaction Testing"],
                }
            ],
        },
    }
}


def test_load_example_native_cv() -> None:
    example = Path(__file__).parent.parent / "examples" / "cv.example.yaml"
    profile, fmt = load_profile(example)
    assert fmt == "assay"
    assert profile.name == "Alex Rivera"
    assert "acme-ai-engineer" in profile.evidence_ids
    assert "eval-harness" in profile.evidence_ids
    assert profile.constraints.currency == "GBP"


def test_deterministic_rendercv_import() -> None:
    profile = import_rendercv(SAMPLE_RENDERCV)
    assert profile.name == "Ada Lovelace, PhD"
    assert profile.location == "London, UK"
    assert profile.constraints.currency == "GBP"
    assert profile.work_authorization is not None
    assert "Global Talent" in profile.work_authorization
    assert profile.constraints.requires_visa_sponsorship is False
    assert "LangGraph" in profile.skills
    assert "Python" in profile.skills
    assert len(profile.experience) == 2
    assert profile.experience[0].id == "synthesized-ai-engineer"
    assert "**" not in profile.experience[0].highlights[0]
    assert "$28 to $8 per run (~70%)" in profile.experience[0].highlights[0]
    assert len(profile.projects) == 1
    assert profile.projects[0].id == "varenna-xr"
    assert profile.projects[0].url == "https://www.varennaxr.com/"
    assert "Varenna XR" in profile.projects[0].name
    assert "synthesized-ai-engineer" in profile.evidence_ids
    assert "varenna-xr" in profile.evidence_ids


def test_load_profile_auto_detects_rendercv_and_roundtrips(tmp_path: Path) -> None:
    import yaml

    src = tmp_path / "rendercv.yaml"
    src.write_text(yaml.safe_dump(SAMPLE_RENDERCV), encoding="utf-8")

    profile, fmt = load_profile(src)
    assert fmt == "rendercv"

    out = tmp_path / "cv.yaml"
    out.write_text(dump_profile_yaml(profile, source_note="rendercv.yaml"), encoding="utf-8")

    reloaded, fmt2 = load_profile(out)
    assert fmt2 == "assay"
    assert reloaded.evidence_ids == profile.evidence_ids
    assert reloaded.constraints.currency == "GBP"


def test_load_profile_auto_detects_json_resume(tmp_path: Path) -> None:
    jr = {
        "basics": {
            "name": "Grace Hopper",
            "label": "Staff Compiler Engineer",
            "location": {"city": "Berlin", "countryCode": "DE"},
        },
        "skills": [{"name": "Systems", "keywords": ["Rust", "Python", "LLVM"]}],
        "work": [
            {
                "name": "CompilerCo",
                "position": "Staff Engineer",
                "startDate": "2022-01",
                "highlights": ["Cut compile latency by 45%."],
            }
        ],
        "projects": [{"name": "FlowCheck", "description": "Static analyzer", "url": "https://example.com"}],
    }
    p = tmp_path / "resume.json"
    p.write_text(json.dumps(jr), encoding="utf-8")

    profile, fmt = load_profile(p)
    assert fmt == "json-resume"
    assert profile.name == "Grace Hopper"
    assert profile.constraints.currency == "EUR"
    assert "Rust" in profile.skills
    assert "compilerco-staff-engineer" in profile.evidence_ids
    assert "flowcheck" in profile.evidence_ids


def test_import_from_resume_text_uses_llm() -> None:
    class FakeLLM:
        def complete_json(self, system: str, user: str) -> dict[str, Any]:
            return {
                "name": "Sam Taylor",
                "headline": "Product Engineer",
                "location": "New York, US",
                "constraints": {"currency": "USD", "target_roles": ["Product Engineer"]},
                "skills": ["TypeScript", "Python"],
                "experience": [
                    {
                        "id": "beta-eng",
                        "company": "Beta Inc",
                        "title": "Product Engineer",
                        "highlights": ["Shipped onboarding flow boosting activation by 18%."],
                    }
                ],
                "projects": [],
                "education": [],
            }

    profile = import_from_resume_text("Sam Taylor\nProduct Engineer at Beta Inc", FakeLLM())
    assert profile.name == "Sam Taylor"
    assert "beta-eng" in profile.evidence_ids
    assert len(profile.voice.banned_phrases) > 0
