"""Tests for Ashby, Greenhouse, Lever, universal HTML/JSON-LD, and resilient fallback fetchers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from assay.fetchers import FetchBlockedError, fetch_job


@respx.mock
def test_fetch_ashby_with_comp_and_siblings() -> None:
    url = "https://jobs.ashbyhq.com/linear/11111111-aaaa-bbbb-cccc-222222222222"
    respx.get("https://api.ashbyhq.com/posting-api/job-board/linear").mock(
        return_value=httpx.Response(
            200,
            json={
                "organizationName": "Linear",
                "jobs": [
                    {
                        "id": "11111111-aaaa-bbbb-cccc-222222222222",
                        "title": "Senior AI Product Engineer",
                        "department": "Engineering",
                        "location": "Remote (US/EU)",
                        "workplaceType": "Remote",
                        "employmentType": "FullTime",
                        "publishedAt": "2026-12-01T10:00:00.000Z",
                        "jobUrl": url,
                        "descriptionPlain": "Build AI product workflows in TypeScript and Python.",
                        "compensation": {
                            "compensationTierSummary": "$200K – $250K • Offers Equity",
                            "summaryComponents": [
                                {
                                    "compensationType": "Salary",
                                    "minValue": 200000,
                                    "maxValue": 250000,
                                    "currencyCode": "USD",
                                    "interval": "1 YEAR",
                                }
                            ],
                        },
                    },
                    {
                        "id": "99999999-aaaa-bbbb-cccc-000000000000",
                        "title": "Staff AI Engineer, Agents",
                        "department": "Engineering",
                        "location": "Remote",
                        "workplaceType": "Remote",
                        "publishedAt": "2026-12-14T10:00:00.000Z",
                        "jobUrl": "https://jobs.ashbyhq.com/linear/99999999-aaaa-bbbb-cccc-000000000000",
                        "compensation": {"compensationTierSummary": "$230K – $280K"},
                    },
                ],
            },
        )
    )

    with httpx.Client() as client:
        job = fetch_job(url, client=client)

    assert job.source_ats == "ashby"
    assert job.company == "Linear"
    assert job.title == "Senior AI Product Engineer"
    assert job.comp is not None
    assert job.comp.min_amount == 200000
    assert job.comp.max_amount == 250000
    assert len(job.sibling_roles) == 1
    assert job.sibling_roles[0].title == "Staff AI Engineer, Agents"


@respx.mock
def test_fetch_greenhouse_job_boards_and_siblings() -> None:
    url = "https://job-boards.greenhouse.io/anthropic/jobs/445566"
    respx.get("https://boards-api.greenhouse.io/v1/boards/anthropic/jobs/445566").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": 445566,
                "title": "Applied AI Engineer",
                "company_name": "Anthropic",
                "absolute_url": url,
                "location": {"name": "London, UK"},
                "departments": [{"name": "Applied AI"}],
                "first_published": "2026-11-20T09:00:00Z",
                "updated_at": "2026-12-10T09:00:00Z",
                "content": "&lt;p&gt;Build &lt;strong&gt;production&lt;/strong&gt; Claude agent workflows.&lt;/p&gt;",
            },
        )
    )
    respx.get("https://boards-api.greenhouse.io/v1/boards/anthropic/jobs").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {"id": 445566, "title": "Applied AI Engineer"},
                    {
                        "id": 778899,
                        "title": "Research Engineer, Evaluations",
                        "absolute_url": "https://job-boards.greenhouse.io/anthropic/jobs/778899",
                        "location": {"name": "London, UK"},
                        "updated_at": "2026-12-12T09:00:00Z",
                    },
                ]
            },
        )
    )

    with httpx.Client() as client:
        job_fast = fetch_job(url, client=client, include_siblings=False)
        job_deep = fetch_job(url, client=client, include_siblings=True)

    assert job_fast.source_ats == "greenhouse"
    assert job_fast.sibling_roles == []

    assert job_deep.source_ats == "greenhouse"
    assert job_deep.company == "Anthropic"
    assert "production" in job_deep.description_text
    assert "&lt;" not in job_deep.description_text
    assert len(job_deep.sibling_roles) == 1
    assert job_deep.sibling_roles[0].title == "Research Engineer, Evaluations"


@respx.mock
def test_fetch_lever_with_salary_and_lists() -> None:
    url = "https://jobs.lever.co/mistralaico/abc-123"
    respx.get("https://api.lever.co/v0/postings/mistralaico/abc-123").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "abc-123",
                "text": "AI Platform Engineer",
                "hostedUrl": url,
                "createdAt": 1796083200000,
                "workplaceType": "hybrid",
                "categories": {
                    "location": "Paris, France",
                    "department": "Engineering",
                    "commitment": "Full-time",
                },
                "salaryRange": {"min": 95000, "max": 125000, "currency": "EUR", "interval": "per-year"},
                "descriptionPlain": "Own inference and agent platform tooling.",
                "lists": [
                    {"text": "Requirements", "content": "<li>Strong Python & distributed systems</li>"}
                ],
            },
        )
    )
    siblings_route = respx.get("https://api.lever.co/v0/postings/mistralaico").mock(
        return_value=httpx.Response(
            200,
            json=[
                {"id": "abc-123", "text": "AI Platform Engineer"},
                {"id": "def-456", "text": "Staff AI Systems Engineer"},
            ],
        )
    )

    with httpx.Client() as client:
        job_fast = fetch_job(url, client=client, include_siblings=False)
        assert not siblings_route.called
        assert job_fast.sibling_roles == []

        job = fetch_job(url, client=client, include_siblings=True)
        assert siblings_route.called

    assert job.source_ats == "lever"
    assert job.comp is not None
    assert job.comp.currency == "EUR"
    assert job.comp.min_amount == 95000
    assert "Requirements" in job.description_text
    assert "Strong Python" in job.description_text
    assert len(job.sibling_roles) == 1


@respx.mock
def test_fetch_universal_json_ld_html() -> None:
    url = "https://careers.example.dev/roles/ai-eng"
    ld = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "AI Systems Engineer",
        "hiringOrganization": {"@type": "Organization", "name": "Example Labs"},
        "datePosted": "2026-12-01",
        "jobLocationType": "TELECOMMUTE",
        "baseSalary": {
            "@type": "MonetaryAmount",
            "currency": "GBP",
            "value": {"@type": "QuantitativeValue", "minValue": 100000, "maxValue": 130000, "unitText": "YEAR"},
        },
        "description": "<p>Design and ship LLM evaluation pipelines and production agents in Python and TypeScript for enterprise teams.</p>",
    }
    html_doc = f"<html><head><script type='application/ld+json'>{json.dumps(ld)}</script></head><body></body></html>"
    respx.get(url).mock(return_value=httpx.Response(200, text=html_doc))

    with httpx.Client() as client:
        job = fetch_job(url, client=client)

    assert job.source_ats == "html"
    assert job.company == "Example Labs"
    assert job.workplace_type == "Remote"
    assert job.comp is not None
    assert job.comp.currency == "GBP"
    assert job.comp.max_amount == 130000


@respx.mock
def test_ashby_api_failure_falls_back_gracefully_to_html() -> None:
    url = "https://jobs.ashbyhq.com/brokenorg/12345678-1234-1234-1234-1234567890ab"
    respx.get("https://api.ashbyhq.com/posting-api/job-board/brokenorg").mock(
        return_value=httpx.Response(500, text="Server Error")
    )
    respx.get(url).mock(
        return_value=httpx.Response(
            200,
            text=(
                "<html><body><main><h1>Backend Engineer</h1>"
                "<p>We build distributed Python services, APIs, and Postgres pipelines for high-throughput teams. "
                "Compensation is $160,000 - $195,000 plus equity. Fully remote across US and UK.</p>"
                "</main></body></html>"
            ),
        )
    )

    with httpx.Client() as client:
        job = fetch_job(url, client=client)

    assert job.source_ats == "html"
    assert job.title == "Backend Engineer"
    assert len(job.fetch_warnings) == 1
    assert "Ashby API unavailable" in job.fetch_warnings[0]


@respx.mock
def test_fetch_blocked_raises_helpful_error() -> None:
    url = "https://www.linkedin.com/jobs/view/123456789"
    respx.get(url).mock(return_value=httpx.Response(403, text="Forbidden"))

    with httpx.Client() as client, pytest.raises(FetchBlockedError, match="pbpaste"):
        fetch_job(url, client=client)


def test_fetch_local_file(tmp_path: Path) -> None:
    jd = tmp_path / "acme_ai_role.md"
    jd.write_text("# Senior AI Engineer\nWe need Python, LangGraph, and eval pipelines.\n", encoding="utf-8")

    job = fetch_job(str(jd))
    assert job.source_ats == "file"
    assert job.title == "Senior AI Engineer"
    assert "LangGraph" in job.description_text


@respx.mock
def test_embedded_greenhouse_gh_jid_upgrades_and_fetches_siblings() -> None:
    url = "https://acme.ai/careers?gh_jid=987654"
    respx.get(url).mock(
        return_value=httpx.Response(
            200,
            text='<html><body><script src="https://boards.greenhouse.io/embed/job_board/js?for=acmeai"></script></body></html>',
        )
    )
    respx.get("https://boards-api.greenhouse.io/v1/boards/acmeai/jobs/987654").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": 987654,
                "title": "Staff AI Engineer",
                "company_name": "Acme AI",
                "location": {"name": "Remote"},
                "content": "<p>Own agent evals.</p>",
            },
        )
    )
    respx.get("https://boards-api.greenhouse.io/v1/boards/acmeai/jobs").mock(
        return_value=httpx.Response(
            200,
            json={"jobs": [{"id": 987654, "title": "Staff AI Engineer"}, {"id": 111, "title": "AI Engineer"}]},
        )
    )

    with httpx.Client() as client:
        job = fetch_job(url, client=client, include_siblings=True)

    assert job.source_ats == "greenhouse"
    assert job.title == "Staff AI Engineer"
    assert len(job.sibling_roles) == 1


@respx.mock
def test_html_footer_ashby_link_does_not_hijack_page() -> None:
    url = "https://acme.dev/careers/platform"
    respx.get(url).mock(
        return_value=httpx.Response(
            200,
            text=(
                "<html><body><main><h1>Platform Engineer</h1>"
                "<p>Own distributed Python services, CI pipelines, and Kubernetes observability across global regions. "
                "Compensation: $175,000 - $210,000.</p></main>"
                '<footer><a href="https://jobs.ashbyhq.com/acme/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee">Other role</a></footer>'
                "</body></html>"
            ),
        )
    )

    with httpx.Client() as client:
        job = fetch_job(url, client=client)

    assert job.source_ats == "html"
    assert job.title == "Platform Engineer"


def test_fetch_stdin(monkeypatch) -> None:
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("# Product Engineer\nBuild fast web tools in TypeScript.\n"))
    job = fetch_job("-")
    assert job.source_ats == "stdin"
    assert job.title == "Product Engineer"


@respx.mock
def test_empty_ats_payload_falls_back_to_html_with_warning() -> None:
    url = "https://job-boards.greenhouse.io/emptyco/jobs/55555"
    respx.get("https://boards-api.greenhouse.io/v1/boards/emptyco/jobs/55555").mock(
        return_value=httpx.Response(200, json={})
    )
    respx.get(url).mock(
        return_value=httpx.Response(
            200,
            text=(
                "<html><body><main><h1>Staff Engineer</h1>"
                "<p>Own Python backend systems, Postgres performance, and API reliability for enterprise teams. "
                "Salary: $190,000 - $230,000 per year.</p></main></body></html>"
            ),
        )
    )

    with httpx.Client() as client:
        job = fetch_job(url, client=client)

    assert job.source_ats == "html"
    assert job.title == "Staff Engineer"
    assert any("Greenhouse API unavailable" in w for w in job.fetch_warnings)


def test_normalize_interval_preserves_unknown_for_unsupported_units() -> None:
    from assay.fetchers._utils import normalize_interval

    assert normalize_interval("WEEK") == "unknown"
    assert normalize_interval("unknown") == "unknown"
    assert normalize_interval("YEAR") == "yearly"
    assert normalize_interval("per-hour") == "hourly"
