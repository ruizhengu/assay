"""Ashby public Posting API fetcher (with structured comp tiers and sibling-role discovery)."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import httpx

from assay.fetchers._utils import ATSTarget, format_company_name, normalize_interval, parse_iso_dt
from assay.models import CompBand, JobPosting, SiblingRole

_ASHBY_HOSTS = {"jobs.ashbyhq.com"}


def parse_ashby_url(url: str) -> ATSTarget | None:
    """Return an ATSTarget if URL is an Ashby job posting."""
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    if host not in _ASHBY_HOSTS:
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2 or parts[1].lower() in {"application", "apply"}:
        return None
    return ATSTarget(ats="ashby", org=parts[0], job_id=parts[1])


def _extract_component_range(comp: dict[str, Any]) -> tuple[float | None, float | None, str, str] | None:
    mn = comp.get("minValue") or comp.get("min") or comp.get("minimum")
    mx = comp.get("maxValue") or comp.get("max") or comp.get("maximum")
    if mn is None and mx is None:
        return None
    return (
        float(mn) if mn is not None else None,
        float(mx) if mx is not None else None,
        str(comp.get("currencyCode") or comp.get("currency") or "USD"),
        normalize_interval(comp.get("interval")),
    )


def _parse_ashby_comp(comp_obj: Any) -> CompBand | None:
    if not isinstance(comp_obj, dict):
        return None

    raw_summary = (
        comp_obj.get("compensationTierSummary")
        or comp_obj.get("salarySummary")
        or comp_obj.get("scrapeableCompensationSalarySummary")
    )
    min_val: float | None = None
    max_val: float | None = None
    currency = "USD"
    interval: str = "yearly"

    candidates: list[dict[str, Any]] = [
        c
        for c in (comp_obj.get("summaryComponents") or [])
        if isinstance(c, dict) and str(c.get("compensationType") or "").lower() in {"salary", "base", ""}
    ]
    for tier in comp_obj.get("compensationTiers") or comp_obj.get("tiers") or []:
        if not isinstance(tier, dict):
            continue
        tier_comps = tier.get("components") or tier.get("compensationComponents") or [tier]
        candidates.extend(c for c in tier_comps if isinstance(c, dict))

    for comp in candidates:
        extracted = _extract_component_range(comp)
        if extracted is not None:
            min_val, max_val, currency, interval = extracted
            break

    if min_val is None and max_val is None and not raw_summary:
        return None

    return CompBand(
        min_amount=min_val,
        max_amount=max_val,
        currency=currency,
        interval=normalize_interval(interval),
        raw_summary=str(raw_summary).strip() if raw_summary else None,
        source="ats_api",
    )


def fetch_ashby_job(org: str, job_id: str, url: str, client: httpx.Client) -> JobPosting:
    """Fetch an Ashby job posting and sibling roles from the public Posting API."""
    api_url = f"https://api.ashbyhq.com/posting-api/job-board/{org}"
    resp = client.get(api_url, params={"includeCompensation": "true"})
    resp.raise_for_status()
    payload = resp.json()

    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("Unexpected Ashby API payload: missing 'jobs' list")

    target: dict[str, Any] | None = None
    siblings: list[SiblingRole] = []

    for item in jobs:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id") or "")
        item_url = str(item.get("jobUrl") or "")
        if item_id == job_id or item_url.rstrip("/").endswith(f"/{job_id}"):
            target = item
        else:
            sib_comp = _parse_ashby_comp(item.get("compensation"))
            siblings.append(
                SiblingRole(
                    title=str(item.get("title") or "Untitled Role"),
                    url=item_url or None,
                    department=str(item.get("department") or item.get("team") or "") or None,
                    location=str(item.get("location") or "") or None,
                    workplace_type=str(item.get("workplaceType") or "") or None,
                    comp_summary=sib_comp.display() if sib_comp else None,
                    comp_max=sib_comp.max_amount if sib_comp else None,
                    comp_currency=sib_comp.currency if sib_comp else None,
                    published_at=parse_iso_dt(item.get("publishedAt")),
                )
            )

    if target is None:
        raise LookupError(f"Job ID '{job_id}' not found on Ashby board '{org}'")

    locations = [str(target.get("location"))] if target.get("location") else []
    for sec in target.get("secondaryLocations") or []:
        if isinstance(sec, dict) and sec.get("location"):
            locations.append(str(sec["location"]))
        elif isinstance(sec, str) and sec:
            locations.append(sec)

    workplace = target.get("workplaceType")
    if not workplace and target.get("isRemote") is True:
        workplace = "Remote"

    desc = str(target.get("descriptionPlain") or "").strip()
    if not desc and target.get("descriptionHtml"):
        from assay.fetchers.html import html_to_markdown

        desc = html_to_markdown(str(target["descriptionHtml"]))

    company = str(payload.get("organizationName") or format_company_name(org))

    return JobPosting(
        source_ats="ashby",
        company=company,
        title=str(target.get("title") or "Unknown Role"),
        url=str(target.get("jobUrl") or url),
        location=", ".join(dict.fromkeys(locations)) or None,
        workplace_type=str(workplace) if workplace else None,
        department=str(target.get("department") or target.get("team") or "") or None,
        employment_type=str(target.get("employmentType") or "") or None,
        published_at=parse_iso_dt(target.get("publishedAt")),
        comp=_parse_ashby_comp(target.get("compensation")),
        description_text=desc,
        raw_metadata={
            "org_slug": org,
            "job_id": job_id,
            "is_remote": target.get("isRemote"),
            "board_total_openings": len(jobs),
        },
        sibling_roles=siblings,
    )
