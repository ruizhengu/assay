"""Lever public Postings API fetcher (with structured salaryRange and sibling-role discovery)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from assay.fetchers._utils import ATSTarget, format_company_name, normalize_interval
from assay.models import CompBand, JobPosting, SiblingRole


def parse_lever_url(url: str) -> ATSTarget | None:
    """Return an ATSTarget if URL is a Lever job posting."""
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    if host not in {"jobs.lever.co", "jobs.eu.lever.co"}:
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        return None
    return ATSTarget(ats="lever", org=parts[0], job_id=parts[1], is_eu=host == "jobs.eu.lever.co")


def _parse_epoch_ms(value: Any) -> datetime | None:
    if isinstance(value, (int, float)) and value > 0:
        return datetime.fromtimestamp(value / 1000.0, tz=UTC)
    return None


def _parse_lever_comp(data: dict[str, Any]) -> CompBand | None:
    sr = data.get("salaryRange")
    sal_desc = data.get("salaryDescriptionPlain") or data.get("salaryDescription")
    if not isinstance(sr, dict) and not sal_desc:
        return None

    min_val: float | None = None
    max_val: float | None = None
    currency = "USD"
    interval = "yearly"

    if isinstance(sr, dict):
        if sr.get("min") is not None:
            min_val = float(sr["min"])
        if sr.get("max") is not None:
            max_val = float(sr["max"])
        currency = str(sr.get("currency") or currency)
        interval = normalize_interval(sr.get("interval"))

    if min_val is None and max_val is None and not sal_desc:
        return None

    return CompBand(
        min_amount=min_val,
        max_amount=max_val,
        currency=currency,
        interval=normalize_interval(interval),
        raw_summary=str(sal_desc).strip() if sal_desc else None,
        source="ats_api",
    )


def _assemble_lever_description(data: dict[str, Any]) -> str:
    parts: list[str] = []
    if data.get("descriptionPlain"):
        parts.append(str(data["descriptionPlain"]).strip())
    for section in data.get("lists") or []:
        if not isinstance(section, dict):
            continue
        heading = str(section.get("text") or "").strip()
        content = str(section.get("content") or "").strip()
        if heading:
            parts.append(f"## {heading}")
        if content:
            from assay.fetchers.html import html_to_markdown

            parts.append(html_to_markdown(content))
    if data.get("additionalPlain"):
        parts.append(str(data["additionalPlain"]).strip())
    return "\n\n".join(p for p in parts if p)


def fetch_lever_job(
    org: str,
    posting_id: str,
    url: str,
    client: httpx.Client,
    *,
    is_eu: bool = False,
    include_siblings: bool = False,
) -> JobPosting:
    """Fetch a Lever posting and board siblings from the public Postings API."""
    api_host = "api.eu.lever.co" if is_eu else "api.lever.co"
    resp = client.get(f"https://{api_host}/v0/postings/{org}/{posting_id}", params={"mode": "json"})
    resp.raise_for_status()
    data = resp.json()

    cats = data.get("categories") or {}
    location = cats.get("location")
    all_locs = cats.get("allLocations") or []
    if all_locs and not location:
        location = ", ".join(str(x) for x in all_locs)

    workplace = data.get("workplaceType")
    if isinstance(workplace, str):
        workplace = workplace.capitalize()

    siblings: list[SiblingRole] = []
    board_total: int | None = None
    if include_siblings:
        try:
            board_resp = client.get(f"https://{api_host}/v0/postings/{org}", params={"mode": "json"})
            if board_resp.is_success and isinstance(board_resp.json(), list):
                board_jobs = board_resp.json()
                board_total = len(board_jobs)
                for item in board_jobs:
                    if not isinstance(item, dict) or str(item.get("id") or "") == posting_id:
                        continue
                    icats = item.get("categories") or {}
                    icomp = _parse_lever_comp(item)
                    siblings.append(
                        SiblingRole(
                            title=str(item.get("text") or "Untitled Role"),
                            url=str(item.get("hostedUrl") or "") or None,
                            department=str(icats.get("department") or icats.get("team") or "") or None,
                            location=str(icats.get("location") or "") or None,
                            workplace_type=str(item.get("workplaceType") or "") or None,
                            comp_summary=icomp.display() if icomp else None,
                            comp_max=icomp.max_amount if icomp else None,
                            comp_currency=icomp.currency if icomp else None,
                            published_at=_parse_epoch_ms(item.get("createdAt")),
                        )
                    )
        except httpx.HTTPError:
            pass

    return JobPosting(
        source_ats="lever",
        company=format_company_name(org),
        title=str(data.get("text") or "Unknown Role"),
        url=str(data.get("hostedUrl") or url),
        location=str(location) if location else None,
        workplace_type=workplace if isinstance(workplace, str) else None,
        department=str(cats.get("department") or cats.get("team") or "") or None,
        employment_type=str(cats.get("commitment") or "") or None,
        published_at=_parse_epoch_ms(data.get("createdAt")),
        comp=_parse_lever_comp(data),
        description_text=_assemble_lever_description(data),
        raw_metadata={
            "org_slug": org,
            "posting_id": posting_id,
            "level": cats.get("level"),
            "board_total_openings": board_total,
        },
        sibling_roles=siblings,
    )
