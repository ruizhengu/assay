"""Greenhouse public Boards API fetcher (supports boards, job-boards, EU, and sibling roles)."""

from __future__ import annotations

import html as html_lib
from typing import Any
from urllib.parse import urlparse

import httpx

from assay.fetchers._utils import ATSTarget, format_company_name, parse_iso_dt
from assay.models import JobPosting, SiblingRole

_GH_HOSTS = {
    "boards.greenhouse.io",
    "job-boards.greenhouse.io",
    "job-boards.eu.greenhouse.io",
    "boards.eu.greenhouse.io",
}


def parse_greenhouse_url(url: str) -> ATSTarget | None:
    """Return an ATSTarget if URL is a direct Greenhouse job URL."""
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    if host not in _GH_HOSTS:
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 3 and parts[1].lower() == "jobs" and parts[2].isdigit():
        return ATSTarget(ats="greenhouse", org=parts[0], job_id=parts[2])
    return None


def fetch_greenhouse_job(
    board_token: str,
    job_id: str,
    url: str,
    client: httpx.Client,
    *,
    include_siblings: bool = False,
) -> JobPosting:
    """Fetch a Greenhouse job posting and board siblings via the public Boards API."""
    from assay.fetchers.html import html_to_markdown

    detail_url = f"https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs/{job_id}"
    resp = client.get(detail_url, params={"questions": "true"})
    resp.raise_for_status()
    data = resp.json()

    raw_content = html_lib.unescape(str(data.get("content") or ""))
    desc = html_to_markdown(raw_content)

    loc_obj = data.get("location")
    location = loc_obj.get("name") if isinstance(loc_obj, dict) else None

    departments = [
        str(d.get("name"))
        for d in (data.get("departments") or [])
        if isinstance(d, dict) and d.get("name")
    ]

    metadata_map: dict[str, Any] = {
        str(m["name"]): m.get("value")
        for m in (data.get("metadata") or [])
        if isinstance(m, dict) and m.get("name")
    }

    siblings: list[SiblingRole] = []
    board_total: int | None = None
    if include_siblings:
        try:
            board_resp = client.get(f"https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs")
            if board_resp.is_success:
                board_jobs = board_resp.json().get("jobs") or []
                board_total = len(board_jobs)
                for item in board_jobs:
                    if not isinstance(item, dict) or str(item.get("id") or "") == str(job_id):
                        continue
                    iloc = item.get("location")
                    siblings.append(
                        SiblingRole(
                            title=str(item.get("title") or "Untitled Role"),
                            url=str(item.get("absolute_url") or "") or None,
                            location=iloc.get("name") if isinstance(iloc, dict) else None,
                            published_at=parse_iso_dt(item.get("updated_at")),
                        )
                    )
        except httpx.HTTPError:
            pass

    company = str(data.get("company_name") or format_company_name(board_token))

    workplace_type: str | None = None
    loc_lower = (location or "").lower()
    if "remote" in loc_lower:
        workplace_type = "Remote"
    elif "hybrid" in loc_lower:
        workplace_type = "Hybrid"

    return JobPosting(
        source_ats="greenhouse",
        company=company,
        title=str(data.get("title") or "Unknown Role"),
        url=str(data.get("absolute_url") or url),
        location=str(location) if location else None,
        workplace_type=workplace_type,
        department=", ".join(departments) or None,
        published_at=parse_iso_dt(data.get("first_published")),
        updated_at=parse_iso_dt(data.get("updated_at")),
        description_text=desc,
        raw_metadata={
            "board_token": board_token,
            "job_id": job_id,
            "custom_metadata": metadata_map,
            "board_total_openings": board_total,
        },
        sibling_roles=siblings,
    )
