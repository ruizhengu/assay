"""Shared parsing helpers and typed ATS target dispatch for job fetchers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import httpx

from assay.models import JobPosting


@dataclass(frozen=True)
class ATSTarget:
    ats: Literal["ashby", "greenhouse", "lever"]
    org: str
    job_id: str
    is_eu: bool = False


def parse_iso_dt(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            return datetime.fromisoformat(value[:10])
        except ValueError:
            return None


def format_company_name(slug: str) -> str:
    return re.sub(r"[-_]+", " ", slug).strip().title()


def normalize_interval(raw: Any) -> Literal["yearly", "hourly", "monthly", "unknown"]:
    if raw is None or not str(raw).strip():
        return "yearly"
    low = str(raw).strip().lower()
    if "hour" in low or "/hr" in low:
        return "hourly"
    if "month" in low or "/mo" in low:
        return "monthly"
    if any(k in low for k in ("year", "annual", "/yr")):
        return "yearly"
    return "unknown"


def dispatch_ats(
    target: ATSTarget,
    url: str,
    client: httpx.Client,
    *,
    include_siblings: bool = False,
) -> JobPosting:
    """Dispatch a typed ATSTarget to its official public JSON API fetcher."""
    if target.ats == "ashby":
        from assay.fetchers.ashby import fetch_ashby_job

        posting = fetch_ashby_job(target.org, target.job_id, url, client)
    elif target.ats == "greenhouse":
        from assay.fetchers.greenhouse import fetch_greenhouse_job

        posting = fetch_greenhouse_job(
            target.org, target.job_id, url, client, include_siblings=include_siblings
        )
    else:
        from assay.fetchers.lever import fetch_lever_job

        posting = fetch_lever_job(
            target.org,
            target.job_id,
            url,
            client,
            is_eu=target.is_eu,
            include_siblings=include_siblings,
        )

    if not posting.description_text.strip():
        raise ValueError(f"{target.ats.title()} API returned an empty job description.")
    return posting
