"""3-layer resilient job fetcher router: official ATS APIs -> universal JSON-LD/HTML -> file/stdin."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

from assay.fetchers._utils import dispatch_ats
from assay.fetchers.ashby import parse_ashby_url
from assay.fetchers.greenhouse import parse_greenhouse_url
from assay.fetchers.html import FetchBlockedError, fetch_html_job
from assay.fetchers.lever import parse_lever_url
from assay.models import JobPosting

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
}


def build_http_client(timeout: float = 20.0) -> httpx.Client:
    return httpx.Client(
        headers=DEFAULT_HEADERS,
        timeout=timeout,
        follow_redirects=True,
    )


def _posting_from_text(text: str, source: str, label: str) -> JobPosting:
    lines = [line.strip().lstrip("#").strip() for line in text.splitlines() if line.strip()]
    title = lines[0][:120] if lines else label
    company = (
        "From Text"
        if source == "stdin"
        else Path(label).stem.replace("_", " ").replace("-", " ").title()
    )
    return JobPosting(
        source_ats="stdin" if source == "stdin" else "file",
        company=company,
        title=title,
        description_text=text.strip(),
        raw_metadata={"source_label": label},
    )


def _detect_direct_ats(url: str):
    for parser in (parse_ashby_url, parse_greenhouse_url, parse_lever_url):
        if target := parser(url):
            return target
    return None


def fetch_job(
    target: str,
    client: httpx.Client | None = None,
    *,
    include_siblings: bool = False,
) -> JobPosting:
    """Fetch a job posting from URL, local file path, or '-' (stdin) with graceful fallbacks."""
    if target == "-":
        raw = sys.stdin.read()
        if not raw.strip():
            raise ValueError("No job description received on stdin.")
        return _posting_from_text(raw, source="stdin", label="Pasted Job Description")

    if not target.startswith(("http://", "https://")):
        path = Path(target).expanduser()
        if path.exists() and path.is_file():
            raw = path.read_text(encoding="utf-8")
            if not raw.strip():
                raise ValueError(f"Job description file is empty: {path}")
            return _posting_from_text(raw, source="file", label=str(path))
        raise ValueError(
            f"'{target}' is neither an HTTP(S) URL nor an existing local file. "
            "Pass a job URL, a local file path, or '-' to read from stdin."
        )

    owns_client = client is None
    http = client or build_http_client()
    warnings: list[str] = []

    try:
        # Layer 1: Official public JSON APIs (Ashby, Greenhouse, Lever)
        if ats_target := _detect_direct_ats(target):
            try:
                return dispatch_ats(ats_target, target, http, include_siblings=include_siblings)
            except Exception as exc:
                warnings.append(
                    f"{ats_target.ats.title()} API unavailable ({exc}); fell back to HTML extraction."
                )

        # Layer 2: Universal JSON-LD JobPosting + HTML fallback
        posting = fetch_html_job(
            target,
            http,
            allow_ats_upgrade=not warnings,
            include_siblings=include_siblings,
        )
        if warnings:
            posting.fetch_warnings.extend(warnings)
        return posting
    finally:
        if owns_client:
            http.close()


__all__ = ["FetchBlockedError", "build_http_client", "fetch_job"]
