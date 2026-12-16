"""Universal HTML + schema.org JobPosting JSON-LD fetcher with embedded ATS auto-upgrade."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

import html2text
import httpx
from bs4 import BeautifulSoup

from assay.fetchers._utils import ATSTarget, dispatch_ats, normalize_interval, parse_iso_dt
from assay.models import CompBand, JobPosting


class FetchBlockedError(RuntimeError):
    """Raised when a target job page is login-walled, bot-blocked, or empty JS shell."""


_GH_EMBED_TOKEN_RE = re.compile(
    r"(?:boards(?:-api)?\.greenhouse\.io/(?:embed/job_board(?:/js)?\?for=|v1/boards/)|job-boards(?:\.eu)?\.greenhouse\.io/)([A-Za-z0-9_-]+)"
)
_ASHBY_EMBED_RE = re.compile(r"https?://jobs\.ashbyhq\.com/([A-Za-z0-9_-]+)/([0-9a-fA-F-]{8,})")
_LEVER_EMBED_RE = re.compile(r"https?://jobs\.(eu\.)?lever\.co/([A-Za-z0-9_-]+)/([0-9a-fA-F-]{8,})")


def html_to_markdown(raw_html: str) -> str:
    """Convert raw HTML to compact readable Markdown."""
    if not raw_html.strip():
        return ""
    converter = html2text.HTML2Text()
    converter.ignore_links = False
    converter.ignore_images = True
    converter.body_width = 0
    text = converter.handle(raw_html)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _iter_json_ld_objects(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        found.append(node)
        if isinstance(node.get("@graph"), list):
            for child in node["@graph"]:
                found.extend(_iter_json_ld_objects(child))
    elif isinstance(node, list):
        for item in node:
            found.extend(_iter_json_ld_objects(item))
    return found


def _extract_job_posting_json_ld(soup: BeautifulSoup) -> dict[str, Any] | None:
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text() or ""
        if not raw.strip():
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        for obj in _iter_json_ld_objects(parsed):
            obj_type = obj.get("@type")
            if obj_type == "JobPosting" or (
                isinstance(obj_type, list) and "JobPosting" in obj_type
            ):
                return obj
    return None


def _parse_json_ld_comp(ld: dict[str, Any]) -> CompBand | None:
    salary = ld.get("baseSalary") or ld.get("estimatedSalary")
    if isinstance(salary, list) and salary:
        salary = salary[0]
    if not isinstance(salary, dict):
        return None

    currency = str(salary.get("currency") or "USD")
    val = salary.get("value")
    min_val: float | None = None
    max_val: float | None = None
    interval = "yearly"

    if isinstance(val, dict):
        if val.get("minValue") is not None:
            min_val = float(val["minValue"])
        if val.get("maxValue") is not None:
            max_val = float(val["maxValue"])
        if min_val is None and max_val is None and val.get("value") is not None:
            min_val = max_val = float(val["value"])
        interval = normalize_interval(val.get("unitText"))
    elif isinstance(val, (int, float)):
        min_val = max_val = float(val)

    if min_val is None and max_val is None:
        return None

    return CompBand(
        min_amount=min_val,
        max_amount=max_val,
        currency=currency,
        interval=normalize_interval(interval),
        source="json_ld",
    )


def _extract_json_ld_location(ld: dict[str, Any]) -> tuple[str | None, str | None]:
    workplace: str | None = None
    if "TELECOMMUTE" in str(ld.get("jobLocationType") or "").upper():
        workplace = "Remote"

    locs: list[str] = []
    raw_loc = ld.get("jobLocation")
    loc_items = raw_loc if isinstance(raw_loc, list) else ([raw_loc] if raw_loc else [])
    for item in loc_items:
        if not isinstance(item, dict):
            continue
        addr = item.get("address")
        if isinstance(addr, dict):
            parts = [
                str(addr.get(k)).strip()
                for k in ("addressLocality", "addressRegion", "addressCountry")
                if addr.get(k)
            ]
            if parts:
                locs.append(", ".join(parts))
        elif isinstance(addr, str) and addr.strip():
            locs.append(addr.strip())

    if not locs and isinstance(ld.get("applicantLocationRequirements"), dict):
        req_name = ld["applicantLocationRequirements"].get("name")
        if req_name:
            locs.append(str(req_name))

    return (", ".join(dict.fromkeys(locs)) or None), workplace


def detect_embedded_ats(url: str, soup: BeautifulSoup, raw_html: str) -> ATSTarget | None:
    """Detect embedded Greenhouse/Ashby/Lever embeds via ?gh_jid or iframe/canonical elements only."""
    qs = parse_qs(urlparse(url).query)
    gh_jid = qs.get("gh_jid", [None])[0]
    if gh_jid and str(gh_jid).isdigit():
        match = _GH_EMBED_TOKEN_RE.search(raw_html)
        if match:
            return ATSTarget(ats="greenhouse", org=match.group(1), job_id=str(gh_jid))

    # Only inspect iframes and canonical links so sidebar/footer links to other roles cannot hijack the page
    embed_urls: list[str] = []
    for iframe in soup.find_all("iframe", src=True):
        embed_urls.append(str(iframe["src"]))
    for link in soup.find_all("link", rel=lambda r: r and "canonical" in r, href=True):
        embed_urls.append(str(link["href"]))

    from assay.fetchers.greenhouse import parse_greenhouse_url

    for candidate in embed_urls:
        if gh_target := parse_greenhouse_url(candidate):
            return gh_target
        if ashby_m := _ASHBY_EMBED_RE.search(candidate):
            return ATSTarget(ats="ashby", org=ashby_m.group(1), job_id=ashby_m.group(2))
        if lever_m := _LEVER_EMBED_RE.search(candidate):
            return ATSTarget(
                ats="lever",
                org=lever_m.group(2),
                job_id=lever_m.group(3),
                is_eu=bool(lever_m.group(1)),
            )

    return None


def _guess_company_from_url(url: str) -> str:
    host = urlparse(url).netloc.lower().removeprefix("www.")
    skip = {"jobs", "careers", "apply", "com", "io", "ai", "co", "uk", "org", "net", "dev", "app"}
    parts = [p for p in host.split(".") if p not in skip]
    if parts:
        return parts[0].replace("-", " ").title()
    return host or "Unknown Company"


def fetch_html_job(
    url: str,
    client: httpx.Client,
    *,
    allow_ats_upgrade: bool = True,
    include_siblings: bool = False,
) -> JobPosting:
    """Fetch any public job URL via JSON-LD JobPosting + readable HTML fallback."""
    resp = client.get(url)
    if resp.status_code in {401, 403, 429}:
        raise FetchBlockedError(
            f"Page returned HTTP {resp.status_code} (likely login-walled or bot-protected). "
            "Copy the JD text and run: pbpaste | assay check -"
        )
    resp.raise_for_status()
    raw_html = resp.text
    soup = BeautifulSoup(raw_html, "html.parser")

    embed_warnings: list[str] = []
    if allow_ats_upgrade:
        embedded = detect_embedded_ats(str(resp.url), soup, raw_html)
        if embedded is not None:
            try:
                return dispatch_ats(embedded, url, client, include_siblings=include_siblings)
            except Exception as exc:
                embed_warnings.append(
                    f"Embedded {embedded.ats.title()} API unavailable ({exc}); fell back to HTML extraction."
                )

    ld = _extract_job_posting_json_ld(soup)
    if ld is not None:
        org = ld.get("hiringOrganization")
        company = (
            str(org.get("name")).strip()
            if isinstance(org, dict) and org.get("name")
            else _guess_company_from_url(url)
        )
        title = str(ld.get("title") or "").strip() or "Unknown Role"
        location, workplace = _extract_json_ld_location(ld)
        desc_raw = str(ld.get("description") or "")
        desc = html_to_markdown(desc_raw) if "<" in desc_raw else desc_raw.strip()
        emp = ld.get("employmentType")
        if isinstance(emp, list):
            emp = ", ".join(str(x) for x in emp)

        valid_through_dt = parse_iso_dt(ld.get("validThrough"))
        metadata: dict[str, Any] = {"extractor": "json_ld"}
        if valid_through_dt is not None:
            metadata["valid_through"] = valid_through_dt.isoformat()

        if len(desc) >= 80:
            return JobPosting(
                source_ats="html",
                company=company,
                title=title,
                url=url,
                location=location,
                workplace_type=workplace,
                employment_type=str(emp) if emp else None,
                published_at=parse_iso_dt(ld.get("datePosted")),
                comp=_parse_json_ld_comp(ld),
                description_text=desc,
                raw_metadata=metadata,
                fetch_warnings=embed_warnings,
            )

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()

    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(" ", strip=True) if title_tag else "Unknown Role"
    og_site = soup.find("meta", attrs={"property": "og:site_name"})
    company = (
        str(og_site.get("content")).strip()
        if og_site and og_site.get("content")
        else _guess_company_from_url(url)
    )

    main_container = soup.find("main") or soup.find("article") or soup.body or soup
    desc = html_to_markdown(str(main_container))

    if len(desc.strip()) < 100:
        raise FetchBlockedError(
            "Fetched page had almost no readable job text (likely a JS-only or login-walled portal). "
            "Copy the JD text and run: pbpaste | assay check -"
        )

    return JobPosting(
        source_ats="html",
        company=company,
        title=title[:140],
        url=url,
        description_text=desc,
        raw_metadata={"extractor": "html_fallback"},
        fetch_warnings=embed_warnings,
    )
