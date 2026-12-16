"""CV profile loading, deterministic RenderCV & JSON Resume importers, and PDF/text conversion."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol

import yaml
from pypdf import PdfReader

from assay.models import (
    CandidateConstraints,
    CVProfile,
    EducationEntry,
    ExperienceEntry,
    ProjectEntry,
    VoiceConfig,
)
from assay.slop import STARTER_BANNED_PHRASES


class JSONCompleter(Protocol):
    def complete_json(self, system: str, user: str) -> dict[str, Any]: ...


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_NEEDS_SPONSORSHIP_RE = re.compile(r"\b(?:requires?|needs?)\s+(?:visa\s+)?sponsorship\b", re.IGNORECASE)


def _slugify(text: str, max_len: int = 36) -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    slug = re.sub(r"^the-", "", slug)
    if len(slug) > max_len:
        cut = slug[:max_len]
        if "-" in cut:
            cut = cut.rsplit("-", 1)[0]
        slug = cut.rstrip("-")
    return slug or "item"


def _unique_slug(base: str, used: set[str]) -> str:
    slug = _slugify(base)
    if slug not in used:
        used.add(slug)
        return slug
    idx = 2
    while f"{slug}-{idx}" in used:
        idx += 1
    candidate = f"{slug}-{idx}"
    used.add(candidate)
    return candidate


def _clean_markdown(text: str) -> str:
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", text)
    text = _MD_CODE_RE.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_first_link(text: str) -> tuple[str, str | None]:
    match = _MD_LINK_RE.search(text)
    url = match.group(2) if match else None
    cleaned = _clean_markdown(text)
    return cleaned, url


def _infer_currency(location: str | None) -> str:
    if not location:
        return "USD"
    loc = location.lower()
    if any(k in loc for k in ("uk", "united kingdom", "london", "england", "scotland", "wales", "kent", "manchester", "edinburgh", "cambridge", "oxford", "belfast", "sheffield", "birmingham")):
        return "GBP"
    if any(k in loc for k in ("germany", "berlin", "munich", "france", "paris", "netherlands", "amsterdam", "ireland", "dublin", "spain", "madrid", "italy", "europe", "eu")):
        return "EUR"
    if any(k in loc for k in ("canada", "toronto", "vancouver", "montreal")):
        return "CAD"
    if any(k in loc for k in ("australia", "sydney", "melbourne")):
        return "AUD"
    return "USD"


def _format_period(start: Any, end: Any, date: Any = None) -> str | None:
    if start or end:
        s = str(start) if start is not None else ""
        e = str(end) if end is not None else "Present"
        if s and e:
            return f"{s} – {e}"
        return s or e
    if date is not None:
        return str(date)
    return None


def is_rendercv_data(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("cv"), dict)
        and isinstance(data["cv"].get("sections"), dict)
    )


def is_json_resume_data(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("basics"), dict)
        and any(k in data for k in ("work", "skills", "projects", "education"))
    )


def import_rendercv(data: dict[str, Any]) -> CVProfile:
    """Deterministically convert a RenderCV YAML dictionary into an assay CVProfile."""
    cv = data.get("cv", {})
    sections: dict[str, Any] = cv.get("sections", {}) or {}
    used_ids: set[str] = set()

    name = str(cv.get("name") or "").strip()
    location = str(cv.get("location")).strip() if cv.get("location") else None

    headline_parts: list[str] = []
    work_auth: str | None = None
    requires_sponsorship = False
    skills: list[str] = []
    experience: list[ExperienceEntry] = []
    projects: list[ProjectEntry] = []
    education: list[EducationEntry] = []

    for section_name, entries in sections.items():
        if not isinstance(entries, list):
            continue
        key = section_name.lower()

        if any(k in key for k in ("summary", "profile", "about")):
            for item in entries:
                line = _clean_markdown(str(item)) if isinstance(item, str) else ""
                if not line:
                    continue
                low = line.lower()
                if any(
                    w in low
                    for w in (
                        "work authorisation",
                        "work authorization",
                        "visa",
                        "right to work",
                        "sponsorship",
                        "citizen",
                    )
                ):
                    work_auth = line
                    if any(
                        p in low
                        for p in (
                            "no sponsorship",
                            "without sponsorship",
                            "not require sponsorship",
                            "no visa sponsorship",
                        )
                    ):
                        requires_sponsorship = False
                    elif _NEEDS_SPONSORSHIP_RE.search(low):
                        requires_sponsorship = True
                else:
                    headline_parts.append(line)

        elif "skill" in key or "technolog" in key:
            for item in entries:
                if isinstance(item, dict):
                    details = str(item.get("details") or item.get("bullet") or "")
                    for tok in re.split(r"[,;]", _clean_markdown(details)):
                        tok = tok.strip()
                        if tok and tok not in skills:
                            skills.append(tok)
                elif isinstance(item, str):
                    for tok in re.split(r"[,;]", _clean_markdown(item)):
                        tok = tok.strip()
                        if tok and tok not in skills:
                            skills.append(tok)

        elif any(k in key for k in ("experience", "employment", "work")):
            for item in entries:
                if not isinstance(item, dict):
                    continue
                company = _clean_markdown(str(item.get("company") or item.get("organization") or ""))
                title = _clean_markdown(str(item.get("position") or item.get("title") or ""))
                if not company and not title:
                    continue
                period = _format_period(item.get("start_date"), item.get("end_date"), item.get("date"))
                raw_highlights = item.get("highlights") or []
                highlights = [_clean_markdown(str(h)) for h in raw_highlights if str(h).strip()]
                if item.get("summary"):
                    summary_txt = _clean_markdown(str(item["summary"]))
                    if summary_txt:
                        highlights.insert(0, summary_txt)
                entry_id = _unique_slug(f"{company}-{title}" if company else title, used_ids)
                experience.append(
                    ExperienceEntry(
                        id=entry_id,
                        company=company or "Unknown",
                        title=title or "Engineer",
                        period=period,
                        highlights=highlights,
                    )
                )

        elif "project" in key or "open source" in key or "open-source" in key:
            for item in entries:
                if not isinstance(item, dict):
                    continue
                raw_name = str(item.get("name") or item.get("title") or "")
                proj_name, url = _extract_first_link(raw_name)
                if not proj_name:
                    continue
                # Use short prefix before ":" for clean, memorable IDs (e.g., "Varenna XR: ..." -> "varenna-xr")
                id_seed = proj_name.split(":", 1)[0].strip() or proj_name
                proj_id = _unique_slug(id_seed, used_ids)
                raw_summary = _clean_markdown(str(item["summary"])) if item.get("summary") else None
                raw_highlights = [_clean_markdown(str(h)) for h in (item.get("highlights") or []) if str(h).strip()]
                summary = raw_summary
                projects.append(
                    ProjectEntry(
                        id=proj_id,
                        name=proj_name,
                        url=url,
                        summary=summary,
                        metrics=raw_highlights,
                    )
                )

        elif "education" in key:
            for item in entries:
                if not isinstance(item, dict):
                    continue
                inst = _clean_markdown(str(item.get("institution") or ""))
                if not inst:
                    continue
                period = _format_period(item.get("start_date"), item.get("end_date"), item.get("date"))
                summary_bits: list[str] = []
                if item.get("summary"):
                    summary_bits.append(_clean_markdown(str(item["summary"])))
                for h in item.get("highlights") or []:
                    cleaned = _clean_markdown(str(h))
                    if cleaned:
                        summary_bits.append(cleaned)
                education.append(
                    EducationEntry(
                        institution=inst,
                        degree=str(item.get("degree")) if item.get("degree") else None,
                        area=str(item.get("area")) if item.get("area") else None,
                        period=period,
                        summary="; ".join(summary_bits) if summary_bits else None,
                    )
                )

    # Infer starter target_roles from the most recent experience roles (up to 3 unique)
    target_roles: list[str] = []
    for exp in experience[:3]:
        clean_role = re.sub(r"\s*\([^)]*\)", "", exp.title).strip()
        if clean_role and clean_role not in target_roles and "phd" not in clean_role.lower():
            target_roles.append(clean_role)

    return CVProfile(
        name=name,
        headline=" ".join(headline_parts).strip(),
        location=location,
        work_authorization=work_auth,
        constraints=CandidateConstraints(
            currency=_infer_currency(location),
            target_roles=target_roles,
            requires_visa_sponsorship=requires_sponsorship,
        ),
        skills=skills,
        experience=experience,
        projects=projects,
        education=education,
        voice=VoiceConfig(banned_phrases=list(STARTER_BANNED_PHRASES)),
    )


def import_json_resume(data: dict[str, Any]) -> CVProfile:
    """Deterministically convert a JSON Resume dict into an assay CVProfile."""
    basics = data.get("basics", {}) or {}
    used_ids: set[str] = set()

    name = str(basics.get("name") or "").strip()
    headline = " ".join(
        str(p).strip() for p in (basics.get("label"), basics.get("summary")) if p
    ).strip()

    loc_obj = basics.get("location") or {}
    if isinstance(loc_obj, dict):
        loc_parts = [str(loc_obj.get(k)).strip() for k in ("city", "region", "countryCode") if loc_obj.get(k)]
        location = ", ".join(loc_parts) or None
    elif isinstance(loc_obj, str):
        location = loc_obj.strip() or None
    else:
        location = None

    skills: list[str] = []
    for s in data.get("skills") or []:
        if isinstance(s, dict):
            kws = s.get("keywords") or []
            if kws:
                for kw in kws:
                    tok = str(kw).strip()
                    if tok and tok not in skills:
                        skills.append(tok)
            elif s.get("name"):
                tok = str(s["name"]).strip()
                if tok and tok not in skills:
                    skills.append(tok)
        elif isinstance(s, str) and s.strip():
            skills.append(s.strip())

    experience: list[ExperienceEntry] = []
    for w in data.get("work") or []:
        if not isinstance(w, dict):
            continue
        company = str(w.get("name") or w.get("company") or "").strip()
        title = str(w.get("position") or "").strip()
        if not company and not title:
            continue
        period = _format_period(w.get("startDate"), w.get("endDate"))
        highlights = [str(h).strip() for h in (w.get("highlights") or []) if str(h).strip()]
        if w.get("summary"):
            highlights.insert(0, str(w["summary"]).strip())
        experience.append(
            ExperienceEntry(
                id=_unique_slug(f"{company}-{title}" if company else title, used_ids),
                company=company or "Unknown",
                title=title or "Engineer",
                period=period,
                highlights=highlights,
            )
        )

    projects: list[ProjectEntry] = []
    for p in data.get("projects") or []:
        if not isinstance(p, dict):
            continue
        pname = str(p.get("name") or "").strip()
        if not pname:
            continue
        projects.append(
            ProjectEntry(
                id=_unique_slug(pname, used_ids),
                name=pname,
                url=str(p.get("url")) if p.get("url") else None,
                summary=str(p.get("description")).strip() if p.get("description") else None,
                metrics=[str(h).strip() for h in (p.get("highlights") or []) if str(h).strip()],
                stack=[str(k).strip() for k in (p.get("keywords") or []) if str(k).strip()],
            )
        )

    education: list[EducationEntry] = []
    for ed in data.get("education") or []:
        if not isinstance(ed, dict) or not ed.get("institution"):
            continue
        education.append(
            EducationEntry(
                institution=str(ed["institution"]).strip(),
                degree=str(ed.get("studyType")) if ed.get("studyType") else None,
                area=str(ed.get("area")) if ed.get("area") else None,
                period=_format_period(ed.get("startDate"), ed.get("endDate")),
                summary=str(ed.get("score")) if ed.get("score") else None,
            )
        )

    target_roles = [exp.title for exp in experience[:2] if exp.title]

    return CVProfile(
        name=name,
        headline=headline,
        location=location,
        constraints=CandidateConstraints(
            currency=_infer_currency(location),
            target_roles=target_roles,
        ),
        skills=skills,
        experience=experience,
        projects=projects,
        education=education,
        voice=VoiceConfig(banned_phrases=list(STARTER_BANNED_PHRASES)),
    )


def _normalize_native_ids(profile: CVProfile) -> CVProfile:
    used: set[str] = set()
    for exp in profile.experience:
        if not exp.id:
            exp.id = _unique_slug(f"{exp.company}-{exp.title}", used)
        else:
            used.add(exp.id)
    for proj in profile.projects:
        if not proj.id:
            proj.id = _unique_slug(proj.name, used)
        else:
            used.add(proj.id)
    return profile


def load_profile(path: Path) -> tuple[CVProfile, str]:
    """Load a CV profile from assay cv.yaml, RenderCV YAML, or JSON Resume.

    Returns (profile, detected_format) where detected_format is one of:
    'assay', 'rendercv', 'json-resume'.
    """
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()

    if suffix == ".json":
        data = json.loads(raw_text)
        if is_json_resume_data(data):
            return import_json_resume(data), "json-resume"
        return _normalize_native_ids(CVProfile.model_validate(data)), "assay"

    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

    if is_rendercv_data(data):
        return import_rendercv(data), "rendercv"

    if is_json_resume_data(data):
        return import_json_resume(data), "json-resume"

    return _normalize_native_ids(CVProfile.model_validate(data)), "assay"


def extract_text_from_file(path: Path) -> str:
    """Extract readable plain text from a PDF, Markdown, or text resume."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p)
        if not text.strip():
            raise ValueError(f"Could not extract any selectable text from PDF: {path}")
        return text
    return path.read_text(encoding="utf-8")


_EXTRACT_SYSTEM_PROMPT = """You convert a candidate's raw resume text into a strict JSON object for `assay`.
Rules:
1. Extract ONLY facts explicitly present in the resume text. NEVER invent metrics, dates, employers, or skills.
2. Preserve exact numbers, benchmarks, and outcomes verbatim.
3. Assign each experience and project entry a short, unique kebab-case `id` (e.g. "acme-ai-engineer", "varenna-xr").
4. Infer `constraints.currency` from location ("GBP" for UK, "EUR" for EU, "USD" default) and infer 2-3 `constraints.target_roles` from their recent titles. Leave `constraints.min_base` as null.
5. Return ONLY valid JSON matching this schema:
{
  "name": "string",
  "headline": "string",
  "location": "string or null",
  "work_authorization": "string or null",
  "constraints": {
    "min_base": null,
    "currency": "USD|GBP|EUR",
    "target_roles": ["string"],
    "remote_preference": "any",
    "requires_visa_sponsorship": false,
    "dealbreakers": []
  },
  "skills": ["string"],
  "experience": [
    {"id": "kebab-case-id", "company": "string", "title": "string", "period": "string or null", "highlights": ["string"]}
  ],
  "projects": [
    {"id": "kebab-case-id", "name": "string", "role": "string or null", "url": "string or null", "summary": "string or null", "metrics": ["string"], "stack": ["string"]}
  ],
  "education": [
    {"institution": "string", "degree": "string or null", "area": "string or null", "period": "string or null", "summary": "string or null"}
  ]
}"""


def import_from_resume_text(raw_text: str, llm: JSONCompleter) -> CVProfile:
    """Convert raw PDF/Markdown/text resume into a validated CVProfile via LLM."""
    truncated = raw_text[:24000]
    payload = llm.complete_json(
        system=_EXTRACT_SYSTEM_PROMPT,
        user=f"Extract this resume into the JSON schema:\n\n{truncated}",
    )
    profile = CVProfile.model_validate(payload)
    if not profile.voice.banned_phrases:
        profile.voice.banned_phrases = list(STARTER_BANNED_PHRASES)
    return _normalize_native_ids(profile)


def dump_profile_yaml(profile: CVProfile, source_note: str | None = None) -> str:
    """Serialize CVProfile to clean, human-editable YAML with helpful header comments."""
    data = profile.model_dump(mode="json", exclude_none=True)
    header_lines = [
        "# assay CV profile — local single source of truth for fit checks & anti-slop talking points.",
    ]
    if source_note:
        header_lines.append(f"# Converted from: {source_note}")
    header_lines.extend(
        [
            "# Tip: Review `constraints` (min_base, remote_preference, dealbreakers) and `voice` rules.",
            "",
        ]
    )
    body = yaml.safe_dump(
        data,
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )
    return "\n".join(header_lines) + body


def starter_template_yaml() -> str:
    """Return a clean starter cv.yaml template for bare `assay init`."""
    starter = CVProfile(
        name="Your Name",
        headline="Role & core focus (e.g., AI / Product Engineer shipping LLM workflows and full-stack apps).",
        location="London, UK",
        work_authorization="Right to work status (e.g., no sponsorship required)",
        constraints=CandidateConstraints(
            min_base=100000,
            currency="GBP",
            target_roles=["AI Engineer", "Product Engineer"],
            remote_preference="hybrid",
            requires_visa_sponsorship=False,
            dealbreakers=["5 days in office", "Pure agency / consulting work"],
        ),
        skills=["Python", "TypeScript", "React", "FastAPI", "PostgreSQL"],
        experience=[
            ExperienceEntry(
                id="recent-role",
                company="Recent Company",
                title="Senior Engineer",
                period="2024-01 – Present",
                highlights=[
                    "Replace with concrete shipped work and verified numbers.",
                ],
            )
        ],
        projects=[
            ProjectEntry(
                id="flagship-project",
                name="Flagship Project",
                summary="One-line description of what you built and why it mattered.",
                metrics=["Add concrete metric or user signal"],
                stack=["Python", "TypeScript"],
            )
        ],
        voice=VoiceConfig(banned_phrases=list(STARTER_BANNED_PHRASES)),
    )
    return dump_profile_yaml(starter)
