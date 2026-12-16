"""Deterministic pre-LLM BS signal detectors: comp, staleness, location/visa traps, sibling roles."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from assay.models import (
    CompBand,
    CVProfile,
    DeterministicSignals,
    JobPosting,
    SiblingRole,
    SignalFlag,
)

# Supported currency prefixes/codes mapped to ISO 4217 codes (single source of truth).
_SYM_TO_CURRENCY = {
    "$": "USD",
    "US$": "USD",
    "USD": "USD",
    "USD$": "USD",
    "CA$": "CAD",
    "CAD": "CAD",
    "CAD$": "CAD",
    "A$": "AUD",
    "AU$": "AUD",
    "AUD": "AUD",
    "AUD$": "AUD",
    "£": "GBP",
    "GBP": "GBP",
    "€": "EUR",
    "EUR": "EUR",
}
_DOLLAR_CURRENCIES = {"USD", "CAD", "AUD"}
# Unsupported dollar-prefixed codes matched so finditer consumes them instead of re-matching at "$"
_UNSUPPORTED_DOLLAR_CODES = ("NZD", "SGD", "HKD", "NZ", "SG", "HK")

_CODE_PATTERNS = "|".join(
    [
        *(f"{c}\\s*\\$?" for c in ("CAD", "AUD", "USD", "NZD", "SGD", "HKD")),
        *(f"{p}\\$" for p in ("CA", "AU", "US", "NZ", "SG", "HK", "A")),
        r"GBP\s*",
        r"EUR\s*",
        r"[$£€]",
    ]
)
_CURRENCY_TOKEN = rf"(?<![A-Za-z])(?:{_CODE_PATTERNS})"
_COMP_RANGE_RE = re.compile(
    rf"(?P<sym>{_CURRENCY_TOKEN})"
    r"(?P<min>\d{2,3}(?:,\d{3})+|\d{2,3}\s*[kK])"
    r"\s*(?:-|–|—|to)\s*"
    rf"(?P<sym2>{_CURRENCY_TOKEN})?"
    r"(?P<max>\d{2,3}(?:,\d{3})+|\d{2,3}\s*[kK])"
    r"(?:\s*(?P<unit>per\s+year|annually|/yr|/year|per\s+hour|/hr|/hour))?",
    re.IGNORECASE,
)


def _normalize_currency_token(raw: str) -> str | None:
    compact = re.sub(r"\s+", "", raw).upper()
    if any(compact.startswith(code) for code in _UNSUPPORTED_DOLLAR_CODES):
        return None
    return _SYM_TO_CURRENCY.get(compact)

_ONSITE_PATTERNS = [
    re.compile(r"\b(?:4|5)\s+days?\s+(?:a|per)\s+week\s+in[\s-]office\b", re.IGNORECASE),
    re.compile(r"\b(?:fully|100%)\s+(?:on[\s-]?site|in[\s-]?office|in[\s-]?person)\b", re.IGNORECASE),
    re.compile(r"\bin[\s-]?office\s+(?:3|4|5)\s+days?\b", re.IGNORECASE),
    re.compile(r"\bhybrid\s*\([^)]*(?:3|4)\s+days?\b", re.IGNORECASE),
    re.compile(r"\b(?:3|4|5)\s+days?\s+(?:on[\s-]?site|in[\s-]?person)\b", re.IGNORECASE),
]

_HYBRID_PATTERN = re.compile(r"\bhybrid\b", re.IGNORECASE)

_GEO_LOCK_PATTERNS = [
    re.compile(r"\bmust\s+(?:be\s+)?(?:located|reside|based)\s+in\b", re.IGNORECASE),
    re.compile(r"\bremote\s+(?:within|only\s+in|from)\s+(?:the\s+)?(?:us|usa|united states|uk|canada|eu|[A-Z][a-z]+)\b", re.IGNORECASE),
    re.compile(r"\b(?:us|usa|uk)[\s-]based\s+(?:candidates\s+)?only\b", re.IGNORECASE),
    re.compile(r"\b(?:us|eastern|pacific|central|uk|cet|gmt)\s+time\s*zones?\s+(?:only|required|overlap)\b", re.IGNORECASE),
    re.compile(r"\b(?:overlap|working\s+hours)\s+with\s+(?:est|pst|cst|mst|cet|gmt|us\s+hours)\b", re.IGNORECASE),
]

_VISA_NO_SPONSOR_PATTERNS = [
    re.compile(r"\b(?:unable|not\s+able|cannot|do\s+not|does\s+not|won't|will\s+not)\s+(?:to\s+)?(?:provide\s+|offer\s+)?(?:visa\s+)?sponsor", re.IGNORECASE),
    re.compile(r"\bno\s+(?:visa\s+)?sponsorship\b", re.IGNORECASE),
    re.compile(r"\bwithout\s+(?:requiring\s+)?(?:visa\s+)?sponsorship\b", re.IGNORECASE),
    re.compile(r"\bnot\s+eligible\s+for\s+(?:visa\s+)?sponsorship\b", re.IGNORECASE),
]

_CLEARANCE_PATTERNS = [
    re.compile(r"\b(?:active\s+)?(?:top\s+secret|secret|sc|dv|security)\s+clearance\b", re.IGNORECASE),
    re.compile(r"\bu\.?s\.?\s+citizen(?:ship)?\b", re.IGNORECASE),
]

_STOPWORDS = {
    "the", "and", "for", "with", "senior", "staff", "lead", "principal", "junior",
    "ii", "iii", "iv", "remote", "hybrid", "uk", "us", "usa", "london", "ny", "sf",
    "san", "francisco", "new", "york", "at", "of", "in", "to", "a", "an", "-", "&",
}


def _parse_money_token(token: str) -> float:
    cleaned = token.strip().replace(",", "").lower()
    if cleaned.endswith("k"):
        return float(cleaned[:-1]) * 1000.0
    return float(cleaned)


def extract_comp_from_text(text: str) -> CompBand | None:
    """Extract a realistic salary range from unstructured JD text."""
    for match in _COMP_RANGE_RE.finditer(text):
        currency = _normalize_currency_token(match.group("sym"))
        if not currency:
            continue

        sym2_raw = (match.group("sym2") or "").strip()
        if sym2_raw:
            currency2 = _normalize_currency_token(sym2_raw)
            if not currency2:
                continue
            # Allow shorthand bare "$" on the max bound when min bound is a dollar currency (e.g. CA$100k - $120k)
            if currency2 != currency and not (sym2_raw == "$" and currency in _DOLLAR_CURRENCIES):
                continue
        try:
            mn = _parse_money_token(match.group("min"))
            mx = _parse_money_token(match.group("max"))
        except ValueError:
            continue
        if mn <= 0 or mx < mn:
            continue

        unit = (match.group("unit") or "").lower()
        if "hour" in unit or "/hr" in unit:
            interval = "hourly"
            if not (15 <= mn <= 500 and mx <= 750):
                continue
        else:
            interval = "yearly"
            # Guard against non-salary numbers (e.g. $50 - $100 stipend or $10M funding)
            if not (25_000 <= mn <= 950_000 and mx <= 1_500_000):
                continue

        return CompBand(
            min_amount=mn,
            max_amount=mx,
            currency=currency,
            interval=interval,
            raw_summary=match.group(0).strip(),
            source="jd_text",
        )
    return None


def _extract_sentence_quote(text: str, pattern: re.Pattern[str], max_len: int = 200) -> str | None:
    match = pattern.search(text)
    if not match:
        return None
    start = match.start()
    end = match.end()

    # Expand to sentence or line boundaries
    left = max(text.rfind("\n", 0, start), text.rfind(". ", 0, start))
    left = 0 if left == -1 else left + 1

    nl_right = text.find("\n", end)
    dot_right = text.find(". ", end)
    candidates = [idx for idx in (nl_right, dot_right) if idx != -1]
    right = min(candidates) + 1 if candidates else len(text)

    quote = re.sub(r"\s+", " ", text[left:right]).strip(" -•*\t")
    if len(quote) > max_len:
        # Center window around match
        rel = max(0, start - left - 60)
        quote = "…" + quote[rel : rel + max_len - 2].strip() + "…"
    return quote or None


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9+#.]{2,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def rank_sibling_roles(
    job: JobPosting,
    profile: CVProfile | None = None,
    now: datetime | None = None,
    top_k: int = 3,
) -> list[SiblingRole]:
    """Rank other open roles on the same ATS board by relevance to the candidate (or checked role)."""
    if not job.sibling_roles:
        return []

    ref_now = now or datetime.now(UTC)
    target_role_tokens: set[str] = set()
    skill_tokens: set[str] = set()
    if profile:
        for r in profile.constraints.target_roles:
            target_role_tokens |= _tokenize(r)
        for s in profile.skills:
            skill_tokens |= _tokenize(s)

    checked_title_tokens = _tokenize(job.title)
    checked_dept = (job.department or "").lower().strip()

    scored: list[SiblingRole] = []
    for sib in job.sibling_roles:
        sib_tokens = _tokenize(sib.title)
        if not sib_tokens:
            continue

        score = 0.0
        reasons: list[str] = []

        if target_role_tokens:
            role_hits = sib_tokens & target_role_tokens
            if role_hits:
                score += 3.0 * len(role_hits)
                reasons.append(f"matches target role ({', '.join(sorted(role_hits)[:2])})")

        if skill_tokens:
            skill_hits = sib_tokens & skill_tokens
            if skill_hits:
                score += 1.5 * len(skill_hits)
                reasons.append(f"matches skills ({', '.join(sorted(skill_hits)[:2])})")

        title_hits = sib_tokens & checked_title_tokens
        if title_hits:
            weight = 1.0 if target_role_tokens else 2.5
            score += weight * len(title_hits)
            if not reasons:
                reasons.append(f"similar track ({', '.join(sorted(title_hits)[:2])})")

        if checked_dept and sib.department and sib.department.lower().strip() == checked_dept:
            score += 1.0

        # Skip unrelated departments/tracks with zero semantic overlap
        if score < 2.0:
            continue

        if sib.published_at is not None:
            pub = sib.published_at if sib.published_at.tzinfo else sib.published_at.replace(tzinfo=UTC)
            age = (ref_now - pub).days
            if 0 <= age <= 14:
                score += 1.0
                reasons.append(f"fresh ({age}d old)")

        if sib.comp_summary:
            if (
                job.comp
                and job.comp.max_amount
                and sib.comp_max
                and sib.comp_currency
                and sib.comp_currency.upper() == job.comp.currency.upper()
                and sib.comp_max > job.comp.max_amount
            ):
                score += 1.4
                reasons.append("higher comp")
            else:
                score += 0.8
                reasons.append("comp listed")

        scored.append(
            sib.model_copy(
                update={
                    "relevance_score": round(score, 2),
                    "match_reason": "; ".join(reasons) if reasons else "same board track",
                }
            )
        )

    scored.sort(key=lambda r: r.relevance_score, reverse=True)
    return scored[:top_k]


def analyze_signals(
    job: JobPosting,
    profile: CVProfile | None = None,
    now: datetime | None = None,
    *,
    include_siblings: bool = False,
) -> DeterministicSignals:
    """Run deterministic BS checks on a JobPosting and optional CVProfile."""
    ref_now = now or datetime.now(UTC)
    flags: list[SignalFlag] = []

    # 1. Comp extraction fallback & sanity checks
    if job.comp is None and job.description_text:
        extracted = extract_comp_from_text(job.description_text)
        if extracted is not None:
            job.comp = extracted

    comp_present = job.comp is not None
    spread_ratio = job.comp.spread_ratio if job.comp else None

    if not comp_present:
        flags.append(
            SignalFlag(
                code="comp_missing",
                severity="warn",
                category="comp",
                summary="No compensation band disclosed in posting — ask for the band before investing interview hours.",
            )
        )
    else:
        assert job.comp is not None
        if spread_ratio is not None and spread_ratio >= 1.45:
            flags.append(
                SignalFlag(
                    code="comp_wide_spread",
                    severity="warn",
                    category="comp",
                    summary=(
                        f"Wide pay band ({job.comp.display()}, {spread_ratio:.2f}x spread) — "
                        "often signals vague leveling or an unrealistic top end."
                    ),
                )
            )

        if profile and profile.constraints.min_base and job.comp.interval == "yearly":
            cv_curr = profile.constraints.currency.upper()
            job_curr = job.comp.currency.upper()
            floor = profile.constraints.min_base
            if cv_curr == job_curr:
                if job.comp.max_amount is not None and job.comp.max_amount < floor:
                    flags.append(
                        SignalFlag(
                            code="comp_below_floor",
                            severity="red",
                            category="dealbreaker",
                            summary=(
                                f"Top of posted band ({job.comp.display()}) is below your "
                                f"{cv_curr} {floor:,.0f} floor."
                            ),
                        )
                    )
                elif (
                    job.comp.min_amount is not None
                    and job.comp.max_amount is not None
                    and job.comp.min_amount < floor <= job.comp.max_amount
                ):
                    flags.append(
                        SignalFlag(
                            code="comp_floor_near_top",
                            severity="info",
                            category="comp",
                            summary=(
                                f"Your {cv_curr} {floor:,.0f} floor sits inside the posted band "
                                f"({job.comp.display()}) — confirm leveling early."
                            ),
                        )
                    )
            else:
                flags.append(
                    SignalFlag(
                        code="comp_currency_mismatch",
                        severity="info",
                        category="comp",
                        summary=(
                            f"Posted comp is in {job_curr} ({job.comp.display()}) while your "
                            f"constraint is in {cv_curr} — verify local band / FX."
                        ),
                    )
                )

    # 2. Posting staleness / ghost-job risk
    age_days: int | None = None
    ref_dt = job.published_at or job.updated_at
    if ref_dt is not None:
        if ref_dt.tzinfo is None:
            ref_dt = ref_dt.replace(tzinfo=UTC)
        age_days = max(0, (ref_now - ref_dt).days)
        if age_days >= 90:
            flags.append(
                SignalFlag(
                    code="stale_posting_90d",
                    severity="red",
                    category="staleness",
                    summary=f"Posting is {age_days} days old — high ghost-job or stalled-req risk.",
                )
            )
        elif age_days >= 45:
            flags.append(
                SignalFlag(
                    code="stale_posting_45d",
                    severity="warn",
                    category="staleness",
                    summary=f"Posting is {age_days} days old — confirm the req is still actively interviewing.",
                )
            )

    valid_through_raw = job.raw_metadata.get("valid_through")
    if isinstance(valid_through_raw, str):
        try:
            vt = datetime.fromisoformat(valid_through_raw.replace("Z", "+00:00"))
            if vt.tzinfo is None:
                vt = vt.replace(tzinfo=UTC)
            if vt < ref_now:
                flags.append(
                    SignalFlag(
                        code="posting_expired",
                        severity="red",
                        category="staleness",
                        summary=f"Structured posting validThrough date ({vt.strftime('%Y-%m-%d')}) has already passed.",
                    )
                )
        except ValueError:
            pass

    # 3. Location / Remote / Hybrid traps
    desc = job.description_text or ""
    header_blob = f"{job.title} {job.location or ''} {job.workplace_type or ''}".lower()
    claims_remote = "remote" in header_blob

    onsite_quote: str | None = None
    for pat in _ONSITE_PATTERNS:
        onsite_quote = _extract_sentence_quote(desc, pat)
        if onsite_quote:
            break
    hybrid_quote = _extract_sentence_quote(desc, _HYBRID_PATTERN) if claims_remote and not onsite_quote else None

    if claims_remote and (onsite_quote or hybrid_quote):
        flags.append(
            SignalFlag(
                code="remote_contradiction",
                severity="red",
                category="location",
                summary="Role is labelled Remote in metadata/title, but the JD requires hybrid or in-office attendance.",
                evidence_quote=onsite_quote or hybrid_quote,
            )
        )
    elif onsite_quote:
        is_dealbreaker = bool(profile and profile.constraints.remote_preference == "remote")
        flags.append(
            SignalFlag(
                code="onsite_requirement",
                severity="red" if is_dealbreaker else "warn",
                category="dealbreaker" if is_dealbreaker else "location",
                summary=(
                    "Strict in-office requirement conflicts with your remote preference."
                    if is_dealbreaker
                    else "Posting specifies regular in-office attendance."
                ),
                evidence_quote=onsite_quote,
            )
        )

    for pat in _GEO_LOCK_PATTERNS:
        geo_quote = _extract_sentence_quote(desc, pat)
        if geo_quote:
            flags.append(
                SignalFlag(
                    code="geo_restricted_remote",
                    severity="warn",
                    category="location",
                    summary="Geographic residency restriction detected — verify your location qualifies.",
                    evidence_quote=geo_quote,
                )
            )
            break

    # 4. Visa sponsorship & clearance traps
    for pat in _VISA_NO_SPONSOR_PATTERNS:
        visa_quote = _extract_sentence_quote(desc, pat)
        if visa_quote:
            if profile is None:
                severity = "warn"
                category = "visa"
                summary = "Posting explicitly excludes visa sponsorship."
            elif profile.constraints.requires_visa_sponsorship:
                severity = "red"
                category = "dealbreaker"
                summary = "Posting states no visa sponsorship, which hits your visa constraint."
            else:
                severity = "info"
                category = "visa"
                summary = "Posting explicitly excludes visa sponsorship."
            flags.append(
                SignalFlag(
                    code="visa_no_sponsorship",
                    severity=severity,
                    category=category,
                    summary=summary,
                    evidence_quote=visa_quote,
                )
            )
            break

    for pat in _CLEARANCE_PATTERNS:
        clr_quote = _extract_sentence_quote(desc, pat)
        if clr_quote:
            needs_visa = bool(profile and profile.constraints.requires_visa_sponsorship)
            flags.append(
                SignalFlag(
                    code="clearance_or_citizenship",
                    severity="red" if needs_visa else "warn",
                    category="dealbreaker" if needs_visa else "visa",
                    summary="Security clearance or citizenship restriction detected.",
                    evidence_quote=clr_quote,
                )
            )
            break

    # 5. Rank hidden sibling roles on the same board (only when requested / --deep)
    top_siblings = (
        rank_sibling_roles(job, profile=profile, now=ref_now, top_k=3)
        if include_siblings
        else []
    )

    return DeterministicSignals(
        age_days=age_days,
        comp_present=comp_present,
        comp_spread_ratio=spread_ratio,
        flags=flags,
        top_siblings=top_siblings,
    )
