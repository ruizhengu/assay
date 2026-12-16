"""Deterministic JD distiller: strips EEO/perks/legal boilerplate while preserving traps & scope."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*$")
_BOLD_HEADING_RE = re.compile(r"^\*\*([^*]{3,80})\*\*:?\s*$")

_DROP_HEADING_RE = re.compile(
    r"\b("
    r"equal\s+opportunity|eeo|diversity|inclusion|belonging|affirmative\s+action|"
    r"non[\s-]?discrimination|privacy\s+(?:notice|policy)|gdpr|data\s+protection|"
    r"applicant\s+privacy|cookie|legal\s+disclaimer|accommodations?|accessibility|"
    r"recruitment\s+agenc|third[\s-]?party\s+recruiters?|how\s+to\s+apply|"
    r"benefits?|perks?|wellness|401k|pto"
    r")\b",
    re.IGNORECASE,
)

# Never drop a heading outright if it mentions compensation/salary/location/requirements
_KEEP_HEADING_OVERRIDE_RE = re.compile(
    r"\b(comp(?:ensation)?|salary|pay|equity|location|remote|hybrid|visa|requirement|qualif|responsib)\b",
    re.IGNORECASE,
)

_BOILERPLATE_PARA_RE = re.compile(
    r"("
    r"equal\s+opportunity\s+employer|"
    r"without\s+regard\s+to\s+race|"
    r"protected\s+veteran|"
    r"reasonable\s+accommodation|"
    r"applicant\s+privacy\s+(?:notice|policy)|"
    r"participates?\s+in\s+e[\s-]?verify|"
    r"unsolicited\s+resumes?\s+from\s+(?:agencies|recruiters)|"
    r"all\s+qualified\s+applicants\s+will\s+receive\s+consideration"
    r")",
    re.IGNORECASE,
)

# High-signal lines to rescue even if they sit inside a dropped boilerplate section or after truncation
_SIGNAL_LINE_RE = re.compile(
    r"("
    r"[$£€]\s*\d{2,3}(?:,\d{3}|\s*[kK])|"
    r"\b(?:remote|hybrid|on[\s-]?site|in[\s-]?office|days?\s+(?:a|per)\s+week)\b|"
    r"\b(?:visa|sponsor(?:ship)?|clearance|citizen(?:ship)?|right\s+to\s+work)\b|"
    r"\b\d+\+?\s*(?:-|to|–)?\s*\d*\s*years?\s+of\s+experience\b|"
    r"\b(?:salary|base\s+pay|compensation|equity|ote)\b"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DistilledJD:
    text: str
    original_chars: int
    distilled_chars: int
    dropped_sections: list[str] = field(default_factory=list)


def _detect_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    if m := _MD_HEADING_RE.match(stripped):
        return m.group(2).strip().rstrip(":")
    if m := _BOLD_HEADING_RE.match(stripped):
        return m.group(1).strip().rstrip(":")
    if (
        len(stripped) <= 65
        and stripped.endswith(":")
        and not stripped.startswith(("-", "*", "•"))
        and len(stripped.split()) <= 8
    ):
        return stripped[:-1].strip()
    return None


def _split_sections(text: str) -> list[tuple[str | None, list[str]]]:
    sections: list[tuple[str | None, list[str]]] = []
    cur_heading: str | None = None
    cur_lines: list[str] = []

    for raw_line in text.splitlines():
        heading = _detect_heading(raw_line)
        if heading is not None:
            if cur_heading is not None or any(line.strip() for line in cur_lines):
                sections.append((cur_heading, cur_lines))
            cur_heading = heading
            cur_lines = []
        else:
            cur_lines.append(raw_line)

    if cur_heading is not None or any(line.strip() for line in cur_lines):
        sections.append((cur_heading, cur_lines))
    return sections


def _is_signal_line(line: str) -> bool:
    cleaned = line.strip()
    return bool(cleaned and _SIGNAL_LINE_RE.search(cleaned) and not _BOILERPLATE_PARA_RE.search(cleaned))


def _filter_boilerplate_paragraphs(lines: list[str]) -> tuple[str, list[str]]:
    raw = "\n".join(lines).strip()
    if not raw:
        return "", []
    kept_paras: list[str] = []
    rescued: list[str] = []
    for para in re.split(r"\n{2,}", raw):
        p = para.strip()
        if not p:
            continue
        if _BOILERPLATE_PARA_RE.search(p):
            rescued.extend(line.strip() for line in p.splitlines() if _is_signal_line(line))
            continue
        kept_paras.append(p)
    return "\n\n".join(kept_paras), rescued


def distill_jd(description_text: str, *, max_chars: int = 4000) -> DistilledJD:
    """Strip low-signal JD boilerplate while preserving role scope, requirements, and trap lines."""
    original = description_text.strip()
    original_len = len(original)
    if not original:
        return DistilledJD(text="", original_chars=0, distilled_chars=0)

    sections = _split_sections(original)
    kept_blocks: list[str] = []
    dropped_sections: list[str] = []
    rescued_lines: list[str] = []

    for idx, (heading, lines) in enumerate(sections):
        is_drop = bool(
            heading
            and _DROP_HEADING_RE.search(heading)
            and not _KEEP_HEADING_OVERRIDE_RE.search(heading)
        )
        if is_drop:
            assert heading is not None
            dropped_sections.append(heading)
            rescued_lines.extend(line.strip() for line in lines if _is_signal_line(line))
            continue

        body, para_rescued = _filter_boilerplate_paragraphs(lines)
        rescued_lines.extend(para_rescued)

        # Trim verbose explicitly-headed company intros; never truncate unheaded role text
        is_intro = bool(
            idx == 0
            and heading
            and re.search(r"\b(about\s+us|who\s+we\s+are|our\s+mission|company)\b", heading, re.IGNORECASE)
        )
        if is_intro and len(body) > 600:
            body = body[:600].rsplit(" ", 1)[0].rstrip() + "…"

        if not body and not heading:
            continue
        if heading and body:
            kept_blocks.append(f"## {heading}\n{body}")
        elif body:
            kept_blocks.append(body)

    assembled = "\n\n".join(kept_blocks).strip()

    # If filtering was overly aggressive on an unusual JD, fall back to raw text
    if len(assembled) < min(150, original_len):
        assembled = original

    # Capture any high-signal lines from the tail if we need to truncate
    if len(assembled) > max_chars:
        cut_limit = max(1, max_chars - 300)
        head = assembled[:cut_limit].rsplit("\n", 1)[0].rstrip() or assembled[:cut_limit].rstrip()
        tail = assembled[len(head) :]
        rescued_lines.extend(line.strip() for line in tail.splitlines() if _is_signal_line(line))
        assembled = head

    # Deduplicate rescued lines not already present in assembled text, respecting hard max_chars
    extra_lines: list[str] = []
    assembled_lower = assembled.lower()
    for line in dict.fromkeys(rescued_lines):
        if line.lower() not in assembled_lower and len(line) <= 220:
            extra_lines.append(f"- {line}")
        if len(extra_lines) >= 6:
            break

    if extra_lines:
        header = "\n\n## Key Extracted Lines\n"
        budget = max_chars - len(assembled) - len(header)
        fitting: list[str] = []
        used = 0
        for item in extra_lines:
            need = len(item) + (1 if fitting else 0)
            if used + need > budget:
                break
            fitting.append(item)
            used += need
        if fitting:
            assembled = assembled + header + "\n".join(fitting)

    assembled = re.sub(r"\n{3,}", "\n\n", assembled).strip()
    if len(assembled) > max_chars:
        assembled = assembled[:max_chars].rstrip()
    return DistilledJD(
        text=assembled,
        original_chars=original_len,
        distilled_chars=len(assembled),
        dropped_sections=dropped_sections,
    )
