"""Rich terminal Diligence Card renderer and portable GitHub-Flavored Markdown exporter."""

from __future__ import annotations

import re

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from assay.models import DebriefReport, DiligenceReport, PreCallBrief

_VERDICT_STYLES = {
    "GO": ("bold black on green", "green"),
    "MAYBE": ("bold black on yellow", "yellow"),
    "SKIP": ("bold white on red", "red"),
    "SCAN_ONLY": ("bold black on cyan", "cyan"),
}

_COMMITTEE_STYLES = {
    "STRONG_HIRE": ("bold black on green", "green"),
    "HIRE": ("bold black on green", "green"),
    "LEAN_HIRE": ("bold black on yellow", "yellow"),
    "LEAN_NO_HIRE": ("bold white on red", "red"),
    "NO_HIRE": ("bold white on red", "red"),
}


def _md_cell(text: str) -> str:
    """Keep dynamic Markdown table cells single-line and escape pipe separators."""
    return re.sub(r"\r?\n+", " ", text).replace("|", "\\|").strip()


def _job_summary_fields(report: DiligenceReport, *, loc_fallback: str) -> tuple[str, str, str]:
    job = report.job
    comp_str = job.comp.display() if job.comp else "Not disclosed"
    age_str = f"{report.signals.age_days}d old" if report.signals.age_days is not None else "unknown age"
    loc_bits = [b for b in (job.location, job.workplace_type) if b]
    loc_str = " · ".join(loc_bits) if loc_bits else loc_fallback
    return comp_str, age_str, loc_str


def render_markdown(report: DiligenceReport) -> str:
    """Render a DiligenceReport to clean, shareable GitHub-Flavored Markdown."""
    job = report.job
    comp_str, age_str, loc_str = _job_summary_fields(report, loc_fallback="Not specified")

    lines: list[str] = [
        f"# [{report.verdict}] {job.company} — {job.title}",
        "",
        f"- **Comp:** {comp_str}",
        f"- **Location:** {loc_str}",
        f"- **Source:** `{job.source_ats}` ({age_str})" + (f" · {job.url}" if job.url else ""),
        f"- **Checked:** {report.checked_at.strftime('%Y-%m-%d %H:%M UTC')}"
        + (f" · Model: `{report.provider_used}/{report.model_used}`" if report.provider_used else " · Deterministic scan"),
        "",
    ]

    if report.tldr:
        lines.extend([f"> **TL;DR:** {report.tldr}", ""])

    if report.dealbreaker_hits:
        lines.append("## Dealbreakers Hit")
        lines.append("")
        for hit in report.dealbreaker_hits:
            lines.append(f"- **DEALBREAKER:** {hit}")
        lines.append("")

    if report.role_reality:
        lines.extend(["## Role Reality Check", "", report.role_reality, ""])

    if report.comp_and_stage:
        lines.extend(["## Comp & Stage Reality", "", report.comp_and_stage, ""])

    if report.red_flags:
        lines.append("## Red Flags & Traps")
        lines.append("")
        for rf in report.red_flags:
            tag = "RED" if rf.severity == "red" else "WARN"
            lines.append(f"- **[{tag}] {rf.title}:** {rf.detail}")
            if rf.evidence_quote:
                lines.append(f'  > "{rf.evidence_quote}"')
        lines.append("")

    if report.fit_matrix:
        lines.extend(
            [
                "## CV Alignment Matrix",
                "",
                "| Requirement | Fit | Evidence / Gap |",
                "| :--- | :---: | :--- |",
            ]
        )
        for row in report.fit_matrix:
            lines.append(f"| {_md_cell(row.requirement)} | **{row.status.upper()}** | {_md_cell(row.evidence)} |")
        lines.append("")

    if report.talking_points:
        slop_label = "PASS" if report.slop_audit.passed else f"WARN ({len(report.slop_audit.violations)})"
        lines.extend([f"## Voice-Locked Talking Points *(Anti-Slop: {slop_label})*", ""])
        for tp in report.talking_points:
            cites = " ".join(f"`{cid}`" for cid in tp.cited_evidence_ids)
            cite_suffix = f" ({cites})" if cites else ""
            lines.append(f"- **{tp.angle}**{cite_suffix}: {tp.text}")
        if not report.slop_audit.passed:
            lines.append("")
            lines.append("**Anti-slop warnings remaining:**")
            for v in report.slop_audit.violations:
                lines.append(f"- {v}")
        lines.append("")

    if report.signals.top_siblings:
        lines.extend(["## Hidden Sibling Roles on This Board", ""])
        for sib in report.signals.top_siblings:
            meta = [m for m in (sib.comp_summary, sib.location, sib.match_reason) if m]
            meta_str = f" — {' · '.join(meta)}" if meta else ""
            title_part = f"[{sib.title}]({sib.url})" if sib.url else sib.title
            lines.append(f"- {title_part}{meta_str}")
        lines.append("")

    if report.recruiter_questions:
        lines.extend(["## Questions to Ask the Recruiter", ""])
        for q in report.recruiter_questions:
            lines.append(f"1. {q}")
        lines.append("")

    if report.job.fetch_warnings:
        lines.extend(["## Fetch Notes", ""])
        for w in report.job.fetch_warnings:
            lines.append(f"- {w}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_terminal_card(report: DiligenceReport, console: Console) -> None:
    """Render a high-signal, scannable Rich Diligence Card to the terminal."""
    job = report.job
    badge_style, border_style = _VERDICT_STYLES.get(report.verdict, ("bold white on blue", "blue"))
    comp_str, age_str, loc_str = _job_summary_fields(report, loc_fallback="Location unspecified")

    verdict_label = "SCAN" if report.verdict == "SCAN_ONLY" else report.verdict
    header = Text()
    header.append(f" {verdict_label} ", style=badge_style)
    header.append(f"  {job.company}", style="bold white")
    header.append(" — ", style="dim")
    header.append(job.title, style="bold cyan")
    header.append("\n")
    header.append("Comp: ", style="dim")
    header.append(comp_str, style="bold" if job.comp else "yellow")
    header.append("   |   ", style="dim")
    header.append(loc_str, style="white")
    header.append("   |   ", style="dim")
    header.append(f"{job.source_ats} ({age_str})", style="dim")
    if report.personalized:
        header.append("   |   ", style="dim")
        header.append("CV matched", style="green")
    if report.tldr:
        header.append("\n\n")
        header.append(report.tldr, style="white")

    console.print()
    console.print(Panel(header, border_style=border_style, padding=(1, 2)))

    if report.dealbreaker_hits:
        db_lines = "\n".join(f"• {escape(hit)}" for hit in report.dealbreaker_hits)
        console.print(Panel(db_lines, title="[bold red]Dealbreakers Hit[/]", border_style="red", padding=(0, 2)))

    if report.role_reality or report.comp_and_stage:
        if report.role_reality and not report.comp_and_stage:
            console.print(
                Panel(
                    escape(report.role_reality),
                    title="[bold]Role Reality[/]",
                    border_style="blue",
                    padding=(0, 2),
                )
            )
        else:
            body_parts: list[str] = []
            if report.role_reality:
                body_parts.append(f"[bold]Role Reality:[/] {escape(report.role_reality)}")
            if report.comp_and_stage:
                body_parts.append(f"[bold]Comp & Stage:[/] {escape(report.comp_and_stage)}")
            console.print(
                Panel(
                    "\n\n".join(body_parts),
                    title="[bold]Signal Readout[/]",
                    border_style="blue",
                    padding=(0, 2),
                )
            )

    if report.red_flags:
        rf_lines: list[str] = []
        for rf in report.red_flags:
            tag = "[bold red]RED[/]" if rf.severity == "red" else "[bold yellow]WARN[/]"
            rf_lines.append(f"{tag} [bold]{escape(rf.title)}[/] — {escape(rf.detail)}")
            if rf.evidence_quote:
                rf_lines.append(f'     [dim italic]"{escape(rf.evidence_quote)}"[/]')
        console.print(Panel("\n".join(rf_lines), title="[bold yellow]Red Flags & Traps[/]", border_style="yellow", padding=(0, 2)))

    if report.fit_matrix:
        table = Table(
            title="CV Alignment Matrix",
            box=box.SIMPLE_HEAVY,
            expand=True,
            show_lines=False,
        )
        table.add_column("Requirement", style="bold", ratio=3)
        table.add_column("Fit", justify="center", width=10)
        table.add_column("Evidence / Gap", ratio=5)
        status_styles = {
            "strong": "[bold green]STRONG[/]",
            "partial": "[bold yellow]PARTIAL[/]",
            "gap": "[bold red]GAP[/]",
        }
        for row in report.fit_matrix:
            table.add_row(
                escape(row.requirement),
                status_styles.get(row.status, escape(row.status.upper())),
                escape(row.evidence),
            )
        console.print(table)

    if report.talking_points:
        slop_badge = (
            "[bold green]Anti-Slop: PASS[/]"
            if report.slop_audit.passed
            else f"[bold yellow]Anti-Slop: {len(report.slop_audit.violations)} warning(s)[/]"
        )
        tp_lines: list[str] = []
        for tp in report.talking_points:
            cites = " ".join(f"[cyan]{escape(f'[{cid}]')}[/]" for cid in tp.cited_evidence_ids)
            cite_part = f" {cites}" if cites else ""
            tp_lines.append(f"[bold]{escape(tp.angle)}[/]{cite_part}\n  {escape(tp.text)}")
        if not report.slop_audit.passed:
            tp_lines.append("")
            for v in report.slop_audit.violations:
                tp_lines.append(f"[yellow]! {escape(v)}[/]")
        console.print(
            Panel(
                "\n\n".join(tp_lines),
                title=f"[bold]Grounded Talking Points[/]  ({slop_badge})",
                border_style="green" if report.slop_audit.passed else "yellow",
                padding=(0, 2),
            )
        )

    if report.signals.top_siblings:
        sib_lines: list[str] = []
        for sib in report.signals.top_siblings:
            extras = [x for x in (sib.comp_summary, sib.location, sib.match_reason) if x]
            meta = f" [dim]({escape(' · '.join(extras))})[/]" if extras else ""
            sib_lines.append(f"• [bold]{escape(sib.title)}[/]{meta}")
            if sib.url:
                sib_lines.append(f"  [dim]{escape(sib.url)}[/]")
        console.print(
            Panel(
                "\n".join(sib_lines),
                title="[bold magenta]Hidden Sibling Roles on This Board[/]",
                border_style="magenta",
                padding=(0, 2),
            )
        )

    if report.recruiter_questions:
        q_lines = "\n".join(f"{i}. {escape(q)}" for i, q in enumerate(report.recruiter_questions, 1))
        console.print(Panel(q_lines, title="[bold]Questions to Ask the Recruiter[/]", border_style="cyan", padding=(0, 2)))

    if job.fetch_warnings:
        for w in job.fetch_warnings:
            console.print(f"[dim]Note: {escape(w)}[/]")

    if report.mode == "fast" and report.verdict in {"GO", "MAYBE"}:
        console.print(
            "[dim]Tip: Re-run with [bold]--deep[/] for grounded talking points, "
            "recruiter questions, and hidden sibling roles.[/]"
        )

    if not report.personalized:
        console.print(
            "[dim]Tip: Run [bold]assay init --from <cv.yaml|resume.pdf>[/] (or pass [bold]--cv <file>[/]) "
            "to unlock CV alignment checks.[/]"
        )
    console.print()


# ---------------------------------------------------------------------------
# v0.2 — Debrief Scorecard & 60-Second Pre-Call Brief Renderers
# ---------------------------------------------------------------------------


def _format_quote_md(quote: str | None, ts: str | None) -> str:
    if not quote:
        return ""
    ts_part = f"[{ts}] " if ts else ""
    return f'  > {ts_part}"{quote}"'


def render_debrief_markdown(report: DebriefReport) -> str:
    """Render a DebriefReport to portable GitHub-Flavored Markdown."""
    role_part = f" — {report.role_title}" if report.role_title else ""
    verif_label = (
        f"PASS ({report.verification.verified_quotes}/{report.verification.checked_quotes} quotes)"
        if report.verification.passed
        else f"WARN ({len(report.verification.violations)} issue(s))"
    )
    lines: list[str] = [
        f"# [{report.verdict}] {report.company}{role_part} ({report.round_type})",
        "",
        f"- **Calibrated Level:** {report.calibrated_level}",
        f"- **Pass Odds:** {report.pass_odds_low}%–{report.pass_odds_high}%",
        f"- **Input Tier:** `{report.input_tier}` · **Citation Check:** {verif_label}",
        f"- **Outcome:** `{report.outcome}`" + (f" ({report.outcome_note})" if report.outcome_note else ""),
        "",
    ]
    if report.confidence_caveat:
        lines.extend([f"> **Note:** {report.confidence_caveat}", ""])

    lines.extend([f"> **Hiring Committee Summary:** {report.committee_summary}", ""])

    if report.rubric_scores:
        lines.extend(["## Rubric Breakdown", "", "| Dimension | Rating | Note |", "| :--- | :---: | :--- |"])
        for r in report.rubric_scores:
            dim = _md_cell(r.dimension)
            note = _md_cell(r.note)
            if r.evidence_quote:
                ts_part = f"[{_md_cell(r.timestamp)}] " if r.timestamp else ""
                note = f'{note} ({ts_part}"{_md_cell(r.evidence_quote)}")'
            lines.append(f"| {dim} | **{r.rating.upper()}** | {note} |")
        lines.append("")

    recap_tag = " *(recap)*" if report.input_tier == "recap_or_summary" else ""
    if report.strengths:
        lines.extend(["## Strengths", ""])
        for s in report.strengths:
            suffix = recap_tag if not s.evidence_quote else ""
            lines.append(f"- {s.point}{suffix}")
            if q := _format_quote_md(s.evidence_quote, s.timestamp):
                lines.append(q)
        lines.append("")

    if report.critiques:
        lines.extend(["## Critiques & Blind Spots", ""])
        for c in report.critiques:
            suffix = recap_tag if not c.evidence_quote else ""
            lines.append(f"- {c.point}{suffix}")
            if q := _format_quote_md(c.evidence_quote, c.timestamp):
                lines.append(q)
        lines.append("")

    if report.interviewer_intel.has_any():
        lines.extend(["## Interviewer Intelligence (What They Revealed)", ""])
        intel_groups = [
            ("Team Pain", report.interviewer_intel.team_pain),
            ("Tech Stack", report.interviewer_intel.tech_stack),
            ("Next Round", report.interviewer_intel.next_round_clues),
            ("Hidden Priorities", report.interviewer_intel.hidden_priorities),
            ("Comp / Leveling", report.interviewer_intel.comp_or_level_clues),
        ]
        for label, items in intel_groups:
            if items:
                lines.append(f"- **{label}:** " + "; ".join(items))
        lines.append("")

    if report.story_performance:
        lines.extend(["## CV Story Performance", ""])
        for sp in report.story_performance:
            lines.append(f"- `{sp.evidence_id}` — **{sp.result.upper()}**: {sp.note}")
        lines.append("")

    if report.pattern_signals:
        lines.extend(["## Detected Patterns", ""])
        for p in report.pattern_signals:
            lines.append(f"- **{p.title}** (`{p.slug}`) — *Fix cue:* {p.fix_cue}")
        lines.append("")

    if not report.verification.passed:
        lines.extend(["## Citation Verification Warnings", ""])
        for v in report.verification.violations:
            lines.append(f"- {v}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_debrief_terminal(report: DebriefReport, console: Console) -> None:
    """Render a high-signal Hiring Committee Debrief Card to the terminal."""
    badge_style, border_style = _COMMITTEE_STYLES.get(report.verdict, ("bold white on blue", "blue"))
    verif_text = (
        f"Verified ({report.verification.verified_quotes}/{report.verification.checked_quotes})"
        if report.verification.passed
        else f"{len(report.verification.violations)} citation warn"
    )

    header = Text()
    header.append(f" {report.verdict} ", style=badge_style)
    header.append(f"  {report.company}", style="bold white")
    if report.role_title:
        header.append(" — ", style="dim")
        header.append(report.role_title, style="bold cyan")
    header.append("\n")
    header.append("Round: ", style="dim")
    header.append(report.round_type, style="bold")
    header.append("   |   ", style="dim")
    header.append(f"Level: {report.calibrated_level}", style="white")
    header.append("   |   ", style="dim")
    header.append(f"Odds: {report.pass_odds_low}–{report.pass_odds_high}%", style="bold")
    header.append("   |   ", style="dim")
    header.append(f"{report.input_tier} · {verif_text}", style="green" if report.verification.passed else "yellow")
    header.append("\n\n")
    header.append(report.committee_summary, style="white")

    console.print()
    console.print(Panel(header, border_style=border_style, padding=(1, 2)))

    if report.confidence_caveat:
        console.print(f"[yellow]Note:[/] [dim]{escape(report.confidence_caveat)}[/]")

    if report.rubric_scores:
        table = Table(title="Hiring Committee Rubric", box=box.SIMPLE_HEAVY, expand=True)
        table.add_column("Dimension", style="bold", ratio=2)
        table.add_column("Rating", justify="center", width=10)
        table.add_column("Evidence / Note", ratio=5)
        r_styles = {
            "strong": "[bold green]STRONG[/]",
            "solid": "[green]SOLID[/]",
            "mixed": "[bold yellow]MIXED[/]",
            "weak": "[bold red]WEAK[/]",
        }
        for row in report.rubric_scores:
            note_txt = escape(row.note)
            if row.evidence_quote:
                ts_prefix = f"{escape(f'[{row.timestamp}]')} " if row.timestamp else ""
                note_txt += f'\n[dim italic]{ts_prefix}"{escape(row.evidence_quote)}"[/]'
            table.add_row(escape(row.dimension), r_styles.get(row.rating, escape(row.rating.upper())), note_txt)
        console.print(table)

    recap_badge = f" [dim]{escape('[recap]')}[/]" if report.input_tier == "recap_or_summary" else ""
    if report.strengths:
        s_lines: list[str] = []
        for s in report.strengths:
            badge = recap_badge if not s.evidence_quote else ""
            s_lines.append(f"[green]+[/] {escape(s.point)}{badge}")
            if s.evidence_quote:
                ts_prefix = f"{escape(f'[{s.timestamp}]')} " if s.timestamp else ""
                s_lines.append(f'    [dim italic]{ts_prefix}"{escape(s.evidence_quote)}"[/]')
        console.print(Panel("\n".join(s_lines), title="[bold green]Strengths[/]", border_style="green", padding=(0, 2)))

    if report.critiques:
        c_lines: list[str] = []
        for c in report.critiques:
            badge = recap_badge if not c.evidence_quote else ""
            c_lines.append(f"[red]![/] {escape(c.point)}{badge}")
            if c.evidence_quote:
                ts_prefix = f"{escape(f'[{c.timestamp}]')} " if c.timestamp else ""
                c_lines.append(f'    [dim italic]{ts_prefix}"{escape(c.evidence_quote)}"[/]')
        console.print(Panel("\n".join(c_lines), title="[bold red]Critiques & Blind Spots[/]", border_style="red", padding=(0, 2)))

    if report.interviewer_intel.has_any():
        intel_lines: list[str] = []
        for label, items in (
            ("Team Pain", report.interviewer_intel.team_pain),
            ("Tech Stack", report.interviewer_intel.tech_stack),
            ("Next Round", report.interviewer_intel.next_round_clues),
            ("Hidden Priorities", report.interviewer_intel.hidden_priorities),
            ("Comp / Level", report.interviewer_intel.comp_or_level_clues),
        ):
            if items:
                joined = "; ".join(escape(x) for x in items)
                intel_lines.append(f"[bold]{label}:[/] {joined}")
        console.print(
            Panel(
                "\n".join(intel_lines),
                title="[bold cyan]Interviewer Intelligence[/]",
                border_style="cyan",
                padding=(0, 2),
            )
        )

    if report.story_performance:
        sp_lines: list[str] = []
        sp_styles = {"landed": "[bold green]LANDED[/]", "mixed": "[bold yellow]MIXED[/]", "flat": "[bold red]FLAT[/]"}
        for sp in report.story_performance:
            sp_lines.append(
                f"[cyan]{escape(f'[{sp.evidence_id}]')}[/] {sp_styles.get(sp.result, escape(sp.result))} — {escape(sp.note)}"
            )
        console.print(Panel("\n".join(sp_lines), title="[bold]CV Story Performance[/]", border_style="blue", padding=(0, 2)))

    if report.pattern_signals:
        p_lines = [
            f"• [bold]{escape(p.title)}[/] [dim]({escape(p.slug)})[/]\n  [green]Fix cue:[/] {escape(p.fix_cue)}"
            for p in report.pattern_signals
        ]
        console.print(
            Panel("\n".join(p_lines), title="[bold magenta]Detected Patterns[/]", border_style="magenta", padding=(0, 2))
        )

    if not report.verification.passed:
        v_lines = "\n".join(f"• {escape(v)}" for v in report.verification.violations)
        console.print(Panel(v_lines, title="[bold yellow]Citation Verification Warnings[/]", border_style="yellow", padding=(0, 2)))

    console.print()


def render_brief_markdown(brief: PreCallBrief) -> str:
    """Render a 60-Second Pre-Call Brief to portable GitHub-Flavored Markdown."""
    role_part = f" — {brief.role_title}" if brief.role_title else ""
    lines: list[str] = [
        f"# 60-Second Brief: {brief.company}{role_part} ({brief.round_type})",
        "",
        f"> {brief.headline}",
        "",
    ]
    if brief.interviewer:
        lines.extend([f"- **Interviewer:** {brief.interviewer}", ""])

    if brief.top_traps:
        lines.extend(["## Top Personal Traps to Avoid", ""])
        for t in brief.top_traps:
            slug_part = f" (`{t.pattern_slug}`)" if t.pattern_slug else ""
            lines.append(f"- **{t.trap}**{slug_part} → *{t.fix_cue}*")
        lines.append("")

    if brief.company_context:
        lines.extend(["## Company & JD Gaps", ""])
        for item in brief.company_context:
            lines.append(f"- {item}")
        lines.append("")

    if brief.prior_round_intel:
        lines.extend(["## Prior Round Intelligence", ""])
        for item in brief.prior_round_intel:
            lines.append(f"- {item}")
        lines.append("")

    if brief.stories_to_deploy:
        lines.extend(["## CV Stories to Deploy", ""])
        for st in brief.stories_to_deploy:
            lines.append(f"- `{st.evidence_id}` (**{st.angle}**): {st.why_now}")
        lines.append("")

    if brief.questions_to_ask:
        lines.extend(["## Sharp Questions to Ask", ""])
        for idx, q in enumerate(brief.questions_to_ask, 1):
            lines.append(f"{idx}. {q}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_brief_terminal(brief: PreCallBrief, console: Console) -> None:
    """Render a crisp 1-screen 60-Second Pre-Call Brief to the terminal."""
    header = Text()
    header.append(" 60-SEC BRIEF ", style="bold black on cyan")
    header.append(f"  {brief.company}", style="bold white")
    if brief.role_title:
        header.append(" — ", style="dim")
        header.append(brief.role_title, style="bold cyan")
    header.append(f"  ({brief.round_type})", style="dim")
    if brief.interviewer:
        header.append(f"  · with {brief.interviewer}", style="white")
    header.append("\n\n")
    header.append(brief.headline, style="white")

    console.print()
    console.print(Panel(header, border_style="cyan", padding=(1, 2)))

    if brief.top_traps:
        t_lines = [
            f"[bold red]![/] [bold]{escape(t.trap)}[/]\n  [green]Do this:[/] {escape(t.fix_cue)}"
            for t in brief.top_traps
        ]
        console.print(Panel("\n".join(t_lines), title="[bold red]Your Top Traps to Avoid Today[/]", border_style="red", padding=(0, 2)))

    if brief.company_context:
        c_lines = "\n".join(f"• {escape(item)}" for item in brief.company_context)
        console.print(Panel(c_lines, title="[bold blue]Company & JD Context[/]", border_style="blue", padding=(0, 2)))

    if brief.prior_round_intel:
        i_lines = "\n".join(f"• {escape(item)}" for item in brief.prior_round_intel)
        console.print(Panel(i_lines, title="[bold magenta]Prior Round Intel[/]", border_style="magenta", padding=(0, 2)))

    if brief.stories_to_deploy:
        s_lines = [
            f"• [cyan]{escape(f'[{s.evidence_id}]')}[/] [bold]{escape(s.angle)}[/] — {escape(s.why_now)}"
            for s in brief.stories_to_deploy
        ]
        console.print(Panel("\n".join(s_lines), title="[bold green]Best CV Stories to Deploy[/]", border_style="green", padding=(0, 2)))

    if brief.questions_to_ask:
        q_lines = "\n".join(f"{i}. {escape(q)}" for i, q in enumerate(brief.questions_to_ask, 1))
        console.print(Panel(q_lines, title="[bold cyan]Questions to Ask[/]", border_style="cyan", padding=(0, 2)))

    console.print()
