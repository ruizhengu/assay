"""Rich terminal Diligence Card renderer and portable GitHub-Flavored Markdown exporter."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from assay.models import DiligenceReport

_VERDICT_STYLES = {
    "GO": ("bold black on green", "green"),
    "MAYBE": ("bold black on yellow", "yellow"),
    "SKIP": ("bold white on red", "red"),
    "SCAN_ONLY": ("bold black on cyan", "cyan"),
}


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
            req = row.requirement.replace("|", "\\|")
            ev = row.evidence.replace("|", "\\|")
            lines.append(f"| {req} | **{row.status.upper()}** | {ev} |")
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
            cites = " ".join(f"[cyan][{escape(cid)}][/]" for cid in tp.cited_evidence_ids)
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
