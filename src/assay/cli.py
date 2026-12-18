"""Typer CLI entrypoint for assay."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Annotated, cast, get_args

import typer
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from assay import __version__
from assay.analyzer import analyze_job
from assay.brief import BriefContext, generate_brief
from assay.config import DEFAULT_HOME_DIR, AssayPaths, load_env_files, resolve_paths
from assay.db import AssayDB
from assay.debrief import analyze_debrief
from assay.fetchers import FetchBlockedError, fetch_job
from assay.llm import (
    LLMClient,
    LLMError,
    NoProviderConfiguredError,
    create_llm_client,
    list_provider_status,
)
from assay.models import CVProfile, OutcomeStatus, RoundType
from assay.profile import (
    dump_profile_yaml,
    extract_text_from_file,
    import_from_resume_text,
    load_profile,
    starter_template_yaml,
)
from assay.render import (
    render_brief_markdown,
    render_brief_terminal,
    render_debrief_markdown,
    render_debrief_terminal,
    render_markdown,
    render_terminal_card,
)
from assay.signals import analyze_signals
from assay.store import (
    list_saved_reports,
    save_brief_markdown,
    save_debrief_markdown,
    save_report,
)
from assay.transcript import ingest_interview_input

app = typer.Typer(
    name="assay",
    help="Anti-slop job diligence & interview compounding CLI.",
    no_args_is_help=True,
    add_completion=False,
)

console = Console()
err_console = Console(stderr=True)


@app.callback()
def _load_local_env() -> None:
    """Load ./.env and ~/.assay/.env before running any subcommand."""
    load_env_files()


@app.command()
def check(
    target: Annotated[
        str,
        typer.Argument(help="Job URL (Ashby, Greenhouse, Lever, or any career page), local file path, or '-' for stdin."),
    ],
    cv: Annotated[
        Path | None,
        typer.Option("--cv", help="Path to cv.yaml, RenderCV YAML, or JSON Resume."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="LLM provider: custom, anthropic, openai, gemini, zai, openrouter, ollama.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override model ID for the active provider."),
    ] = None,
    no_llm: Annotated[
        bool,
        typer.Option("--no-llm", help="Run fast deterministic BS checks only (no API key needed)."),
    ] = False,
    deep: Annotated[
        bool,
        typer.Option(
            "--deep",
            help="Full prep mode: adds grounded talking points, recruiter questions, comp/stage notes, and sibling roles.",
        ),
    ] = False,
    md: Annotated[
        bool,
        typer.Option("--md", help="Print clean GitHub-Flavored Markdown to stdout."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print structured DiligenceReport JSON to stdout."),
    ] = False,
    no_save: Annotated[
        bool,
        typer.Option("--no-save", help="Do not save report files under .assay/checks/."),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write Markdown (or JSON with --json) to an explicit file path."),
    ] = None,
) -> None:
    """Run a Pre-Apply BS Check & CV alignment report on a job posting."""
    try:
        paths = resolve_paths(explicit_cv=cv)
    except FileNotFoundError as exc:
        err_console.print(f"[red]Error:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    profile = None
    cv_source: str | None = None
    if paths.cv_path is not None:
        try:
            profile, cv_fmt = load_profile(paths.cv_path)
            cv_source = f"{paths.cv_path} ({cv_fmt})"
        except Exception as exc:
            err_console.print(f"[red]Failed to load CV '{escape(str(paths.cv_path))}':[/] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    # Resolve LLM client before network work if LLM mode is requested, so missing keys fail fast
    llm = None
    if not no_llm:
        try:
            llm = create_llm_client(provider=provider, model=model)
        except NoProviderConfiguredError as exc:
            err_console.print(f"[yellow]{escape(str(exc))}[/]")
            raise typer.Exit(code=2) from exc
        except LLMError as exc:
            err_console.print(f"[red]LLM configuration error:[/] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    quiet_status = md or as_json
    try:
        if quiet_status:
            job = fetch_job(target, include_siblings=deep)
        else:
            with err_console.status(f"Fetching posting from {escape(target)}..."):
                job = fetch_job(target, include_siblings=deep)
    except FetchBlockedError as exc:
        err_console.print(f"[yellow]Fetch blocked:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        err_console.print(f"[red]Failed to fetch posting:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    signals = analyze_signals(job, profile=profile, include_siblings=deep)

    try:
        if quiet_status or llm is None:
            report = analyze_job(
                job, signals, profile=profile, llm=llm, cv_source=cv_source, deep=deep
            )
        else:
            base_msg = (
                f"Analyzing {escape(job.company)} — {escape(job.title)} "
                f"({escape(llm.provider)}/{escape(llm.model)})"
            )
            with err_console.status(f"{base_msg}...") as status:
                report = analyze_job(
                    job,
                    signals,
                    profile=profile,
                    llm=llm,
                    cv_source=cv_source,
                    deep=deep,
                    on_progress=lambda step: status.update(f"{base_msg} · {escape(step)}"),
                )
    except LLMError as exc:
        err_console.print(f"[red]Analysis failed:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    saved = None
    if not no_save:
        saved = save_report(report, paths.checks_dir)
        try:
            db = AssayDB(paths.db_path)
            db.upsert_check(saved.json_path.stem, report, source_path=str(saved.json_path))
        except (OSError, sqlite3.Error) as exc:
            err_console.print(
                f"[yellow]Warning: saved check files, but SQLite index update failed:[/] {escape(str(exc))}"
            )

    if out is not None:
        out_path = out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content = report.model_dump_json(indent=2) + "\n" if as_json else render_markdown(report)
        out_path.write_text(content, encoding="utf-8")

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    elif md:
        typer.echo(render_markdown(report), nl=False)
    else:
        render_terminal_card(report, console)
        if saved is not None:
            console.print(f"[dim]Saved: {saved.md_path}[/]")


@app.command()
def init(
    from_file: Annotated[
        Path | None,
        typer.Option(
            "--from",
            help="Convert an existing CV (RenderCV YAML, JSON Resume, PDF, Markdown, or TXT) into cv.yaml.",
        ),
    ] = None,
    global_config: Annotated[
        bool,
        typer.Option("--global", help="Write cv.yaml to ~/.assay/cv.yaml instead of ./cv.yaml."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite existing cv.yaml if it already exists."),
    ] = False,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="LLM provider for PDF/MD/TXT resume extraction."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override model ID for PDF/MD/TXT resume extraction."),
    ] = None,
) -> None:
    """Create or convert your local cv.yaml profile."""
    dest = (DEFAULT_HOME_DIR / "cv.yaml") if global_config else (Path.cwd() / "cv.yaml")
    if dest.exists() and not force:
        err_console.print(f"[yellow]{dest} already exists.[/] Pass [bold]--force[/] to overwrite.")
        raise typer.Exit(code=1)

    dest.parent.mkdir(parents=True, exist_ok=True)

    if from_file is None:
        dest.write_text(starter_template_yaml(), encoding="utf-8")
        console.print(f"[green]Created starter profile:[/] {dest}")
        console.print(
            "[dim]Edit your constraints, experience, projects, and banned voice phrases, "
            "or convert an existing CV with [bold]assay init --from <rendercv.yaml|resume.pdf>[/].[/]"
        )
        return

    src = from_file.expanduser().resolve()
    if not src.exists():
        err_console.print(f"[red]Source file not found:[/] {src}")
        raise typer.Exit(code=1)

    suffix = src.suffix.lower()
    if suffix in {".yaml", ".yml", ".json"}:
        try:
            profile, fmt = load_profile(src)
        except Exception as exc:
            err_console.print(f"[red]Could not parse {src}:[/] {exc}")
            raise typer.Exit(code=1) from exc
        dest.write_text(dump_profile_yaml(profile, source_note=f"{src.name} ({fmt})"), encoding="utf-8")
        console.print(
            f"[green]Converted {fmt} →[/] {dest} "
            f"[dim](deterministic, offline — {len(profile.experience)} roles, {len(profile.projects)} projects, {len(profile.skills)} skills)[/]"
        )
        console.print("[dim]Review `constraints` (min_base, remote_preference, dealbreakers) and `voice` in cv.yaml.[/]")
        return

    # PDF / Markdown / TXT -> extract text + LLM structured conversion
    try:
        llm = create_llm_client(provider=provider, model=model)
    except (NoProviderConfiguredError, LLMError) as exc:
        err_console.print(f"[yellow]{exc}[/]")
        err_console.print(
            "[dim]Tip: Converting RenderCV (.yaml) or JSON Resume (.json) works completely offline with no API key.[/]"
        )
        raise typer.Exit(code=2) from exc

    try:
        raw_text = extract_text_from_file(src)
        with err_console.status(f"Extracting CV profile from {src.name} ({llm.provider}/{llm.model})..."):
            profile = import_from_resume_text(raw_text, llm)
    except Exception as exc:
        err_console.print(f"[red]Failed to convert {src}:[/] {exc}")
        raise typer.Exit(code=1) from exc

    dest.write_text(dump_profile_yaml(profile, source_note=src.name), encoding="utf-8")
    console.print(
        f"[green]Extracted CV profile →[/] {dest} "
        f"[dim]({len(profile.experience)} roles, {len(profile.projects)} projects, {len(profile.skills)} skills)[/]"
    )
    console.print("[dim]Please review extracted numbers and set your `constraints` before running `assay check`.[/]")


@app.command()
def history(
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="Maximum number of past checks to display."),
    ] = 20,
) -> None:
    """List recently saved diligence checks."""
    paths = resolve_paths()
    items = list_saved_reports(paths.checks_dir, limit=limit)
    if not items:
        console.print(f"[dim]No saved checks found in {paths.checks_dir}. Run `assay check <url>` first.[/]")
        return

    table = Table(title=f"Saved Checks ({paths.checks_dir})", box=box.SIMPLE_HEAVY, expand=True)
    table.add_column("Date", width=10, style="dim", no_wrap=True)
    table.add_column("Verdict", width=7, justify="center", no_wrap=True)
    table.add_column("Company", style="bold")
    table.add_column("Role")
    table.add_column("Comp")
    table.add_column("Flags", justify="right", width=6, no_wrap=True)
    table.add_column("Saved", style="dim", overflow="fold")

    v_styles = {
        "GO": "[bold green]GO[/]",
        "MAYBE": "[bold yellow]MAYBE[/]",
        "SKIP": "[bold red]SKIP[/]",
        "SCAN_ONLY": "[bold cyan]SCAN[/]",
    }
    for json_path, report in items:
        red_n = sum(1 for f in report.red_flags if f.severity == "red")
        warn_n = sum(1 for f in report.red_flags if f.severity == "warn")
        flag_str = f"[red]{red_n}R[/]/[yellow]{warn_n}W[/]" if (red_n or warn_n) else "[dim]0[/]"
        md_name = json_path.with_suffix(".md").name
        table.add_row(
            report.checked_at.strftime("%Y-%m-%d"),
            v_styles.get(report.verdict, escape(report.verdict)),
            escape(report.job.company),
            escape(report.job.title),
            escape(report.job.comp.display()) if report.job.comp else "[dim]—[/]",
            flag_str,
            escape(md_name),
        )
    console.print(table)


@app.command()
def doctor() -> None:
    """Inspect local assay config, CV detection, storage dir, and BYO LLM providers."""
    paths = resolve_paths()
    console.print(f"[bold]assay[/] v{__version__}")
    console.print(f"Data dir:   {paths.data_dir}")
    console.print(f"Checks dir: {paths.checks_dir}")
    if paths.cv_path:
        try:
            prof, fmt = load_profile(paths.cv_path)
            console.print(
                f"CV file:    [green]{paths.cv_path}[/] "
                f"[dim]({fmt}: {len(prof.experience)} roles, {len(prof.projects)} projects, {len(prof.skills)} skills)[/]"
            )
        except Exception as exc:
            console.print(f"CV file:    [red]{paths.cv_path} (error: {exc})[/]")
    else:
        console.print("CV file:    [yellow]None detected[/] [dim](run `assay init` or `assay init --from <file>`)[/]")

    configured = [info for info in list_provider_status() if info.configured]
    if not configured:
        console.print(
            "LLM:        [yellow]None configured[/] "
            "[dim](add a key to .env or export ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY / LLM_API_KEY+LLM_BASE_URL, or use --no-llm)[/]"
        )
        return

    active = configured[0]
    console.print(
        f"LLM active: [green]{active.provider}[/] "
        f"[dim](model: {active.default_model}, via {active.env_var})[/]"
    )
    if len(configured) > 1:
        others = ", ".join(f"{c.provider} ({c.default_model})" for c in configured[1:])
        console.print(f"LLM other:  [dim]{others}[/]")


_VALID_ROUNDS: tuple[str, ...] = get_args(RoundType)
_VALID_OUTCOMES: tuple[str, ...] = get_args(OutcomeStatus)


def _parse_round_option(raw: str | None, *, allow_auto: bool = True) -> RoundType | None:
    if raw is None:
        return None
    norm = raw.strip().lower()
    if allow_auto and norm == "auto":
        return None
    if norm not in _VALID_ROUNDS:
        choices = ("auto", *_VALID_ROUNDS) if allow_auto else _VALID_ROUNDS
        err_console.print(
            f"[red]Invalid --round '{escape(raw)}'.[/] Choose from: {', '.join(choices)}."
        )
        raise typer.Exit(code=1)
    return cast(RoundType, norm)


def _load_cli_runtime(
    *,
    cv: Path | None,
    provider: str | None,
    model: str | None,
    need_llm: bool,
) -> tuple[AssayPaths, CVProfile | None, str | None, LLMClient | None]:
    try:
        paths = resolve_paths(explicit_cv=cv)
    except FileNotFoundError as exc:
        err_console.print(f"[red]Error:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    profile: CVProfile | None = None
    cv_source: str | None = None
    if paths.cv_path is not None:
        try:
            profile, cv_fmt = load_profile(paths.cv_path)
            cv_source = f"{paths.cv_path} ({cv_fmt})"
        except Exception as exc:
            err_console.print(
                f"[red]Failed to load CV '{escape(str(paths.cv_path))}':[/] {escape(str(exc))}"
            )
            raise typer.Exit(code=1) from exc

    llm: LLMClient | None = None
    if need_llm:
        try:
            llm = create_llm_client(provider=provider, model=model)
        except NoProviderConfiguredError as exc:
            err_console.print(f"[yellow]{escape(str(exc))}[/]")
            raise typer.Exit(code=2) from exc
        except LLMError as exc:
            err_console.print(f"[red]LLM configuration error:[/] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    return paths, profile, cv_source, llm


@app.command()
def debrief(
    source: Annotated[
        str,
        typer.Argument(
            help="Path to .vtt/.srt/.txt/.md transcript, Wispr Flow recap, summary, or '-' for stdin."
        ),
    ],
    company: Annotated[
        str,
        typer.Option("--company", "-c", help="Company name (used to link prior checks & rounds)."),
    ],
    round_type: Annotated[
        str | None,
        typer.Option(
            "--round",
            "-r",
            help="Round type: auto, recruiter, coding, system_design, hiring_manager, behavioral, general.",
        ),
    ] = None,
    role: Annotated[
        str | None,
        typer.Option("--role", help="Role title (auto-filled from linked check if omitted)."),
    ] = None,
    me: Annotated[
        str | None,
        typer.Option("--me", help="Your speaker label in the transcript (e.g. 'Ruizhen' or 'Speaker 2')."),
    ] = None,
    cv: Annotated[
        Path | None,
        typer.Option("--cv", help="Path to cv.yaml, RenderCV YAML, or JSON Resume."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="LLM provider: custom, anthropic, openai, gemini, zai, openrouter, ollama.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override model ID for the active provider."),
    ] = None,
    deep: Annotated[
        bool,
        typer.Option("--deep", help="Use higher reasoning effort for deeper rubric critique."),
    ] = False,
    md: Annotated[
        bool,
        typer.Option("--md", help="Print GitHub-Flavored Markdown scorecard to stdout."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print structured DebriefReport JSON to stdout."),
    ] = False,
    no_save: Annotated[
        bool,
        typer.Option("--no-save", help="Do not persist debrief to SQLite or .assay/debriefs/."),
    ] = False,
) -> None:
    """Debrief a post-interview transcript, Wispr Flow recap, or meeting summary."""
    chosen_round = _parse_round_option(round_type, allow_auto=True)
    paths, profile, _cv_source, llm = _load_cli_runtime(
        cv=cv, provider=provider, model=model, need_llm=True
    )
    assert llm is not None

    if source == "-":
        raw_text = sys.stdin.read()
        source_label = "stdin"
    else:
        src_path = Path(source).expanduser()
        if not src_path.is_file():
            err_console.print(f"[red]Transcript/recap file not found:[/] {escape(str(src_path))}")
            raise typer.Exit(code=1)
        raw_text = src_path.read_text(encoding="utf-8", errors="replace")
        source_label = str(src_path)

    try:
        ingested = ingest_interview_input(
            raw_text,
            source_label=source_label,
            profile=profile,
            me_speaker=me,
        )
    except ValueError as exc:
        err_console.print(f"[red]Input error:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    db = AssayDB(paths.db_path)
    db.sync_legacy_checks(paths.checks_dir)
    linked = db.find_latest_check(company)
    linked_check_id = linked[0] if linked else None
    linked_check = linked[1] if linked else None
    active_patterns = db.list_patterns(active_only=True)

    quiet_status = md or as_json
    try:
        if quiet_status:
            report = analyze_debrief(
                ingested,
                company=company,
                llm=llm,
                role_title=role,
                round_type=chosen_round,
                linked_check_id=linked_check_id,
                linked_check=linked_check,
                profile=profile,
                active_patterns=active_patterns,
                deep=deep,
            )
        else:
            base_msg = (
                f"Debriefing {escape(company)} ({escape(ingested.input_tier)} · "
                f"{escape(llm.provider)}/{escape(llm.model)})"
            )
            with err_console.status(f"{base_msg}...") as status:
                report = analyze_debrief(
                    ingested,
                    company=company,
                    llm=llm,
                    role_title=role,
                    round_type=chosen_round,
                    linked_check_id=linked_check_id,
                    linked_check=linked_check,
                    profile=profile,
                    active_patterns=active_patterns,
                    deep=deep,
                    on_progress=lambda step: status.update(f"{base_msg} · {escape(step)}"),
                )
    except LLMError as exc:
        err_console.print(f"[red]Debrief failed:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    saved_md: Path | None = None
    if not no_save:
        debrief_id = db.save_debrief(report)
        report = report.model_copy(update={"id": debrief_id})
        try:
            saved_md = save_debrief_markdown(report, paths.debriefs_dir)
        except OSError as exc:
            err_console.print(
                f"[yellow]Warning: debrief committed to DB ({escape(debrief_id)}), "
                f"but Markdown export failed:[/] {escape(str(exc))}"
            )

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    elif md:
        typer.echo(render_debrief_markdown(report), nl=False)
    else:
        render_debrief_terminal(report, console)
        if saved_md is not None:
            console.print(
                f"[dim]Saved: {escape(str(saved_md))} · DB id: {escape(report.id or '')} "
                f"· Log result later with: assay outcome \"{escape(company)}\" passed|rejected|ghosted[/]"
            )


@app.command()
def brief(
    company: Annotated[str, typer.Argument(help="Company name for your upcoming interview.")],
    round_type: Annotated[
        str,
        typer.Option(
            "--round",
            "-r",
            help="Upcoming round type: auto, recruiter, coding, system_design, hiring_manager, behavioral, general.",
        ),
    ] = "general",
    interviewer: Annotated[
        str | None,
        typer.Option("--interviewer", "-i", help="Interviewer name or role if known."),
    ] = None,
    cv: Annotated[
        Path | None,
        typer.Option("--cv", help="Path to cv.yaml, RenderCV YAML, or JSON Resume."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="LLM provider override."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model ID override."),
    ] = None,
    no_llm: Annotated[
        bool,
        typer.Option("--no-llm", help="Assemble instant deterministic brief from local SQLite memory."),
    ] = False,
    md: Annotated[
        bool,
        typer.Option("--md", help="Print GitHub-Flavored Markdown brief to stdout."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print structured PreCallBrief JSON to stdout."),
    ] = False,
    no_save: Annotated[
        bool,
        typer.Option("--no-save", help="Do not save brief Markdown under .assay/briefs/."),
    ] = False,
) -> None:
    """Generate a 60-second pre-call cheat sheet from your local compounding memory."""
    typed_round: RoundType = _parse_round_option(round_type, allow_auto=True) or "general"
    paths, profile, _cv_source, llm = _load_cli_runtime(
        cv=cv, provider=provider, model=model, need_llm=not no_llm
    )

    db = AssayDB(paths.db_path)
    db.sync_legacy_checks(paths.checks_dir)
    linked = db.find_latest_check(company)
    company_debriefs = db.list_debriefs(company=company, limit=5)
    related_debriefs: list = []
    if not company_debriefs:
        related_debriefs = db.search_debriefs(company, limit=3)

    ctx = BriefContext(
        company=company,
        round_type=typed_round,
        interviewer=interviewer,
        linked_check_id=linked[0] if linked else None,
        linked_check=linked[1] if linked else None,
        company_debriefs=company_debriefs,
        related_debriefs=related_debriefs,
        active_patterns=db.list_patterns(active_only=True, limit=10),
        story_stats=db.list_story_stats(),
        profile=profile,
    )

    quiet_status = md or as_json
    try:
        if quiet_status or llm is None:
            result = generate_brief(ctx, llm=llm)
        else:
            base_msg = f"Building 60-sec brief for {escape(company)} ({escape(llm.provider)}/{escape(llm.model)})"
            with err_console.status(f"{base_msg}...") as status:
                result = generate_brief(
                    ctx,
                    llm=llm,
                    on_progress=lambda step: status.update(f"{base_msg} · {escape(step)}"),
                )
    except LLMError as exc:
        err_console.print(f"[red]Brief generation failed:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    saved_md: Path | None = None
    if not no_save:
        saved_md = save_brief_markdown(result, paths.briefs_dir)

    if as_json:
        typer.echo(result.model_dump_json(indent=2))
    elif md:
        typer.echo(render_brief_markdown(result), nl=False)
    else:
        render_brief_terminal(result, console)
        if saved_md is not None:
            console.print(f"[dim]Saved: {escape(str(saved_md))}[/]")


@app.command()
def patterns(
    show_all: Annotated[
        bool,
        typer.Option("--all", help="Include improving/resolved patterns in addition to active ones."),
    ] = False,
) -> None:
    """Show your recurring interview blind spots and CV story hit-rates."""
    paths = resolve_paths()
    db = AssayDB(paths.db_path)
    pats = db.list_patterns(active_only=not show_all)
    stories = db.list_story_stats()

    if not pats and not stories:
        console.print(
            "[dim]No debrief patterns recorded yet. Run `assay debrief <transcript|-> --company <name>` first.[/]"
        )
        return

    if pats:
        table = Table(title="Recurring Interview Patterns", box=box.SIMPLE_HEAVY, expand=True)
        table.add_column("Count", justify="right", width=6, no_wrap=True)
        table.add_column("Pattern", style="bold")
        table.add_column("Category", width=14, style="dim")
        table.add_column("Fix Cue")
        for p in pats:
            table.add_row(
                f"[bold red]{p.occurrences}x[/]" if p.occurrences >= 2 else f"{p.occurrences}x",
                f"{escape(p.title)} [dim]({escape(p.slug)})[/]",
                escape(p.category),
                escape(p.fix_cue),
            )
        console.print(table)

    if stories:
        st_table = Table(title="CV Story Hit-Rate", box=box.SIMPLE_HEAVY, expand=True)
        st_table.add_column("Evidence ID", style="cyan bold")
        st_table.add_column("Hit Rate", justify="right", width=9, no_wrap=True)
        st_table.add_column("Landed / Mixed / Flat", justify="center", width=22, no_wrap=True)
        for st in stories:
            pct = f"{st.hit_rate:.0%}"
            style = "green" if st.hit_rate >= 0.7 else ("yellow" if st.hit_rate >= 0.4 else "red")
            st_table.add_row(
                escape(st.evidence_id),
                f"[{style}]{pct}[/]",
                f"[green]{st.landed}L[/] / [yellow]{st.mixed}M[/] / [red]{st.flat}F[/]",
            )
        console.print(st_table)


@app.command()
def outcome(
    company: Annotated[str, typer.Argument(help="Company name to record the round outcome for.")],
    status: Annotated[str, typer.Argument(help="Outcome: passed, rejected, ghosted, or pending.")],
    round_type: Annotated[
        str | None,
        typer.Option("--round", "-r", help="Optional round type filter if multiple rounds exist."),
    ] = None,
    debrief_id: Annotated[
        str | None,
        typer.Option("--debrief-id", help="Exact debrief ID (overrides company lookup)."),
    ] = None,
    note: Annotated[
        str | None,
        typer.Option("--note", "-n", help="Optional recruiter feedback or rejection note."),
    ] = None,
) -> None:
    """Log the real outcome (passed / rejected / ghosted) for a past interview debrief."""
    norm = status.strip().lower()
    if norm not in _VALID_OUTCOMES:
        err_console.print(
            f"[red]Invalid outcome '{escape(status)}'.[/] Choose from: {', '.join(_VALID_OUTCOMES)}."
        )
        raise typer.Exit(code=1)
    typed_outcome = cast(OutcomeStatus, norm)
    parsed_round = _parse_round_option(round_type, allow_auto=False)

    paths = resolve_paths()
    db = AssayDB(paths.db_path)
    updated = db.record_outcome(
        company,
        typed_outcome,
        debrief_id=debrief_id,
        round_type=parsed_round,
        note=note,
    )
    if updated is None:
        err_console.print(f"[yellow]No saved debrief found matching '{escape(company)}'.[/]")
        raise typer.Exit(code=1)

    console.print(
        f"[green]Updated outcome:[/] [bold]{escape(updated.company)}[/] ({escape(updated.round_type)}) "
        f"→ [bold]{escape(updated.outcome.upper())}[/] "
        f"[dim](predicted {updated.pass_odds_low}–{updated.pass_odds_high}%, id: {escape(updated.id or '')})[/]"
    )


@app.command()
def version() -> None:
    """Print assay version."""
    typer.echo(f"assay {__version__}")
