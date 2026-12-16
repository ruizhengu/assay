"""Typer CLI entrypoint for assay."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from assay import __version__
from assay.analyzer import analyze_job
from assay.config import DEFAULT_HOME_DIR, load_env_files, resolve_paths
from assay.fetchers import FetchBlockedError, fetch_job
from assay.llm import LLMError, NoProviderConfiguredError, create_llm_client, list_provider_status
from assay.profile import (
    dump_profile_yaml,
    extract_text_from_file,
    import_from_resume_text,
    load_profile,
    starter_template_yaml,
)
from assay.render import render_markdown, render_terminal_card
from assay.signals import analyze_signals
from assay.store import list_saved_reports, save_report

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


@app.command()
def version() -> None:
    """Print assay version."""
    typer.echo(f"assay {__version__}")
