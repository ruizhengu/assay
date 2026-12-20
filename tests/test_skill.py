"""Validation tests for the portable Agent Skill (skills/assay/SKILL.md)."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import get_args

import typer
import yaml

from assay import __version__
from assay.cli import app
from assay.models import (
    BriefStory,
    CitedObservation,
    CommitteeVerdict,
    DebriefReport,
    DiligenceReport,
    InputTier,
    OutcomeStatus,
    RedFlagItem,
    RoundType,
    StoryPerformanceItem,
    TalkingPoint,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_PATH = REPO_ROOT / "skills" / "assay" / "SKILL.md"


def _parse_skill(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, flags=re.DOTALL)
    assert match is not None, "SKILL.md must begin with YAML frontmatter delimited by ---"
    frontmatter = yaml.safe_load(match.group(1))
    assert isinstance(frontmatter, dict), "YAML frontmatter must be a mapping"
    return frontmatter, match.group(2)


def _registered_cli_commands() -> dict[str, set[str]]:
    """Return {command_name: {option_flags...}} from the Typer CLI app."""
    typer_group = typer.main.get_command(app)
    commands = getattr(typer_group, "commands", {})
    assert commands, "Expected registered CLI commands on assay.cli.app"
    result: dict[str, set[str]] = {}
    for cmd_name, cmd in commands.items():
        flags: set[str] = set()
        for param in cmd.params:
            if isinstance(param, typer.core.TyperOption):
                flags.update(param.opts)
                flags.update(param.secondary_opts)
        result[cmd_name] = flags
    return result


def _validate_assay_command_line(line: str, commands: dict[str, set[str]]) -> str | None:
    """Validate an `assay <subcommand> ...` snippet and return its subcommand name."""
    tokens = shlex.split(line)
    if not tokens or tokens[0] != "assay":
        return None
    assert len(tokens) >= 2, f"Bare `assay` invocation without subcommand: {line}"
    subcmd = tokens[1]
    assert subcmd in commands, f"Unknown subcommand `{subcmd}` in SKILL.md: {line}"

    valid_flags = commands[subcmd]
    for tok in tokens[2:]:
        if tok in {"|", "&&", "||", ";"}:
            break
        if tok in {"-", "<", ">"}:
            continue
        if tok.startswith("-"):
            flag = tok.split("=", 1)[0]
            assert flag in valid_flags, (
                f"Unknown flag `{flag}` for `assay {subcmd}` in SKILL.md: {line}"
            )
    return subcmd


def test_skill_frontmatter_conforms_to_agent_skills_spec() -> None:
    assert SKILL_PATH.is_file(), f"Missing {SKILL_PATH}"
    fm, body = _parse_skill(SKILL_PATH)

    name = fm.get("name")
    assert name == SKILL_PATH.parent.name == "assay"
    assert isinstance(name, str) and 1 <= len(name) <= 64
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name)

    description = fm.get("description")
    assert isinstance(description, str) and 1 <= len(description.strip()) <= 1024

    compatibility = fm.get("compatibility")
    if compatibility is not None:
        assert isinstance(compatibility, str) and len(compatibility.strip()) <= 500

    # Keep Agensi security scan clean: do not pre-approve arbitrary shell tools
    assert "allowed-tools" not in fm

    metadata = fm.get("metadata")
    assert isinstance(metadata, dict)
    for k, v in metadata.items():
        assert isinstance(k, str) and isinstance(v, str), (
            f"metadata[{k!r}] must map str -> str per Agent Skills spec"
        )
    assert metadata.get("version") == __version__
    assert body.strip()


def test_skill_cli_commands_and_flags_match_real_app() -> None:
    _, body = _parse_skill(SKILL_PATH)
    commands = _registered_cli_commands()
    all_valid_flags = {flag for flags in commands.values() for flag in flags}

    code_blocks = re.findall(r"```bash\n(.*?)```", body, flags=re.DOTALL)
    assert code_blocks, "Expected at least one bash example block in SKILL.md"

    found_commands: set[str] = set()
    for block in code_blocks:
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            subcmd = _validate_assay_command_line(line, commands)
            if subcmd:
                found_commands.add(subcmd)

    body_without_fences = re.sub(r"```.*?```", "", body, flags=re.DOTALL)
    for snippet in re.findall(r"`([^`]+)`", body_without_fences):
        if snippet.startswith("assay "):
            subcmd = _validate_assay_command_line(snippet, commands)
            if subcmd:
                found_commands.add(subcmd)
        elif re.fullmatch(r"--[a-z][a-z0-9-]*", snippet):
            assert snippet in all_valid_flags, f"Unknown inline flag `{snippet}` in SKILL.md"

    for expected in {"doctor", "init", "check", "debrief", "brief", "patterns", "outcome", "history"}:
        assert expected in found_commands, f"Expected `assay {expected}` workflow in SKILL.md"


def test_skill_documented_enums_and_fields_match_models() -> None:
    _, body = _parse_skill(SKILL_PATH)

    for literal in (
        *get_args(RoundType),
        *get_args(OutcomeStatus),
        *get_args(InputTier),
        *get_args(CommitteeVerdict),
    ):
        assert f"`{literal}`" in body, f"Expected documented literal `{literal}` in SKILL.md"

    documented_model_fields = [
        ("evidence_quote", RedFlagItem),
        ("timestamp", CitedObservation),
        ("cited_evidence_ids", TalkingPoint),
        ("evidence_id", StoryPerformanceItem),
        ("evidence_id", BriefStory),
        ("slop_audit", DiligenceReport),
        ("verification", DebriefReport),
        ("confidence_caveat", DebriefReport),
    ]
    for field_name, model_cls in documented_model_fields:
        assert field_name in body, f"Expected `{field_name}` documented in SKILL.md"
        assert field_name in model_cls.model_fields, (
            f"Documented field `{field_name}` missing from {model_cls.__name__}"
        )
