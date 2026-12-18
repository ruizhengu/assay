"""CLI end-to-end smoke tests via Typer CliRunner."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

import assay.cli as cli_mod
import assay.config as config_mod
from assay.cli import app

runner = CliRunner()


def _isolate_home(tmp_path: Path, monkeypatch) -> None:
    fake_home = tmp_path / ".home_assay"
    monkeypatch.setattr(config_mod, "DEFAULT_HOME_DIR", fake_home)
    monkeypatch.setattr(cli_mod, "DEFAULT_HOME_DIR", fake_home)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ASSAY_DATA_DIR", str(tmp_path / ".assay"))


def test_cli_version_and_doctor(tmp_path: Path, monkeypatch) -> None:
    _isolate_home(tmp_path, monkeypatch)

    res_v = runner.invoke(app, ["version"])
    assert res_v.exit_code == 0
    assert "assay 0.2.0" in res_v.output

    res_d = runner.invoke(app, ["doctor"])
    assert res_d.exit_code == 0
    assert "LLM" in res_d.output


def test_cli_init_from_rendercv_and_check_no_llm_history(tmp_path: Path, monkeypatch) -> None:
    _isolate_home(tmp_path, monkeypatch)

    # Create a RenderCV source file
    rc_path = tmp_path / "my_rendercv.yaml"
    rc_path.write_text(
        yaml.safe_dump(
            {
                "cv": {
                    "name": "Test Engineer",
                    "location": "London, UK",
                    "sections": {
                        "Professional Summary": ["AI Engineer. No sponsorship required."],
                        "Technical Skills": [{"label": "Core", "details": "Python, LangGraph"}],
                        "Experience": [
                            {
                                "company": "Synthesized",
                                "position": "AI Engineer",
                                "highlights": ["Cut eval cost by 70%."],
                            }
                        ],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    res_init = runner.invoke(app, ["init", "--from", str(rc_path)])
    assert res_init.exit_code == 0
    assert (tmp_path / "cv.yaml").exists()
    assert "Converted rendercv" in res_init.output

    # Overwrite guard without --force
    res_dup = runner.invoke(app, ["init"])
    assert res_dup.exit_code == 1

    # Check a local JD file in deterministic --no-llm mode with --json
    jd_file = tmp_path / "sample_jd.md"
    jd_file.write_text(
        "# Senior AI Engineer (Remote)\n"
        "Salary: £110,000 - £140,000 per year.\n"
        "Engineers are expected 4 days a week in-office in London.\n",
        encoding="utf-8",
    )

    res_check = runner.invoke(app, ["check", str(jd_file), "--no-llm", "--json"])
    assert res_check.exit_code == 0
    payload = json.loads(res_check.output)
    assert payload["verdict"] == "SCAN_ONLY"
    assert payload["personalized"] is True
    assert any(rf["title"] == "Remote Contradiction" for rf in payload["red_flags"])

    res_md = runner.invoke(app, ["check", str(jd_file), "--no-llm", "--md", "--no-save"])
    assert res_md.exit_code == 0
    assert "# [SCAN_ONLY]" in res_md.output
    assert "Remote Contradiction" in res_md.output

    # Verify files were saved and history displays the entry and saved filename
    saved_mds = list((tmp_path / ".assay" / "checks").glob("*.md"))
    assert len(saved_mds) == 1

    res_hist = runner.invoke(app, ["history"], env={"COLUMNS": "140"})
    assert res_hist.exit_code == 0
    assert "Senior AI" in res_hist.output
    assert "Engineer" in res_hist.output
    assert "1R/0W" in res_hist.output
    assert ".md" in res_hist.output


def test_cli_check_fast_vs_deep_modes(tmp_path: Path, monkeypatch) -> None:
    _isolate_home(tmp_path, monkeypatch)
    jd = tmp_path / "role.md"
    jd.write_text("# AI Engineer\nBuild Python agents. Salary: £100k - £130k.\n", encoding="utf-8")

    res_fast = runner.invoke(app, ["check", str(jd), "--no-llm", "--json", "--no-save"])
    assert res_fast.exit_code == 0
    assert json.loads(res_fast.output)["mode"] == "fast"

    res_deep = runner.invoke(app, ["check", str(jd), "--no-llm", "--deep", "--json", "--no-save"])
    assert res_deep.exit_code == 0
    assert json.loads(res_deep.output)["mode"] == "deep"


def test_cli_v02_compounding_loop_debrief_patterns_brief_outcome(tmp_path: Path, monkeypatch) -> None:
    _isolate_home(tmp_path, monkeypatch)

    class StubLLM:
        provider = "fake"
        model = "fake-1"

        def complete_json(self, system: str, user: str, *, reasoning_effort=None, on_progress=None):
            del system, user, reasoning_effort, on_progress
            return {
                "verdict": "LEAN_HIRE",
                "round_type": "coding",
                "calibrated_level": "Senior",
                "pass_odds_low": 55,
                "pass_odds_high": 70,
                "committee_summary": "Good debugging recovery after one nudge.",
                "interviewer_intel": {"tech_stack": ["LangGraph"], "next_round_clues": ["System design next"]},
                "story_performance": [],
                "pattern_signals": [
                    {
                        "slug": "clarify-constraints-first",
                        "title": "Coding before clarifying constraints",
                        "category": "debugging",
                        "fix_cue": "Spend 2 minutes confirming edge cases first.",
                    }
                ],
            }

    monkeypatch.setattr(cli_mod, "create_llm_client", lambda provider=None, model=None: StubLLM())

    recap_file = tmp_path / "archways_recap.txt"
    recap_file.write_text(
        "Wispr Flow recap: Finished Archways coding round. Started coding a bit early before clarifying constraints. "
        "They use LangGraph and said system design is next.",
        encoding="utf-8",
    )

    res_deb = runner.invoke(app, ["debrief", str(recap_file), "--company", "Archways", "--round", "auto", "--json"])
    assert res_deb.exit_code == 0
    deb_payload = json.loads(res_deb.output)
    assert deb_payload["input_tier"] == "recap_or_summary"
    assert deb_payload["verdict"] == "LEAN_HIRE"
    assert deb_payload["id"]

    # Also verify terminal rendering does not crash on bracketed timestamps/IDs
    res_term = runner.invoke(app, ["debrief", str(recap_file), "--company", "Archways", "--no-save"])
    assert res_term.exit_code == 0
    assert "Archways" in res_term.output

    res_pat = runner.invoke(app, ["patterns"], env={"COLUMNS": "140"})
    assert res_pat.exit_code == 0
    assert "clarify-constraints-first" in res_pat.output

    res_brief = runner.invoke(app, ["brief", "Archways", "--round", "system_design", "--no-llm", "--json"])
    assert res_brief.exit_code == 0
    brief_payload = json.loads(res_brief.output)
    assert brief_payload["top_traps"][0]["pattern_slug"] == "clarify-constraints-first"
    assert any("LangGraph" in x for x in brief_payload["prior_round_intel"])

    res_out = runner.invoke(app, ["outcome", "Archways", "passed", "--note", "Moved to final round"])
    assert res_out.exit_code == 0
    assert "PASSED" in res_out.output

    # #8: blank --round must fail validation instead of silently updating latest debrief
    res_bad_round = runner.invoke(app, ["outcome", "Archways", "rejected", "--round", " "])
    assert res_bad_round.exit_code == 1
