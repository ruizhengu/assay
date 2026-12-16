"""Tests for deterministic BS signals (comp, staleness, traps, sibling ranking)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from assay.models import CandidateConstraints, CompBand, CVProfile, JobPosting, SiblingRole
from assay.signals import analyze_signals, extract_comp_from_text


def test_extract_comp_supports_usd_gbp_eur_and_ignores_funding() -> None:
    band_gbp = extract_comp_from_text("We raised $25M Series A. Base salary is £95,000 - £125,000 per year.")
    assert band_gbp is not None
    assert band_gbp.currency == "GBP"
    assert band_gbp.min_amount == 95000
    assert band_gbp.max_amount == 125000

    band_usd = extract_comp_from_text("Compensation: $180k–$240k plus equity.")
    assert band_usd is not None
    assert band_usd.currency == "USD"
    assert band_usd.min_amount == 180000
    assert band_usd.max_amount == 240000

    band_cad = extract_comp_from_text("Salary: CA$100,000 - $120,000 per year.")
    assert band_cad is not None
    assert band_cad.currency == "CAD"

    band_cad_space = extract_comp_from_text("Salary: CAD $100,000 - $120,000 per year.")
    assert band_cad_space is not None
    assert band_cad_space.currency == "CAD"

    band_aud = extract_comp_from_text("Salary: A$120,000 - $150,000 per year.")
    assert band_aud is not None
    assert band_aud.currency == "AUD"

    # Unsupported prefixed currencies & mismatched bounds must not be misparsed as USD
    assert extract_comp_from_text("Salary: NZ$100,000 - $120,000 per year.") is None
    assert extract_comp_from_text("Salary: NZD $100,000 - $120,000 per year.") is None
    assert extract_comp_from_text("Salary: CA$100,000 - £120,000 per year.") is None


def test_cad_comp_does_not_trigger_usd_floor_dealbreaker() -> None:
    now = datetime(2026, 12, 16, tzinfo=UTC)
    profile = CVProfile(constraints=CandidateConstraints(min_base=130000, currency="USD"))
    job = JobPosting(
        company="MapleCo",
        title="AI Engineer",
        description_text="Salary: CAD $100,000 - $120,000 per year.",
    )
    signals = analyze_signals(job, profile=profile, now=now)
    codes = {f.code for f in signals.flags}
    assert "comp_below_floor" not in codes
    assert "comp_currency_mismatch" in codes


def test_comp_wide_spread_and_below_floor_dealbreaker() -> None:
    now = datetime(2026, 12, 16, tzinfo=UTC)
    profile = CVProfile(constraints=CandidateConstraints(min_base=110000, currency="GBP"))
    job = JobPosting(
        company="Lowball Ltd",
        title="AI Engineer",
        comp=CompBand(min_amount=60000, max_amount=100000, currency="GBP", interval="yearly"),
        published_at=now - timedelta(days=95),
        description_text="Build AI tools.",
    )
    signals = analyze_signals(job, profile=profile, now=now)
    codes = {f.code: f for f in signals.flags}

    assert "comp_wide_spread" in codes
    assert "comp_below_floor" in codes
    assert codes["comp_below_floor"].severity == "red"
    assert codes["comp_below_floor"].category == "dealbreaker"
    assert "stale_posting_90d" in codes
    assert codes["stale_posting_90d"].severity == "red"
    assert signals.age_days == 95


def test_remote_contradiction_and_visa_trap_quotes() -> None:
    now = datetime(2026, 12, 16, tzinfo=UTC)
    profile = CVProfile(constraints=CandidateConstraints(requires_visa_sponsorship=True))
    job = JobPosting(
        company="BaitCo",
        title="Senior Engineer (Remote)",
        workplace_type="Remote",
        description_text=(
            "Great team building developer tools. "
            "Note that engineers are expected 4 days a week in-office in Austin. "
            "We are unable to sponsor visas at this time."
        ),
    )
    signals = analyze_signals(job, profile=profile, now=now)
    codes = {f.code: f for f in signals.flags}

    assert "remote_contradiction" in codes
    assert codes["remote_contradiction"].severity == "red"
    assert "4 days a week in-office" in (codes["remote_contradiction"].evidence_quote or "")

    assert "visa_no_sponsorship" in codes
    assert codes["visa_no_sponsorship"].severity == "red"
    assert "unable to sponsor" in (codes["visa_no_sponsorship"].evidence_quote or "").lower()


def test_sibling_role_ranking_prioritizes_target_roles_and_filters_unrelated() -> None:
    now = datetime(2026, 12, 16, tzinfo=UTC)
    profile = CVProfile(
        constraints=CandidateConstraints(target_roles=["AI Engineer", "Product Engineer"]),
        skills=["Python", "LangGraph", "TypeScript"],
    )
    job = JobPosting(
        company="GoodCo",
        title="Backend Engineer",
        department="Engineering",
        description_text="Comp: $170k - $200k.",
        sibling_roles=[
            SiblingRole(title="Account Executive, EMEA", department="Sales"),
            SiblingRole(
                title="Staff AI Product Engineer",
                department="Engineering",
                comp_summary="$210k – $250k",
                comp_max=250000,
                comp_currency="USD",
                published_at=now - timedelta(days=3),
            ),
            SiblingRole(
                title="Senior Python Agent Engineer",
                department="Engineering",
                published_at=now - timedelta(days=20),
            ),
            SiblingRole(title="Corporate Paralegal", department="Legal"),
        ],
    )
    signals_fast = analyze_signals(job, profile=profile, now=now, include_siblings=False)
    assert signals_fast.top_siblings == []

    signals = analyze_signals(job, profile=profile, now=now, include_siblings=True)
    titles = [s.title for s in signals.top_siblings]

    assert "Staff AI Product Engineer" == titles[0]
    assert "higher comp" in (signals.top_siblings[0].match_reason or "")
    assert "Senior Python Agent Engineer" in titles
    assert "Account Executive, EMEA" not in titles
    assert "Corporate Paralegal" not in titles


def test_plain_hybrid_no_sponsorship_us_citizen_and_expired_valid_through() -> None:
    now = datetime(2026, 12, 16, tzinfo=UTC)
    profile = CVProfile(constraints=CandidateConstraints(requires_visa_sponsorship=True))
    job = JobPosting(
        company="GovTech",
        title="Remote AI Engineer",
        workplace_type="Remote",
        raw_metadata={"valid_through": "2026-11-01T00:00:00+00:00"},
        description_text=(
            "This is a hybrid role based out of Boston with US timezones only. "
            "No sponsorship available. Must be a US Citizen."
        ),
    )
    signals = analyze_signals(job, profile=profile, now=now)
    codes = {f.code: f for f in signals.flags}

    assert codes["posting_expired"].severity == "red"
    assert codes["remote_contradiction"].severity == "red"
    assert codes["geo_restricted_remote"].severity == "warn"
    assert codes["visa_no_sponsorship"].severity == "red"
    assert codes["clearance_or_citizenship"].severity == "red"
