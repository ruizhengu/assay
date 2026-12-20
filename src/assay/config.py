"""Local paths, CV discovery, and environment configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HOME_DIR = Path.home() / ".assay"


@dataclass(frozen=True)
class AssayPaths:
    data_dir: Path
    checks_dir: Path
    debriefs_dir: Path
    briefs_dir: Path
    db_path: Path
    cv_path: Path | None


def resolve_data_dir(cwd: Path | None = None) -> Path:
    """Resolve storage directory: ASSAY_DATA_DIR -> ./.assay (if local project) -> ~/.assay."""
    env_dir = os.environ.get("ASSAY_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    base = cwd or Path.cwd()
    local_dir = base / ".assay"
    if local_dir.exists() or (base / "cv.yaml").exists():
        return local_dir
    return DEFAULT_HOME_DIR


def resolve_cv_path(explicit_cv: Path | None = None, cwd: Path | None = None) -> Path | None:
    """Resolve CV file in precedence order: --cv -> ./cv.yaml -> ~/.assay/cv.yaml."""
    if explicit_cv is not None:
        resolved = explicit_cv.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"CV file not found: {resolved}")
        return resolved

    base = cwd or Path.cwd()
    candidates = [
        base / "cv.yaml",
        DEFAULT_HOME_DIR / "cv.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _parse_env_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].strip()
    if "=" not in stripped:
        return None
    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return key, value


def load_env_files(cwd: Path | None = None, home_dir: Path | None = None) -> list[Path]:
    """Load key=value pairs from ./.env and ~/.assay/.env without overriding existing shell env.

    Precedence: existing shell env > ./.env > ~/.assay/.env.
    """
    base = cwd or Path.cwd()
    home = home_dir or DEFAULT_HOME_DIR
    loaded: list[Path] = []
    for env_path in (base / ".env", home / ".env"):
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_env_line(line)
            if parsed is not None:
                key, value = parsed
                os.environ.setdefault(key, value)
        loaded.append(env_path)
    return loaded


def resolve_paths(explicit_cv: Path | None = None, cwd: Path | None = None) -> AssayPaths:
    data_dir = resolve_data_dir(cwd=cwd)
    cv_path = resolve_cv_path(explicit_cv=explicit_cv, cwd=cwd)
    return AssayPaths(
        data_dir=data_dir,
        checks_dir=data_dir / "checks",
        debriefs_dir=data_dir / "debriefs",
        briefs_dir=data_dir / "briefs",
        db_path=data_dir / "assay.db",
        cv_path=cv_path,
    )
