"""Read repo-local credentials without executing shell code or logging values."""
from __future__ import annotations

import os
import re
from pathlib import Path


REPO_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"Invalid .env assignment on line {number}")
        if value.startswith(("'", '"')):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"Unclosed .env quote on line {number}")
            value = value[1:-1]
        values[name] = value
    return values


def get_secret(name: str) -> str | None:
    # An explicit shell value (even empty) takes precedence over the file.
    if name in os.environ:
        return os.environ[name]
    return read_env_file(REPO_ENV_PATH).get(name)
