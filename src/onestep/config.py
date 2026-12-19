"""Local paths and settings. Everything lives under ONESTEP_HOME (default ~/.onestep)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    home: Path

    @property
    def db_path(self) -> Path:
        return self.home / "memory.db"


def load_settings() -> Settings:
    home = Path(os.environ.get("ONESTEP_HOME", Path.home() / ".onestep")).expanduser()
    return Settings(home=home)
