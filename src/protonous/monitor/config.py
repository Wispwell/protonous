"""The monitor's saved settings: the paths it searches for trace databases.

They live in `monitor.json` in the user's config directory, as platformdirs places
it (`~/.config/protonous` on Linux, `~/Library/Application Support/protonous` on
macOS, `%APPDATA%\\protonous` on Windows), or in `$PROTONOUS_CONFIG_DIR` when that
is set: a monitor container points it at a mounted volume, tests at a temp dir.
"""
from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ValidationError

from protonous import ConfigurationError

CONFIG_FILE = "monitor.json"
CONFIG_DIR_ENV = "PROTONOUS_CONFIG_DIR"


class MonitorConfig(BaseModel):
    paths: list[Path] = []  # absolute; directories or database files


def config_path() -> Path:
    override = os.environ.get(CONFIG_DIR_ENV)
    if override:
        return Path(override) / CONFIG_FILE
    try:
        import platformdirs
    except ImportError as e:  # the core installs without the monitor's extra
        raise ConfigurationError("the monitor needs its extra: pip install 'protonous[cli]'") from e
    return Path(platformdirs.user_config_dir("protonous", appauthor=False)) / CONFIG_FILE


def load() -> MonitorConfig:
    """The saved settings, or the defaults if nothing is saved yet."""
    path = config_path()
    if not path.is_file():
        return MonitorConfig()
    try:
        return MonitorConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as e:
        raise ConfigurationError(f"{path}: not a valid monitor config ({e})") from e


def save(config: MonitorConfig) -> Path:
    """Write the settings, replacing the file in one step; returns its path."""
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def absolute(path: str | Path) -> Path:
    """How a search path is stored and compared: `~` expanded, made absolute and
    resolved. It doesn't have to exist (a mount may come later)."""
    return Path(path).expanduser().resolve()


def add_path(path: str | Path) -> bool:
    """Save a search path; False if it was saved already."""
    config = load()
    new = absolute(path)
    if new in config.paths:
        return False
    config.paths.append(new)
    save(config)
    return True


def remove_path(path: str | Path) -> bool:
    """Forget a search path; False if it wasn't saved."""
    config = load()
    old = absolute(path)
    if old not in config.paths:
        return False
    config.paths.remove(old)
    save(config)
    return True
