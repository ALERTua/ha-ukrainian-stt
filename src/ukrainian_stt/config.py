"""Settings that the server reads from environment variables."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

TRUE_VALUES = ("1", "true", "yes", "on", "y", "t")
FALSE_VALUES = ("0", "false", "no", "off", "n", "f", "")
DEVICES = ("cpu", "cuda")
# the names that both Python logging and uvicorn accept; the aliases are the other names of logging
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
LOG_LEVEL_ALIASES = {"WARN": "WARNING", "FATAL": "CRITICAL"}
CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
# None on Windows and macOS, which have no os.sched_getaffinity
SCHED_GETAFFINITY: Callable[[int], set[int]] | None = getattr(os, "sched_getaffinity", None)


class SettingsError(ValueError):
    """An environment variable holds a value that the server cannot use."""


def _bool(env: Mapping[str, str], name: str, *, default: bool) -> bool:
    raw = env.get(name)
    if raw is None:
        return default

    value = raw.strip().lower()
    if value in TRUE_VALUES:
        return True

    if value in FALSE_VALUES:
        return False

    msg = f"{name}={raw!r} is not a boolean. Use 1 or 0."
    raise SettingsError(msg)


def _int(env: Mapping[str, str], name: str, *, default: int) -> int:
    raw = env.get(name, "")
    value = raw.strip()
    if not value:
        return default

    if not (value.isascii() and value.isdigit()):
        msg = f"{name}={raw!r} is not a whole number from 0."
        raise SettingsError(msg)

    return int(value)


def _choice(env: Mapping[str, str], name: str, *, default: str, choices: tuple[str, ...]) -> str:
    value = env.get(name, default).strip().lower() or default
    if value not in choices:
        msg = f"{name}={value!r} is not one of {', '.join(choices)}."
        raise SettingsError(msg)

    return value


def _log_level(env: Mapping[str, str], name: str, *, default: str) -> str:
    raw = env.get(name, "")
    value = raw.strip().upper() or default
    value = LOG_LEVEL_ALIASES.get(value, value)
    if value not in LOG_LEVELS:
        msg = f"{name}={raw!r} is not one of {', '.join(LOG_LEVELS)}."
        raise SettingsError(msg)

    return value


def _cpu_limit_threads() -> int:
    """Whole CPUs of the container limit (cgroup v2), or 0 when there is no limit or the file is unusable."""
    try:
        quota, period = CGROUP_CPU_MAX.read_text(encoding="ascii").split()
    except OSError, ValueError:
        return 0

    if not (quota.isdigit() and period.isdigit() and int(period) > 0):
        return 0

    return math.ceil(int(quota) / int(period))


def _affinity_threads() -> int:
    """Size of the affinity set (`--cpuset-cpus`), or 0 when it holds all host CPUs or is unknown."""
    if SCHED_GETAFFINITY is None:
        return 0

    try:
        cpus = len(SCHED_GETAFFINITY(0))
    except OSError:
        return 0

    # glibc counts the host CPUs (musl counts the set), so a set of all of them is no pinning
    host = os.cpu_count()
    if host is not None and cpus >= host:
        return 0

    return cpus


def _auto_threads() -> int:
    """Threads for THREADS=0: the smaller of the container CPU limit and the affinity set, 0 when neither limits."""
    return min((n for n in (_cpu_limit_threads(), _affinity_threads()) if n), default=0)


@dataclass(frozen=True)
class Settings:
    """Server settings. Each field has the environment variable of the same name in upper case."""

    http_host: str = "0.0.0.0"
    http_port: int = 8000
    wyoming_host: str = "0.0.0.0"
    wyoming_port: int = 10200
    device: str = "cpu"
    preload: bool = True
    web_ui: bool = False
    unload_after_seconds: int = 0
    threads: int = 0
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Read the settings from the environment, with the defaults of this class."""
        env = os.environ if env is None else env
        defaults = cls()
        return cls(
            http_host=env.get("HTTP_HOST", defaults.http_host),
            http_port=_int(env, "HTTP_PORT", default=defaults.http_port),
            wyoming_host=env.get("WYOMING_HOST", defaults.wyoming_host),
            wyoming_port=_int(env, "WYOMING_PORT", default=defaults.wyoming_port),
            device=_choice(env, "DEVICE", default=defaults.device, choices=DEVICES),
            preload=_bool(env, "PRELOAD", default=defaults.preload),
            web_ui=_bool(env, "WEB_UI", default=defaults.web_ui),
            unload_after_seconds=_int(env, "UNLOAD_AFTER_SECONDS", default=defaults.unload_after_seconds),
            # the libraries start a thread per host core, so a container limit or CPU pinning must set the number
            threads=_int(env, "THREADS", default=defaults.threads) or _auto_threads(),
            log_level=_log_level(env, "LOG_LEVEL", default=defaults.log_level),
        )
