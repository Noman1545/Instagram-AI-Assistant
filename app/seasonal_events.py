"""Config-driven calendar and moon-sighting seasonal event selection."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from app.profiles import ProfileRole

DEFAULT_SEASONAL_CONFIG = Path("config/seasonal_events.example.json")
LOCAL_SEASONAL_CONFIG = Path("config/seasonal_events.local.json")
PROFILE_ROLES = ("friend", "bestie", "gf", "default")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DateWindow:
    start: date
    end: date


@dataclass(frozen=True)
class SeasonalEvent:
    name: str
    enabled: bool
    priority: int
    default_message: str
    role_notes: Mapping[str, str]
    once_per_sender_per_event: bool
    fixed_month: int | None = None
    fixed_day: int | None = None
    before_days: int = 0
    after_days: int = 0
    sighting_key: str | None = None
    duration_days: int = 1
    approximate_windows: tuple[DateWindow, ...] = ()

    def message_for(self, role: ProfileRole) -> str:
        return self.role_notes.get(role, self.role_notes.get("default", self.default_message))

    def instance_key(
        self,
        config: SeasonalConfig,
        current: datetime,
        override: str,
    ) -> str:
        local_date = current.astimezone(config.timezone).date()
        if self.fixed_month is not None and self.fixed_day is not None:
            for year in (local_date.year - 1, local_date.year, local_date.year + 1):
                try:
                    occurrence = date(year, self.fixed_month, self.fixed_day)
                except ValueError:
                    continue
                if occurrence - timedelta(days=self.before_days) <= local_date <= (
                    occurrence + timedelta(days=self.after_days)
                ):
                    return occurrence.isoformat()
        if self.sighting_key:
            sighting = config.sightings.get(self.sighting_key)
            if sighting is not None:
                return sighting.isoformat()
        if config.approximate_windows_enabled:
            for window in self.approximate_windows:
                if window.start <= local_date <= window.end:
                    return window.start.isoformat()
        return "manual" if override != "auto" else local_date.isoformat()


@dataclass(frozen=True)
class SeasonalConfig:
    timezone: ZoneInfo
    events: Mapping[str, SeasonalEvent]
    sightings: Mapping[str, date | None]
    approximate_windows_enabled: bool


def load_seasonal_config(
    environment: Mapping[str, str],
    *,
    default_path: Path = DEFAULT_SEASONAL_CONFIG,
) -> tuple[SeasonalConfig, str]:
    """Load seasonal settings; an explicit local file replaces the example file."""
    configured_path = environment.get("BOT_SEASONAL_CONFIG", "").strip()
    if configured_path:
        path = Path(configured_path)
    elif LOCAL_SEASONAL_CONFIG.is_file():
        path = LOCAL_SEASONAL_CONFIG
    else:
        path = default_path

    try:
        contents = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if not configured_path and path != LOCAL_SEASONAL_CONFIG:
            raise
        logger.warning(
            "Seasonal config %s not found; falling back to %s",
            path,
            default_path,
        )
        contents = default_path.read_text(encoding="utf-8")

    data = json.loads(contents)
    if not isinstance(data, dict):
        raise TypeError("Seasonal configuration must be a JSON object")
    timezone_name = (
        environment.get("BOT_TIMEZONE", "").strip()
        or str(data.get("timezone", "UTC"))
    )
    timezone = ZoneInfo(timezone_name)
    events_data = data.get("events")
    if not isinstance(events_data, dict):
        raise TypeError("'events' must be a JSON object")
    events = {
        name: _parse_event(name, value)
        for name, value in events_data.items()
        if isinstance(name, str)
    }
    if len(events) != len(events_data):
        raise TypeError("Seasonal event names must be strings")

    sightings_data = data.get("sightings", {})
    if not isinstance(sightings_data, dict):
        raise TypeError("'sightings' must be a JSON object")
    sightings = {
        key: _parse_optional_date(value, f"sightings.{key}")
        for key, value in sightings_data.items()
        if isinstance(key, str)
    }
    if len(sightings) != len(sightings_data):
        raise TypeError("Sighting keys must be strings")

    approximate_enabled = data.get("approximate_windows_enabled", False)
    if not isinstance(approximate_enabled, bool):
        raise TypeError("'approximate_windows_enabled' must be a boolean")
    override = environment.get("BOT_EVENT_OVERRIDE", "auto").strip().lower() or "auto"
    if override not in {"auto", "none"}:
        event = events.get(override)
        if event is None or not event.enabled:
            raise ValueError(f"Unknown or disabled seasonal event override: {override}")
    return (
        SeasonalConfig(
            timezone=timezone,
            events=events,
            sightings=sightings,
            approximate_windows_enabled=approximate_enabled,
        ),
        override,
    )


def select_active_event(
    config: SeasonalConfig,
    *,
    override: str = "auto",
    now: datetime | None = None,
) -> SeasonalEvent | None:
    """Select the enabled event with highest priority for the local calendar date."""
    if override == "none":
        return None
    if override != "auto":
        event = config.events.get(override)
        if event is None or not event.enabled:
            raise ValueError(f"Unknown or disabled seasonal event override: {override}")
        return event

    current = now or datetime.now(config.timezone)
    if current.tzinfo is None:
        raise ValueError("Seasonal event evaluation requires a timezone-aware datetime")
    local_date = current.astimezone(config.timezone).date()
    active = [
        event
        for event in config.events.values()
        if event.enabled and _event_is_active(event, config, local_date)
    ]
    return min(active, key=lambda event: (-event.priority, event.name)) if active else None


def _event_is_active(
    event: SeasonalEvent,
    config: SeasonalConfig,
    current: date,
) -> bool:
    if event.fixed_month is not None and event.fixed_day is not None:
        for year in (current.year - 1, current.year, current.year + 1):
            try:
                occurrence = date(year, event.fixed_month, event.fixed_day)
            except ValueError:
                continue
            if occurrence - timedelta(days=event.before_days) <= current <= (
                occurrence + timedelta(days=event.after_days)
            ):
                return True

    if event.sighting_key:
        sighting = config.sightings.get(event.sighting_key)
        if (
            sighting
            and sighting <= current
            < sighting + timedelta(days=event.duration_days)
        ):
            return True

    if config.approximate_windows_enabled:
        return any(window.start <= current <= window.end for window in event.approximate_windows)
    return False


def _parse_event(name: str, data: object) -> SeasonalEvent:
    if not isinstance(data, dict):
        raise TypeError(f"Event '{name}' must be a JSON object")
    enabled = data.get("enabled", False)
    priority = data.get("priority", 0)
    once = data.get("once_per_sender_per_event", True)
    if not isinstance(enabled, bool) or not isinstance(once, bool):
        raise TypeError(f"Event '{name}' enabled and once setting must be booleans")
    if not isinstance(priority, int) or isinstance(priority, bool):
        raise TypeError(f"Event '{name}' priority must be an integer")

    default_message = data.get("default_message", "")
    if not isinstance(default_message, str) or not default_message.strip():
        raise ValueError(f"Event '{name}' must define a non-empty default_message")
    role_notes_data = data.get("role_notes", {})
    if not isinstance(role_notes_data, dict):
        raise TypeError(f"Event '{name}' role_notes must be a JSON object")
    role_notes: dict[str, str] = {}
    for role, message in role_notes_data.items():
        if role not in PROFILE_ROLES or not isinstance(message, str) or not message.strip():
            raise ValueError(f"Event '{name}' has an invalid role note for '{role}'")
        role_notes[role] = message

    fixed_date = data.get("fixed_date")
    month: int | None = None
    day: int | None = None
    before_days = after_days = 0
    if fixed_date is not None:
        if not isinstance(fixed_date, dict):
            raise TypeError(f"Event '{name}' fixed_date must be an object")
        month = fixed_date.get("month")
        day = fixed_date.get("day")
        if (
            not isinstance(month, int)
            or isinstance(month, bool)
            or not isinstance(day, int)
            or isinstance(day, bool)
        ):
            raise TypeError(f"Event '{name}' fixed_date month and day must be integers")
        date(2000, month, day)
        window = data.get("active_window", {})
        if not isinstance(window, dict):
            raise TypeError(f"Event '{name}' active_window must be an object")
        before_days = _nonnegative_int(window.get("before_days", 0), name)
        after_days = _nonnegative_int(window.get("after_days", 0), name)

    sighting_key = data.get("sighting_key")
    if sighting_key is not None and not isinstance(sighting_key, str):
        raise TypeError(f"Event '{name}' sighting_key must be a string")
    duration_days = _positive_int(data.get("duration_days", 1), name)
    windows_data = data.get("approximate_windows", [])
    if not isinstance(windows_data, list):
        raise TypeError(f"Event '{name}' approximate_windows must be a list")
    windows: list[DateWindow] = []
    for index, value in enumerate(windows_data):
        if not isinstance(value, dict):
            raise TypeError(f"Event '{name}' approximate window must be an object")
        start = _parse_optional_date(
            value.get("start_date"),
            f"{name}.approximate_windows[{index}].start_date",
        )
        end = _parse_optional_date(
            value.get("end_date"),
            f"{name}.approximate_windows[{index}].end_date",
        )
        if start is None or end is None or end < start:
            raise ValueError(f"Event '{name}' approximate window must have ordered dates")
        windows.append(DateWindow(start, end))

    return SeasonalEvent(
        name=name,
        enabled=enabled,
        priority=priority,
        default_message=default_message,
        role_notes=role_notes,
        once_per_sender_per_event=once,
        fixed_month=month,
        fixed_day=day,
        before_days=before_days,
        after_days=after_days,
        sighting_key=sighting_key,
        duration_days=duration_days,
        approximate_windows=tuple(windows),
    )


def _parse_optional_date(value: object, field: str) -> date | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"'{field}' must be a YYYY-MM-DD string or null")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"'{field}' must be a YYYY-MM-DD date") from error
    if parsed.isoformat() != value:
        raise ValueError(f"'{field}' must use YYYY-MM-DD format")
    return parsed


def _nonnegative_int(value: object, event_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"Event '{event_name}' day window must be a non-negative integer")
    return value


def _positive_int(value: object, event_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"Event '{event_name}' duration_days must be a positive integer")
    return value


class SeasonalGreetingGuard:
    """Prevent repeated greeting lines from being sent to the same sender."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._sent: set[tuple[str, str]] = set()

    async def claim(self, sender_id: str, event_name: str) -> bool:
        key = (sender_id, event_name)
        async with self._lock:
            if key in self._sent:
                return False
            self._sent.add(key)
            return True


Clock = Callable[[], datetime]
