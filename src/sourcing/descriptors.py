"""Load and validate source descriptors (descriptors.yaml)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from apscheduler.triggers.cron import CronTrigger
from pydantic import BaseModel, Field, field_validator

DEFAULT_PATH = Path(__file__).with_name("descriptors.yaml")

# Standard cron numbers weekdays 0-7 with 0 and 7 = Sunday. APScheduler 3's
# CronTrigger numbers them 0 = Monday, and from_crontab passes the field
# through unchanged, so "* * * * 0" would fire on Monday. Translate to names.
_CRON_DOW = {
    "0": "sun",
    "1": "mon",
    "2": "tue",
    "3": "wed",
    "4": "thu",
    "5": "fri",
    "6": "sat",
    "7": "sun",
}


def cron_trigger(expr: str, timezone: str = "UTC") -> CronTrigger:
    """Build a CronTrigger from a standard 5-field crontab expression."""
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError(f"expected 5 cron fields, got {len(fields)}: {expr!r}")
    minute, hour, day, month, dow = fields
    dow = re.sub(r"(?<![/\d])[0-7](?!\d)", lambda m: _CRON_DOW[m.group(0)], dow)
    return CronTrigger(
        minute=minute,
        hour=hour,
        day=day,
        month=month,
        day_of_week=dow,
        timezone=ZoneInfo(timezone),
    )


class SourceDescriptor(BaseModel):
    source_id: str
    jurisdiction: str
    endpoint_style: str
    base_url: str
    doc_types: list[str] = Field(default_factory=list)
    rate_limit_rps: float = 0.5
    schedule: str
    timezone: str = "UTC"
    max_documents_per_run: int = 200
    license: str = "verify-pending"
    attribution: str = ""
    is_official: bool = True
    language: str = "id"
    enabled: bool = True

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown timezone {value!r}") from exc
        return value

    @field_validator("schedule")
    @classmethod
    def _valid_cron(cls, value: str) -> str:
        cron_trigger(value)  # raises ValueError on a bad expression
        return value

    @field_validator("rate_limit_rps")
    @classmethod
    def _sane_rate(cls, value: float) -> float:
        if not 0 < value <= 5:
            raise ValueError("rate_limit_rps must be between 0 and 5")
        return value

    def trigger(self) -> CronTrigger:
        """Cron trigger evaluated in the descriptor's own timezone."""
        return cron_trigger(self.schedule, self.timezone)


def load_descriptors(path: Optional[Path] = None) -> list[SourceDescriptor]:
    raw = yaml.safe_load((path or DEFAULT_PATH).read_text(encoding="utf-8")) or []
    descriptors = [SourceDescriptor.model_validate(item) for item in raw]
    ids = [d.source_id for d in descriptors]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate source_id: {sorted(duplicates)}")
    return descriptors


def get_descriptor(source_id: str, path: Optional[Path] = None) -> SourceDescriptor:
    for descriptor in load_descriptors(path):
        if descriptor.source_id == source_id:
            return descriptor
    raise KeyError(source_id)
