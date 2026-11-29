"""Base class for sourcing connectors (one class per endpoint_style)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Optional

from src.sourcing.models import RawRecord, canonical_from_slug

if TYPE_CHECKING:
    from src.sourcing.descriptors import SourceDescriptor
    from src.sourcing.http import PoliteClient


class SourcingConnector(ABC):
    """Lists and fetches instruments from one source.

    ``sync`` yields raw records; it never validates or ingests. It updates
    ``cursor_hint`` as it goes, and the runner persists that cursor only when
    the whole run was clean.
    """

    endpoint_style: str = ""

    def __init__(
        self,
        descriptor: SourceDescriptor,
        http: PoliteClient,
        known_canonical_ids: Optional[set[str]] = None,
    ) -> None:
        self.descriptor = descriptor
        self.http = http
        self.known = known_canonical_ids or set()
        self.cursor_hint: dict[str, Any] = {}

    def is_known(self, slug: str) -> bool:
        canonical = canonical_from_slug(slug)
        return canonical is not None and canonical in self.known

    @abstractmethod
    def sync(self, cursor: dict[str, Any]) -> AsyncIterator[RawRecord]:
        """Yield raw records starting from ``cursor``."""

    @abstractmethod
    async def fetch_binary(self, url: str) -> bytes:
        """Download the original document."""
