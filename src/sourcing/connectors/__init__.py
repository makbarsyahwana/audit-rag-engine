"""Connector registry: endpoint_style → connector class."""

from __future__ import annotations

from src.sourcing.connectors.base import SourcingConnector
from src.sourcing.connectors.peraturan_go_id import PeraturanGoIdConnector

CONNECTORS: dict[str, type[SourcingConnector]] = {
    PeraturanGoIdConnector.endpoint_style: PeraturanGoIdConnector,
}


def connector_class(endpoint_style: str) -> type[SourcingConnector]:
    try:
        return CONNECTORS[endpoint_style]
    except KeyError as exc:
        raise NotImplementedError(
            f"No connector for endpoint_style {endpoint_style!r}; keep the source disabled "
            "until one is written and tested against captured responses."
        ) from exc
