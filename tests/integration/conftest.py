"""Shared fixtures for integration tests (requires Docker infra)."""

import pytest
from httpx import ASGITransport, AsyncClient

from src.main import app, lifespan

pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest.fixture(scope="module")
async def client():
    """ASGI client with app lifespan so Neo4j, MongoDB, etc. are connected."""
    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac
