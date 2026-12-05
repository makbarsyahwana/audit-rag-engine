"""ASI03 middleware: bad tokens get 401 (not 500); only metrics skip auth."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config import settings
from src.security.service_auth import ServiceAuthMiddleware

TOKEN = "test-service-token"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "service_auth_token", TOKEN)
    app = FastAPI()
    app.add_middleware(ServiceAuthMiddleware)

    for path in ("/health", "/health/ready", "/metrics", "/ops/alerts", "/retrieve/"):

        @app.get(path)
        async def ok():
            return {"ok": True}

    return TestClient(app)


def test_missing_token_is_401(client):
    r = client.get("/retrieve/")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_wrong_token_is_401(client):
    r = client.get("/retrieve/", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_valid_token_passes(client):
    r = client.get("/retrieve/", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200


@pytest.mark.parametrize("path", ["/health", "/health/ready", "/metrics"])
def test_probes_and_metrics_are_public(client, path):
    assert client.get(path).status_code == 200


def test_other_ops_routes_need_a_token(client):
    assert client.get("/ops/alerts").status_code == 401
