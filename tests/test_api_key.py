import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.main import app


def test_api_key(monkeypatch):
    client = TestClient(app)
    monkeypatch.delenv("API_KEY", raising=False)
    assert client.get("/metadata").status_code == 200
    monkeypatch.setenv("API_KEY", "test-only-key")
    assert client.get("/health").status_code == 200
    assert client.get("/metadata").status_code == 401
    assert client.get("/metadata", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/metadata", headers={"X-API-Key": "test-only-key"}).status_code == 200
