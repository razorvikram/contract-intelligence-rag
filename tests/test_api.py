import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("WARM_UP", "0")  # tests index samples on demand, not in a background thread
import app as app_module  # noqa: E402
import contract_engine as ce
from conftest import SAMPLE


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(ce, "llm", lambda prompt: "Governed by the laws of India [doc].")
    return TestClient(app_module.app)


def upload(name="contract.txt", data=SAMPLE.encode()):
    return {"file": (name, data, "text/plain")}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Contract Intelligence" in r.text


def test_ask(client):
    r = client.post("/ask", files=upload(), data={"question": "Which law governs?"})
    assert r.status_code == 200
    body = r.json()
    assert "India" in body["answer"]
    assert body["sources"]


def test_same_file_reuses_index(client):
    app_module._cache.clear()
    client.post("/ask", files=upload(), data={"question": "a"})
    client.post("/ask", files=upload(), data={"question": "b"})
    assert len(app_module._cache) == 1


def test_rejects_bad_type(client):
    r = client.post("/ask", files=upload("data.exe", b"MZ"), data={"question": "x"})
    assert r.status_code == 415


def test_rejects_empty_question(client):
    r = client.post("/ask", files=upload(), data={"question": "   "})
    assert r.status_code == 400


def test_llm_error_becomes_502(monkeypatch):
    def boom(prompt):
        raise RuntimeError("GROQ_API_KEY is not set")
    monkeypatch.setattr(ce, "llm", boom)
    r = TestClient(app_module.app).post("/ask", files=upload(), data={"question": "x"})
    assert r.status_code == 502


def test_ask_with_bundled_sample(client):
    r = client.post("/ask", data={"question": "Which law governs?", "sample": "google"})
    assert r.status_code == 200 and r.json()["sources"]
    assert client.get("/samples").json()["samples"] == ["apple", "google"]


def test_unknown_sample_and_missing_input(client):
    assert client.post("/ask", data={"question": "x", "sample": "nope"}).status_code == 404
    assert client.post("/ask", data={"question": "x"}).status_code == 400


def test_cors_allows_the_github_pages_front_end(client):
    r = client.get("/health", headers={"Origin": "https://razorvikram.github.io"})
    assert r.headers.get("access-control-allow-origin") == "https://razorvikram.github.io"
    r = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_report(client, monkeypatch):
    md = "## 1. Executive Summary\n## 2. Overall Risk Level\nLOW\n## 3. Risk Findings\n## 4. Key Clauses\n## 5. Recommendations"
    monkeypatch.setattr(ce, "llm", lambda prompt: md)
    r = client.post("/report", files=upload())
    assert r.status_code == 200
    assert r.json()["risk_level"] == "LOW" and r.json()["complete"] is True
