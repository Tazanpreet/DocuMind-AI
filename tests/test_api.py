from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main
from app.store import DocumentStore
from app.nlp import chunk_text, extract_entities, tokenize

SAMPLE = Path(__file__).resolve().parent.parent / "sample_docs" / "acme_policy.txt"


@pytest.fixture()
def client():
    main.store = DocumentStore(persist=False)
    return TestClient(main.app)


def upload(client):
    return client.post("/api/documents", files={"file": ("acme_policy.txt", SAMPLE.read_bytes(), "text/plain")})


def test_nlp_basics():
    assert "the" not in tokenize("The refund policy")
    assert len(chunk_text("One. Two. Three. " * 100, max_words=30)) > 3
    assert "EMAIL" in extract_entities("mail security@acme.example now")


def test_upload_and_dedupe(client):
    r = upload(client)
    assert r.status_code == 200 and r.json()["chunks"] >= 1
    assert upload(client).json().get("duplicate") is True


def test_ask_returns_cited_answer(client):
    upload(client)
    r = client.post("/api/ask", json={"question": "How many days of annual leave do employees get?"}).json()
    assert r["grounded"] and "24" in r["answer"]
    assert r["citations"][0]["doc"] == "acme_policy.txt"


def test_refund_question(client):
    upload(client)
    r = client.post("/api/ask", json={"question": "What is the refund window?"}).json()
    assert "30 days" in r["answer"]


def test_unanswerable(client):
    upload(client)
    r = client.post("/api/ask", json={"question": "Who won the football world cup?"}).json()
    assert not r["grounded"]


def test_unsupported_and_delete(client):
    assert client.post("/api/documents", files={"file": ("x.exe", b"abc")}).status_code == 400
    doc = upload(client).json()
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 200
    assert client.get("/api/documents").json() == []
