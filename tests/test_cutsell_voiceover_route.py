"""POST /v1/voiceover/match: off until CUTSELL_VOICEOVER_MATCH=1, queued once, limited per hour."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cutsell_app import main
from cutsell_worker import queueing
from cutsell_worker.voiceover_match import run_voiceover_job

BODY = {"project_id": "p1", "user_id": "u1"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(queueing, "wake_worker", lambda: None)
    return TestClient(main.app)


class FakeQueue:
    name = "cutsell"

    def __init__(self):
        self.calls = []

    def enqueue(self, path, payload, **options):
        self.calls.append((path, payload, options))
        return SimpleNamespace(id="job-1")


def test_off_by_default(client, monkeypatch):
    monkeypatch.delenv("CUTSELL_VOICEOVER_MATCH", raising=False)
    assert client.get("/v1/capabilities").json()["voiceover_match"] is False
    assert client.post("/v1/voiceover/match", json=BODY).status_code == 404


def test_on_it_queues_the_job(client, monkeypatch):
    queue = FakeQueue()
    monkeypatch.setenv("CUTSELL_VOICEOVER_MATCH", "1")
    monkeypatch.setattr(queueing, "get_queue", lambda *_: queue)
    monkeypatch.setattr(queueing, "guard", lambda *_: None)
    assert client.get("/v1/capabilities").json()["voiceover_match"] is True
    answer = client.post("/v1/voiceover/match", json=BODY)
    assert answer.status_code == 202 and answer.json()["job_id"] == "job-1"
    path, payload, options = queue.calls[0]
    assert path == f"{run_voiceover_job.__module__}.{run_voiceover_job.__name__}"
    assert payload["project_id"] == "p1" and options["meta"]["user_id"] == "u1"


def test_the_hourly_limit_answers_429(client, monkeypatch):
    def full(*_):
        raise queueing.ProcessingLimitError("voiceover_hourly_limit")
    monkeypatch.setenv("CUTSELL_VOICEOVER_MATCH", "1")
    monkeypatch.setattr(queueing, "guard", full)
    assert client.post("/v1/voiceover/match", json=BODY).status_code == 429


def test_the_outcome_line_has_only_numbers(caplog):
    result = {"pieces": [{"clip_id": "secret", "start": 1.0, "end": 3.5}], "matched": 1, "looked": True, "unused": [],
              "missing_sec": 0.0, "clips": {"secret": "action"}}
    main.log_voiceover_outcome(SimpleNamespace(result=result))
    assert "clips=1 ambient=0 action=1 pieces=[2.5] matched=1" in caplog.text and "secret" not in caplog.text
    caplog.clear()
    main.log_voiceover_outcome(SimpleNamespace(result={"revision": 3}))
    main.log_voiceover_outcome(SimpleNamespace(result=None))
    assert not caplog.text
