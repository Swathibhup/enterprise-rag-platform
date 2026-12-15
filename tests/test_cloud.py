"""Tests for the AWS-deployment features: async upload jobs, Bedrock fallback, shared-state config."""

import time

import pandas as pd

from tests.test_api import ADMIN_KEY, make_app_client
from tests.test_pipeline import workspace  # noqa: F401  (fixture re-export)


def test_async_upload_returns_job_and_completes(workspace, monkeypatch):  # noqa: F811
    from src.cloud import jobs

    monkeypatch.setenv("ASYNC_INDEXING", "true")
    monkeypatch.setattr(jobs, "_store", jobs.MemoryJobs())
    with make_app_client(workspace, monkeypatch) as c:
        c.headers["X-API-Key"] = ADMIN_KEY
        data = pd.DataFrame({"region": ["N", "S"], "revenue": [10, 20]}).to_csv(index=False).encode()
        r = c.post("/upload", files={"file": ("sales.csv", data, "text/csv")})
        assert r.status_code == 202 and r.json()["status"] == "queued"
        job_id = r.json()["job_id"]

        for _ in range(100):
            job = c.get(f"/jobs/{job_id}").json()
            if job["status"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        assert job["status"] == "indexed", job
        assert job["result"]["chunks"] > 0
        assert "sales.csv" in c.get("/documents").json()

        # other users can't read someone else's job
        from tests.test_api import BOB_KEY
        assert c.get(f"/jobs/{job_id}", headers={"X-API-Key": BOB_KEY}).status_code == 404


def test_bedrock_fallback_used_when_openai_fails():
    from src.answering.answer_generator import AnswerGenerator, BedrockFallback

    class FakeBedrock:
        def converse(self, **req):
            assert req["modelId"] == "us.anthropic.claude-haiku-5-5"
            return {"output": {"message": {"content": [{"text": "from bedrock"}]}}}

        def converse_stream(self, **req):
            return {"stream": [{"contentBlockDelta": {"delta": {"text": "from "}}},
                               {"contentBlockDelta": {"delta": {"text": "bedrock"}}}]}

    class BrokenOpenAI:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError("openai down")

    gen = AnswerGenerator(fallback=BedrockFallback("us.anthropic.claude-haiku-5-5", client=FakeBedrock()))
    gen._client = BrokenOpenAI()
    assert gen.generate_answer("q") == "from bedrock" and gen.last_provider == "bedrock"
    assert "".join(gen.stream_answer("q")) == "from bedrock"


def test_no_fallback_configured_reraises(monkeypatch):
    import pytest

    from src.answering.answer_generator import AnswerGenerator, BedrockFallback

    monkeypatch.delenv("BEDROCK_FALLBACK_MODEL", raising=False)
    gen = AnswerGenerator(fallback=BedrockFallback(""))

    class Broken:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError("down")

    gen._client = Broken()
    with pytest.raises(RuntimeError):
        gen.generate_answer("q")


def test_redis_url_built_from_elasticache_settings(monkeypatch):
    import redis

    from src.cloud import redis_client

    seen = {}
    monkeypatch.setattr(redis.Redis, "from_url", classmethod(lambda cls, url, **kw: seen.setdefault("url", url)))
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setenv("REDIS_HOST", "master.cache.example")
    monkeypatch.setenv("REDIS_AUTH_TOKEN", "tok/en+1")
    redis_client.reset_redis_client()
    try:
        redis_client.get_redis()
        assert seen["url"] == "rediss://:tok%2Fen%2B1@master.cache.example:6379/0"
    finally:
        redis_client.reset_redis_client()


def test_single_admin_key_env(monkeypatch):
    from src.security.auth import authenticate

    monkeypatch.delenv("ADMIN_API_KEYS", raising=False)
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.setenv("ADMIN_API_KEY", "x" * 40)
    p = authenticate({"x-api-key": "x" * 40}, "10.0.0.9")
    assert p and p.is_admin and p.id == "admin"


def test_topic_classification_parallel_batches_keep_order(monkeypatch):
    """321 items -> 9 concurrent batches; labels come back in input order, and a failed
    batch falls back to the local classifier instead of stalling indexing."""
    import json as _json

    from src.semantic_layer import chunk_generator as cg

    calls = []

    class FakeCompletions:
        @staticmethod
        def create(**kw):
            calls.append(kw)
            assert kw["max_tokens"] <= 64 + 12 * cg._CLASSIFY_BATCH
            lines = [l for l in kw["messages"][0]["content"].splitlines() if l[:1].isdigit()]
            if any("BOOM" in l for l in lines):
                raise TimeoutError("simulated slow call")
            labels = ["alpha" if "a-item" in l else "beta" for l in lines]
            msg = type("M", (), {"content": _json.dumps({"labels": labels})})
            return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions})

        def with_options(self, **kw):
            assert kw["timeout"] <= 60
            return self

    monkeypatch.setattr(cg, "_client", lambda: FakeClient())
    texts = [f"{'a' if i % 3 else 'b'}-item {i}" for i in range(321)]
    texts[100] = "BOOM alpha"          # this item's batch fails -> keyword fallback
    labels = cg.classify_topics_batch(texts, ["alpha", "beta", "general"])

    assert len(labels) == 321 and len(calls) == 9
    for i, t in enumerate(texts):
        if not (80 <= i < 120):        # items in the failed batch use the fallback
            assert labels[i] == ("alpha" if t.startswith("a-item") else "beta"), i
    assert labels[100] == "alpha"      # keyword fallback matched "alpha"


def test_interrupted_jobs_are_reported_failed(monkeypatch):
    """A job left 'running' by a dead container (deploy/crash) must not spin forever."""
    from datetime import datetime, timedelta, timezone

    import backend.app as app_mod
    from src.cloud import jobs, redis_client

    monkeypatch.setattr(redis_client, "get_redis", lambda: object())
    holder = {"v": None}
    monkeypatch.setattr(jobs.IndexingLock, "holder", staticmethod(lambda: holder["v"]))
    now = datetime.now(timezone.utc)

    running = {"id": "job1", "status": "running", "created_at": str(now)}
    assert "interrupted" in app_mod._interrupted_reason(running)
    holder["v"] = "job1"                                   # still holding the lock -> genuinely running
    assert app_mod._interrupted_reason(running) is None

    fresh_queued = {"id": "job2", "status": "queued", "created_at": str(now)}
    stale_queued = {"id": "job3", "status": "queued", "created_at": str(now - timedelta(hours=2))}
    assert app_mod._interrupted_reason(fresh_queued) is None
    assert "never started" in app_mod._interrupted_reason(stale_queued)
    assert app_mod._interrupted_reason({"id": "j", "status": "indexed", "created_at": str(now)}) is None


def test_indexing_lock_heartbeat_extends_and_releases(monkeypatch):
    from src.cloud import jobs, redis_client

    class FakeRedis:
        def __init__(self):
            self.store, self.extends = {}, 0

        def set(self, k, v, nx=False, ex=None):
            if nx and k in self.store:
                return False
            self.store[k] = v
            return True

        def get(self, k):
            return self.store.get(k)

        def eval(self, script, n, key, token, *args):
            if self.store.get(key) != token:
                return 0
            if "pexpire" in script:
                self.extends += 1
                return 1
            del self.store[key]
            return 1

    fake = FakeRedis()
    monkeypatch.setattr(redis_client, "get_redis", lambda: fake)
    lock = jobs.IndexingLock(ttl_sec=0.3, token="jobX")
    assert lock.acquire(timeout=0)
    assert jobs.IndexingLock.holder() == "jobX"
    time.sleep(0.35)
    assert fake.extends >= 2                                # heartbeat kept the lock alive
    lock.release()
    assert jobs.IndexingLock.holder() is None


def test_cache_key_changes_when_index_changes(workspace, monkeypatch):  # noqa: F811
    from src.pipeline.indexing_pipeline import index_file
    from src.pipeline.query_pipeline import QueryPipeline
    from src.retrieval.index_manager import IndexManager
    from tests.fakes import fake_embed

    p = workspace / "a.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    index_file(p, embed_fn=fake_embed, log=lambda *a: None)
    pipe = QueryPipeline(index_dir=IndexManager().out_dir, use_reranker=False)
    before = pipe.index_stamp()
    time.sleep(0.05)
    pd.DataFrame({"a": [2]}).to_csv(p, index=False)
    index_file(p, embed_fn=fake_embed, log=lambda *a: None)
    assert pipe.index_stamp() != before
