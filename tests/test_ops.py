"""The LLMOps layer: health/readiness, metrics, logs, tracing, cost, API keys,
rate limiting, demo mode and upstream failure handling."""

from __future__ import annotations

import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest
from fastapi.testclient import TestClient

from secure_rag import api
from secure_rag.apikeys import create_key, revoke_key
from secure_rag.auth import mint_token
from secure_rag.db import admin_connect
from secure_rag.models import ContextChunk, GroqGenerator, UpstreamRateLimited
from secure_rag.observability import LangfuseExporter, MemoryExporter, RequestTrace, llm_cost_usd

from .conftest import principal_for


@pytest.fixture()
def make_client(db, monkeypatch):
    """make_client(**settings_overrides) -> (TestClient, MemoryExporter)"""
    clients = []

    def _make(**overrides):
        s = dataclasses.replace(db, **overrides)
        exporter = MemoryExporter()
        monkeypatch.setattr(api, "get_settings", lambda: s)
        monkeypatch.setattr(api, "make_exporter", lambda _s: exporter)
        c = TestClient(api.app)
        c.__enter__()
        clients.append(c)
        return c, exporter

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def bearer(db, user="dave", tenant="acme", groups=("all",)):
    return {"Authorization": f"Bearer {mint_token(db.jwt_secret, user, tenant, list(groups))}"}


# ------------------------------------------------------------------ health / metrics / logs
def test_health_ready_and_request_id(make_client):
    c, _ = make_client()
    assert c.get("/health").json() == {"status": "ok"}
    r = c.get("/ready")
    assert r.status_code == 200 and r.json()["checks"] == {"models": "ok", "database": "ok"}
    assert len(c.get("/health").headers["x-request-id"]) == 36
    assert c.get("/health", headers={"X-Request-ID": "trace-abc-123"}).headers["x-request-id"] == "trace-abc-123"
    # junk ids are replaced, not echoed into logs
    assert c.get("/health", headers={"X-Request-ID": "bad id\n"}).headers["x-request-id"] != "bad id\n"


def test_ready_reports_database_down(make_client, monkeypatch):
    c, _ = make_client()

    class Broken:
        def connection(self, **kw):
            raise RuntimeError("db down")

    monkeypatch.setattr(api.app.state.service, "pool", Broken())
    r = c.get("/ready")
    assert r.status_code == 503 and r.json()["checks"]["database"].startswith("error")


def test_query_reports_usage_and_updates_metrics(make_client, db):
    c, _ = make_client()
    r = c.post("/query", json={"question": "annual leave days"}, headers=bearer(db))
    assert r.status_code == 200
    body = r.json()
    assert body["latency_ms"] > 0
    assert body["usage"]["input_tokens"] > 0          # mock estimates tokens...
    assert body["usage"]["cost_usd"] == 0.0           # ...but costs nothing
    assert c.post("/query", json={"question": "annual leave days"}, headers=bearer(db)).json()["cached"]

    m = c.get("/metrics").text
    assert 'secure_rag_queries_total{cached="false",outcome="ok",tenant="acme"} 1.0' in m
    assert 'secure_rag_queries_total{cached="true",outcome="ok",tenant="acme"} 1.0' in m
    for stage in ("embed", "retrieve", "retrieve.dense", "retrieve.lexical", "audit", "generate", "total"):
        assert f'secure_rag_stage_duration_seconds_count{{stage="{stage}"}}' in m
    assert 'secure_rag_http_requests_total{method="POST",route="/query",status="200"} 2.0' in m
    c.get("/ready"); c.get("/health")
    assert 'route="/ready"' not in c.get("/metrics").text, "health checks must not count as traffic"


def test_structured_json_log_line(make_client, db, capsys):
    c, _ = make_client()
    c.post("/query", json={"question": "annual leave days"}, headers=bearer(db))
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    req = [x for x in lines if x.get("msg") == "request" and x.get("path") == "/query"]
    assert req, lines
    rec = req[-1]
    assert rec["status"] == 200 and rec["tenant"] == "acme" and rec["user"] == "dave"
    assert rec["auth"] == "jwt" and rec["outcome"] == "ok" and rec["audit_id"] > 0
    assert "request_id" in rec and "annual" not in json.dumps(rec), "question text must not be logged"


# ------------------------------------------------------------------ tracing
def test_trace_spans_and_privacy_default(make_client, db):
    c, exp = make_client()
    c.post("/query", json={"question": "annual leave days"}, headers=bearer(db))
    trace, total, outcome = exp.traces[-1]
    names = [s.name for s in trace.spans]
    assert names[:2] == ["embed", "cache.lookup"]
    assert {"retrieve", "retrieve.dense", "retrieve.lexical", "audit", "generate"} <= set(names)
    assert trace.generation.model == "mock-extractive" and trace.generation.input_tokens > 0
    assert outcome == "ok" and total > 0 and trace.audit_id
    assert trace.doc_ids == ["acme/handbook"]
    assert trace.question is None and trace.answer is None, "TRACE_CONTENT defaults to off"
    assert len(trace.query_sha256) == 64


def test_trace_content_opt_in(make_client, db):
    c, exp = make_client(trace_content=True)
    c.post("/query", json={"question": "annual leave days"}, headers=bearer(db))
    trace = exp.traces[-1][0]
    assert trace.question == "annual leave days" and trace.answer


def test_langfuse_exporter_sends_trace_spans_and_generation():
    """Real Langfuse SDK v2 against a fake ingestion endpoint."""
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append(json.loads(body))
            self.send_response(207)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"successes": [], "errors": []}')

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        exp = LangfuseExporter("pk-lf-test", "sk-lf-test", f"http://127.0.0.1:{srv.server_port}")
        tr = RequestTrace("11111111-2222-3333-4444-555555555555", "dave", "acme", ("all",))
        with tr.span("embed"):
            pass
        with tr.span("retrieve"):
            with tr.span("retrieve.dense", parent="retrieve"):
                pass
        from secure_rag.observability import Generation
        tr.generation = Generation("generate", "openai/gpt-oss-120b", tr.started, tr.started + 0.5,
                                   1000, 200, llm_cost_usd(1000, 200, 0.33, 0.71))
        exp.export(tr, total_s=0.6, outcome="ok")
        exp.flush()
    finally:
        srv.shutdown()
    events = [e for batch in received for e in batch["batch"]]
    types = [e["type"] for e in events]
    assert "trace-create" in types and "span-create" in types and "generation-create" in types
    gen = next(e["body"] for e in events if e["type"] == "generation-create")
    assert gen["model"] == "openai/gpt-oss-120b"
    assert gen["usage"]["input"] == 1000 and gen["usage"]["output"] == 200
    spans = {e["body"]["name"]: e["body"] for e in events if e["type"] == "span-create"}
    assert spans["retrieve.dense"].get("parentObservationId") == spans["retrieve"]["id"]
    assert spans["embed"].get("parentObservationId") is None
    trace_ev = next(e["body"] for e in events if e["type"] == "trace-create")
    assert trace_ev["userId"] == "acme:dave" and trace_ev["id"] == tr.request_id


# ------------------------------------------------------------------ cost
def test_cost_math():
    assert llm_cost_usd(1_000_000, 0, 0.33, 0.71) == pytest.approx(0.33)
    assert llm_cost_usd(1000, 500, 0.33, 0.71) == pytest.approx(0.000685)


def _groq(handler):
    return GroqGenerator("gsk-test", "openai/gpt-oss-120b", transport=httpx.MockTransport(handler))


CTX = [ContextChunk(1, "acme/handbook", "Handbook", "25 days of paid leave.")]


def test_groq_usage_is_parsed():
    g = _groq(lambda req: httpx.Response(200, json={
        "model": "openai/gpt-oss-120b",
        "choices": [{"message": {"content": "25 days [1]"}}],
        "usage": {"prompt_tokens": 812, "completion_tokens": 64}}))
    out = g.generate("leave?", CTX)
    assert (out.text, out.input_tokens, out.output_tokens) == ("25 days [1]", 812, 64)


def test_groq_429_becomes_typed_error():
    g = _groq(lambda req: httpx.Response(429, headers={"retry-after": "7"}, json={}))
    with pytest.raises(UpstreamRateLimited) as ei:
        g.generate("leave?", CTX)
    assert ei.value.retry_after == 7.0


def test_groq_cost_flows_through_api(make_client, db, monkeypatch):
    c, exp = make_client()
    g = _groq(lambda req: httpx.Response(200, json={
        "model": "openai/gpt-oss-120b", "choices": [{"message": {"content": "ok [1]"}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500}}))
    monkeypatch.setattr(api.app.state.service, "generator", g)
    body = c.post("/query", json={"question": "annual leave days"}, headers=bearer(db)).json()
    assert body["usage"] == {"input_tokens": 1000, "output_tokens": 500,
                             "cost_usd": pytest.approx(llm_cost_usd(1000, 500, db.price_in_per_m, db.price_out_per_m))}
    assert 'secure_rag_llm_cost_usd_total{tenant="acme"}' in c.get("/metrics").text


def test_upstream_rate_limit_maps_to_503(make_client, db, monkeypatch):
    c, _ = make_client()
    monkeypatch.setattr(api.app.state.service, "generator",
                        _groq(lambda req: httpx.Response(429, headers={"retry-after": "12"}, json={})))
    r = c.post("/query", json={"question": "annual leave days"}, headers=bearer(db))
    assert r.status_code == 503 and r.headers["retry-after"] == "12"
    assert 'outcome="upstream_rate_limited"' in c.get("/metrics").text


def test_upstream_auth_error_maps_to_502(make_client, db, monkeypatch):
    c, _ = make_client()
    monkeypatch.setattr(api.app.state.service, "generator", _groq(lambda req: httpx.Response(401, json={})))
    r = c.post("/query", json={"question": "annual leave days"}, headers=bearer(db))
    assert r.status_code == 502 and r.json()["detail"] == "LLM provider returned 401"
    assert 'outcome="upstream_error"' in c.get("/metrics").text


def test_daily_token_budget(make_client, db):
    c, _ = make_client(daily_token_budget=10, cache_enabled=False)
    assert c.post("/query", json={"question": "annual leave"}, headers=bearer(db)).status_code == 200
    r = c.post("/query", json={"question": "home office"}, headers=bearer(db))
    assert r.status_code == 503 and "budget" in r.json()["detail"]


# ------------------------------------------------------------------ rate limiting
def test_rate_limit_per_principal(make_client, db):
    c, _ = make_client(rate_limit="3/minute")
    dave = bearer(db)
    codes = [c.post("/query", json={"question": "leave"}, headers=dave).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    # another user has their own bucket
    alice = bearer(db, "alice", "acme", ("all", "engineering"))
    assert c.post("/query", json={"question": "leave"}, headers=alice).status_code == 200
    assert 'secure_rag_rate_limited_total{route="/query"} 1.0' in c.get("/metrics").text


# ------------------------------------------------------------------ API keys
def test_api_key_auth_and_revocation(make_client, db, corpus):
    c, _ = make_client()
    with admin_connect(db) as conn:
        key = create_key(conn, principal_for(corpus, "dave"), "test")
    me = c.get("/me", headers={"X-API-Key": key})
    assert me.status_code == 200 and me.json() == {"user_id": "dave", "tenant_id": "acme", "groups": ["all"]}

    # a key carries exactly its user's permissions: dave cannot see salary bands
    body = c.post("/query", json={"question": "Acme salary bands 2026"}, headers={"X-API-Key": key}).json()
    assert all(s["doc_id"] == "acme/handbook" for s in body["sources"])

    assert c.get("/me", headers={"X-API-Key": key + "x"}).status_code == 401
    assert c.get("/me", headers={"X-API-Key": "not-a-key"}).status_code == 401
    prefix = key.split("_")[1]
    with admin_connect(db) as conn:
        assert revoke_key(conn, prefix)
    assert c.get("/me", headers={"X-API-Key": key}).status_code == 401


def test_app_role_cannot_read_key_table(app_conn):
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        app_conn.execute("SELECT * FROM api_keys").fetchall()


def test_missing_credentials(make_client):
    c, _ = make_client()
    assert c.post("/query", json={"question": "x"}).status_code == 401


# ------------------------------------------------------------------ demo mode
def test_demo_endpoints_off_by_default(make_client):
    c, _ = make_client()
    assert c.get("/demo/users").status_code == 404
    assert c.post("/demo/token", json={"user": "dave"}).status_code == 404
    assert c.get("/config").json()["demo_mode"] is False
    assert "secure-rag" in c.get("/").text


def test_demo_mode_issues_scoped_tokens(make_client):
    c, _ = make_client(demo_mode=True, demo_token_rate_limit="5/minute")
    users = c.get("/demo/users").json()
    assert {u["user"] for u in users} >= {"dave", "carol", "kai"}
    tok = c.post("/demo/token", json={"user": "kai"}).json()
    assert tok["tenant"] == "halcyon"
    me = c.get("/me", headers={"Authorization": f"Bearer {tok['token']}"}).json()
    assert me == {"user_id": "kai", "tenant_id": "halcyon", "groups": ["all"]}
    assert c.post("/demo/token", json={"user": "mallory"}).status_code == 404
    codes = [c.post("/demo/token", json={"user": "dave"}).status_code for _ in range(5)]
    assert codes[-1] == 429
