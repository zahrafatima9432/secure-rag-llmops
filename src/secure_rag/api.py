"""FastAPI app.  Run with:  uvicorn secure_rag.api:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /            demo web UI
  GET  /health      liveness: the process is up (no dependencies checked)
  GET  /ready       readiness: models loaded and Postgres reachable as the app role
  GET  /metrics     Prometheus metrics
  GET  /config      what the UI needs to know (demo mode, generator, model)
  GET  /me          the authenticated principal
  POST /query       ask a question (Bearer JWT or X-API-Key)
  GET  /demo/users  DEMO_MODE only: synthetic users from corpus/tenants.yaml
  POST /demo/token  DEMO_MODE only: short-lived JWT for one of those users

Run with ONE worker: the semantic cache, rate-limit counters and Prometheus
counters are in-process. Scale out by running more containers behind a load
balancer once those move to Redis.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from importlib import resources

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from psycopg.errors import InsufficientPrivilege
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .apikeys import resolve_key
from .auth import AuthError, mint_token, principal_from_token
from .cache import SemanticCache
from .config import get_settings
from .db import make_app_pool
from .ingest import load_corpus
from .models import UpstreamRateLimited, make_embedder, make_generator, make_reranker
from .observability import (
    DailyTokenBudget,
    Metrics,
    RequestTrace,
    make_exporter,
    request_id_var,
    setup_logging,
)
from .principal import Principal
from .service import RAGService, UnknownTenant

log = logging.getLogger("secure_rag.api")
bearer = HTTPBearer(auto_error=False)
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

# ---------------------------------------------------------------- rate limiting
# Limits are read at request time so tests and env changes take effect without
# re-importing. /query is keyed by tenant+user (set by the auth dependency);
# everything else falls back to the client IP.
_limits = {"query": "20/minute", "demo_token": "10/minute"}


def _rate_key(request: Request) -> str:
    return getattr(request.state, "rate_key", None) or f"ip:{get_remote_address(request)}"


limiter = Limiter(key_func=_rate_key, headers_enabled=False)


# ---------------------------------------------------------------- lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    if not settings.jwt_secret:
        raise RuntimeError("JWT_SECRET must be set")
    _limits["query"] = settings.rate_limit
    _limits["demo_token"] = settings.demo_token_rate_limit
    limiter.reset()

    app.state.ready = False
    app.state.settings = settings
    app.state.metrics = Metrics()
    app.state.exporter = make_exporter(settings)
    app.state.budget = DailyTokenBudget(settings.daily_token_budget)
    corpus = load_corpus(settings.corpus_dir)
    app.state.demo_users = [
        {"user": u.id, "tenant": u.tenant, "tenant_name": corpus.tenants[u.tenant], "groups": u.groups}
        for u in corpus.users.values()
    ]
    app.state.demo_index = {u.id: u for u in corpus.users.values()}

    t0 = time.perf_counter()
    pool = make_app_pool(settings)
    generator = make_generator(settings)
    app.state.service = RAGService(
        settings, pool, make_embedder(settings), generator, make_reranker(settings),
        SemanticCache(settings.cache_threshold) if settings.cache_enabled else None,
    )
    app.state.ready = True
    log.info("startup complete", extra={
        "startup_s": round(time.perf_counter() - t0, 2), "embedder": settings.embedder,
        "reranker": settings.reranker, "generator": generator.name, "model": generator.model,
        "tracing": app.state.exporter.name, "demo_mode": settings.demo_mode,
        "rate_limit": settings.rate_limit,
    })
    yield
    app.state.ready = False
    app.state.exporter.shutdown()
    pool.close()


app = FastAPI(title="secure-rag", version="0.2.0", lifespan=lifespan)
app.state.limiter = limiter


# ---------------------------------------------------------------- middleware
@app.middleware("http")
async def observe(request: Request, call_next):
    incoming = request.headers.get("x-request-id", "")
    rid = incoming if REQUEST_ID_RE.match(incoming) else str(uuid.uuid4())
    request.state.request_id = rid
    request.state.log = {}
    token = request_id_var.set(rid)
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    except Exception:
        log.exception("unhandled error")
        response = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
    finally:
        dur = time.perf_counter() - t0
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unmatched")
        metrics: Metrics | None = getattr(request.app.state, "metrics", None)
        # Health checks (Docker polls /ready every 10 s) and scrapes would swamp
        # request rate and dilute the error rate, so they aren't counted.
        if metrics is not None and route_path not in ("/metrics", "/health", "/ready"):
            metrics.http_requests.labels(request.method, route_path, str(status)).inc()
            metrics.http_latency.labels(route_path).observe(dur)
        if route_path not in ("/metrics", "/health", "/ready"):
            log.info("request", extra={"method": request.method, "path": route_path, "status": status,
                                       "duration_ms": round(dur * 1000, 1), **request.state.log})
        request_id_var.reset(token)
    response.headers["X-Request-ID"] = rid
    return response


@app.exception_handler(RateLimitExceeded)
async def rate_limited(request: Request, exc: RateLimitExceeded):
    route = getattr(request.scope.get("route"), "path", "unmatched")
    request.app.state.metrics.rate_limited.labels(route).inc()
    request.state.log["rate_limited"] = True
    return JSONResponse({"detail": f"rate limit exceeded: {exc.detail}"}, status_code=429,
                        headers={"Retry-After": "60"})


# ---------------------------------------------------------------- auth
def current_principal(
    request: Request, creds: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> Principal:
    api_key = request.headers.get("x-api-key")
    if api_key:
        with request.app.state.service.pool.connection() as conn:
            p = resolve_key(conn, api_key)
        if p is None:
            raise HTTPException(status_code=401, detail="invalid api key")
        auth_kind = "api_key"
    elif creds is not None:
        try:
            p = principal_from_token(creds.credentials, request.app.state.settings.jwt_secret)
        except AuthError as e:
            raise HTTPException(status_code=401, detail=f"invalid token: {e}") from e
        auth_kind = "jwt"
    else:
        raise HTTPException(status_code=401, detail="missing credentials (Bearer token or X-API-Key)")
    request.state.rate_key = f"principal:{p.tenant_id}:{p.user_id}"
    request.state.log.update(tenant=p.tenant_id, user=p.user_id, auth=auth_kind)
    return p


# ---------------------------------------------------------------- schemas
class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    n: int
    doc_id: str
    title: str
    chunk_id: int


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cost_usd: float


class QueryOut(BaseModel):
    request_id: str
    answer: str
    sources: list[Source]
    cached: bool
    latency_ms: float
    usage: Usage


class DemoTokenIn(BaseModel):
    user: str = Field(min_length=1, max_length=64)


# ---------------------------------------------------------------- endpoints
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return resources.files("secure_rag").joinpath("static/index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> JSONResponse:
    checks: dict[str, str] = {"models": "ok" if getattr(request.app.state, "ready", False) else "loading"}
    try:
        with request.app.state.service.pool.connection(timeout=2) as conn:
            conn.execute("SELECT 1").fetchone()
        checks["database"] = "ok"
    except Exception as e:  # noqa: BLE001 - report, don't raise
        checks["database"] = f"error: {type(e).__name__}"
    ok = all(v == "ok" for v in checks.values())
    return JSONResponse({"status": "ready" if ok else "not_ready", "checks": checks},
                        status_code=200 if ok else 503)


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request) -> Response:
    return Response(generate_latest(request.app.state.metrics.registry), media_type=CONTENT_TYPE_LATEST)


@app.get("/config")
def config(request: Request) -> dict:
    s = request.app.state.settings
    gen = request.app.state.service.generator
    return {"demo_mode": s.demo_mode, "generator": gen.name, "model": gen.model,
            "reranker": s.reranker, "embedder": s.embedder, "rate_limit": s.rate_limit}


@app.get("/me")
def me(p: Principal = Depends(current_principal)) -> dict:
    return {"user_id": p.user_id, "tenant_id": p.tenant_id, "groups": list(p.groups)}


def _require_demo(request: Request) -> None:
    if not request.app.state.settings.demo_mode:
        raise HTTPException(status_code=404, detail="not found")


@app.get("/demo/users", dependencies=[Depends(_require_demo)])
def demo_users(request: Request) -> list[dict]:
    return request.app.state.demo_users


@app.post("/demo/token", dependencies=[Depends(_require_demo)])
@limiter.limit(lambda: _limits["demo_token"])
def demo_token(body: DemoTokenIn, request: Request) -> dict:
    u = request.app.state.demo_index.get(body.user)
    if u is None:
        raise HTTPException(status_code=404, detail="unknown demo user")
    s = request.app.state.settings
    tok = mint_token(s.jwt_secret, u.id, u.tenant, list(u.groups), s.demo_token_ttl_minutes)
    return {"token": tok, "expires_in": s.demo_token_ttl_minutes * 60,
            "user": u.id, "tenant": u.tenant, "groups": u.groups}


@app.post("/query", response_model=QueryOut)
@limiter.limit(lambda: _limits["query"])
def query(body: QueryIn, request: Request, p: Principal = Depends(current_principal)) -> QueryOut:
    st = request.app.state
    m: Metrics = st.metrics
    if st.budget.exhausted():
        m.queries.labels(p.tenant_id, "budget_exhausted", "false").inc()
        raise HTTPException(status_code=503, detail="daily LLM budget for this demo is used up; try tomorrow",
                            headers={"Retry-After": "3600"})

    trace = RequestTrace(request.state.request_id, p.user_id, p.tenant_id, p.groups)
    t0 = time.perf_counter()
    outcome = "ok"
    try:
        ans = st.service.answer(p, body.question, body.k, trace=trace)
    except UnknownTenant as e:
        outcome = "unknown_tenant"
        raise HTTPException(status_code=403, detail="unknown tenant") from e
    except InsufficientPrivilege as e:
        # The audit tripwire fired (e.g. access revoked mid-request). Fail closed.
        outcome = "acl_changed"
        raise HTTPException(status_code=409, detail="permissions changed during request; retry") from e
    except UpstreamRateLimited as e:
        outcome = "upstream_rate_limited"
        raise HTTPException(status_code=503, detail="LLM provider is rate limiting; retry shortly",
                            headers={"Retry-After": str(int(e.retry_after or 10))}) from e
    except httpx.HTTPStatusError as e:
        # e.g. 401 from a wrong GROQ_API_KEY: the provider's fault, not ours -> 502 with the reason
        outcome = "upstream_error"
        log.error("LLM provider error", extra={"upstream_status": e.response.status_code})
        raise HTTPException(status_code=502,
                            detail=f"LLM provider returned {e.response.status_code}") from e
    except httpx.TransportError as e:
        outcome = "upstream_unreachable"
        log.error("LLM provider unreachable", extra={"error": type(e).__name__})
        raise HTTPException(status_code=502, detail="could not reach the LLM provider") from e
    except Exception:
        outcome = "error"
        raise
    finally:
        total = time.perf_counter() - t0
        cached = "true" if trace.cached else "false"
        m.queries.labels(p.tenant_id, outcome, cached).inc()
        m.stage_latency.labels("total").observe(total)
        for s in trace.spans:
            m.stage_latency.labels(s.name).observe(s.duration_s)
        if trace.generation is not None:
            m.llm_tokens.labels(p.tenant_id, "input").inc(trace.input_tokens)
            m.llm_tokens.labels(p.tenant_id, "output").inc(trace.output_tokens)
            m.llm_cost.labels(p.tenant_id).inc(trace.cost_usd)
            st.budget.add(trace.input_tokens + trace.output_tokens)
        request.state.log.update(
            outcome=outcome, cached=trace.cached, audit_id=trace.audit_id, docs=trace.doc_ids,
            input_tokens=trace.input_tokens, output_tokens=trace.output_tokens,
            cost_usd=round(trace.cost_usd, 8), query_ms=round(total * 1000, 1),
        )
        try:
            st.exporter.export(trace, total_s=total, outcome=outcome)
        except Exception:  # noqa: BLE001 - tracing must never fail a request
            log.warning("trace export failed", exc_info=True)

    return QueryOut(
        request_id=ans.request_id, answer=ans.answer,
        sources=[Source(**s) for s in ans.sources], cached=ans.cached,
        latency_ms=round(total * 1000, 1),
        usage=Usage(input_tokens=ans.input_tokens, output_tokens=ans.output_tokens,
                    cost_usd=round(ans.cost_usd, 8)),
    )
