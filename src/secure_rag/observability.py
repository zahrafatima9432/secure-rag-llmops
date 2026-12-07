"""Logging, metrics, tracing and cost accounting.

Three outputs, one source of truth per request:

* **Structured logs** (JSON lines on stdout): one `request` line per HTTP call,
  carrying the request id, principal, status, latency, tokens and cost.
* **Prometheus metrics** at /metrics: request counts, latency histograms per
  pipeline stage, token and cost counters per tenant, cache hits.
* **Traces** (Langfuse): one trace per /query with a span per pipeline stage
  and a generation carrying model, token usage and cost.

The pipeline records into a `RequestTrace` (plain Python, no network). Export
to Langfuse happens after the response is computed, so a slow or unreachable
tracing backend can never fail or slow a user request, and tests can assert
on the recorded spans directly.

Privacy: question and answer text leave the process only when
TRACE_CONTENT=true. Otherwise traces carry the query hash, doc ids and
numbers, the same default as the audit log.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

# --------------------------------------------------------------------------- logging
_STD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = request_id_var.get()
        if rid:
            out["request_id"] = rid
        for k, v in record.__dict__.items():
            if k not in _STD_ATTRS and not k.startswith("_"):
                out[k] = v
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # uvicorn's own access log duplicates our request line; keep its errors.
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
    logging.getLogger("uvicorn.access").disabled = True
    for noisy in ("httpx", "httpcore", "sentence_transformers", "langfuse", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# --------------------------------------------------------------------------- metrics
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 8, 13, 20)


class Metrics:
    """All Prometheus metrics, on a private registry (keeps tests isolated)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.http_requests = Counter(
            "secure_rag_http_requests_total", "HTTP requests", ["method", "route", "status"], registry=r)
        self.http_latency = Histogram(
            "secure_rag_http_request_duration_seconds", "HTTP request latency",
            ["route"], buckets=LATENCY_BUCKETS, registry=r)
        self.queries = Counter(
            "secure_rag_queries_total", "RAG queries by outcome",
            ["tenant", "outcome", "cached"], registry=r)
        self.stage_latency = Histogram(
            "secure_rag_stage_duration_seconds", "Pipeline stage latency",
            ["stage"], buckets=LATENCY_BUCKETS, registry=r)
        self.llm_tokens = Counter(
            "secure_rag_llm_tokens_total", "LLM tokens", ["tenant", "kind"], registry=r)
        self.llm_cost = Counter(
            "secure_rag_llm_cost_usd_total", "LLM cost in USD", ["tenant"], registry=r)
        self.rate_limited = Counter(
            "secure_rag_rate_limited_total", "Requests rejected by rate limiting", ["route"], registry=r)


# --------------------------------------------------------------------------- cost
def llm_cost_usd(input_tokens: int, output_tokens: int, price_in_per_m: float, price_out_per_m: float) -> float:
    return (input_tokens * price_in_per_m + output_tokens * price_out_per_m) / 1_000_000


class DailyTokenBudget:
    """Service-wide cap on LLM tokens per UTC day. In-process, single worker."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._day = date.min
        self._used = 0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self._day, self._used = today, 0

    def exhausted(self) -> bool:
        if self.limit <= 0:
            return False
        with self._lock:
            self._roll()
            return self._used >= self.limit

    def add(self, tokens: int) -> None:
        with self._lock:
            self._roll()
            self._used += tokens

    @property
    def used(self) -> int:
        with self._lock:
            self._roll()
            return self._used


# --------------------------------------------------------------------------- tracing
@dataclass
class Span:
    name: str
    start: float          # wall clock, seconds since epoch
    end: float
    metadata: dict[str, Any] = field(default_factory=dict)
    parent: str | None = None   # name of the enclosing span, for the trace tree

    @property
    def duration_s(self) -> float:
        return self.end - self.start


@dataclass
class Generation:
    name: str
    model: str
    start: float
    end: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    input: Any = None
    output: Any = None


@dataclass
class RequestTrace:
    """What happened inside one request. Filled in by the pipeline."""

    request_id: str
    user_id: str
    tenant_id: str
    groups: tuple[str, ...]
    query_sha256: str = ""
    question: str | None = None       # only kept when TRACE_CONTENT=true
    answer: str | None = None
    spans: list[Span] = field(default_factory=list)
    generation: Generation | None = None
    cached: bool = False
    doc_ids: list[str] = field(default_factory=list)
    audit_id: int | None = None
    started: float = field(default_factory=time.time)

    class _Timer:
        def __init__(self, trace: RequestTrace, name: str, metadata: dict[str, Any], parent: str | None):
            self.trace, self.name, self.metadata, self.parent = trace, name, metadata, parent

        def __enter__(self) -> dict[str, Any]:
            self.t0 = time.time()
            return self.metadata

        def __exit__(self, *exc) -> None:
            if exc[0] is not None:
                self.metadata["error"] = repr(exc[1])
            self.trace.spans.append(Span(self.name, self.t0, time.time(), self.metadata, self.parent))

    def span(self, name: str, *, parent: str | None = None, **metadata: Any) -> RequestTrace._Timer:
        """`with trace.span("retrieve") as meta: ...; meta["n"] = 5`"""
        return RequestTrace._Timer(self, name, dict(metadata), parent)

    @property
    def input_tokens(self) -> int:
        return self.generation.input_tokens if self.generation else 0

    @property
    def output_tokens(self) -> int:
        return self.generation.output_tokens if self.generation else 0

    @property
    def cost_usd(self) -> float:
        return self.generation.cost_usd if self.generation else 0.0


class TraceExporter:
    name = "none"

    def export(self, trace: RequestTrace, *, total_s: float, outcome: str) -> None:  # pragma: no cover
        pass

    def flush(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


class LangfuseExporter(TraceExporter):
    """Langfuse Python SDK v2. Batches and sends on a background thread."""

    name = "langfuse"

    def __init__(self, public_key: str, secret_key: str, host: str, *, flush_interval: float = 1.0) -> None:
        from langfuse import Langfuse

        self.client = Langfuse(public_key=public_key, secret_key=secret_key, host=host,
                               flush_interval=flush_interval)

    @staticmethod
    def _dt(t: float) -> datetime:
        return datetime.fromtimestamp(t, timezone.utc)

    def export(self, trace: RequestTrace, *, total_s: float, outcome: str) -> None:
        lf_trace = self.client.trace(
            id=trace.request_id,
            name="rag.query",
            user_id=f"{trace.tenant_id}:{trace.user_id}",
            session_id=trace.tenant_id,
            input=trace.question if trace.question is not None else {"query_sha256": trace.query_sha256},
            output=trace.answer if trace.answer is not None else {"doc_ids": trace.doc_ids},
            tags=[f"tenant:{trace.tenant_id}", "cached" if trace.cached else "uncached", outcome],
            metadata={
                "tenant": trace.tenant_id,
                "groups": list(trace.groups),
                "audit_id": trace.audit_id,
                "doc_ids": trace.doc_ids,
                "cached": trace.cached,
                "outcome": outcome,
                "latency_s": round(total_s, 4),
                "cost_usd": trace.cost_usd,
            },
            timestamp=self._dt(trace.started),
        )
        # Children are recorded before their parent finishes, so create parents
        # first, then nest children under them, everything in start-time order.
        clients: dict[str, Any] = {}
        ordered = sorted(trace.spans, key=lambda s: (s.parent is not None, s.start))
        for s in ordered:
            owner = clients.get(s.parent, lf_trace) if s.parent else lf_trace
            clients[s.name] = owner.span(
                name=s.name, start_time=self._dt(s.start), end_time=self._dt(s.end),
                metadata=s.metadata, level="ERROR" if "error" in s.metadata else "DEFAULT")
        g = trace.generation
        if g is not None:
            lf_trace.generation(
                name=g.name, model=g.model,
                start_time=self._dt(g.start), end_time=self._dt(g.end),
                input=g.input, output=g.output,
                usage={"input": g.input_tokens, "output": g.output_tokens,
                       "total": g.input_tokens + g.output_tokens, "unit": "TOKENS",
                       "total_cost": g.cost_usd},
            )

    def flush(self) -> None:
        self.client.flush()

    def shutdown(self) -> None:
        self.client.shutdown()


class MemoryExporter(TraceExporter):
    """Keeps traces in memory. Used by tests."""

    name = "memory"

    def __init__(self) -> None:
        self.traces: list[tuple[RequestTrace, float, str]] = []

    def export(self, trace: RequestTrace, *, total_s: float, outcome: str) -> None:
        self.traces.append((trace, total_s, outcome))


def make_exporter(settings) -> TraceExporter:
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        try:
            return LangfuseExporter(settings.langfuse_public_key, settings.langfuse_secret_key,
                                    settings.langfuse_host)
        except Exception:  # tracing must never take the API down
            logging.getLogger(__name__).exception("langfuse init failed; tracing disabled")
    return TraceExporter()
