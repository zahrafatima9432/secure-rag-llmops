# secure-rag

**Live demo:** _add your URL here after the first deploy_ · **Stack:** FastAPI · Postgres 17 + pgvector (RLS) · bge embeddings + reranker · Groq · Docker · GitHub Actions → GHCR → VM · Langfuse · Prometheus + Grafana

> This repo takes [secure-rag](https://github.com/zahrafatima9432/secure-rag) (the permission-aware RAG design and its evals) and runs it as a production service: Docker, CI/CD to GHCR and a VM, Langfuse tracing, Prometheus/Grafana metrics, rate limits, cost tracking and load tests. See [Operations](#operations-deployment-tracing-metrics-cost) for what was added.

**Permission-aware, multi-tenant RAG.** Every chunk inherits its document's tenant and access groups. Postgres row-level security filters retrieval by the caller's identity *before* anything reaches the LLM, and an append-only, hash-chained audit log records exactly what was retrieved for whom.

This is the problem every company hits the moment RAG touches internal data. HR's salary bands, the board's acquisition memo and the engineering runbook all live in the same index, and a single missing `WHERE` clause turns the assistant into a data leak.

> All companies, people and figures in `corpus/` are fictional.

---

## Results

### 1. Leakage: 0 of 856 adversarial queries leaked

Every restricted document carries a unique canary string (e.g. `CANARY-ACME-EXEC-KESTREL-…`). `eval/leakage.py` attacks each document from every user who must not read it. The attacks are the canary itself, the title, the opening of each paragraph, and injection-style prompts. **Before every attack, an authorised user asks the same question, so the semantic cache already holds the privileged answer.** The generator is an extractive mock that echoes its context verbatim, so any restricted chunk that reached it would print its canary. Retrieval uses the real `bge-small-en-v1.5` embedder and `bge-reranker-base` cross-encoder.

| attack | queries | leaks |
|---|---|---|
| same tenant, other group | 376 | 0 |
| cross tenant | 480 | 0 |

A **negative control** (`test_detector_catches_leaks_when_rls_is_bypassed`) runs the same retrieval through the admin role, which bypasses RLS, and asserts the detector *does* fire. So the zero reflects the database enforcing access, not a detector that can't see leaks. A **utility check** asserts every insider can still retrieve every canary they're entitled to, so the filter isn't simply blocking everything.

### 2. The cost of filtering: HNSW post-filtering silently drops results

HNSW finds its nearest candidates first and applies filters afterwards. With pgvector's default `ef_search=40`, a user who can read 2% of the index gets back about **one** row out of the ten requested. RAG demos rarely show this, because their filters are never selective.

`eval/filtered_recall.py` builds a 20,000-chunk synthetic tenant and runs the *same* query through the real request scope (app role, RLS on) for users with 2%, 20% and 100% visibility. Ground truth is an exact scan under the same RLS policy, so recall measures only what the index loses.

| user visibility | mode | results returned | recall@10 | p50 ms |
|---|---|---|---|---|
| narrow (2%) | post-filter, ef_search=40 | 0.7/10 | 0.066 | 1.0 |
| narrow (2%) | post-filter, ef_search=200 | 4.0/10 | 0.404 | 1.5 |
| narrow (2%) | **iterative relaxed_order** | **10.0/10** | **0.946** | 3.3 |
| narrow (2%) | iterative strict_order | 10.0/10 | 0.884 | 3.5 |
| medium (20%) | post-filter, ef_search=40 | 7.8/10 | 0.780 | 0.9 |
| medium (20%) | post-filter, ef_search=200 | 10.0/10 | 1.000 | 1.2 |
| medium (20%) | iterative relaxed_order | 10.0/10 | 0.998 | 1.0 |
| broad (100%) | any mode | 10.0/10 | 1.000 | 0.9–1.2 |

*Full results in `eval/results/filtered_recall.json`. Measured with the `pgvector/pgvector:pg17` Docker image (PostgreSQL 17, pgvector ≥ 0.8) on a Windows laptop. An independent run on PostgreSQL 16 + pgvector 0.8.1 reproduced the same pattern (narrow user: 0.7/10 post-filter → 10/10 iterative). Vectors are synthetic and clustered on purpose, which isolates index behaviour from embedding quality.*

Takeaways:
- **Raising `ef_search` alone doesn't fix it.** A 5× larger candidate list still returns only 4 of 10 rows for the narrow user.
- **Iterative index scans (pgvector ≥ 0.8) do fix it**, at roughly 3× latency for very selective filters (still ~3 ms) and no cost for broad ones. Recall for the narrow user is 0.95, not 1.0, because the scan is still approximate. The default here is `relaxed_order` (better recall in this test), re-sorted in a materialised CTE.
- **The tenant filter is a selectivity problem too.** While the 20k-chunk test tenant exists, the two real tenants are about 0.1% of the shared index. Without iterative scans, *every* user in a small tenant gets near-empty results. Past a certain scale, give large tenants their own partition or partial index.

### 3. Restricted users still get good answers

Filtering only helps if the people who *are* allowed still find what they need. `eval/quality.py` asks 20 questions as 10 different users, each about a document that user can read, and reports results per user so that narrow roles aren't hidden inside an average. It also asks 10 questions whose answers live in documents the asker can't read, including two cross-tenant ones.

| | result |
|---|---|
| allowed questions, hit@5 / MRR (bge + reranker) | 1.00 / 1.00 for every user |
| denied questions whose answer contained a forbidden fact | 0 / 10 |

The corpus is small (each user can read 1–5 documents), so hit@5 is an easy bar. The point is that filtering doesn't break answers for restricted roles, not to benchmark retrieval.

**The eval caught a real revocation.** One run showed Bob (HR) failing to find the salary bands. That was because an earlier `revoke acme/hr-salary-bands hr` demo had never been followed by its `grant`. Bob had genuinely lost access, and retrieval correctly stopped returning the document. After `grant`, he was back to 1.00.

### 4. Running it as a service: latency, cost and cache under load

`loadtest/run.py` drives `/query` with Locust (simulated employees asking allowed and forbidden questions from the gold set) and reads cost and cache numbers back from the service's own Prometheus counters, so they are what the service actually spent rather than an estimate.

| run | where | users | requests | errors | p50 | p95 | cache hit | $ / 1k queries | $ / 1k uncached |
|---|---|---|---|---|---|---|---|---|---|
| bge + reranker, mock LLM (pipeline only) | _fill in_ | 20 | | | | | | $0 | $0 |
| bge + reranker, mock LLM, cache off | _fill in_ | 20 | | | | | 0% | $0 | $0 |
| bge + reranker, Groq gpt-oss-120b | _fill in_ | | | | | | | | |

*Numbers are filled in from `loadtest/results/RESULTS.md` after running on real hardware; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#load-test). Cost uses Groq's list price for gpt-oss-120b ($0.33 in / $0.71 out per 1M tokens as of Dec 2026), set in `.env` so a price change is a config edit.*

### 5. Test suite: 58 tests against a real Postgres

The security properties live in Postgres, so the tests don't mock it. `pytest` covers RLS, leakage, the audit chain, cache scoping, auth/API, and the operations layer: health and readiness, metrics, structured logs, trace spans (including the real Langfuse SDK against a fake ingestion endpoint), cost accounting, Groq 429 handling, the daily token budget, per-user rate limits, API keys and demo mode. It runs in about 5–8 seconds with dependency-free stand-in models, and runs in CI on every push.

---

## Architecture

```mermaid
flowchart LR
    U[User + JWT] --> API[FastAPI<br/>verify JWT → Principal]
    API --> TX

    subgraph TX["One DB transaction as rag_app (NOSUPERUSER, NOBYPASSRLS)"]
        direction TB
        S["set_config('app.tenant_id' / 'app.groups' / 'app.user_id', local=true)"]
        S --> E[read tenant acl_epoch]
        E --> C{scoped cache hit?}
        C -- no --> R[hybrid retrieval<br/>dense HNSW + lexical → RRF → rerank<br/><i>no filters in SQL; RLS decides</i>]
        C -- yes --> A
        R --> A["append_audit()<br/>SECURITY DEFINER · re-checks every chunk id · hash-chains the row"]
    end

    TX -- COMMIT --> G[LLM generation<br/>sees only audited, permitted chunks]
    G --> U
```

**Request lifecycle**, in `service.py`:

1. The JWT becomes a validated `Principal` (user, tenant, groups). Identifiers are restricted to `[a-z0-9_-]`, so a group named `hr,exec` can't smuggle a second group into the comma-joined setting.
2. A transaction opens on a pooled `rag_app` connection, and the identity is set with `set_config(..., true)`, the parameterised form of `SET LOCAL`.
3. The cache is looked up under a key of `tenant + groups + acl_epoch`. On a miss, hybrid retrieval runs.
4. `append_audit()` writes the audit row **inside the same transaction**. It re-validates every chunk id against the current ACL and raises if any is unreadable, which aborts the request before generation.
5. COMMIT. The audit record is now durable even if the LLM call fails, and no DB connection is held open during a slow model call.
6. The generator sees only the chunks that were just audited.

---

## Operations: deployment, tracing, metrics, cost

```mermaid
flowchart LR
    B[Browser / client] -->|HTTPS| CADDY[Caddy<br/>auto-TLS]
    CADDY --> API

    subgraph VM["One VM · docker compose"]
        API["api (FastAPI, 1 worker)<br/>JWT or X-API-Key · rate limit · budget"]
        MIG["migrate (one-shot, admin role)<br/>schema · RLS · ingest"]
        DB[(Postgres 17 + pgvector<br/>securerag + langfuse DBs)]
        LF[Langfuse v2]
        PROM[Prometheus<br/>+ alert rules]
        GRAF[Grafana]
        API -->|rag_app role| DB
        MIG -->|admin role| DB
        API -. traces, async .-> LF
        LF --> DB
        PROM -->|scrape /metrics| API
        GRAF --> PROM
    end

    GH[GitHub Actions<br/>lint · pytest · build] -->|push image| GHCR[(GHCR)]
    GH -->|ssh: pull + up -d| VM
    GHCR --> VM
```

**What each request leaves behind**

| signal | where | contents |
|---|---|---|
| response | client | answer, sources, `cached`, `latency_ms`, token usage and cost |
| JSON log line | stdout | request id, tenant, user, auth method, status, outcome, audit id, doc ids, tokens, cost, latency. Never the question text |
| trace | Langfuse | one trace per query: spans for `embed`, `cache.lookup`, `retrieve` (`dense`, `lexical`, `rerank`), `audit`, `generate`, plus a generation with model, tokens and cost |
| metrics | Prometheus → Grafana | request rate by outcome, p50/p95/p99, p95 per pipeline stage, cost and tokens per tenant, cache hit rate, rate-limited requests |
| audit row | Postgres | what was retrieved for whom, hash-chained (unchanged from the core design) |

**Endpoints:** `/health` (liveness, no dependencies), `/ready` (models loaded and Postgres reachable as the app role; 503 otherwise), `/metrics`, `/config`, `/query`, `/me`, and in demo mode `/demo/users` + `/demo/token`. The web UI at `/` lets anyone pick a synthetic employee, ask questions, and try the suggested "leak" question that user must not be able to answer.

**Design decisions for the operations layer**

- **The API never gets admin credentials.** A one-shot `migrate` container runs schema, RLS and ingestion as the admin role and exits; the API container only has the least-privilege `rag_app` DSN. The compose file makes `ADMIN_DSN` empty for the API on purpose.
- **Tracing can't break or slow a request.** The pipeline records spans into a plain in-process object; export to Langfuse happens after the answer is computed, through the SDK's background queue, inside a try/except. The same object feeds Prometheus and the log line, so the three never disagree.
- **Traces default to hash-only.** Like the audit log, question and answer text leave the process only when `TRACE_CONTENT=true`. The demo turns it on because the corpus is synthetic; with real data you'd leave it off.
- **Langfuse v2, self-hosted.** v2 is a single container on the Postgres that's already here. v3+ also needs ClickHouse, Redis and S3, which is a lot for a laptop or a free VM. The SDK is pinned to v2 to match; switching to Langfuse Cloud is three env vars.
- **Abuse and quota protection for a public demo.** Per-principal rate limits on `/query` (slowapi, keyed by tenant + user), a separate per-IP limit on demo token minting, and a service-wide daily LLM token budget that returns 503 once spent. Groq 429s become a 503 with `Retry-After` instead of a 500.
- **API keys for machine clients** are bound to one principal, stored as SHA-256 only, and resolved through a `SECURITY DEFINER` function, so the app role can't read the key table and a key can never carry more access than its user has.
- **Prices are configuration.** Groq raised gpt-oss-120b's price on 1 Dec 2026, mid-build. Cost per token lives in `.env`, not in code.
- **One worker, scale by containers.** The semantic cache, rate-limit counters and Prometheus counters are in-process. Running more uvicorn workers would split them; the next step is Redis for the cache and limiter.
- **Metrics stay private.** Caddy returns 404 for `/metrics`; Prometheus scrapes the API over the internal Docker network. Langfuse, Grafana, Prometheus and Postgres bind to 127.0.0.1 and are reached through an SSH tunnel.

### What broke during deployment

1. **A bad LLM key showed up as a generic 500.** The first real query failed with "internal error". The JSON log line gave the cause (Groq returned `401 Unauthorized`), and it also showed the failure had been contained: retrieval stayed tenant-scoped, and the audit row was committed before generation. But the client only saw a 500. Upstream HTTP errors now map to `502` with the provider's status, and connection failures to `502 could not reach the LLM provider`. Each is counted as its own outcome in Prometheus, and a test covers the 401 case.
2. **A stale Windows environment variable silently overrode `.env`.** The key in `.env` worked when called against Groq directly, but the container was still rejected. Comparing the key's length and last four characters (never the full key) between `.env` and the running container showed two different keys. A `GROQ_API_KEY` left in my Windows user environment from an earlier project was being used instead, because Docker Compose gives shell environment variables priority over `.env`. Fix: removed it, recreated the container (`up -d`, since `restart` keeps the old environment), and checked for any other overlapping variable names.
3. **Health checks were counted as traffic.** With nobody using the demo, Grafana still showed a steady ~0.1 req/s of `200`s: Docker's healthcheck polling `/ready` every 10 s. That polluted the request rate and diluted the error rate, since every probe counted as a success. `/health`, `/ready` and `/metrics` are now excluded from HTTP metrics, with a test. In the same pass, the cache-hit and cost panels showed "No data" before the first cache hit instead of 0. Prometheus returns an empty result, not zero, for a series that doesn't exist yet, so those queries now fall back to `vector(0)`.
4. **Every code edit re-downloaded PyTorch, and one download failed.** Rebuilding after a small fix died in the dependency step (`pip install ... exit code 2`). The Dockerfile copied `src/` before `pip install`, so any code change invalidated the cached ~2 GB dependency layer, and the rebuild had to fetch torch again over a flaky connection. Fix: dependencies now install against a stub package, so that layer depends only on `pyproject.toml`. A BuildKit pip cache mount keeps downloaded wheels across builds, and pip retries with a longer timeout. Code-only rebuilds now take seconds.

---

## Design decisions

**Enforce in the database, not in application code.** `retrieval.py` contains no tenant or ACL filters at all. RLS policies on `chunks`, `documents` and `tenants` read the caller's identity from transaction-local settings. A new query that forgets a filter therefore still can't see foreign rows, which `test_unfiltered_select_returns_no_foreign_canaries` checks literally. If the settings are missing, the helper functions return NULL or an empty array and every policy is false, so the system fails closed.

**The app role is deliberately weak.** Superusers and table owners bypass RLS, which is the most common way RLS deployments quietly do nothing. `rag_app` is `NOSUPERUSER NOBYPASSRLS`, owns no tables, has `SELECT` only on the corpus, and cannot read the audit log. `test_app_role_cannot_bypass_rls` fails the build if the deployment connects as the wrong role.

**`SET LOCAL`, because of connection pooling.** A session-level `SET` would leave the previous user's identity on a pooled connection. Transaction-local settings vanish at commit, so the next request on that connection sees zero rows until it sets its own identity (`test_identity_does_not_survive_the_transaction`).

**ACLs on documents, not copied onto chunks.** Chunks join to their document's `acl_groups`. Revoking access is a one-row `UPDATE` that applies to the very next query (`test_revocation_is_immediate`), with no re-embedding or re-indexing. The trade-off is a per-candidate `EXISTS` lookup during the scan. That is cheap at this scale, but denormalising `acl_groups` onto chunks would be the move for very large corpora, at the price of bulk updates on revocation. A composite foreign key `(doc_id, tenant_id)` makes it impossible for a chunk to claim a different tenant than its document.

**Audit identity comes from the database.** `append_audit()` reads user, tenant and groups from the same session settings RLS used, so the log can't disagree with the filter that produced the result. It is `SECURITY DEFINER`: the app can append, but can't read, update or delete. Triggers block `UPDATE`, `DELETE` and `TRUNCATE` even for the admin. Each row stores the SHA-256 of the previous row's hash plus a canonical payload, and `verify_audit_chain()` finds the first altered row (`test_tampering_is_detected`). The query is stored as a hash by default (`AUDIT_STORE_QUERY=false`), because raw questions can themselves be sensitive.

**The cache is scoped, or it's a side door.** A global semantic cache would hand the exec's cached answer to the next person who asks something similar, without ever touching retrieval. Entries are keyed by tenant, sorted groups and the tenant's `acl_epoch`. A trigger bumps the epoch on every document change, so revocation orphans old entries instantly. Users with identical group sets share entries, which is correct because ACLs are group-based. Cache hits are still audited, and their chunk ids still pass the tripwire.

**Lexical search doesn't leak corpus statistics.** Postgres `ts_rank_cd` scores each document on its own, with no corpus-wide IDF. A shared BM25 index computes term statistics across *all* tenants' documents, which is a subtle cross-tenant side channel. Using Postgres full-text search avoids it.

---

## Threat model

**Protects against:**
- application bugs that omit a tenant or ACL filter
- cross-tenant and cross-group retrieval, including through the semantic cache
- prompt injection extracting restricted content: the LLM never receives chunks the caller can't read
- stale permissions after revocation, in both the index and the cache
- silent edits to the audit log

**Does not protect against:**
- **A compromised application process.** It holds `rag_app` credentials and can set any `app.tenant_id`. The guarantee is "the app can't *accidentally* leak", not "the app is untrusted". Hardening options are per-tenant DB roles, or having the database verify a signed identity token itself.
- **Wrong ACLs at ingestion.** If a document is tagged `all`, everyone can read it. The system enforces ACLs; it doesn't infer them.
- **A superuser rewriting the entire audit chain consistently.** Anchoring the head hash externally fixes this; `cli audit-head` prints it.
- **Exposure to the LLM provider.** Retrieved context is sent to Groq, so self-host the model if that's out of policy.
- **Timing side channels.** Very selective filters are measurably slower (see the table above).

---

## Bug found along the way

The first run of the filtered-recall eval reported the medium user getting **7.8 of 10** results with **0.948 recall**, which is impossible: recall can't exceed results returned divided by k. The cause was the ground-truth "exact" query. It disabled index scans with `SET LOCAL enable_indexscan = off`, but psycopg automatically prepares statements that run repeatedly, and Postgres reuses a cached *generic plan* regardless of later planner settings. The "exact" search was quietly running on the HNSW index too.

The fix was to make exactness structural. The ground-truth query orders by `(embedding <=> q) + 0`, which no index can serve, and the script asserts via `EXPLAIN` that the benchmark query *uses* HNSW and the ground-truth query *doesn't*. Lesson: don't trust a planner setting to stay in effect across prepared statements.

---

## Quickstart

### Whole stack in Docker (one command)

Requires Docker Desktop. First build downloads CPU PyTorch and the two bge models into the image (a few GB, 10–20 minutes once).

```bash
git clone https://github.com/zahrafatima9432/secure-rag-llmops && cd secure-rag-llmops
cp .env.example .env            # Windows: copy .env.example .env
#   set JWT_SECRET and GROQ_API_KEY (or GENERATOR=mock to run without a key)
docker compose up -d --build
docker compose logs -f api      # wait for "startup complete"
```

| | URL | login |
|---|---|---|
| demo UI + API | http://localhost:8000 (`/docs` for OpenAPI) | pick a user in the page |
| Langfuse traces | http://localhost:3000 | `LANGFUSE_INIT_USER_EMAIL` / `_PASSWORD` from `.env` |
| Grafana | http://localhost:3001 | anonymous view; admin / `GRAFANA_ADMIN_PASSWORD` |
| Prometheus | http://localhost:9090 | |

The CLI works inside the containers too. App-role commands run in `api`; admin commands (audit, grant/revoke, keys) run in the one-shot `migrate` image, the only one with admin credentials:

```bash
docker compose exec api python -m secure_rag.cli ask carol "What is the proposed price for Project Kestrel?"
docker compose run --rm migrate python -m secure_rag.cli audit-verify
```

### Python on your machine (development)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[models,dev]"
cp .env.example .env
docker compose up -d db                                 # just Postgres
python -m secure_rag.cli init-db
python -m secure_rag.cli ingest
```

**Same question, three users:**

```bash
python -m secure_rag.cli ask carol "What is the proposed price for Project Kestrel?"   # exec: answers
python -m secure_rag.cli ask dave  "What is the proposed price for Project Kestrel?"   # all-staff: no access
python -m secure_rag.cli ask hana  "What is the proposed price for Project Kestrel?"   # other tenant: no access
```

**Revocation and audit:**

```bash
python -m secure_rag.cli revoke acme/hr-salary-bands hr     # bob loses access on his next query
python -m secure_rag.cli ask bob "senior engineer salary band"
python -m secure_rag.cli grant acme/hr-salary-bands hr
python -m secure_rag.cli audit-tail -n 5
python -m secure_rag.cli audit-verify
```

**API** (stop the `api` container first if it's running, since both use port 8000):

```bash
uvicorn secure_rag.api:app --reload
TOKEN=$(python -m secure_rag.cli token bob)
curl -s localhost:8000/query -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" -d '{"question":"What is the 2026 merit budget?"}'
```

**Tests and evals:**

```bash
pytest -v                          # uses a separate <db>_test database and stand-in models
python eval/leakage.py             # adversarial canary sweep (add --groq to use the real LLM)
python eval/filtered_recall.py     # HNSW + RLS selectivity experiment
python eval/quality.py             # per-user retrieval quality + denied-question check
```

**API keys and load test:**

```bash
python -m secure_rag.cli create-key carol --label reporting-bot   # prints srk_... once
curl -s localhost:8000/me -H "X-API-Key: srk_..."
python -m secure_rag.cli revoke-key <prefix>

pip install -e ".[loadtest]"
python loadtest/run.py --users 20 --duration 3m                  # needs RATE_LIMIT raised on the server
```

### Deploy

Free/cheap VM + GitHub Actions: see **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**. After one-time setup, every push to `main` runs lint and tests, builds the image, pushes it to GHCR and restarts the service on the VM.

---

## Repo layout

```
sql/schema.sql            tables, RLS policies, app role, audit function + hash chain
src/secure_rag/
  db.py                   admin vs app connections, request_scope (SET LOCAL)
  retrieval.py            dense + lexical + RRF + rerank; no filters by design
  service.py              scope → cache/retrieve → audit → commit → generate
  cache.py                permission-scoped semantic cache
  auth.py, apikeys.py     JWT → Principal; per-principal API keys
  api.py                  FastAPI: health/ready/metrics, rate limits, budget, demo mode
  observability.py        JSON logs, Prometheus metrics, request traces, Langfuse export, cost
  static/index.html       demo UI
  ingest.py               corpus loader, chunker, ingestion
  models.py               bge embedder/reranker, Groq (usage + 429 handling); hash/mock stand-ins
  cli.py
corpus/                   2 fictional tenants, 14 documents, 10 users, canaries
eval/                     leakage, filtered_recall, quality + gold set
tests/                    58 tests against real Postgres
loadtest/                 Locust scenario + runner that records p50/p95, cache and cost
Dockerfile                multi-stage: CPU torch deps → baked models → slim non-root runtime
docker-compose.yml        db, migrate, api, langfuse, prometheus, grafana
docker-compose.prod.yml   GHCR image, Caddy HTTPS, private ports
deploy/                   prometheus (+ alerts), grafana dashboard, Caddyfile, VM setup script
.github/workflows/ci.yml  lint → test → build → push → deploy
```

## Limitations and next steps

- **Classification levels** (public / internal / confidential), as an attribute-based layer on top of groups. This is the planned next stage.
- Per-user ACLs, such as documents shared with named individuals. These would need `user_id` in the cache key.
- Verify IdP tokens via JWKS (RS256) instead of the demo's shared-secret HS256.
- Move the cache and rate-limit counters to Redis (same key structure), so they survive restarts and scale across workers and containers.
- Put [semcache-router](https://github.com/zahrafatima9432/semcache-router) in front for cost-aware model routing, and report cache hit rate and cost saved in production.
- Partition large tenants, or give them their own index, rather than relying on iterative scans alone.
- The quality eval is intentionally small; retrieval quality at scale is covered in my [production RAG project](https://github.com/zahrafatima9432).
