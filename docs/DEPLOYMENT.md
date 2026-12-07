# Deploying secure-rag

Target: one small VM running the same `docker compose` stack as your laptop, with Caddy in front for HTTPS, and GitHub Actions redeploying on every push to `main`.

```
push to main ─► lint ─► pytest (real Postgres) ─► docker build ─► push ghcr.io/<you>/secure-rag:sha-xxxxxxx
                                                                   └─► ssh to VM: pull + up -d ─► smoke test /ready
```

## 1. Pick a host

The full stack (API with bge models, Postgres, Langfuse, Prometheus, Grafana, Caddy) needs about **3–4 GB RAM**. `bge-reranker-base` alone is ~1.1 GB in memory.

| option | cost | fits the full stack? | notes |
|---|---|---|---|
| **Oracle Cloud Always Free, Ampere A1** | free | yes (up to 4 OCPU / 24 GB) | ARM: set the repo variable `IMAGE_PLATFORMS=linux/amd64,linux/arm64`. Free ARM capacity is sometimes "out of capacity" in a region; retry or pick another region |
| Hetzner CX22 / CAX11 | ~€4/month | yes (4 GB) | simplest; CAX11 is ARM |
| Render / Fly.io free tiers | free–low | no | 256–512 MB RAM: only with `RERANKER=none`, no Langfuse/Grafana on the box, Langfuse Cloud instead |

Check current free-tier terms before signing up; they change.

## 2. Prepare the VM (once)

Open ports 22, 80 and 443 in the provider's firewall (on Oracle: the VCN security list), then on the VM:

```bash
curl -fsSL https://raw.githubusercontent.com/zahrafatima9432/secure-rag-llmops/main/deploy/setup-vm.sh | bash
newgrp docker                # or log out and back in
cd ~/secure-rag
cp .env.example .env && nano .env
```

In `.env` on the VM, set at least:

```ini
JWT_SECRET=<48+ random chars>
GROQ_API_KEY=gsk_...
POSTGRES_PASSWORD=<random>
RAG_APP_PASSWORD=<random>
LANGFUSE_INIT_USER_PASSWORD=<random>
LANGFUSE_NEXTAUTH_SECRET=<random>
LANGFUSE_SALT=<random>
LANGFUSE_PUBLIC_KEY=pk-lf-<random>
LANGFUSE_SECRET_KEY=sk-lf-<random>
GRAFANA_ADMIN_PASSWORD=<random>
DOMAIN=203-0-113-7.sslip.io       # your VM's public IP with dashes; free HTTPS, no domain needed
DEMO_MODE=true
DAILY_TOKEN_BUDGET=150000          # caps Groq spend per day for the public demo
```

Random values: `openssl rand -hex 24`.

> **Change the Postgres password before the first start.** Postgres only reads `POSTGRES_PASSWORD` when it creates the volume. If you change it later, either run `ALTER USER admin PASSWORD '...'` or `docker compose down -v` (deletes data) and start again.

## 3. GitHub configuration (once)

Repo → Settings → Secrets and variables → Actions:

| kind | name | value |
|---|---|---|
| secret | `DEPLOY_HOST` | VM public IP |
| secret | `DEPLOY_USER` | `ubuntu` (Oracle/most Ubuntu images) |
| secret | `DEPLOY_SSH_KEY` | a private key whose public half is in the VM's `~/.ssh/authorized_keys` |
| variable | `PUBLIC_URL` | `https://203-0-113-7.sslip.io` (enables the post-deploy smoke test) |
| variable | `IMAGE_PLATFORMS` | only for an ARM VM: `linux/amd64,linux/arm64` |

Make a dedicated deploy key rather than reusing your personal one:

```bash
ssh-keygen -t ed25519 -f deploy_key -N "" -C "github-actions-secure-rag"
# put deploy_key.pub into ~/.ssh/authorized_keys on the VM; paste deploy_key into DEPLOY_SSH_KEY
```

Settings → Environments → create `production` (the deploy job uses it; you can add a required reviewer there).

Until `DEPLOY_HOST` exists, the deploy job prints a notice and skips, so CI stays green.

## 4. First deploy

Push to `main` (or run the workflow manually: Actions → ci → Run workflow). After the image is in GHCR, the GHCR package is **private** by default. Either make it public (your profile → Packages → secure-rag → Package settings → Change visibility), or log the VM in once:

```bash
echo <PAT with read:packages> | docker login ghcr.io -u zahrafatima9432 --password-stdin
```

Then on the VM (the deploy job does this on later pushes):

```bash
cd ~/secure-rag
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
docker compose -f docker-compose.yml -f docker-compose.prod.yml logs -f api caddy
curl -s https://$DOMAIN/ready
```

## 5. Reaching the private dashboards

Langfuse, Grafana, Prometheus and the raw API port are bound to the VM's loopback. From your laptop:

```bash
ssh -L 3000:localhost:3000 -L 3001:localhost:3001 -L 9090:localhost:9090 -L 8000:localhost:8000 ubuntu@<vm-ip>
```

then open http://localhost:3000 (Langfuse), http://localhost:3001 (Grafana), http://localhost:9090/alerts.

## Load test

Three runs give an honest picture. Install with `pip install -e ".[loadtest]"`. Set `JWT_SECRET` in your shell to the server's value (or rely on `DEMO_MODE` token minting).

**Before each run**, raise the per-user limit on the server (`RATE_LIMIT=100000/minute` in `.env`, then `docker compose up -d api`). Put it back afterwards.

| run | server settings | command | what it tells you |
|---|---|---|---|
| A. pipeline capacity | `GENERATOR=mock` | `python loadtest/run.py --users 20 --duration 3m --label mock` | embed + hybrid retrieval + rerank + audit throughput on your hardware, no LLM |
| B. uncached pipeline | `GENERATOR=mock`, `CACHE_ENABLED=false` | `... --label mock-nocache` | the same without the cache: worst-case retrieval latency |
| C. real LLM | `GENERATOR=groq`, `DAILY_TOKEN_BUDGET=0` | `python loadtest/run.py --users 2 --duration 3m --label groq` | real end-to-end latency, tokens per query, **real $ per 1k queries** |

Run C uses few users on purpose: Groq's free tier has tight per-minute token limits (check yours at console.groq.com → Settings → Limits), so 20 concurrent users would mostly measure 503s from upstream rate limiting. That is useful to see once (the service should return clean 503s with `Retry-After` and the `LLMProviderRateLimiting` alert should fire), but report latency and cost from a run that stays under the limit, and say so.

The question pool is the 30 gold-set questions, so with the cache on most repeats are cache hits. Report both "$ / 1k queries" (with the observed hit rate) and "$ / 1k uncached".

Against the VM: open the SSH tunnel above, then
`python loadtest/run.py --host https://$DOMAIN --metrics-url http://localhost:8000/metrics ...`

Each run writes `loadtest/results/<timestamp>-<label>.json` and appends a row to `loadtest/results/RESULTS.md`. Copy the rows into the README results table.

## Done checklist

- [ ] Live URL at the top of the README
- [ ] Screenshot of one Langfuse trace (spans + generation with tokens and cost) → `docs/img/trace.png`
- [ ] Screenshot of the Grafana dashboard during a load test → `docs/img/grafana.png`
- [ ] Load-test table in the README filled from `RESULTS.md`
- [ ] "What broke during deployment" written from what actually happened
- [ ] Fresh-clone test: on a clean machine, `git clone` → `cp .env.example .env` → `docker compose up -d --build` → UI answers

## CV bullet (fill in from the results table)

> Deployed a multi-tenant, permission-aware RAG service (Postgres RLS, hash-chained audit log) with Docker, GitHub Actions CI/CD to GHCR and a VM, Langfuse tracing and Prometheus/Grafana metrics; load-tested at N concurrent users with p95 latency of X s and $Y per 1k queries.

## Troubleshooting

| symptom | likely cause |
|---|---|
| `migrate` exits with password authentication failed | the Postgres volume was created with a different `POSTGRES_PASSWORD`; see the note in step 2 |
| `api` restarts with `JWT_SECRET must be set` / compose says `set JWT_SECRET` | `.env` missing or not in the folder you run compose from |
| `GENERATOR=groq needs GROQ_API_KEY` | set the key, or `GENERATOR=mock` |
| Langfuse shows no traces | check `docker compose logs langfuse` finished migrations; keys in `.env` must match `LANGFUSE_INIT_PROJECT_*` (they're the same variables by default). Traces arrive ~1 s after the request |
| Grafana panels say "No data" | send a few queries first; Prometheus scrapes every 5 s. `http://localhost:9090/targets` should show `secure-rag` as UP |
| Caddy can't get a certificate | ports 80/443 closed (cloud firewall, or Oracle's iptables; `setup-vm.sh` opens them), or `DOMAIN` doesn't resolve to the VM |
| many 503 "LLM provider is rate limiting" | Groq free-tier limits; lower concurrency or wait |
| 503 "daily LLM budget" | `DAILY_TOKEN_BUDGET` reached; resets at 00:00 UTC or on restart |
