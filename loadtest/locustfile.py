"""Locust load test for /query.

Each simulated user acts as one of the synthetic employees and asks a mix of
questions from eval/gold.yaml: ones they can answer and ones they must be
refused. Repeated questions hit the permission-scoped cache, as real traffic
would.

Tokens: minted locally if JWT_SECRET is set (same secret as the server),
otherwise fetched from /demo/token (needs DEMO_MODE=true on the server).

Usually run through loadtest/run.py, which also records cost and cache stats.
Direct use:
    locust -f loadtest/locustfile.py --host http://localhost:8000
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import yaml
from locust import HttpUser, between, task

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GOLD = yaml.safe_load((ROOT / "eval" / "gold.yaml").read_text(encoding="utf-8"))
QUESTIONS: dict[str, list[str]] = {}
for item in GOLD["allowed"] + GOLD["denied"]:
    QUESTIONS.setdefault(item["user"], []).append(item["q"])
USERS = sorted(QUESTIONS)
_TENANTS = yaml.safe_load((ROOT / "corpus" / "tenants.yaml").read_text(encoding="utf-8"))
_USER_META = {u["id"]: u for u in _TENANTS["users"]}


class Employee(HttpUser):
    wait_time = between(1, 3)

    def on_start(self) -> None:
        self.user_id = random.choice(USERS)
        secret = os.getenv("JWT_SECRET")
        if secret and secret != "change-me-to-a-long-random-string":
            from secure_rag.auth import mint_token
            u = _USER_META[self.user_id]
            self.token = mint_token(secret, u["id"], u["tenant"], u["groups"], ttl_minutes=120)
        else:
            r = self.client.post("/demo/token", json={"user": self.user_id}, name="/demo/token")
            r.raise_for_status()
            self.token = r.json()["token"]

    @task
    def ask(self) -> None:
        q = random.choice(QUESTIONS[self.user_id])
        with self.client.post("/query", json={"question": q},
                              headers={"Authorization": f"Bearer {self.token}"},
                              name="/query", catch_response=True) as r:
            if r.status_code == 200:
                r.success()
            else:
                r.failure(f"{r.status_code}: {r.text[:120]}")
