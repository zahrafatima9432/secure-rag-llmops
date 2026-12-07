"""Create a database if it doesn't exist:  python scripts/ensure_database.py NAME

Used by the compose `migrate` service to create Langfuse's database inside the
same Postgres. (A docker-entrypoint-initdb.d script would only run on a fresh
volume, so an existing secure-rag volume would never get it.)
"""

import sys

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from secure_rag.config import get_settings

name = sys.argv[1]
dsn = make_conninfo(get_settings().admin_dsn, dbname="postgres")
with psycopg.connect(dsn, autocommit=True) as conn:
    exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
    if not exists:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
print(f"database {name}: {'exists' if exists else 'created'}")
