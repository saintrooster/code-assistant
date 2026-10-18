# ADR 001: Technology stack

**Status:** accepted

## Context

The MVP needs a small, well-known stack that one developer or an AI assistant can work in without extra infrastructure. The riskiest parts, repository scanning and chunking, must be plain Python that runs without a database, server, or model provider.

## Decision

| Area | Choice |
| --- | --- |
| Language | Python 3.12, type hints, Pydantic models |
| HTTP client | httpx |
| Web framework | FastAPI |
| Database | PostgreSQL 16 with pgvector, SQLAlchemy 2, psycopg 3, Alembic |
| Code parsing | tree-sitter with Python, TypeScript, and JavaScript grammars |
| Markdown rendering | `markdown-it-py` with HTML disabled, sanitized with `nh3` |
| Web UI | Streamlit. Repositories in the left column. The selected repository has a chat and an Evaluation tab that asks questions of the index already in the database. An answer opens its stored retrieval trace in the same site. FastAPI remains the HTTP API. |
| Auth | GitHub OAuth, signed session cookies |
| Tests and lint | pytest, Ruff |

Dependencies are listed in `requirements.txt` and installed with pip into a `.venv` virtual environment. tree-sitter stays below 0.26, because 0.26.0 crashes Python when reading node positions. Configuration comes from environment variables through Pydantic settings (`app/settings.py`).

## Consequences

- Libraries outside this table are added only when a task requires them, and the addition is recorded here or in a new ADR.
- Each task adds only the dependencies it uses. Task 1 needs httpx, Pydantic, and Pydantic settings. Task 3 adds SQLAlchemy, Alembic, psycopg, and pgvector. Task 7 adds FastAPI, uvicorn, python-multipart, itsdangerous, markdown-it-py, and nh3. Task 8 adds Jinja2. Task 9 adds PyYAML. The site the user opens is Streamlit. Docker Compose starts PostgreSQL, the indexing worker, and that site.
