"""All limits in one place. Any value can be overridden in the .env file."""

import uuid
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MB = 1024 * 1024
GB = 1024 * MB


def count_tokens(text: str) -> int:
    """About four characters per token. Every budget in the project uses this."""
    return (len(text) + 3) // 4


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # GitHub download
    github_token: SecretStr | None = None
    github_max_download_bytes: int = 1 * GB
    github_timeout_seconds: float = 1800.0

    # Uploaded files
    upload_max_bytes: int = 1 * GB

    # Archive safety. Expanded size covers a 1 GB repository plus files we skip.
    archive_max_entries: int = 200_000
    archive_max_expanded_bytes: int = 4 * GB
    archive_max_compression_ratio: int = 100

    # What we keep. One file and the whole source can each be up to 1 GB.
    scan_max_file_bytes: int = 1 * GB
    scan_max_files: int = 100_000
    scan_max_total_text_bytes: int = 1 * GB

    # Local PostgreSQL from docker-compose.yml. Tests use other databases
    # on the same server; they never write to this one.
    database_url: str = "postgresql+psycopg://pr1:pr1@localhost:5433/pr1"

    # Embeddings. The key is never logged. Budget is checked before the first call.
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_timeout_seconds: float = 60.0
    embedding_batch_size: int = 16
    embedding_budget_tokens: int = 300_000_000
    embedding_usd_per_million_tokens: float = 0.02
    transient_max_retries: int = 3

    # Answer model. OpenAI-compatible chat completions. The key is never logged.
    llm_api_key: SecretStr | None = None
    llm_model: str = "gpt-6-luna"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_timeout_seconds: float = 120.0
    llm_max_output_tokens: int = 1_500
    llm_usd_per_million_input_tokens: float = 0.10
    llm_usd_per_million_output_tokens: float = 0.50

    # Index time: the answer model writes a short description of each code
    # chunk (app/describe.py). Without an answer-model key nothing is described.
    index_descriptions: bool = True
    describe_concurrency: int = 8

    # Retrieval. The evidence gate stays off until a threshold is configured.
    retrieval_top_k: int = 80
    retrieval_rrf_k: int = 10
    retrieval_max_spans: int = 12
    retrieval_max_tokens: int = 8_000
    # Documentation and tests together take at most this many of the spans
    # in general retrieval; code fills the rest. Free spans still go to them.
    retrieval_max_side_spans: int = 4
    # Full-text leg of hybrid search: "all" needs every question word in one
    # chunk, "any" matches any content word (app/retrieval_bench.py compares).
    retrieval_fts_match: Literal["all", "any"] = "any"
    # Optional cross-encoder pass over the first N fused candidates
    # (app/rerank.py). Unset keeps plain RRF. Aliases: minilm, minilm-l12,
    # bge, bge-m3, jina-turbo, jina-v2, a full fastembed model name, or the path
    # of a local ONNX directory (model.onnx + tokenizer.json), e.g. a fine-tuned one.
    retrieval_reranker: str | None = None
    retrieval_rerank_top_n: int = 40
    # Earlier turns of this repository's chat, sent with the next question.
    chat_history_turns: int = 8
    chat_history_tokens: int = 2_000
    evidence_distance_threshold: float | None = None
    # After the answer, one model call checks every cited claim against its
    # cited lines, shortens or removes the claims they do not support
    # (app/verify.py).
    verify_claims: bool = True
    verify_max_tokens: int = 600

    # Answer pipeline. "agentic" runs the LangGraph loop in app/agent.py:
    # call a tool, grade the snippets, call another tool, then answer. The
    # site can switch it per question; this is the default.
    answer_mode: Literal["classic", "agentic"] = "classic"
    # Tool permissions: the allowlist, and limits checked before each call.
    agent_tools: list[str] = ["search_code", "find_symbol", "read_lines"]
    agent_max_tool_calls: int = 4
    agent_read_max_lines: int = 200
    # Guardrail: model tokens the agent may spend before it must answer.
    agent_max_tokens: int = 40_000
    agent_grade_max_tokens: int = 400

    # Web API. The session secret signs the cookie. OAuth secrets are never logged.
    session_secret: SecretStr = SecretStr("dev-only-change-me")
    session_https_only: bool = True
    app_base_url: str = "http://localhost:8000"
    github_oauth_client_id: str = ""
    github_oauth_client_secret: SecretStr | None = None
    sources_per_day: int = 10
    questions_per_minute: int = 10
    question_max_characters: int = 2_000
    inspection_context_lines: int = 3

    # MCP server (app/mcp_server.py). Repositories of this user are exposed;
    # unset works only while the database has a single user.
    mcp_user_id: uuid.UUID | None = None
    mcp_max_snippet_chars: int = 4_000

    # Indexing worker.
    index_lease_seconds: float = 120.0
    index_attempt_seconds: float = 12 * 60 * 60
    index_max_attempts: int = 3
    reaper_interval_seconds: float = 30.0
