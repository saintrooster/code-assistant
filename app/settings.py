"""All limits in one place. Any value can be overridden in the .env file."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MB = 1024 * 1024


def count_tokens(text: str) -> int:
    """About four characters per token. Every budget in the project uses this."""
    return (len(text) + 3) // 4


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # GitHub download
    github_token: SecretStr | None = None
    github_max_download_bytes: int = 100 * MB
    github_timeout_seconds: float = 300.0

    # Uploaded files
    upload_max_bytes: int = 100 * MB

    # Archive safety
    archive_max_entries: int = 20_000
    archive_max_expanded_bytes: int = 200 * MB
    archive_max_compression_ratio: int = 100

    # What we keep
    scan_max_file_bytes: int = 1 * MB
    scan_max_files: int = 5_000
    scan_max_total_text_bytes: int = 50 * MB

    # Local PostgreSQL from docker-compose.yml. Tests use other databases
    # on the same server; they never write to this one.
    database_url: str = "postgresql+psycopg://pr1:pr1@localhost:5433/pr1"

    # Embeddings. The key is never logged. Budget is checked before the first call.
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_timeout_seconds: float = 60.0
    embedding_batch_size: int = 16
    embedding_budget_tokens: int = 1_000_000
    embedding_usd_per_million_tokens: float = 0.02
    transient_max_retries: int = 3

    # Answer model. OpenAI-compatible chat completions. The key is never logged.
    llm_api_key: SecretStr | None = None
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_timeout_seconds: float = 120.0
    llm_max_output_tokens: int = 1_500
    llm_usd_per_million_input_tokens: float = 0.15
    llm_usd_per_million_output_tokens: float = 0.60

    # Retrieval. The evidence gate stays off until a threshold is configured.
    retrieval_top_k: int = 30
    retrieval_rrf_k: int = 60
    retrieval_max_spans: int = 12
    retrieval_max_tokens: int = 8_000
    evidence_distance_threshold: float | None = None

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

    # Indexing worker.
    index_lease_seconds: float = 120.0
    index_attempt_seconds: float = 15 * 60
    index_max_attempts: int = 3
    reaper_interval_seconds: float = 30.0
