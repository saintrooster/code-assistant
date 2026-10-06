"""All limits in one place. Any value can be overridden in the .env file."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MB = 1024 * 1024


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
