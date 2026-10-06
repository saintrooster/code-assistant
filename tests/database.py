"""Create empty databases and point Alembic at them. Names are fixed."""

from pathlib import Path

from alembic.config import Config
from sqlalchemy import create_engine, text

from app.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


def server_url() -> str:
    return Settings().database_url


def with_database(url: str, name: str) -> str:
    prefix, _, database = url.rpartition("/")
    _, separator, query = database.partition("?")
    suffix = f"?{query}" if separator else ""
    return f"{prefix}/{name}{suffix}"


def recreate_database(name: str) -> str:
    target = with_database(server_url(), name)
    admin = create_engine(
        with_database(server_url(), "postgres"),
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 3},
    )
    try:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            connection.execute(text(f'CREATE DATABASE "{name}"'))
    finally:
        admin.dispose()
    return target


def alembic_config(url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    # ConfigParser treats % as interpolation.
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def public_tables(url: str) -> set[str]:
    engine = create_engine(url)
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            )
            return {row[0] for row in rows}
    finally:
        engine.dispose()
