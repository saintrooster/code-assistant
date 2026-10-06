"""PostgreSQL for the database tests.

Scanner and chunker tests do not ask for these fixtures, so they never connect.
The server is the one in docker-compose.yml (or DATABASE_URL). Each test run
gets empty databases named pr1_test and pr1_migrate.
"""

import pytest
from alembic import command
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from tests.database import alembic_config, recreate_database


@pytest.fixture(scope="session")
def database_url() -> str:
    url = recreate_database("pr1_test")
    command.upgrade(alembic_config(url), "head")
    return url


@pytest.fixture(scope="session")
def engine(database_url: str):
    engine = create_engine(database_url)
    yield engine
    engine.dispose()


@pytest.fixture
def db(engine) -> Session:
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection)
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()
