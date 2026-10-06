"""Create the full schema from the SQLAlchemy models.

The models are the schema. Upgrade creates every table, check, and index;
downgrade drops them and the vector extension.

Revision ID: 0001
Revises:
Create Date: 2026-10-04
"""

from alembic import op

from app.db.models import Base

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    Base.metadata.create_all(op.get_bind())


def downgrade() -> None:
    Base.metadata.drop_all(op.get_bind())
    op.execute("DROP EXTENSION IF EXISTS vector")
