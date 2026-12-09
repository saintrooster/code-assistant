"""Plain-language chunk descriptions and their vectors.

0001 builds the schema from the current models, so a fresh database already
has the columns. Only an older database needs them added.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-09
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE code_chunk ADD COLUMN IF NOT EXISTS description text")
    op.execute(
        "ALTER TABLE code_chunk ADD COLUMN IF NOT EXISTS description_embedding vector"
    )
    op.execute(
        "ALTER TABLE index_job ADD COLUMN IF NOT EXISTS description_cost_usd numeric(14, 6)"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE index_job DROP COLUMN IF EXISTS description_cost_usd")
    op.execute("ALTER TABLE code_chunk DROP COLUMN IF EXISTS description_embedding")
    op.execute("ALTER TABLE code_chunk DROP COLUMN IF EXISTS description")
