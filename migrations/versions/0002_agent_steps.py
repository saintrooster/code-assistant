"""Store the answer mode and the agent's steps on each query.

0001 builds the schema from the current models, so a fresh database already
has these columns. Only an older database needs them added.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-29
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def _columns() -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns("query")}


def upgrade() -> None:
    present = _columns()
    if "answer_mode" not in present:
        op.add_column("query", sa.Column("answer_mode", sa.String(16), nullable=True))
    if "agent_steps" not in present:
        op.add_column("query", sa.Column("agent_steps", JSONB, nullable=True))


def downgrade() -> None:
    present = _columns()
    if "agent_steps" in present:
        op.drop_column("query", "agent_steps")
    if "answer_mode" in present:
        op.drop_column("query", "answer_mode")
