"""Allow queries asked through the MCP server (origin = 'mcp').

0001 builds the schema from the current models, so a fresh database already
accepts the value. Only an older database needs the constraint replaced.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-30
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_query_origin", "query", type_="check")
    op.create_check_constraint(
        "ck_query_origin", "query", "origin IN ('user', 'eval', 'mcp')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM query WHERE origin = 'mcp'")
    op.drop_constraint("ck_query_origin", "query", type_="check")
    op.create_check_constraint("ck_query_origin", "query", "origin IN ('user', 'eval')")
