"""Link a retained source blob to its document: ocr_file_content_blobs.document_id.

The OCR pipeline used to delete the uploaded file's blob as soon as its batch was
submitted, so the original PDF was gone once OCR finished and nothing recorded
which document it had belonged to. The owner directive of 2026-09-13 keeps the
upload and requires the database to retain its S3 id, so it can be retrieved
later; this column is the link that makes retrieval possible.

Nullable and additive, with no backfill: rows written before this revision
describe blobs that were already deleted, and chunk blobs (still deleted at
submit) are written with NULL deliberately. Currently-deployed code neither reads
nor writes the column, so it keeps working in both directions — expand phase of
expand/contract. The index on the column is its own phase (revision 004), because
a ``CREATE INDEX CONCURRENTLY`` cannot share a transaction with anything else.

Revision ID: 003
Revises: 002
Create Date: 2026-09-13
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "003"
down_revision = "002"
branch_labels = None
depends_on = None


def _postgres() -> bool:
    """Whether this run targets Postgres (including offline SQL generation).

    ``IF NOT EXISTS`` on ``ADD COLUMN`` is Postgres syntax; SQLite — which the
    ocr test suite migrates against — rejects it outright. The guard is what
    Squawk's ``prefer-robust-stmts`` asks of the generated artifact, and the
    artifact is generated against the postgres dialect, so gating on the dialect
    keeps the deployed SQL robust without breaking the sqlite path.
    """
    return op.get_context().dialect.name == "postgresql"


def upgrade() -> None:
    op.add_column(
        "ocr_file_content_blobs",
        sa.Column("document_id", sa.String, nullable=True),
        if_not_exists=True if _postgres() else None,
    )


def downgrade() -> None:
    op.drop_column(
        "ocr_file_content_blobs",
        "document_id",
        if_exists=True if _postgres() else None,
    )
