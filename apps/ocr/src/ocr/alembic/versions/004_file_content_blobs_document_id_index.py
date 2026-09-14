"""Index ocr_file_content_blobs.document_id (the source-blob lookup).

Retrieval of a document's retained original upload is a single equality read on
``document_id`` (``ocr.store.get_source_blob_for_document``, called by every
``ocr export``). The table now grows one retained row per document — before
revision 003 it held only transient rows — so that read needs an index rather
than a sequential scan.

Its own phase, containing nothing else: ``CREATE INDEX CONCURRENTLY`` cannot run
inside a transaction, and a non-transactional phase must be resumable, hence
``IF NOT EXISTS``. The index name is SQLAlchemy's convention for the mapped
``index=True`` column, so the ORM metadata and the deployed schema agree.

Revision ID: 004
Revises: 003
Create Date: 2026-09-13
"""

from __future__ import annotations

from alembic import op

revision = "004"
down_revision = "003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.create_index(
            "ix_ocr_file_content_blobs_document_id",
            "ocr_file_content_blobs",
            ["document_id"],
            unique=False,
            if_not_exists=True,
            postgresql_concurrently=True,
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.drop_index(
            "ix_ocr_file_content_blobs_document_id",
            table_name="ocr_file_content_blobs",
            if_exists=True,
            postgresql_concurrently=True,
        )
