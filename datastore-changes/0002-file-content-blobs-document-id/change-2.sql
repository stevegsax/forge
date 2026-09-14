
-- Running upgrade 003 -> 004

CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_ocr_file_content_blobs_document_id ON ocr_file_content_blobs (document_id);

UPDATE alembic_version_ocr SET version_num='004' WHERE alembic_version_ocr.version_num = '003';

