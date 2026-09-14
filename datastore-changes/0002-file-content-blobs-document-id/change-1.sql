
-- Running upgrade 002 -> 003

ALTER TABLE ocr_file_content_blobs ADD COLUMN IF NOT EXISTS document_id VARCHAR;

UPDATE alembic_version_ocr SET version_num='003' WHERE alembic_version_ocr.version_num = '002';

