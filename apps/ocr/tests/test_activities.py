"""Tests for ocr.activities — pure helpers and engine-injected functions."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pytest
import sqlalchemy as sa
from sax_platform.contracts.models import BatchJobStatus
from sax_platform.ocr import BatchPollStatus, BatchResultEntry, ExtractedImage
from sax_platform.testing import FakeMistralOcr

from ocr.activities import (
    CHUNK_SIZE_PAGES,
    MAX_FILE_SIZE_BYTES,
    MAX_PAGES,
    OcrStoreActivities,
    _derive_display_status,
    _derive_status,
    _get_export_dir,
    _mime_to_extension,
    _strip_image_prefix,
    build_mark_result,
    build_ocr_batch_body,
    compute_file_hash,
    detect_mime_type,
    execute_build_request_blob,
    execute_check_ocr_duplicate,
    execute_export_ocr_document,
    execute_list_ocr_jobs,
    execute_read_and_store_file,
    execute_reassemble_ocr_chunks,
    execute_split_file_into_chunks,
    execute_store_ocr_result,
    is_marked_for_removal,
    parse_ocr_pages,
    resolve_source_blob,
    rewrite_image_references,
    rewrite_ocr_uris_to_local,
    source_candidate_ids,
    source_lookup_ids,
    validate_file_size,
)
from ocr.models import (
    OcrBuildRequestInput,
    OcrExportInput,
    OcrFetchStoreInput,
    OcrJobDerivedStatus,
    OcrListJobsInput,
    OcrMarkResult,
    OcrProcessingStatus,
    OcrReadStoreInput,
    OcrReassembleInput,
    OcrSplitInput,
    OcrStatusUpsertInput,
    OcrSubmitBatchInput,
    SourceBlobRef,
    TrackerHeartbeatInput,
    TrackerLiveJob,
)
from ocr.store import (
    clear_ocr_removal_mark,
    get_file_content,
    get_ocr_images,
    get_ocr_job_status,
    get_ocr_result,
    get_source_blob_for_document,
    mark_ocr_for_removal,
    save_file_content,
    save_ocr_result,
    upsert_ocr_job_status,
)

# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------


class TestPure:
    def test_build_body_image_vs_document(self) -> None:
        img = build_ocr_batch_body("ZGF0YQ==", "image/png")
        assert img["document"]["type"] == "image_url"
        assert img["include_image_base64"] is True
        doc = build_ocr_batch_body("ZGF0YQ==", "application/pdf")
        assert doc["document"]["type"] == "document_url"

    def test_rewrite_image_references(self) -> None:
        md = "see ![alt](img-0.jpeg) here"
        out = rewrite_image_references(md, {"img-0.jpeg": "uuid-1"})
        assert out == "see ![alt](ocr-image://uuid-1) here"

    def test_rewrite_image_references_partial_mapping_leaves_unmapped(self) -> None:
        """A ref not present in the mapping is left untouched (not just dropped)."""
        md = "![a](img-0.jpeg) and ![b](img-1.jpeg)"
        out = rewrite_image_references(md, {"img-0.jpeg": "uuid-1"})
        assert out == "![a](ocr-image://uuid-1) and ![b](img-1.jpeg)"

    def test_rewrite_no_mapping_is_noop(self) -> None:
        assert rewrite_image_references("![a](img-0.jpeg)", {}) == "![a](img-0.jpeg)"

    def test_parse_ocr_pages(self) -> None:
        body = json.dumps(
            {
                "model": "mistral-ocr",
                "pages": [{"markdown": "page one ![a](img-0.jpeg)"}, {"markdown": "page two"}],
                "usage_info": {"pages_processed": 2, "doc_size_bytes": 99},
            }
        )
        result = parse_ocr_pages(body, {"img-0.jpeg": "uuid-1"})
        assert "ocr-image://uuid-1" in result.text
        assert "page two" in result.text
        assert result.page_count == 2
        assert result.model_name == "mistral-ocr"
        assert result.image_ids == ["uuid-1"]

    def test_strip_image_prefix(self) -> None:
        clean = b"\xff\xd8\xffreal"
        assert _strip_image_prefix(b"junk" + clean) == clean
        assert _strip_image_prefix(clean) == clean

    def test_strip_image_prefix_no_marker_returns_unchanged(self) -> None:
        """When no JPEG/PNG signature is found anywhere, the data passes through."""
        data = b"not an image at all"
        assert _strip_image_prefix(data) == data

    @pytest.mark.parametrize(
        ("ocr_status", "provider_status", "expected"),
        [
            # OCR-terminal states ignore the provider column.
            (OcrProcessingStatus.STORED, None, OcrJobDerivedStatus.SUCCEEDED),
            (OcrProcessingStatus.STORED, BatchJobStatus.FAILED, OcrJobDerivedStatus.SUCCEEDED),
            (OcrProcessingStatus.FAILED, None, OcrJobDerivedStatus.ERRORED),
            (OcrProcessingStatus.FAILED, BatchJobStatus.ENDED, OcrJobDerivedStatus.ERRORED),
            # In-flight: a provider-terminal failure surfaces as errored early.
            (OcrProcessingStatus.SUBMITTED, BatchJobStatus.FAILED, OcrJobDerivedStatus.ERRORED),
            (OcrProcessingStatus.SUBMITTED, BatchJobStatus.EXPIRED, OcrJobDerivedStatus.ERRORED),
            (OcrProcessingStatus.SUBMITTED, BatchJobStatus.MISSING, OcrJobDerivedStatus.ERRORED),
            (OcrProcessingStatus.PROCESSING, BatchJobStatus.MISSING, OcrJobDerivedStatus.ERRORED),
            # In-flight: every non-failure provider state (incl. ended, None) reads processing.
            (OcrProcessingStatus.SUBMITTED, None, OcrJobDerivedStatus.PROCESSING),
            (
                OcrProcessingStatus.SUBMITTED,
                BatchJobStatus.SUBMITTED,
                OcrJobDerivedStatus.PROCESSING,
            ),
            (
                OcrProcessingStatus.SUBMITTED,
                BatchJobStatus.PROCESSING,
                OcrJobDerivedStatus.PROCESSING,
            ),
            (OcrProcessingStatus.SUBMITTED, BatchJobStatus.ENDED, OcrJobDerivedStatus.PROCESSING),
            (OcrProcessingStatus.PROCESSING, None, OcrJobDerivedStatus.PROCESSING),
        ],
    )
    def test_derive_status(
        self,
        ocr_status: OcrProcessingStatus,
        provider_status: BatchJobStatus | None,
        expected: OcrJobDerivedStatus,
    ) -> None:
        assert _derive_status(ocr_status, provider_status) == expected

    def test_derive_display_status_coerces_valid_strings(self) -> None:
        """The raw-string boundary parses valid values, then derives normally."""
        assert _derive_display_status("stored", "ended") == OcrJobDerivedStatus.SUCCEEDED
        assert _derive_display_status("submitted", None) == OcrJobDerivedStatus.PROCESSING
        assert _derive_display_status("submitted", "missing") == OcrJobDerivedStatus.ERRORED

    def test_derive_display_status_unknown_ocr_string_is_unknown(self) -> None:
        """A legacy/unknown stored OCR status reads as UNKNOWN, never crashes."""
        assert _derive_display_status("queued", "running") == OcrJobDerivedStatus.UNKNOWN

    def test_derive_display_status_unknown_provider_string_tolerated(self) -> None:
        """An unrecognized provider string is treated as 'no provider info' (processing)."""
        assert _derive_display_status("submitted", "weird-legacy") == OcrJobDerivedStatus.PROCESSING

    def test_compute_file_hash_matches_sha256(self, tmp_path) -> None:
        path = tmp_path / "content.bin"
        data = b"some file bytes to hash" * 100
        path.write_bytes(data)
        assert compute_file_hash(str(path)) == hashlib.sha256(data).hexdigest()


class TestDetectMimeType:
    def test_pdf(self) -> None:
        assert detect_mime_type("/tmp/test.pdf") == "application/pdf"

    def test_png(self) -> None:
        assert detect_mime_type("/tmp/test.png") == "image/png"

    def test_jpeg(self) -> None:
        assert detect_mime_type("/tmp/test.jpg") == "image/jpeg"

    def test_unknown(self) -> None:
        assert detect_mime_type("/tmp/test.xyz123") == "application/octet-stream"


class TestMimeToExtension:
    def test_jpeg(self) -> None:
        assert _mime_to_extension("image/jpeg") == ".jpeg"

    def test_png(self) -> None:
        assert _mime_to_extension("image/png") == ".png"

    def test_unknown(self) -> None:
        assert _mime_to_extension("application/x-unknown-thing") == ".bin"


class TestValidateFileSize:
    def test_pdf_not_rejected_for_size(self) -> None:
        """PDFs are never rejected by validate_file_size (they get split instead)."""
        validate_file_size(100 * 1024 * 1024, "application/pdf")

    def test_non_pdf_under_limit_passes(self) -> None:
        validate_file_size(MAX_FILE_SIZE_BYTES, "image/png")

    def test_non_pdf_over_limit_raises(self) -> None:
        with pytest.raises(ValueError, match="Non-PDF file"):
            validate_file_size(MAX_FILE_SIZE_BYTES + 1, "image/png")


class TestRewriteOcrUrisToLocal:
    def test_rewrites_matching_uris(self) -> None:
        md = "![chart](ocr-image://abc-123) and ![logo](ocr-image://def-456)"
        mapping = {"abc-123": "abc-123.jpeg", "def-456": "def-456.png"}
        result = rewrite_ocr_uris_to_local(md, mapping)
        assert result == "![chart](abc-123.jpeg) and ![logo](def-456.png)"

    def test_leaves_unknown_uris_unchanged(self) -> None:
        md = "![x](ocr-image://unknown-id)"
        result = rewrite_ocr_uris_to_local(md, {"other": "other.jpeg"})
        assert result == md

    def test_empty_mapping(self) -> None:
        md = "![x](ocr-image://abc)"
        assert rewrite_ocr_uris_to_local(md, {}) == md

    def test_no_ocr_uris(self) -> None:
        md = "![x](https://example.com/img.png)"
        assert rewrite_ocr_uris_to_local(md, {"abc": "abc.jpeg"}) == md


# ---------------------------------------------------------------------------
# execute_read_and_store_file
# ---------------------------------------------------------------------------


class TestExecuteReadAndStoreFile:
    def test_reads_and_stores_bytes(self, store_engine, blobs, tmp_path) -> None:
        engine = store_engine
        path = tmp_path / "doc.pdf"
        data = b"%PDF-1.4 fake pdf bytes"
        path.write_bytes(data)

        ref = execute_read_and_store_file(str(path), engine, blobs, document_id="doc-read")

        assert ref.mime_type == "application/pdf"
        assert ref.file_size_bytes == len(data)
        stored = get_file_content(engine, ref.content_id, blobs)
        assert stored is not None
        assert stored["data"] == data

    def test_links_document_id_to_source_blob(self, store_engine, blobs, tmp_path) -> None:
        """The uploaded file's blob is recorded against its document id so the
        original upload stays retrievable after OCR (owner directive 2026-09-13)."""
        engine = store_engine
        path = tmp_path / "linked.pdf"
        data = b"%PDF-1.4 linked bytes"
        path.write_bytes(data)

        ref = execute_read_and_store_file(str(path), engine, blobs, document_id="doc-linked")

        source = get_source_blob_for_document(engine, "doc-linked")
        assert source is not None
        assert source.content_id == ref.content_id


# ---------------------------------------------------------------------------
# execute_split_file_into_chunks
# ---------------------------------------------------------------------------


def _create_test_pdf(page_count: int) -> bytes:
    """Create a minimal PDF with the given number of pages using PyMuPDF."""
    import fitz

    doc = fitz.open()
    for i in range(page_count):
        page = doc.new_page(width=200, height=200)
        page.insert_text((10, 50), f"Page {i + 1}")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestExecuteSplitFileIntoChunks:
    def test_non_pdf_single_chunk(self, store_engine, blobs) -> None:
        """Non-PDF files produce a single chunk reusing the original blob."""
        engine = store_engine
        content_id = "img-content"
        data = b"fake image bytes"
        save_file_content(
            engine,
            content_id=content_id,
            data=data,
            mime_type="image/png",
            file_size_bytes=len(data),
            blobs=blobs,
        )

        result = execute_split_file_into_chunks(content_id, "image/png", len(data), engine, blobs)

        assert len(result.chunks) == 1
        assert result.chunks[0].content_id == content_id  # reuses original
        assert result.chunks[0].chunk_index == 0
        assert result.chunks[0].page_start == 1
        assert result.chunks[0].page_end == 1
        assert result.total_pages == 1
        assert result.original_content_id == content_id

    def test_non_pdf_over_size_raises(self, store_engine, blobs) -> None:
        """Non-PDF files exceeding the size limit are rejected."""
        engine = store_engine
        content_id = "big-img"
        data = b"x" * (MAX_FILE_SIZE_BYTES + 1)
        save_file_content(
            engine,
            content_id=content_id,
            data=data,
            mime_type="image/png",
            file_size_bytes=len(data),
            blobs=blobs,
        )

        with pytest.raises(ValueError, match="Non-PDF file"):
            execute_split_file_into_chunks(content_id, "image/png", len(data), engine, blobs)

    def test_small_pdf_single_chunk(self, store_engine, blobs) -> None:
        """PDFs under cutoffs produce a single chunk reusing the original blob."""
        engine = store_engine
        pdf_data = _create_test_pdf(10)
        content_id = "small-pdf"
        save_file_content(
            engine,
            content_id=content_id,
            data=pdf_data,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_data),
            blobs=blobs,
        )

        result = execute_split_file_into_chunks(
            content_id, "application/pdf", len(pdf_data), engine, blobs
        )

        assert len(result.chunks) == 1
        assert result.chunks[0].content_id == content_id  # reuses original
        assert result.chunks[0].page_start == 1
        assert result.chunks[0].page_end == 10
        assert result.total_pages == 10
        assert get_file_content(engine, content_id, blobs) is not None

    def test_boundary_30_pages_single_chunk(self, store_engine, blobs) -> None:
        """Exactly MAX_PAGES pages stays a single chunk."""
        engine = store_engine
        pdf_data = _create_test_pdf(MAX_PAGES)
        content_id = "boundary-30"
        save_file_content(
            engine,
            content_id=content_id,
            data=pdf_data,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_data),
            blobs=blobs,
        )

        result = execute_split_file_into_chunks(
            content_id, "application/pdf", len(pdf_data), engine, blobs
        )

        assert len(result.chunks) == 1
        assert result.total_pages == MAX_PAGES

    def test_boundary_31_pages_splits(self, store_engine, blobs) -> None:
        """MAX_PAGES + 1 pages triggers a split: 25 + 6."""
        engine = store_engine
        pdf_data = _create_test_pdf(MAX_PAGES + 1)
        content_id = "boundary-31"
        save_file_content(
            engine,
            content_id=content_id,
            data=pdf_data,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_data),
            blobs=blobs,
        )

        result = execute_split_file_into_chunks(
            content_id, "application/pdf", len(pdf_data), engine, blobs
        )

        assert len(result.chunks) == 2
        assert result.total_pages == MAX_PAGES + 1

        assert result.chunks[0].page_start == 1
        assert result.chunks[0].page_end == CHUNK_SIZE_PAGES
        assert result.chunks[0].chunk_index == 0

        assert result.chunks[1].page_start == CHUNK_SIZE_PAGES + 1
        assert result.chunks[1].page_end == MAX_PAGES + 1
        assert result.chunks[1].chunk_index == 1

    def test_large_pdf_60_pages_3_chunks(self, store_engine, blobs) -> None:
        """60-page PDF splits into 3 chunks: 25 + 25 + 10."""
        engine = store_engine
        pdf_data = _create_test_pdf(60)
        content_id = "large-60"
        save_file_content(
            engine,
            content_id=content_id,
            data=pdf_data,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_data),
            blobs=blobs,
        )

        result = execute_split_file_into_chunks(
            content_id, "application/pdf", len(pdf_data), engine, blobs
        )

        assert len(result.chunks) == 3
        assert result.total_pages == 60
        assert (result.chunks[0].page_start, result.chunks[0].page_end) == (1, 25)
        assert (result.chunks[1].page_start, result.chunks[1].page_end) == (26, 50)
        assert (result.chunks[2].page_start, result.chunks[2].page_end) == (51, 60)

    def test_original_blob_kept_after_split(self, store_engine, blobs) -> None:
        """After a multi-chunk split, the ORIGINAL blob is retained (owner
        directive 2026-09-13 — the PDF copy is kept after OCR); chunk blobs also
        exist."""
        engine = store_engine
        pdf_data = _create_test_pdf(MAX_PAGES + 1)
        content_id = "keep-after-split-test"
        save_file_content(
            engine,
            content_id=content_id,
            data=pdf_data,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_data),
            blobs=blobs,
        )

        result = execute_split_file_into_chunks(
            content_id, "application/pdf", len(pdf_data), engine, blobs
        )

        assert get_file_content(engine, content_id, blobs) is not None
        for chunk in result.chunks:
            assert get_file_content(engine, chunk.content_id, blobs) is not None

    def test_chunk_blobs_are_not_linked_to_any_document(self, store_engine, blobs) -> None:
        """Chunk blobs stay unlinked (document_id NULL): each chunk is deleted
        as soon as its batch is submitted, so a link on one would dangle. Only
        the original uploaded blob is the document's retained source of record."""
        engine = store_engine
        pdf_data = _create_test_pdf(MAX_PAGES + 1)
        content_id = "split-link-test"
        save_file_content(
            engine,
            content_id=content_id,
            data=pdf_data,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_data),
            document_id="doc-split",
            blobs=blobs,
        )

        result = execute_split_file_into_chunks(
            content_id, "application/pdf", len(pdf_data), engine, blobs
        )

        assert len(result.chunks) > 1

        source = get_source_blob_for_document(engine, "doc-split")
        assert source is not None
        assert source.content_id == content_id

        for chunk in result.chunks:
            assert get_source_blob_for_document(engine, chunk.content_id) is None

    def test_original_blob_kept_for_single_chunk(self, store_engine, blobs) -> None:
        """The single-chunk case preserves the original blob."""
        engine = store_engine
        pdf_data = _create_test_pdf(5)
        content_id = "keep-test"
        save_file_content(
            engine,
            content_id=content_id,
            data=pdf_data,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_data),
            blobs=blobs,
        )

        execute_split_file_into_chunks(content_id, "application/pdf", len(pdf_data), engine, blobs)

        assert get_file_content(engine, content_id, blobs) is not None

    def test_chunk_pdfs_are_valid(self, store_engine, blobs) -> None:
        """Each chunk blob is a valid PDF with the expected page count."""
        import fitz

        engine = store_engine
        pdf_data = _create_test_pdf(60)
        content_id = "valid-chunks"
        save_file_content(
            engine,
            content_id=content_id,
            data=pdf_data,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_data),
            blobs=blobs,
        )

        result = execute_split_file_into_chunks(
            content_id, "application/pdf", len(pdf_data), engine, blobs
        )

        for chunk, expected in zip(result.chunks, [25, 25, 10], strict=True):
            blob = get_file_content(engine, chunk.content_id, blobs)
            assert blob is not None
            doc = fitz.open(stream=blob["data"], filetype="pdf")
            assert len(doc) == expected
            doc.close()

    def test_missing_content_raises(self, store_engine, blobs) -> None:
        """Raises RuntimeError if the content_id is not found in the store."""
        engine = store_engine
        with pytest.raises(RuntimeError, match="File content not found"):
            execute_split_file_into_chunks("nonexistent", "application/pdf", 1000, engine, blobs)


# ---------------------------------------------------------------------------
# execute_store_ocr_result
# ---------------------------------------------------------------------------


class TestStoreOcrResult:
    def test_body_no_images(self, store_engine, blobs) -> None:
        engine = store_engine
        body = json.dumps(
            {"model": "m", "pages": [{"markdown": "hello"}], "usage_info": {"pages_processed": 1}}
        )
        result = execute_store_ocr_result(
            request_id="r1",
            document_id="doc-1",
            file_path="/a.pdf",
            batch_id="b1",
            workflow_id="wf",
            raw_response_json=body,
            extracted_images=[],
            engine=engine,
            blobs=blobs,
        )
        assert result.text_length > 0
        assert get_ocr_result(engine, "doc-1")["text"] == "hello"
        assert get_ocr_job_status(engine, "r1")["status"] == "stored"

    def test_with_extracted_images(self, store_engine, blobs) -> None:
        engine = store_engine
        body = json.dumps(
            {"model": "m", "pages": [{"markdown": "![x](img-0.jpeg)"}], "usage_info": {}}
        )
        images = [
            ExtractedImage(
                original_image_id="img-0.jpeg",
                page_index=0,
                image_base64="ZmFrZQ==",
                mime_type="image/jpeg",
            )
        ]
        result = execute_store_ocr_result(
            request_id="r2",
            document_id="doc-2",
            file_path="",
            batch_id="b2",
            workflow_id="wf",
            raw_response_json=body,
            extracted_images=images,
            engine=engine,
            blobs=blobs,
        )
        assert result.page_count == 1
        stored = get_ocr_result(engine, "doc-2")
        assert "ocr-image://" in stored["text"]
        imgs = get_ocr_images(engine, "doc-2")
        assert len(imgs) == 1
        assert imgs[0]["document_id"] == "doc-2"

    def test_idempotent_on_retry(self, store_engine, blobs) -> None:
        engine = store_engine
        body = json.dumps({"model": "m", "pages": [{"markdown": "hi"}], "usage_info": {}})
        kw = dict(
            request_id="r3",
            document_id="doc-3",
            file_path="",
            batch_id="b3",
            workflow_id="wf",
            raw_response_json=body,
            extracted_images=[],
            engine=engine,
            blobs=blobs,
        )
        execute_store_ocr_result(**kw)
        execute_store_ocr_result(**kw)  # retry — must not raise or duplicate
        assert get_ocr_result(engine, "doc-3") is not None

    def test_image_with_data_uri_prefix_is_decoded(self, store_engine, blobs) -> None:
        """image_base64 delivered as a data: URI has its header stripped before decode."""
        engine = store_engine
        body = json.dumps(
            {"model": "m", "pages": [{"markdown": "![x](img-0.jpeg)"}], "usage_info": {}}
        )
        images = [
            ExtractedImage(
                original_image_id="img-0.jpeg",
                page_index=0,
                image_base64="data:image/png;base64,ZmFrZQ==",
                mime_type="image/png",
            )
        ]
        execute_store_ocr_result(
            request_id="r5",
            document_id="doc-5",
            file_path="",
            batch_id="b5",
            workflow_id="wf",
            raw_response_json=body,
            extracted_images=images,
            engine=engine,
            blobs=blobs,
        )
        imgs = get_ocr_images(engine, "doc-5")
        assert len(imgs) == 1
        assert imgs[0]["mime_type"] == "image/png"

    def test_file_hash_computed_when_file_exists(self, store_engine, blobs, tmp_path) -> None:
        engine = store_engine
        path = tmp_path / "source.pdf"
        data = b"%PDF-1.4 content"
        path.write_bytes(data)
        body = json.dumps({"model": "m", "pages": [{"markdown": "hi"}], "usage_info": {}})

        execute_store_ocr_result(
            request_id="r6",
            document_id="doc-6",
            file_path=str(path),
            batch_id="b6",
            workflow_id="wf",
            raw_response_json=body,
            extracted_images=[],
            engine=engine,
            blobs=blobs,
        )
        stored = get_ocr_result(engine, "doc-6")
        assert stored["file_hash"] == hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# submit_ocr_batch / fetch_and_store_ocr_result activities
# ---------------------------------------------------------------------------


class TestOcrBatchActivities:
    """The new Mistral-facing activities, built with an injected FakeMistralOcr."""

    async def test_submit_ocr_batch_reads_blob_and_submits(self, store_engine, blobs) -> None:
        requests = [{"custom_id": "rid-1", "body": {"document": {}}}]
        s3_key = blobs.build_key("ocr-request-rid-1")
        blobs.put(s3_key, json.dumps(requests).encode("utf-8"), "application/json")
        fake = FakeMistralOcr(submit_batch_id="batch-xyz")
        activities = OcrStoreActivities(store_engine, blobs, fake)

        batch_id = await activities.submit_ocr_batch(
            OcrSubmitBatchInput(s3_key=s3_key, model="mistral-ocr-latest")
        )

        assert batch_id == "batch-xyz"
        # The activity forwarded the parsed request list + endpoint to Mistral.
        call = next(c for c in fake.calls if c.method == "submit_batch")
        assert call.args[0] == requests
        assert call.args[1] == "mistral-ocr-latest"
        assert call.kwargs["endpoint"] == "/v1/ocr"

    async def test_fetch_and_store_selects_by_request_id_and_stores(
        self, store_engine, blobs
    ) -> None:
        body = json.dumps({"model": "m", "pages": [{"markdown": "hi"}], "usage_info": {}})
        entries = [
            BatchResultEntry(custom_id="other", succeeded=True, raw_response_json="{}"),
            BatchResultEntry(custom_id="rid-1", succeeded=True, raw_response_json=body),
        ]
        fake = FakeMistralOcr(entries=entries)
        activities = OcrStoreActivities(store_engine, blobs, fake)

        result = await activities.fetch_and_store_ocr_result(
            OcrFetchStoreInput(
                batch_id="b1",
                request_id="rid-1",
                document_id="doc-fetch",
                file_path="",
                workflow_id="wf",
            )
        )

        assert result.document_id == "doc-fetch"
        assert get_ocr_result(store_engine, "doc-fetch")["text"] == "hi"
        assert get_ocr_job_status(store_engine, "rid-1")["status"] == "stored"

    async def test_fetch_and_store_absent_entry_raises(self, store_engine, blobs) -> None:
        from temporalio.exceptions import ApplicationError

        fake = FakeMistralOcr(entries=[])
        activities = OcrStoreActivities(store_engine, blobs, fake)
        with pytest.raises(ApplicationError, match="No OCR result entry"):
            await activities.fetch_and_store_ocr_result(
                OcrFetchStoreInput(
                    batch_id="b1",
                    request_id="missing",
                    document_id="doc-x",
                    file_path="",
                    workflow_id="wf",
                )
            )

    async def test_fetch_and_store_failed_entry_raises(self, store_engine, blobs) -> None:
        from temporalio.exceptions import ApplicationError

        entries = [BatchResultEntry(custom_id="rid-1", succeeded=False, error="provider boom")]
        fake = FakeMistralOcr(entries=entries)
        activities = OcrStoreActivities(store_engine, blobs, fake)
        with pytest.raises(ApplicationError, match="provider boom"):
            await activities.fetch_and_store_ocr_result(
                OcrFetchStoreInput(
                    batch_id="b1",
                    request_id="rid-1",
                    document_id="doc-x",
                    file_path="",
                    workflow_id="wf",
                )
            )


# ---------------------------------------------------------------------------
# execute_build_request_blob
# ---------------------------------------------------------------------------


class TestBuildRequestBlob:
    def test_mints_id_and_stashes_blob(self, store_engine, blobs) -> None:
        engine = store_engine
        save_file_content(
            engine,
            content_id="c1",
            data=b"%PDF-1.4",
            mime_type="application/pdf",
            file_size_bytes=8,
            blobs=blobs,
        )
        ref = execute_build_request_blob(
            content_id="c1",
            mime_type="application/pdf",
            model_name="mistral:mistral-ocr-latest",
            engine=engine,
            blobs=blobs,
        )
        assert ref.request_id
        assert ref.model == "mistral-ocr-latest"
        requests = json.loads(blobs.get(ref.s3_key).decode("utf-8"))
        assert requests[0]["custom_id"] == ref.request_id
        assert requests[0]["body"]["include_image_base64"] is True

    def test_missing_content_raises(self, store_engine, blobs) -> None:
        engine = store_engine
        with pytest.raises(RuntimeError, match="File content not found"):
            execute_build_request_blob(
                content_id="nonexistent",
                mime_type="application/pdf",
                model_name="mistral:mistral-ocr-latest",
                engine=engine,
                blobs=blobs,
            )


# ---------------------------------------------------------------------------
# execute_reassemble_ocr_chunks
# ---------------------------------------------------------------------------


class TestExecuteReassembleOcrChunks:
    def test_combines_chunk_results_and_cleans_up(self, store_engine) -> None:
        engine = store_engine
        for doc_id, text, tokens_in, tokens_out in (
            ("chunk-1", "page one", 5, 10),
            ("chunk-2", "page two", 7, 14),
        ):
            save_ocr_result(
                engine,
                document_id=doc_id,
                file_path="",
                text=text,
                model_name="mistral-ocr",
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                batch_id="b-chunk",
                workflow_id="wf-chunk",
            )

        result = execute_reassemble_ocr_chunks(
            document_id="combined-doc",
            chunk_document_ids=["chunk-1", "chunk-2"],
            file_path="",
            total_pages=2,
            engine=engine,
        )

        assert result.document_id == "combined-doc"
        assert result.page_count == 2
        combined = get_ocr_result(engine, "combined-doc")
        assert combined["text"] == "page one\n\npage two"
        assert combined["input_tokens"] == 12
        assert combined["output_tokens"] == 24
        assert combined["model_name"] == "mistral-ocr"
        # Chunk rows are removed after reassembly.
        assert get_ocr_result(engine, "chunk-1") is None
        assert get_ocr_result(engine, "chunk-2") is None

    def test_missing_chunk_raises(self, store_engine) -> None:
        engine = store_engine
        with pytest.raises(RuntimeError, match="OCR result not found"):
            execute_reassemble_ocr_chunks(
                document_id="combined-doc",
                chunk_document_ids=["no-such-chunk"],
                file_path="",
                total_pages=1,
                engine=engine,
            )


# ---------------------------------------------------------------------------
# _get_export_dir
# ---------------------------------------------------------------------------


class TestGetExportDir:
    def test_explicit_output_dir_wins(self) -> None:
        assert _get_export_dir("doc-1", "/explicit/dir") == Path("/explicit/dir")

    def test_falls_back_to_xdg_data_home(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XDG_DATA_HOME", "/xdg/data")
        assert _get_export_dir("doc-1", "") == Path("/xdg/data") / "ocr" / "export" / "doc-1"

    def test_falls_back_to_home_when_no_xdg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        expected = Path.home() / ".local" / "share" / "ocr" / "export" / "doc-1"
        assert _get_export_dir("doc-1", "") == expected


# ---------------------------------------------------------------------------
# execute_export_ocr_document
# ---------------------------------------------------------------------------


class TestExecuteExportOcrDocument:
    def test_not_found_document(self, store_engine, blobs, tmp_path) -> None:
        engine = store_engine
        result = execute_export_ocr_document(
            document_id="no-such-doc", output_dir=str(tmp_path), engine=engine, blobs=blobs
        )
        assert result.status == "not_found"
        assert result.image_count == 0
        assert result.export_dir == ""

    def test_exports_text_and_images(self, store_engine, blobs, tmp_path) -> None:
        from ocr.store import ocr_image_id, save_ocr_image

        engine = store_engine
        image_id = ocr_image_id("req-export", "img-0.jpeg", 0)
        save_ocr_image(
            engine,
            image_id=image_id,
            document_id="doc-export",
            page_index=0,
            original_image_id="img-0.jpeg",
            data=b"\xff\xd8\xffimgdata",
            mime_type="image/jpeg",
            file_size_bytes=10,
            blobs=blobs,
        )
        save_ocr_result(
            engine,
            document_id="doc-export",
            file_path="/orig/report.pdf",
            text=f"see ![x](ocr-image://{image_id})",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        result = execute_export_ocr_document(
            document_id="doc-export", output_dir=str(tmp_path), engine=engine, blobs=blobs
        )

        assert result.status == "exported"
        assert result.image_count == 1
        md_path = Path(result.markdown_path)
        assert md_path.exists()
        content = md_path.read_text()
        assert f"]({image_id}.jpeg)" in content
        assert (tmp_path / f"{image_id}.jpeg").exists()

    def test_exports_source_file_and_reports_it(self, store_engine, blobs, tmp_path) -> None:
        """A retained source blob is written back out as ``source<ext>`` and the
        result reports its content id, S3 key, and the file it was written to
        (owner directive 2026-09-13)."""
        engine = store_engine
        pdf_bytes = b"%PDF-1.4 source bytes"
        save_file_content(
            engine,
            content_id="src-export",
            data=pdf_bytes,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_bytes),
            document_id="doc-with-source",
            blobs=blobs,
        )
        save_ocr_result(
            engine,
            document_id="doc-with-source",
            file_path="/orig/report.pdf",
            text="hello",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        result = execute_export_ocr_document(
            document_id="doc-with-source", output_dir=str(tmp_path), engine=engine, blobs=blobs
        )

        assert result.status == "exported"
        assert result.source_content_id == "src-export"
        assert result.source_s3_key
        assert result.source_path is not None
        source_path = Path(result.source_path)
        assert source_path.name == "source.pdf"
        assert source_path.exists()
        assert source_path.read_bytes() == pdf_bytes

    def test_export_source_fields_not_swapped_when_key_and_id_differ(
        self, store_engine, ocr_s3, tmp_path
    ) -> None:
        """Pins ``source_content_id`` and ``source_s3_key`` to their correct
        values when the two genuinely differ.

        The (autouse) ``ocr_s3`` fixture points at the mocked bucket without a
        key prefix; the (non-autouse) ``blobs`` fixture used elsewhere builds a
        bare ``S3Blobs(bucket)`` (prefix defaults to ``""``), which makes every
        blob's S3 key byte-identical to its content id — with id == key, no
        assertion can tell a swapped implementation from a correct one.
        Building an ``S3Blobs`` with an explicit non-empty prefix here makes
        the two values genuinely differ, so a transposed implementation fails
        this test (see
        ``TestListOcrJobsSourceFields.test_source_fields_are_not_swapped_when_key_and_id_differ``).
        """
        from sax_platform.contracts.s3_blobs import S3Blobs

        blobs = S3Blobs(ocr_s3, "srcpfx/")

        engine = store_engine
        pdf_bytes = b"%PDF-1.4 distinct export bytes"
        save_file_content(
            engine,
            content_id="src-export-distinct",
            data=pdf_bytes,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_bytes),
            document_id="doc-export-distinct",
            blobs=blobs,
        )
        save_ocr_result(
            engine,
            document_id="doc-export-distinct",
            file_path="/orig/report.pdf",
            text="hello",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        expected = get_source_blob_for_document(engine, "doc-export-distinct")
        assert expected is not None
        # Guard: if this ever degrades to id == key, the test below would pass
        # regardless of which field held which value — recreating the hole.
        assert expected.s3_key != expected.content_id

        result = execute_export_ocr_document(
            document_id="doc-export-distinct",
            output_dir=str(tmp_path),
            engine=engine,
            blobs=blobs,
        )

        assert result.status == "exported"
        assert result.source_content_id == expected.content_id
        assert result.source_s3_key == expected.s3_key

    def test_export_without_source_blob_leaves_source_fields_none(
        self, store_engine, blobs, tmp_path
    ) -> None:
        """A document with no retained source blob (never uploaded under the
        retention change) exports its markdown but writes no ``source.*`` file."""
        engine = store_engine
        save_ocr_result(
            engine,
            document_id="doc-no-source",
            file_path="/orig/report.pdf",
            text="hello",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        result = execute_export_ocr_document(
            document_id="doc-no-source", output_dir=str(tmp_path), engine=engine, blobs=blobs
        )

        assert result.status == "exported"
        assert result.source_content_id is None
        assert result.source_s3_key is None
        assert result.source_path is None
        assert not any(p.name.startswith("source.") for p in tmp_path.iterdir())

    def test_export_of_chunk_finds_parent_document_source_blob(
        self, store_engine, blobs, tmp_path
    ) -> None:
        """A chunk id (``<doc>__chunk_N``) has no source blob of its own — the
        export falls back to the parent document's retained upload."""
        engine = store_engine
        pdf_bytes = b"%PDF-1.4 parent source bytes"
        save_file_content(
            engine,
            content_id="src-parent",
            data=pdf_bytes,
            mime_type="application/pdf",
            file_size_bytes=len(pdf_bytes),
            document_id="doc-1",
            blobs=blobs,
        )
        save_ocr_result(
            engine,
            document_id="doc-1__chunk_0",
            file_path="/orig/report.pdf",
            text="chunk text",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        result = execute_export_ocr_document(
            document_id="doc-1__chunk_0", output_dir=str(tmp_path), engine=engine, blobs=blobs
        )

        assert result.status == "exported"
        assert result.source_content_id == "src-parent"
        assert result.source_path is not None
        assert Path(result.source_path).exists()


# ---------------------------------------------------------------------------
# source_lookup_ids
# ---------------------------------------------------------------------------


class TestSourceLookupIds:
    def test_parent_document_returns_itself_only(self) -> None:
        assert source_lookup_ids("doc-1") == ("doc-1",)

    def test_chunk_id_falls_back_to_parent(self) -> None:
        assert source_lookup_ids("doc-1__chunk_3") == ("doc-1__chunk_3", "doc-1")


# ---------------------------------------------------------------------------
# source_candidate_ids
# ---------------------------------------------------------------------------


class TestSourceCandidateIds:
    """The id-set builder for the listing's batched source-blob read (R9): every
    requested id plus each chunk's parent, deduplicated, in first-seen order."""

    def test_plain_id_yields_itself(self) -> None:
        assert source_candidate_ids(["doc-1"]) == ("doc-1",)

    def test_chunk_id_yields_chunk_then_parent(self) -> None:
        assert source_candidate_ids(["doc-1__chunk_2"]) == ("doc-1__chunk_2", "doc-1")

    def test_id_repeated_across_inputs_appears_once(self) -> None:
        assert source_candidate_ids(["doc-1", "doc-1"]) == ("doc-1",)

    def test_two_chunks_of_one_parent_yield_parent_once(self) -> None:
        result = source_candidate_ids(["doc-1__chunk_0", "doc-1__chunk_1"])
        assert result.count("doc-1") == 1
        assert set(result) == {"doc-1__chunk_0", "doc-1__chunk_1", "doc-1"}

    def test_empty_string_id_is_dropped(self) -> None:
        assert source_candidate_ids(["", "doc-1"]) == ("doc-1",)

    def test_empty_input_yields_empty_tuple(self) -> None:
        assert source_candidate_ids([]) == ()


# ---------------------------------------------------------------------------
# resolve_source_blob
# ---------------------------------------------------------------------------


class TestResolveSourceBlob:
    """The pure resolver behind each listed job's source fields (R8): looks up
    the job's own id first, then falls back to a chunk id's parent."""

    def test_own_id_present_returns_its_ref(self) -> None:
        ref = SourceBlobRef(
            content_id="c1", s3_key="k1", mime_type="application/pdf", file_size_bytes=10
        )
        assert resolve_source_blob("doc-1", {"doc-1": ref}) == ref

    def test_chunk_id_falls_back_to_parent_ref(self) -> None:
        parent_ref = SourceBlobRef(
            content_id="cp", s3_key="kp", mime_type="application/pdf", file_size_bytes=20
        )
        assert resolve_source_blob("doc-1__chunk_2", {"doc-1": parent_ref}) == parent_ref

    def test_chunk_own_id_present_wins_over_parent(self) -> None:
        own_ref = SourceBlobRef(
            content_id="c-own", s3_key="k-own", mime_type="image/png", file_size_bytes=5
        )
        parent_ref = SourceBlobRef(
            content_id="cp", s3_key="kp", mime_type="application/pdf", file_size_bytes=20
        )
        mapping = {"doc-1__chunk_0": own_ref, "doc-1": parent_ref}
        assert resolve_source_blob("doc-1__chunk_0", mapping) == own_ref

    def test_no_match_returns_none(self) -> None:
        other_ref = SourceBlobRef(
            content_id="x", s3_key="y", mime_type="application/pdf", file_size_bytes=1
        )
        assert resolve_source_blob("doc-1__chunk_0", {"other": other_ref}) is None

    def test_empty_mapping_returns_none(self) -> None:
        assert resolve_source_blob("doc-1", {}) is None


# ---------------------------------------------------------------------------
# build_mark_result
# ---------------------------------------------------------------------------


class TestBuildMarkResult:
    """The pure builder behind ``mark_ocr_for_removal``/``clear_ocr_removal_mark``:
    ``found`` and the source-blob fields are independent axes (R6)."""

    def test_no_source_blob_yields_none_fields(self) -> None:
        result = build_mark_result("doc-1", found=True, source=None)
        assert result == OcrMarkResult(
            document_id="doc-1", found=True, source_content_id=None, source_s3_key=None
        )

    def test_source_blob_populates_fields_independent_of_found(self) -> None:
        ref = SourceBlobRef(
            content_id="c1", s3_key="k1", mime_type="application/pdf", file_size_bytes=10
        )
        result = build_mark_result("doc-1", found=False, source=ref)
        assert result == OcrMarkResult(
            document_id="doc-1", found=False, source_content_id="c1", source_s3_key="k1"
        )


# ---------------------------------------------------------------------------
# execute_check_ocr_duplicate
# ---------------------------------------------------------------------------


class TestExecuteCheckOcrDuplicate:
    def test_no_prior_result_is_not_duplicate(self, store_engine, tmp_path) -> None:
        engine = store_engine
        path = tmp_path / "fresh.pdf"
        path.write_bytes(b"unique content")
        result = execute_check_ocr_duplicate(str(path), engine)
        assert result.is_duplicate is False
        assert result.existing_document_id == ""

    def test_matching_hash_is_duplicate(self, store_engine, tmp_path) -> None:
        from ocr.store import save_ocr_result as _save

        engine = store_engine
        data = b"same bytes both times"
        file_hash = hashlib.sha256(data).hexdigest()
        _save(
            engine,
            document_id="doc-existing",
            file_path="/other/path.pdf",
            text="t",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
            file_hash=file_hash,
        )
        path = tmp_path / "dup.pdf"
        path.write_bytes(data)

        result = execute_check_ocr_duplicate(str(path), engine)
        assert result.is_duplicate is True
        assert result.existing_document_id == "doc-existing"


# ---------------------------------------------------------------------------
# execute_list_ocr_jobs (status join)
# ---------------------------------------------------------------------------


class TestListOcrJobs:
    def test_status_join(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import batch_jobs
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        # Platform owns batch_jobs — create it for the join (OCR migration doesn't).
        bj_metadata.create_all(engine)

        # A stored job, a still-processing job, and a provider-failed job.
        upsert_ocr_job_status(
            engine, request_id="r-ok", document_id="d-ok", file_path="/ok.pdf", status="stored"
        )
        upsert_ocr_job_status(
            engine, request_id="r-go", document_id="d-go", file_path="/go.pdf", status="submitted"
        )
        upsert_ocr_job_status(
            engine,
            request_id="r-bad",
            document_id="d-bad",
            file_path="/bad.pdf",
            status="submitted",
        )
        with engine.begin() as conn:
            conn.execute(
                sa.insert(batch_jobs).values(
                    id="r-bad", batch_id="b", workflow_id="wf", status="failed", provider="mistral"
                )
            )

        result = execute_list_ocr_jobs(engine)
        by_doc = {j.document_id: j.status for j in result.jobs}
        assert by_doc["d-ok"] == OcrJobDerivedStatus.SUCCEEDED.value
        assert by_doc["d-go"] == OcrJobDerivedStatus.PROCESSING.value
        assert by_doc["d-bad"] == OcrJobDerivedStatus.ERRORED.value

    def test_succeeded_filter_matches_stored_row(self, store_engine) -> None:
        """The filter is the DERIVED vocabulary (``succeeded``), not the raw column.

        A raw ``status="stored"`` row derives to ``succeeded``; filtering by the
        raw value "stored" would (pre-fix) match zero rows since ``_derive_status``
        never runs against the SQL predicate.
        """
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        upsert_ocr_job_status(
            engine, request_id="r-a", document_id="d-a", file_path="/a.pdf", status="stored"
        )
        upsert_ocr_job_status(
            engine, request_id="r-b", document_id="d-b", file_path="/b.pdf", status="submitted"
        )

        result = execute_list_ocr_jobs(engine, status_filter="succeeded")

        assert result.total == 1
        assert result.jobs[0].document_id == "d-a"
        assert result.jobs[0].status == OcrJobDerivedStatus.SUCCEEDED

    def test_errored_filter_matches_failed_row(self, store_engine) -> None:
        """An ``errored`` filter matches an OCR-terminal ``failed`` row.

        ``failed`` is OCR-terminal and derives straight to ``errored`` regardless
        of the (absent) provider ledger row — see ``_derive_status``.
        """
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        upsert_ocr_job_status(
            engine, request_id="r-ok", document_id="d-ok", file_path="/ok.pdf", status="stored"
        )
        upsert_ocr_job_status(
            engine, request_id="r-bad", document_id="d-bad", file_path="/bad.pdf", status="failed"
        )

        result = execute_list_ocr_jobs(engine, status_filter="errored")

        assert result.total == 1
        assert result.jobs[0].document_id == "d-bad"
        assert result.jobs[0].status == OcrJobDerivedStatus.ERRORED

    def test_unknown_status_filter_is_rejected(self, store_engine) -> None:
        """An out-of-vocabulary filter is rejected with a clear message, not silently 0 rows."""
        with pytest.raises(ValueError, match="Unknown --status filter 'bogus'"):
            execute_list_ocr_jobs(store_engine, status_filter="bogus")

    def test_limit_applied_after_filter(self, store_engine) -> None:
        """``limit`` bounds the FILTERED result set, not the pre-filter row scan.

        Seeds rows so the two most-recent (by ``created_at``, the listing's sort
        key) are ``succeeded`` and the three oldest are ``errored``. A SQL-side
        ``LIMIT`` applied before filtering would take the two most-recent rows
        (both ``succeeded``) and filter ``errored`` down to zero. Filtering first
        and limiting the filtered set returns the requested count of actual
        ``errored`` rows instead.
        """
        from datetime import UTC, datetime, timedelta

        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        from ocr.store import OcrJobStatus

        engine = store_engine
        bj_metadata.create_all(engine)
        base = datetime(2026, 1, 1, tzinfo=UTC)
        # Oldest -> newest: three errored, then two succeeded (most recent).
        rows = [
            ("d-err-1", "failed", base),
            ("d-err-2", "failed", base + timedelta(minutes=1)),
            ("d-err-3", "failed", base + timedelta(minutes=2)),
            ("d-ok-1", "stored", base + timedelta(minutes=3)),
            ("d-ok-2", "stored", base + timedelta(minutes=4)),
        ]
        with engine.begin() as conn:
            for i, (doc_id, status, created_at) in enumerate(rows):
                conn.execute(
                    sa.insert(OcrJobStatus.__table__).values(
                        request_id=f"r-{i}",
                        document_id=doc_id,
                        file_path=f"/{doc_id}.pdf",
                        status=status,
                        created_at=created_at,
                        updated_at=created_at,
                    )
                )

        result = execute_list_ocr_jobs(engine, limit=2, status_filter="errored")

        assert result.total == 2
        assert {job.document_id for job in result.jobs} == {"d-err-2", "d-err-3"}
        assert all(job.status == OcrJobDerivedStatus.ERRORED for job in result.jobs)

    def test_legacy_unknown_status_reads_as_unknown(self, store_engine) -> None:
        """A row with an out-of-vocabulary status (legacy) reads as UNKNOWN, never crashes.

        The status must be inserted directly — ``upsert_ocr_job_status`` rejects
        unknown strings — to prove the read side stays tolerant of old rows.
        """
        from datetime import UTC, datetime

        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        from ocr.store import OcrJobStatus

        engine = store_engine
        bj_metadata.create_all(engine)
        now = datetime.now(UTC)
        with engine.begin() as conn:
            conn.execute(
                sa.insert(OcrJobStatus.__table__).values(
                    request_id="r-legacy",
                    document_id="d-legacy",
                    file_path="/legacy.pdf",
                    status="ancient-status",
                    created_at=now,
                    updated_at=now,
                )
            )

        result = execute_list_ocr_jobs(engine)

        by_doc = {j.document_id: j.status for j in result.jobs}
        assert by_doc["d-legacy"] == OcrJobDerivedStatus.UNKNOWN


# ---------------------------------------------------------------------------
# execute_list_ocr_jobs (source fields — owner directive 2026-09-13)
# ---------------------------------------------------------------------------


class TestListOcrJobsSourceFields:
    """Each listed job carries its retained source blob's id and key, if any
    (R1-R3, R5-R6)."""

    def test_job_with_retained_blob_carries_its_id_and_key(self, store_engine, blobs) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        save_file_content(
            engine,
            content_id="src-a",
            data=b"%PDF-1.4 original",
            mime_type="application/pdf",
            file_size_bytes=18,
            document_id="d-with-source",
            blobs=blobs,
        )
        upsert_ocr_job_status(
            engine,
            request_id="r-with-source",
            document_id="d-with-source",
            file_path="/a.pdf",
            status="stored",
        )

        result = execute_list_ocr_jobs(engine)

        entry = next(j for j in result.jobs if j.document_id == "d-with-source")
        expected = get_source_blob_for_document(engine, "d-with-source")
        assert expected is not None
        assert entry.source_content_id == "src-a"
        assert entry.source_s3_key == expected.s3_key

    def test_job_without_retained_blob_carries_none_for_both(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        upsert_ocr_job_status(
            engine,
            request_id="r-no-source",
            document_id="d-no-source",
            file_path="/b.pdf",
            status="stored",
        )

        result = execute_list_ocr_jobs(engine)

        entry = next(j for j in result.jobs if j.document_id == "d-no-source")
        assert entry.source_content_id is None
        assert entry.source_s3_key is None

    def test_chunk_job_carries_parent_documents_blob(self, store_engine, blobs) -> None:
        """A listed chunk job (``<doc>__chunk_N``) has no blob of its own — the
        only retained source is the parent's whole uploaded file."""
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        save_file_content(
            engine,
            content_id="src-parent",
            data=b"%PDF-1.4 parent",
            mime_type="application/pdf",
            file_size_bytes=15,
            document_id="d-parent",
            blobs=blobs,
        )
        upsert_ocr_job_status(
            engine,
            request_id="r-chunk",
            document_id="d-parent__chunk_1",
            file_path="/parent.pdf",
            status="stored",
        )

        result = execute_list_ocr_jobs(engine)

        entry = next(j for j in result.jobs if j.document_id == "d-parent__chunk_1")
        expected = get_source_blob_for_document(engine, "d-parent")
        assert expected is not None
        assert entry.source_content_id == "src-parent"
        assert entry.source_s3_key == expected.s3_key

    def test_source_fields_survive_status_filter(self, store_engine, blobs) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        save_file_content(
            engine,
            content_id="src-filtered",
            data=b"%PDF-1.4 f",
            mime_type="application/pdf",
            file_size_bytes=10,
            document_id="d-filtered",
            blobs=blobs,
        )
        upsert_ocr_job_status(
            engine,
            request_id="r-filtered",
            document_id="d-filtered",
            file_path="/f.pdf",
            status="stored",
        )
        upsert_ocr_job_status(
            engine,
            request_id="r-other",
            document_id="d-other",
            file_path="/o.pdf",
            status="submitted",
        )

        result = execute_list_ocr_jobs(engine, status_filter="succeeded")

        assert result.total == 1
        assert result.jobs[0].source_content_id == "src-filtered"

    def test_source_fields_survive_limit(self, store_engine, blobs) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        for i, doc_id in enumerate(("d-limit-1", "d-limit-2")):
            save_file_content(
                engine,
                content_id=f"src-limit-{i}",
                data=b"%PDF-1.4",
                mime_type="application/pdf",
                file_size_bytes=8,
                document_id=doc_id,
                blobs=blobs,
            )
            upsert_ocr_job_status(
                engine,
                request_id=f"r-limit-{i}",
                document_id=doc_id,
                file_path=f"/{doc_id}.pdf",
                status="stored",
            )

        result = execute_list_ocr_jobs(engine, limit=1)

        assert len(result.jobs) == 1
        assert result.jobs[0].source_content_id is not None

    def test_empty_listing_returns_zero_jobs(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)

        result = execute_list_ocr_jobs(engine)

        assert result.jobs == []
        assert result.total == 0

    def test_all_rows_filtered_away_returns_zero_jobs(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        upsert_ocr_job_status(
            engine,
            request_id="r-solo",
            document_id="d-solo",
            file_path="/solo.pdf",
            status="stored",
        )

        result = execute_list_ocr_jobs(engine, status_filter="errored")

        assert result.jobs == []
        assert result.total == 0

    def test_source_fields_are_not_swapped_when_key_and_id_differ(
        self, store_engine, ocr_s3
    ) -> None:
        """Pins ``source_content_id`` and ``source_s3_key`` to their correct
        values when the two genuinely differ (R1-R3, R5-R6).

        The autouse ``ocr_s3`` fixture deletes ``FORGE_OCR_S3_PREFIX``, and the
        (non-autouse) ``blobs`` fixture builds a bare ``S3Blobs(bucket)``
        (prefix defaults to ``""``), which makes every blob's S3 key
        byte-identical to its content id — with id == key, no assertion can
        tell a swapped implementation from a correct one. Building an
        ``S3Blobs`` with an explicit non-empty ``prefix`` here makes the two
        values genuinely differ, so a transposed implementation fails this test.
        """
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata
        from sax_platform.contracts.s3_blobs import S3Blobs

        blobs = S3Blobs(ocr_s3, "srcpfx/")

        engine = store_engine
        bj_metadata.create_all(engine)
        save_file_content(
            engine,
            content_id="src-distinct",
            data=b"%PDF-1.4 distinct",
            mime_type="application/pdf",
            file_size_bytes=18,
            document_id="d-distinct",
            blobs=blobs,
        )
        upsert_ocr_job_status(
            engine,
            request_id="r-distinct",
            document_id="d-distinct",
            file_path="/distinct.pdf",
            status="stored",
        )

        expected = get_source_blob_for_document(engine, "d-distinct")
        assert expected is not None
        # Guard: if this ever degrades to id == key, the test below would pass
        # regardless of which field held which value — recreating the hole.
        assert expected.s3_key != expected.content_id

        result = execute_list_ocr_jobs(engine)

        entry = next(j for j in result.jobs if j.document_id == "d-distinct")
        assert entry.source_content_id == "src-distinct"
        assert entry.source_s3_key == expected.s3_key


# ---------------------------------------------------------------------------
# execute_list_ocr_jobs (marked-only listing — ``ocr list marked``)
# ---------------------------------------------------------------------------


def _seed_listed_document(
    engine,
    document_id: str,
    *,
    status: str = "stored",
    marked: bool = False,
    with_result: bool = True,
) -> None:
    """Seed one job-status row and (by default) its ``ocr_results`` row.

    ``marked`` sets the removal mark on the result row through the store's own
    ``mark_ocr_for_removal`` — the same act the CLI's ``mark`` command performs.
    """
    upsert_ocr_job_status(
        engine,
        request_id=f"r-{document_id}",
        document_id=document_id,
        file_path=f"/{document_id}.pdf",
        status=status,
    )
    if with_result:
        save_ocr_result(
            engine,
            document_id=document_id,
            file_path=f"/{document_id}.pdf",
            text="t",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )
    if marked:
        assert mark_ocr_for_removal(engine, document_id) is True


class TestOcrListJobsInputMarkedOnly:
    """``OcrListJobsInput.marked_only`` (R1)."""

    def test_defaults_to_false(self) -> None:
        assert OcrListJobsInput().marked_only is False

    def test_explicit_true_round_trips(self) -> None:
        wf_input = OcrListJobsInput(limit=5, status_filter="succeeded", marked_only=True)

        assert wf_input.marked_only is True
        assert OcrListJobsInput.model_validate(wf_input.model_dump()).marked_only is True


class TestIsMarkedForRemoval:
    """The pure predicate deciding whether a job row's document is marked (R3)."""

    @pytest.mark.parametrize(
        ("document_id", "marked_ids", "expected"),
        [
            # The id itself is marked.
            ("doc", frozenset({"doc"}), True),
            ("doc", frozenset({"other", "doc"}), True),
            # A chunk id whose parent is marked.
            ("doc__chunk_0", frozenset({"doc"}), True),
            ("doc__chunk_12", frozenset({"doc"}), True),
            # A chunk id that is itself in the set is "the id itself".
            ("doc__chunk_1", frozenset({"doc__chunk_1"}), True),
            # Nothing marked.
            ("doc", frozenset(), False),
            ("doc__chunk_0", frozenset(), False),
            # Another document is marked.
            ("doc", frozenset({"other"}), False),
            ("doc__chunk_0", frozenset({"other"}), False),
            # A mere prefix is not a parent.
            ("doc2", frozenset({"doc"}), False),
            ("doc2__chunk_0", frozenset({"doc"}), False),
            # The rule runs chunk -> parent only: a marked chunk does not mark
            # its parent, nor a sibling chunk.
            ("doc", frozenset({"doc__chunk_0"}), False),
            ("doc__chunk_1", frozenset({"doc__chunk_0"}), False),
            # An empty id is never marked, even when "" is in the set.
            ("", frozenset(), False),
            ("", frozenset({""}), False),
            ("", frozenset({"", "doc"}), False),
        ],
    )
    def test_decision_table(
        self, document_id: str, marked_ids: frozenset[str], expected: bool
    ) -> None:
        assert is_marked_for_removal(document_id, marked_ids) is expected


class TestListOcrJobsMarkedOnly:
    """``execute_list_ocr_jobs(..., marked_only=...)`` (R4)."""

    def test_default_lists_marked_and_unmarked(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        _seed_listed_document(engine, "d-marked", marked=True)
        _seed_listed_document(engine, "d-plain")

        result = execute_list_ocr_jobs(engine)

        assert {j.document_id for j in result.jobs} == {"d-marked", "d-plain"}
        assert result.total == 2

    def test_explicit_false_lists_marked_and_unmarked(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        _seed_listed_document(engine, "d-marked", marked=True)
        _seed_listed_document(engine, "d-plain")

        result = execute_list_ocr_jobs(engine, marked_only=False)

        assert {j.document_id for j in result.jobs} == {"d-marked", "d-plain"}
        assert result.total == 2

    def test_marked_only_returns_only_marked_rows(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        _seed_listed_document(engine, "d-marked-1", marked=True)
        _seed_listed_document(engine, "d-marked-2", marked=True)
        _seed_listed_document(engine, "d-plain")
        # A job with no result row at all (still processing) is not marked.
        _seed_listed_document(engine, "d-pending", status="submitted", with_result=False)

        result = execute_list_ocr_jobs(engine, marked_only=True)

        assert {j.document_id for j in result.jobs} == {"d-marked-1", "d-marked-2"}
        assert len(result.jobs) == 2
        assert result.total == 2

    def test_marked_only_includes_chunk_job_row_of_marked_parent(self, store_engine) -> None:
        """A chunked submission has job rows keyed ``<doc>__chunk_N`` but one
        result row keyed ``<doc>``; marking the parent selects its chunk rows."""
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        # The marked parent: a result row only, with two chunk job rows.
        save_ocr_result(
            engine,
            document_id="d-big",
            file_path="/d-big.pdf",
            text="t",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )
        assert mark_ocr_for_removal(engine, "d-big") is True
        _seed_listed_document(engine, "d-big__chunk_0", with_result=False)
        _seed_listed_document(engine, "d-big__chunk_1", with_result=False)
        # An unmarked chunked document and an unmarked whole document.
        _seed_listed_document(engine, "d-other__chunk_0", with_result=False)
        _seed_listed_document(engine, "d-plain")

        result = execute_list_ocr_jobs(engine, marked_only=True)

        assert {j.document_id for j in result.jobs} == {"d-big__chunk_0", "d-big__chunk_1"}
        assert result.total == 2

    def test_marked_result_without_job_row_is_not_listed(self, store_engine) -> None:
        """The listing's rows come from ``ocr_job_status``; a marked result with
        no job row contributes nothing."""
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        save_ocr_result(
            engine,
            document_id="d-orphan",
            file_path="/d-orphan.pdf",
            text="t",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )
        assert mark_ocr_for_removal(engine, "d-orphan") is True
        _seed_listed_document(engine, "d-plain")

        result = execute_list_ocr_jobs(engine, marked_only=True)

        assert result.jobs == []
        assert result.total == 0

    def test_marked_only_composes_with_status_filter(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        _seed_listed_document(engine, "d-marked-ok", status="stored", marked=True)
        _seed_listed_document(engine, "d-marked-bad", status="failed", marked=True)
        _seed_listed_document(engine, "d-plain-ok", status="stored")
        _seed_listed_document(engine, "d-plain-bad", status="failed")

        succeeded = execute_list_ocr_jobs(engine, status_filter="succeeded", marked_only=True)
        errored = execute_list_ocr_jobs(engine, status_filter="errored", marked_only=True)

        assert [j.document_id for j in succeeded.jobs] == ["d-marked-ok"]
        assert succeeded.jobs[0].status == OcrJobDerivedStatus.SUCCEEDED
        assert succeeded.total == 1
        assert [j.document_id for j in errored.jobs] == ["d-marked-bad"]
        assert errored.jobs[0].status == OcrJobDerivedStatus.ERRORED
        assert errored.total == 1

    def test_status_filter_with_no_marked_match_returns_zero_jobs(self, store_engine) -> None:
        """Both filters apply: a marked row of the wrong status is excluded, and
        so is an unmarked row of the right one."""
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        _seed_listed_document(engine, "d-marked-ok", status="stored", marked=True)
        _seed_listed_document(engine, "d-plain-bad", status="failed")

        result = execute_list_ocr_jobs(engine, status_filter="errored", marked_only=True)

        assert result.jobs == []
        assert result.total == 0

    def test_limit_applied_after_marked_filter(self, store_engine) -> None:
        """``limit`` bounds the MARKED rows, not the pre-filter row scan.

        The three oldest rows are marked and the two newest are not. A limit
        taken before the marked filter would keep the two newest rows (both
        unmarked) and return nothing.
        """
        from datetime import UTC, datetime, timedelta

        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        from ocr.store import OcrJobStatus

        engine = store_engine
        bj_metadata.create_all(engine)
        base = datetime(2026, 1, 1, tzinfo=UTC)
        # Oldest -> newest: three marked, then two unmarked (most recent).
        rows = [
            ("d-mark-1", True, base),
            ("d-mark-2", True, base + timedelta(minutes=1)),
            ("d-mark-3", True, base + timedelta(minutes=2)),
            ("d-new-1", False, base + timedelta(minutes=3)),
            ("d-new-2", False, base + timedelta(minutes=4)),
        ]
        with engine.begin() as conn:
            for i, (doc_id, _marked, created_at) in enumerate(rows):
                conn.execute(
                    sa.insert(OcrJobStatus.__table__).values(
                        request_id=f"r-{i}",
                        document_id=doc_id,
                        file_path=f"/{doc_id}.pdf",
                        status="stored",
                        created_at=created_at,
                        updated_at=created_at,
                    )
                )
        for doc_id, marked, _created_at in rows:
            save_ocr_result(
                engine,
                document_id=doc_id,
                file_path=f"/{doc_id}.pdf",
                text="t",
                model_name="m",
                input_tokens=0,
                output_tokens=0,
                batch_id="b",
                workflow_id="wf",
            )
            if marked:
                assert mark_ocr_for_removal(engine, doc_id) is True

        result = execute_list_ocr_jobs(engine, limit=2, marked_only=True)

        assert len(result.jobs) == 2
        assert result.total == 2
        listed = {job.document_id for job in result.jobs}
        assert len(listed) == 2
        assert listed <= {"d-mark-1", "d-mark-2", "d-mark-3"}

    def test_limit_at_or_above_marked_count_returns_all_marked(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        _seed_listed_document(engine, "d-marked-1", marked=True)
        _seed_listed_document(engine, "d-marked-2", marked=True)
        _seed_listed_document(engine, "d-plain")

        result = execute_list_ocr_jobs(engine, limit=2, marked_only=True)

        assert {j.document_id for j in result.jobs} == {"d-marked-1", "d-marked-2"}
        assert result.total == 2

    def test_no_marked_rows_returns_zero_jobs(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        _seed_listed_document(engine, "d-plain-1")
        _seed_listed_document(engine, "d-plain-2")

        result = execute_list_ocr_jobs(engine, marked_only=True)

        assert result.jobs == []
        assert result.total == 0

    def test_empty_store_returns_zero_jobs(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)

        result = execute_list_ocr_jobs(engine, marked_only=True)

        assert result.jobs == []
        assert result.total == 0

    def test_unmarked_row_no_longer_appears(self, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        engine = store_engine
        bj_metadata.create_all(engine)
        _seed_listed_document(engine, "d-toggle", marked=True)
        _seed_listed_document(engine, "d-stays", marked=True)
        before = execute_list_ocr_jobs(engine, marked_only=True)
        assert {j.document_id for j in before.jobs} == {"d-toggle", "d-stays"}

        assert clear_ocr_removal_mark(engine, "d-toggle") is True

        after = execute_list_ocr_jobs(engine, marked_only=True)
        assert [j.document_id for j in after.jobs] == ["d-stays"]
        assert after.total == 1
        # Un-marking removes it from the marked view only, not from the listing.
        everything = execute_list_ocr_jobs(engine)
        assert {j.document_id for j in everything.jobs} == {"d-toggle", "d-stays"}


class TestListOcrJobsActivityMarkedOnly:
    """The ``list_ocr_jobs`` activity honors ``OcrListJobsInput.marked_only`` (R5).

    Called as a plain bound method, per the convention in ``TestActivityWrappers``.
    """

    async def test_marked_only_true_returns_only_marked(
        self, store_activities, store_engine
    ) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        bj_metadata.create_all(store_engine)
        _seed_listed_document(store_engine, "wdoc-marked", marked=True)
        _seed_listed_document(store_engine, "wdoc-plain")

        result = store_activities.list_ocr_jobs(OcrListJobsInput(marked_only=True))

        assert [j.document_id for j in result.jobs] == ["wdoc-marked"]
        assert result.total == 1

    async def test_marked_only_default_returns_both(self, store_activities, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        bj_metadata.create_all(store_engine)
        _seed_listed_document(store_engine, "wdoc-marked", marked=True)
        _seed_listed_document(store_engine, "wdoc-plain")

        result = store_activities.list_ocr_jobs(OcrListJobsInput(limit=10, status_filter=""))

        assert {j.document_id for j in result.jobs} == {"wdoc-marked", "wdoc-plain"}
        assert result.total == 2

    async def test_marked_only_carries_limit_and_status_filter(
        self, store_activities, store_engine
    ) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        bj_metadata.create_all(store_engine)
        _seed_listed_document(store_engine, "wdoc-marked-ok", status="stored", marked=True)
        _seed_listed_document(store_engine, "wdoc-marked-bad", status="failed", marked=True)
        _seed_listed_document(store_engine, "wdoc-plain-ok", status="stored")

        result = store_activities.list_ocr_jobs(
            OcrListJobsInput(limit=10, status_filter="errored", marked_only=True)
        )

        assert [j.document_id for j in result.jobs] == ["wdoc-marked-bad"]
        assert result.total == 1


# ---------------------------------------------------------------------------
# Tracker activities (T4.4 stateless status tracker)
# ---------------------------------------------------------------------------


def _seed_batch_job(
    engine,
    *,
    request_id: str,
    batch_id: str,
    workflow_id: str,
    status: str = "submitted",
) -> None:
    """Insert a platform ``batch_jobs`` ledger row (the tracker LEFT-joins to it)."""
    from sax_platform.contracts.batch_jobs import batch_jobs

    with engine.begin() as conn:
        conn.execute(
            sa.insert(batch_jobs).values(
                id=request_id,
                batch_id=batch_id,
                workflow_id=workflow_id,
                status=status,
                provider="mistral",
            )
        )


class TestListLiveOcrJobs:
    async def test_live_row_with_ledger_returned(self, store_activities, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        bj_metadata.create_all(store_engine)
        upsert_ocr_job_status(
            store_engine, request_id="r1", document_id="d1", file_path="/a.pdf", status="submitted"
        )
        _seed_batch_job(store_engine, request_id="r1", batch_id="batch-1", workflow_id="wf-1")

        jobs = store_activities.list_live_ocr_jobs()

        assert jobs == [TrackerLiveJob(request_id="r1", batch_id="batch-1", workflow_id="wf-1")]

    async def test_missing_ledger_skipped_and_warned(
        self, store_activities, store_engine, caplog
    ) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        bj_metadata.create_all(store_engine)
        upsert_ocr_job_status(
            store_engine,
            request_id="r-ok",
            document_id="d-ok",
            file_path="/ok.pdf",
            status="submitted",
        )
        _seed_batch_job(store_engine, request_id="r-ok", batch_id="batch-ok", workflow_id="wf-ok")
        # A live row with NO ledger row: unroutable, dropped with a warning.
        upsert_ocr_job_status(
            store_engine,
            request_id="r-orphan",
            document_id="d-orphan",
            file_path="/orphan.pdf",
            status="submitted",
        )

        with caplog.at_level(logging.WARNING, logger="ocr.activities"):
            jobs = store_activities.list_live_ocr_jobs()

        assert [j.request_id for j in jobs] == ["r-ok"]
        assert "r-orphan" in caplog.text

    async def test_terminal_rows_excluded(self, store_activities, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        bj_metadata.create_all(store_engine)
        seeds = (("r-stored", "stored"), ("r-failed", "failed"), ("r-live", "submitted"))
        for rid, status in seeds:
            upsert_ocr_job_status(
                store_engine,
                request_id=rid,
                document_id=f"d-{rid}",
                file_path=f"/{rid}.pdf",
                status=status,
            )
            _seed_batch_job(
                store_engine, request_id=rid, batch_id=f"b-{rid}", workflow_id=f"wf-{rid}"
            )

        jobs = store_activities.list_live_ocr_jobs()

        assert [j.request_id for j in jobs] == ["r-live"]

    async def test_over_age_row_excluded(self, store_activities, store_engine) -> None:
        """A live, fully-routable row created past the wait ceiling is excluded by age."""
        from datetime import UTC, datetime, timedelta

        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        from ocr.store import OcrJobStatus

        bj_metadata.create_all(store_engine)
        now = datetime.now(UTC)
        old = now - timedelta(hours=200)  # well past the 25h ceiling + 1h grace
        with store_engine.begin() as conn:
            for rid, created in (("r-fresh", now), ("r-old", old)):
                conn.execute(
                    sa.insert(OcrJobStatus.__table__).values(
                        request_id=rid,
                        document_id=f"d-{rid}",
                        file_path=f"/{rid}.pdf",
                        status="submitted",
                        created_at=created,
                        updated_at=created,
                    )
                )
        _seed_batch_job(store_engine, request_id="r-fresh", batch_id="b-fresh", workflow_id="wf-f")
        _seed_batch_job(store_engine, request_id="r-old", batch_id="b-old", workflow_id="wf-o")

        jobs = store_activities.list_live_ocr_jobs()

        assert [j.request_id for j in jobs] == ["r-fresh"]


class TestSweepMistralBatches:
    async def test_maps_statuses_and_passes_cutoff(self, store_engine, blobs) -> None:
        from datetime import UTC, datetime

        fake = FakeMistralOcr(
            list_statuses={
                "batch-a": BatchPollStatus.ENDED,
                "batch-b": BatchPollStatus.IN_PROGRESS,
                "batch-c": BatchPollStatus.PENDING,
            }
        )
        activities = OcrStoreActivities(store_engine, blobs, fake)

        result = await activities.sweep_mistral_batches()

        # Mapped to the raw enum values (PENDING stays "pending" — not the poll-state map).
        assert result == {"batch-a": "ended", "batch-b": "in_progress", "batch-c": "pending"}
        call = next(c for c in fake.calls if c.method == "list_batch_statuses")
        created_after = call.kwargs["created_after"]
        assert isinstance(created_after, datetime)
        assert created_after < datetime.now(UTC)
        # A sweep is status-only: it never downloads results.
        assert not any(c.method == "fetch_batch_results" for c in fake.calls)


class TestRecordTrackerHeartbeat:
    async def test_upsert_single_row_increments_cycles(
        self, store_activities, store_engine
    ) -> None:
        from ocr.store import OcrTrackerHeartbeat, get_tracker_heartbeat

        store_activities.record_tracker_heartbeat(TrackerHeartbeatInput(live_jobs=3, hints_sent=2))
        store_activities.record_tracker_heartbeat(TrackerHeartbeatInput(live_jobs=5, hints_sent=4))

        row = get_tracker_heartbeat(store_engine)
        assert row is not None
        assert row["cycles_total"] == 2
        assert row["live_jobs"] == 5  # overwritten with the latest cycle
        assert row["hints_sent"] == 4
        assert row["last_run_at"] is not None
        # Still exactly one row (singleton on id=1).
        with store_engine.connect() as conn:
            count = conn.execute(
                sa.select(sa.func.count()).select_from(OcrTrackerHeartbeat.__table__)
            ).scalar()
        assert count == 1


# ---------------------------------------------------------------------------
# Temporal activity methods — OcrStoreActivities bound-method shells
# ---------------------------------------------------------------------------


class TestActivityWrappers:
    """Exercises the ``@activity.defn`` bound methods directly as plain async calls.

    Per project convention these are called without a Temporal worker. The
    dependencies (store engine + ``S3Blobs``) are injected via the
    ``store_activities`` fixture: an ``OcrStoreActivities`` bound to the test's
    migrated sqlite store and a moto-backed bucket — no real service is reachable.
    """

    async def test_read_and_store_file_content(
        self, store_activities, store_engine, blobs, tmp_path
    ) -> None:
        path = tmp_path / "in.pdf"
        path.write_bytes(b"%PDF-1.4 bytes")
        ref = store_activities.read_and_store_file_content(
            OcrReadStoreInput(file_path=str(path), document_id="wdoc-read")
        )
        assert ref.mime_type == "application/pdf"
        assert get_file_content(store_engine, ref.content_id, blobs) is not None

    async def test_split_file_into_chunks(self, store_activities, store_engine, blobs) -> None:
        save_file_content(
            store_engine,
            content_id="split-me",
            data=b"img",
            mime_type="image/png",
            file_size_bytes=3,
            blobs=blobs,
        )
        result = store_activities.split_file_into_chunks(
            OcrSplitInput(content_id="split-me", mime_type="image/png", file_size_bytes=3)
        )
        assert len(result.chunks) == 1
        assert result.chunks[0].content_id == "split-me"

    async def test_build_ocr_request_blob(self, store_activities, store_engine, blobs) -> None:
        save_file_content(
            store_engine,
            content_id="blob-me",
            data=b"%PDF-1.4",
            mime_type="application/pdf",
            file_size_bytes=8,
            blobs=blobs,
        )
        ref = store_activities.build_ocr_request_blob(
            OcrBuildRequestInput(
                content_id="blob-me",
                mime_type="application/pdf",
                model_name="mistral:mistral-ocr-latest",
            )
        )
        assert ref.model == "mistral-ocr-latest"

    async def test_delete_file_content_blob(self, store_activities, store_engine, blobs) -> None:
        save_file_content(
            store_engine,
            content_id="del-me",
            data=b"x",
            mime_type="image/png",
            file_size_bytes=1,
            blobs=blobs,
        )
        store_activities.delete_file_content_blob("del-me")
        assert get_file_content(store_engine, "del-me", blobs) is None

    async def test_fetch_and_store_ocr_result(self, store_engine, blobs) -> None:
        body = json.dumps({"model": "m", "pages": [{"markdown": "hi"}], "usage_info": {}})
        entries = [BatchResultEntry(custom_id="wr-1", succeeded=True, raw_response_json=body)]
        activities = OcrStoreActivities(store_engine, blobs, FakeMistralOcr(entries=entries))
        result = await activities.fetch_and_store_ocr_result(
            OcrFetchStoreInput(
                batch_id="wb-1",
                request_id="wr-1",
                document_id="wdoc-1",
                file_path="",
                workflow_id="wf",
            )
        )
        assert result.document_id == "wdoc-1"
        assert get_ocr_result(store_engine, "wdoc-1") is not None

    async def test_upsert_ocr_status(self, store_activities, store_engine) -> None:
        store_activities.upsert_ocr_status(
            OcrStatusUpsertInput(
                request_id="wr-2",
                document_id="wdoc-2",
                file_path="/a.pdf",
                status=OcrProcessingStatus.SUBMITTED,
            )
        )
        assert get_ocr_job_status(store_engine, "wr-2")["status"] == "submitted"

    async def test_reassemble_ocr_chunks(self, store_activities, store_engine) -> None:
        for doc_id in ("wchunk-1", "wchunk-2"):
            save_ocr_result(
                store_engine,
                document_id=doc_id,
                file_path="",
                text="t",
                model_name="m",
                input_tokens=1,
                output_tokens=1,
                batch_id="b",
                workflow_id="wf",
            )
        result = store_activities.reassemble_ocr_chunks(
            OcrReassembleInput(
                document_id="wcombined",
                chunk_document_ids=["wchunk-1", "wchunk-2"],
                file_path="",
                total_pages=2,
            )
        )
        assert result.document_id == "wcombined"

    async def test_export_ocr_document(self, store_activities, store_engine, tmp_path) -> None:
        save_ocr_result(
            store_engine,
            document_id="wexport",
            file_path="/orig/f.pdf",
            text="hello",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )
        result = store_activities.export_ocr_document(
            OcrExportInput(document_id="wexport", output_dir=str(tmp_path))
        )
        assert result.status == "exported"

    async def test_check_ocr_duplicate(self, store_activities, tmp_path) -> None:
        path = tmp_path / "check.pdf"
        path.write_bytes(b"content")
        result = store_activities.check_ocr_duplicate(str(path))
        assert result.is_duplicate is False

    async def test_mark_and_clear_ocr_removal(self, store_activities, store_engine) -> None:
        save_ocr_result(
            store_engine,
            document_id="wmark",
            file_path="",
            text="t",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )
        marked = store_activities.mark_ocr_for_removal("wmark")
        assert marked.found is True
        assert get_ocr_result(store_engine, "wmark")["marked_for_removal"] is True

        cleared = store_activities.clear_ocr_removal_mark("wmark")
        assert cleared.found is True
        assert get_ocr_result(store_engine, "wmark")["marked_for_removal"] is False

    async def test_list_ocr_jobs(self, store_activities, store_engine) -> None:
        from sax_platform.contracts.batch_jobs import metadata as bj_metadata

        bj_metadata.create_all(store_engine)
        upsert_ocr_job_status(
            store_engine,
            request_id="wr-list",
            document_id="wdoc-list",
            file_path="/x.pdf",
            status="stored",
        )
        result = store_activities.list_ocr_jobs(OcrListJobsInput(limit=10, status_filter=""))
        assert result.total == 1


# ---------------------------------------------------------------------------
# mark_ocr_for_removal / clear_ocr_removal_mark: source-blob fields
# ---------------------------------------------------------------------------


class TestMarkUnmarkSourceFields:
    """Both removal-mark activities report the retained source blob linked to
    a document, alongside the ``found`` flag (R1-R6, owner directive
    2026-09-13). Parametrized over the two activity names since the source-
    field behavior is identical for mark and unmark."""

    @pytest.mark.parametrize("method_name", ["mark_ocr_for_removal", "clear_ocr_removal_mark"])
    async def test_reports_source_fields_when_blob_exists(
        self, store_activities, store_engine, blobs, method_name
    ) -> None:
        save_file_content(
            store_engine,
            content_id="src-mark",
            data=b"%PDF-1.4 mark bytes",
            mime_type="application/pdf",
            file_size_bytes=19,
            document_id="d-mark",
            blobs=blobs,
        )
        save_ocr_result(
            store_engine,
            document_id="d-mark",
            file_path="",
            text="t",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        expected = get_source_blob_for_document(store_engine, "d-mark")
        assert expected is not None

        method = getattr(store_activities, method_name)
        result = method("d-mark")

        assert result.source_content_id == "src-mark"
        assert result.source_s3_key == expected.s3_key

    @pytest.mark.parametrize("method_name", ["mark_ocr_for_removal", "clear_ocr_removal_mark"])
    async def test_source_fields_none_when_no_blob_linked(
        self, store_activities, store_engine, method_name
    ) -> None:
        save_ocr_result(
            store_engine,
            document_id="d-no-blob",
            file_path="",
            text="t",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        method = getattr(store_activities, method_name)
        result = method("d-no-blob")

        assert result.source_content_id is None
        assert result.source_s3_key is None

    @pytest.mark.parametrize("method_name", ["mark_ocr_for_removal", "clear_ocr_removal_mark"])
    async def test_source_fields_not_swapped_when_key_and_id_differ(
        self, store_activities, store_engine, ocr_s3, method_name
    ) -> None:
        """R4: pins the content id to ``source_content_id`` and the S3 key to
        ``source_s3_key`` using a blob whose key genuinely differs from its
        id.

        The autouse ``ocr_s3`` fixture deletes ``FORGE_OCR_S3_PREFIX``, and
        the ``store_activities`` fixture builds a bare ``S3Blobs(bucket)``
        (prefix defaults to ``""``) — under that, every blob's S3 key is
        byte-identical to its content id, so no assertion could tell a
        transposed implementation from a correct one. The mark/unmark
        activities read the key out of the database row rather than from
        ``S3Blobs``, so building a *separate*, prefixed ``S3Blobs`` only for
        ``save_file_content`` below is enough to make the two values genuinely
        differ — ``store_activities`` itself does not need rebuilding.
        """
        from sax_platform.contracts.s3_blobs import S3Blobs

        distinct_blobs = S3Blobs(ocr_s3, "srcpfx/")
        save_file_content(
            store_engine,
            content_id="src-distinct",
            data=b"%PDF-1.4 distinct",
            mime_type="application/pdf",
            file_size_bytes=18,
            document_id="d-distinct",
            blobs=distinct_blobs,
        )
        save_ocr_result(
            store_engine,
            document_id="d-distinct",
            file_path="",
            text="t",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        expected = get_source_blob_for_document(store_engine, "d-distinct")
        assert expected is not None
        # Guard: if this ever degrades to id == key, the assertion below would
        # pass regardless of which field held which value — recreating the hole.
        assert expected.s3_key != expected.content_id

        method = getattr(store_activities, method_name)
        result = method("d-distinct")

        assert result.source_content_id == "src-distinct"
        assert result.source_s3_key == expected.s3_key

    @pytest.mark.parametrize("method_name", ["mark_ocr_for_removal", "clear_ocr_removal_mark"])
    async def test_chunk_resolves_to_parent_documents_blob(
        self, store_activities, store_engine, blobs, method_name
    ) -> None:
        """R5: a chunk id (``<parent>__chunk_N``) has no blob of its own — its
        own bytes no longer exist — so mark/unmark resolve the parent
        document's retained upload instead."""
        save_file_content(
            store_engine,
            content_id="src-parent-mark",
            data=b"%PDF-1.4 parent",
            mime_type="application/pdf",
            file_size_bytes=15,
            document_id="d-parent-mark",
            blobs=blobs,
        )
        save_ocr_result(
            store_engine,
            document_id="d-parent-mark__chunk_0",
            file_path="",
            text="chunk text",
            model_name="m",
            input_tokens=0,
            output_tokens=0,
            batch_id="b",
            workflow_id="wf",
        )

        method = getattr(store_activities, method_name)
        result = method("d-parent-mark__chunk_0")

        assert result.source_content_id == "src-parent-mark"

    @pytest.mark.parametrize("method_name", ["mark_ocr_for_removal", "clear_ocr_removal_mark"])
    async def test_found_false_with_blob_but_no_ocr_result_row(
        self, store_activities, store_engine, blobs, method_name
    ) -> None:
        """R6: ``found`` reports whether an ``ocr_results`` row was updated;
        the source fields report the blob independently of it. A document
        with a retained blob but no ``ocr_results`` row yields ``found is
        False`` with both source fields populated."""
        save_file_content(
            store_engine,
            content_id="src-orphan",
            data=b"%PDF-1.4 orphan",
            mime_type="application/pdf",
            file_size_bytes=16,
            document_id="d-orphan",
            blobs=blobs,
        )

        method = getattr(store_activities, method_name)
        result = method("d-orphan")

        assert result.found is False
        assert result.source_content_id == "src-orphan"
        assert result.source_s3_key is not None
