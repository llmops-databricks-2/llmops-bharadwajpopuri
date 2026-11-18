"""Tests of the document pipeline's logic, without Spark, a gateway or Lakebase.

The parser output is a hand-built document (the same shape the chunking tests use); the papers
table is a dict; the embedding usage is built directly. What is checked is the shape and provenance
of the rows, the strictness of attaching vectors, the summaries, and the verification of a synced
table's report.
"""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from evidence_curator.chunking import BASELINE, SECTIONS
from evidence_curator.gateway import EmbeddingUsage
from evidence_curator.pipeline import (
    CHUNKS_SCHEMA,
    SOURCE_CHECKS,
    attach_embeddings,
    chunk_length_report,
    chunk_rows,
    chunk_tuples,
    chunks_table_checks,
    embedding_summary,
    parse_new_pdfs_sql,
    parsed_documents,
    pmcid_of_path,
    processing_summary,
    read_parsed_document,
    sync_status,
    verify_destination,
)
from evidence_curator.trials import columns_of


def _element(idx: int, kind: str, content: str, page: int = 0) -> dict:
    return {"bbox": [{"coord": [0, 0, 1, 1], "page_id": page}], "content": content, "id": idx, "type": kind}


DOCUMENT = {
    "document": {
        "pages": [{"id": 0}, {"id": 1}],
        "elements": [
            _element(0, "title", "Once-Weekly Semaglutide in Adults with Overweight or Obesity"),
            _element(1, "section_header", "Methods"),
            _element(2, "text", "Participants were randomly assigned to semaglutide or placebo. " * 6),
            _element(3, "section_header", "Results", page=1),
            _element(
                4, "text", "Mean change in body weight was -14.9% with semaglutide and -2.4% with placebo.", page=1
            ),
            _element(5, "page_footer", "1 of 14", page=1),
        ],
    }
}
PAPERS = {
    "PMC9556320": {
        "pmcid": "PMC9556320",
        "title": "STEP 1",
        "journal": "NEJM",
        "pub_year": 2021,
        "therapies": "semaglutide",
        "nct_ids": "NCT03548935",
        "license": "CC BY",
    }
}
PATH = "/Volumes/llmops_dev/bharadwajpopuri/evidence_files/pmc_papers/PMC9556320.pdf"


def test_pmcid_of_path_strips_folder_and_extension() -> None:
    """The PMCID is the file name without `.pdf`."""
    assert pmcid_of_path(PATH) == "PMC9556320"
    assert pmcid_of_path("PMC1.pdf") == "PMC1"


def test_read_parsed_document_counts_pages_elements_and_errors() -> None:
    """A parsed row becomes elements with type counts, the page count and the parser's error status."""
    doc = read_parsed_document(PATH, json.dumps(DOCUMENT))
    assert doc.pmcid == "PMC9556320" and doc.pages == 2 and doc.error is None
    assert doc.counts == {"title": 1, "section_header": 2, "text": 2, "page_footer": 1}
    assert len(doc.elements) == 6 and doc.elements[3].page == 1
    assert doc.describe().startswith("PMC9556320   pages   2")
    with_error = read_parsed_document(PATH, {**DOCUMENT, "error_status": "TIMEOUT"})
    assert with_error.error == "TIMEOUT" and "ERROR: TIMEOUT" in with_error.describe()


def test_parsed_documents_skips_paths_not_in_the_papers_table() -> None:
    """Only papers the ingest step selected are chunked; others are reported, not silently dropped."""
    rows = [
        {"path": PATH, "parsed_content": json.dumps(DOCUMENT)},
        {"path": "/x/PMC0000000.pdf", "parsed_content": "{}"},
    ]
    documents, skipped = parsed_documents(rows, PAPERS)
    assert [d.pmcid for d in documents] == ["PMC9556320"] and skipped == ["/x/PMC0000000.pdf"]


def test_parse_new_pdfs_sql_parses_only_new_paths() -> None:
    """The insert reads the volume and excludes paths already in the table; the cast yields JSON text."""
    create, insert = parse_new_pdfs_sql("/Volumes/c/s/v/pmc_papers", "c.s.parsed_papers", 202611180900)
    assert create.startswith("CREATE TABLE IF NOT EXISTS c.s.parsed_papers (path STRING")
    assert "CAST(ai_parse_document(content) AS STRING)" in insert
    assert "WHERE path NOT IN (SELECT path FROM c.s.parsed_papers)" in insert and "202611180900 AS processed" in insert


def test_chunk_rows_carry_provenance_and_paper_metadata_per_strategy() -> None:
    """Every row has a unique id of pmcid:strategy:seq, its origin elements, and the paper's filter columns."""
    docs, _ = parsed_documents([{"path": PATH, "parsed_content": DOCUMENT}], PAPERS)
    rows = chunk_rows(docs, PAPERS, [BASELINE, SECTIONS])
    assert rows and len({r["id"] for r in rows}) == len(rows)
    assert {r["strategy"] for r in rows} == {BASELINE, SECTIONS}
    first = rows[0]
    assert first["id"] == f"PMC9556320:{first['strategy']}:{first['chunk_seq']:04d}"
    assert first["title"] == "STEP 1" and first["nct_ids"] == "NCT03548935" and first["therapies"] == "semaglutide"
    assert first["n_chars"] == len(first["text"]) and first["element_ids"]
    assert set(columns_of(CHUNKS_SCHEMA)) - {"embedding", "embedding_model", "processed"} <= set(first)


def test_chunk_length_report_counts_over_the_model_window() -> None:
    """Per-strategy statistics include how many chunks exceed the embedding window."""
    rows = [
        {"strategy": "section", "n_chars": 100},
        {"strategy": "section", "n_chars": 40_000},
        {"strategy": "element", "n_chars": 10},
    ]
    report = chunk_length_report(rows, ["section", "element"])
    assert report["section"]["count"] == 2 and report["section"]["over_limit"] == 1
    assert report["element"]["max"] == 10 and report["element"]["over_limit"] == 0


def test_attach_embeddings_is_strict_about_count_and_dimension() -> None:
    """One vector per row, 1,024 wide, or the step fails before anything is written."""
    rows = [{"id": "a"}, {"id": "b"}]
    when = datetime(2026, 11, 18, tzinfo=UTC)
    attach_embeddings(rows, [[0.1] * 1024, [0.2] * 1024], "course_ops.gateway.embed", when)
    assert rows[1]["embedding"][0] == 0.2 and rows[1]["embedding_model"] == "course_ops.gateway.embed"
    assert rows[0]["processed"] == when
    with pytest.raises(ValueError, match="1 vectors for 2 chunks"):
        attach_embeddings([{"id": "a"}, {"id": "b"}], [[0.1] * 1024], "m", when)
    with pytest.raises(ValueError, match="dimension 3"):
        attach_embeddings([{"id": "a"}], [[1.0, 2.0, 3.0]], "m", when)


def test_chunk_tuples_follow_the_schema_order() -> None:
    """Tuples are ordered like CHUNKS_SCHEMA so Spark never has to match by name."""
    (row,) = chunk_tuples([{"id": "x", "text": "t", "pmcid": "P"}])
    columns = columns_of(CHUNKS_SCHEMA)
    assert row[columns.index("id")] == "x" and row[columns.index("pmcid")] == "P" and row[columns.index("page")] is None


def test_summaries_and_checks() -> None:
    """The exit summary carries the embedding throughput and per-strategy stats; checks name the service."""
    usage = EmbeddingUsage(model="course_ops.gateway.embed")
    usage.add(n_texts=3, prompt_tokens=120, latency_s=0.5, dimension=1024)
    usage.rate_limit_hits, usage.rate_limit_wait_s = 1, 15.0
    summary = embedding_summary(usage, 12.6)
    assert summary == {
        "model": "course_ops.gateway.embed",
        "texts": 3,
        "calls": 1,
        "prompt_tokens": 120,
        "latency_s": 0.5,
        "dimension": 1024,
        "rate_limit_hits": 1,
        "rate_limit_wait_s": 15.0,
        "batch_splits": 0,
        "wall_s": 13,
    }
    rows = [
        {"strategy": "section", "n_chars": 5, "kind": "table"},
        {"strategy": "section", "n_chars": 7, "kind": "text"},
    ]
    full = processing_summary(24, 0, [], rows, ["section"], usage, 1.0, "c.s.paper_chunks")
    assert (
        full["papers_parsed_total"] == 24
        and full["tables_as_chunks"] == 1
        and full["chunks_by_strategy"]["section"]["count"] == 2
    )
    assert any(
        "course_ops.gateway.embed" in condition for condition, _ in chunks_table_checks("t", "course_ops.gateway.embed")
    )
    assert SOURCE_CHECKS[0][0] == "id IS NULL"


def test_sync_status_reads_the_sdk_shape_and_tolerates_missing_fields() -> None:
    """The status record takes the enum's value and stringifies the time; a bare table gives Nones."""
    table = SimpleNamespace(
        name="c.s.paper_chunks_synced",
        status=SimpleNamespace(
            detailed_state=SimpleNamespace(value="SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE"),
            pipeline_id="pipe-1",
            last_sync_time=datetime(2026, 11, 18, tzinfo=UTC),
            last_processed_commit_version=7,
            message="ok",
        ),
    )
    status = sync_status(table)
    assert status["state"] == "SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE" and status["pipeline_id"] == "pipe-1"
    assert status["last_sync_time"].startswith("2026-11-18") and status["last_processed_commit_version"] == 7
    assert sync_status(SimpleNamespace(name="t", status=None))["state"] is None


def test_verify_destination_names_every_problem() -> None:
    """A good report passes; each mismatch is reported, all at once."""
    good = {
        "row_count": 2141,
        "null_vectors": 0,
        "embedding_type": "vector",
        "embedding_dims": 1024,
        "indexes": [{"name": "a"}, {"name": "b"}],
    }
    verify_destination(good, ["a", "b"], 2141)
    bad = {
        "row_count": 2000,
        "null_vectors": 3,
        "embedding_type": "ARRAY",
        "embedding_dims": 768,
        "indexes": [{"name": "a"}],
    }
    with pytest.raises(AssertionError) as excinfo:
        verify_destination(bad, ["a", "b"], 2141)
    message = str(excinfo.value)
    assert "2000 rows, source 2141" in message and "3 null vectors" in message
    assert "not vector" in message and "dimension 768" in message and "indexes missing: ['b']" in message
