"""The document pipeline's logic, out of the notebooks: parse → chunk → embed → write, then sync and verify.

The two deployment notebooks (`process_papers.py`, `sync_paper_chunks.py`) orchestrate; every step
that decides something lives here so it can be read in one place and tested without Spark, a
gateway or Lakebase. Functions that touch Spark take the session as an argument and do one SQL or
DataFrame operation each; the pure functions (reading the parser output, building chunk rows,
attaching vectors, summarising, verifying a report) are what the tests cover.

Maria's review of PR #5 asked for this split ("all the processing logic can go into a module";
"move those checks into a module").
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from evidence_curator.chunking import Element, chunk_elements, element_type_counts, length_stats, parse_elements
from evidence_curator.gateway import EmbeddingUsage
from evidence_curator.trials import rows_in_schema_order

EMBEDDING_DIMENSION = 1024
MODEL_WINDOW_CHARS = 8192 * 4  # the embedding model's window at four characters per token
CHUNKS_SCHEMA = (
    "id STRING, pmcid STRING, chunk_seq INT, strategy STRING, kind STRING, section STRING, page INT, "
    "element_ids STRING, n_chars INT, n_tokens_est INT, text STRING, title STRING, journal STRING, "
    "pub_year INT, therapies STRING, nct_ids STRING, license STRING, embedding ARRAY<FLOAT>, "
    "embedding_model STRING, processed TIMESTAMP"
)
PARSED_COLUMNS = "path STRING, parsed_content STRING, processed LONG"
PAPER_COLUMNS = ("title", "journal", "pub_year", "therapies", "nct_ids", "license")


# ---------------------------------------------------------------------- parse


@dataclass
class ParsedDocument:
    """One paper as the parser left it: its elements and what the inspection reports about them."""

    pmcid: str
    elements: list[Element]
    counts: dict[str, int] = field(default_factory=dict)
    pages: int = 0
    error: str | None = None

    def describe(self) -> str:
        """One log line: pages, element-type counts, the parser's error status if any."""
        return f"{self.pmcid:<12} pages {self.pages:>3}  {json.dumps(self.counts)}{'  ERROR: ' + self.error if self.error else ''}"


def pmcid_of_path(path: str) -> str:
    """`/Volumes/.../pmc_papers/PMC9556320.pdf` → `PMC9556320`."""
    return path.rsplit("/", 1)[-1].removesuffix(".pdf")


def read_parsed_document(path: str, parsed_content: str | Mapping[str, Any]) -> ParsedDocument:
    """Turn one `parsed_papers` row into a document: elements, type counts, page count, error status."""
    payload = json.loads(parsed_content) if isinstance(parsed_content, str) else dict(parsed_content)
    elements = parse_elements(payload)
    pages = (payload.get("document") or {}).get("pages") or payload.get("pages") or []
    error = payload.get("error_status") or (payload.get("metadata") or {}).get("error_status")
    return ParsedDocument(
        pmcid=pmcid_of_path(path),
        elements=elements,
        counts=element_type_counts(elements),
        pages=len(pages),
        error=str(error) if error else None,
    )


def parsed_documents(
    rows: Iterable[Mapping[str, Any]], papers: Mapping[str, Mapping[str, Any]]
) -> tuple[list[ParsedDocument], list[str]]:
    """Read every parsed row whose paper is in `papers`; return the documents and the paths skipped."""
    documents: list[ParsedDocument] = []
    skipped: list[str] = []
    for row in rows:
        if pmcid_of_path(row["path"]) not in papers:
            skipped.append(row["path"])
            continue
        documents.append(read_parsed_document(row["path"], row["parsed_content"]))
    return documents, skipped


def parse_new_pdfs_sql(pdf_dir: str, parsed_table: str, processed: int) -> tuple[str, str]:
    """Build the two statements of the parse step: create the table if needed, parse only the PDFs not parsed before.

    `ai_parse_document` is billed per page, so re-running costs nothing for files already in the
    table. `CAST(... AS STRING)` yields the JSON text whether the function returns VARIANT or STRING.
    """
    create = f"CREATE TABLE IF NOT EXISTS {parsed_table} ({PARSED_COLUMNS})"
    insert = (
        f"INSERT INTO {parsed_table} "
        f"SELECT path, CAST(ai_parse_document(content) AS STRING) AS parsed_content, {processed} AS processed "
        f"FROM READ_FILES('{pdf_dir}', format => 'binaryFile') "
        f"WHERE path NOT IN (SELECT path FROM {parsed_table})"
    )
    return create, insert


# ---------------------------------------------------------------------- chunk


def chunk_rows(
    documents: Sequence[ParsedDocument], papers: Mapping[str, Mapping[str, Any]], strategies: Sequence[str]
) -> list[dict[str, Any]]:
    """One row per chunk per strategy, with provenance and the paper's metadata for filtering."""
    rows: list[dict[str, Any]] = []
    for doc in documents:
        meta = papers[doc.pmcid]
        for strategy in strategies:
            for chunk in chunk_elements(doc.elements, strategy):
                rows.append(
                    {
                        "id": f"{doc.pmcid}:{strategy}:{chunk.seq:04d}",
                        "pmcid": doc.pmcid,
                        "chunk_seq": chunk.seq,
                        "strategy": strategy,
                        "kind": chunk.kind,
                        "section": chunk.section,
                        "page": chunk.page,
                        "element_ids": ",".join(str(i) for i in chunk.element_ids),
                        "n_chars": chunk.n_chars,
                        "n_tokens_est": chunk.n_tokens_est,
                        "text": chunk.text,
                        **{column: meta.get(column) for column in PAPER_COLUMNS},
                    }
                )
    return rows


def chunk_length_report(rows: Sequence[Mapping[str, Any]], strategies: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Length statistics per strategy, with the count over the embedding model's window."""
    return {
        strategy: length_stats([r["n_chars"] for r in rows if r["strategy"] == strategy], limit=MODEL_WINDOW_CHARS)
        for strategy in strategies
    }


# ---------------------------------------------------------------------- embed


def attach_embeddings(
    rows: Sequence[dict[str, Any]], vectors: Sequence[Sequence[float]], model: str, processed_at: datetime
) -> None:
    """Put each vector on its row (in order, one per row) with the model that made it and the time."""
    if len(rows) != len(vectors):
        raise ValueError(f"{len(vectors)} vectors for {len(rows)} chunks")
    for row, vector in zip(rows, vectors, strict=True):
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(f"chunk {row['id']}: vector of dimension {len(vector)}, expected {EMBEDDING_DIMENSION}")
        row["embedding"] = list(vector)
        row["embedding_model"] = model
        row["processed"] = processed_at


def embedding_summary(usage: EmbeddingUsage, wall_s: float) -> dict[str, Any]:
    """Record the embedding step's throughput: calls, tokens, latency, rate-limit hits, waits, splits."""
    return {
        "model": usage.model,
        "texts": usage.n_texts,
        "calls": usage.n_calls,
        "prompt_tokens": usage.prompt_tokens,
        "latency_s": usage.latency_s,
        "dimension": usage.dimension,
        "rate_limit_hits": usage.rate_limit_hits,
        "rate_limit_wait_s": usage.rate_limit_wait_s,
        "batch_splits": usage.batch_splits,
        "wall_s": round(wall_s),
    }


# ---------------------------------------------------------------------- write and check


def chunk_tuples(rows: Sequence[Mapping[str, Any]]) -> list[tuple]:
    """Rows as tuples in `CHUNKS_SCHEMA` order, for `spark.createDataFrame`."""
    return rows_in_schema_order(rows, CHUNKS_SCHEMA)


def chunks_table_checks(chunks_table: str, embedding_model: str) -> list[tuple[str, str]]:
    """(filter, message) pairs that must all count zero rows after the write; the notebook runs them."""
    return [
        ("embedding IS NULL OR size(embedding) <> 1024", "a chunk has no 1,024-d embedding"),
        (f"embedding_model <> '{embedding_model}'", "mixed embedding models"),
        ("pmcid IS NULL OR text IS NULL OR text = ''", "provenance or text missing"),
    ]


def processing_summary(
    parsed_total: int,
    parsed_this_run: int,
    documents: Sequence[ParsedDocument],
    rows: Sequence[Mapping[str, Any]],
    strategies: Sequence[str],
    usage: EmbeddingUsage,
    wall_s: float,
    chunks_table: str,
) -> dict[str, Any]:
    """Build what the processing task reports when it exits."""
    return {
        "papers_parsed_total": parsed_total,
        "papers_parsed_this_run": parsed_this_run,
        "papers_chunked": len(documents),
        "chunks_by_strategy": {s: length_stats([r["n_chars"] for r in rows if r["strategy"] == s]) for s in strategies},
        "tables_as_chunks": sum(1 for r in rows if r["kind"] == "table"),
        "embedding": embedding_summary(usage, wall_s),
        "chunks_table": chunks_table,
    }


# ---------------------------------------------------------------------- sync and verify


SOURCE_CHECKS: tuple[tuple[str, str], ...] = (
    ("id IS NULL", "null ids"),
    ("embedding IS NULL OR size(embedding) <> 1024", "rows without a 1,024-d vector"),
)


def sync_status(table: Any) -> dict[str, Any]:  # noqa: ANN401 - the SDK's SyncedTable
    """Pick the fields of a synced table's status worth logging and reporting."""
    status = getattr(table, "status", None)
    state = getattr(status, "detailed_state", None)
    return {
        "name": getattr(table, "name", None),
        "state": state.value if state is not None and hasattr(state, "value") else state,
        "pipeline_id": getattr(status, "pipeline_id", None),
        "last_sync_time": str(status.last_sync_time)
        if status is not None and getattr(status, "last_sync_time", None)
        else None,
        "last_processed_commit_version": getattr(status, "last_processed_commit_version", None),
        "message": getattr(status, "message", None),
    }


def verify_destination(report: Mapping[str, Any], index_names: Iterable[str], source_rows: int) -> None:
    """Check the Lakebase copy against the source: row count, no null vectors, pgvector type and dimension, indexes."""
    problems: list[str] = []
    if report.get("row_count") != source_rows:
        problems.append(f"destination has {report.get('row_count')} rows, source {source_rows}")
    if report.get("null_vectors"):
        problems.append(f"{report['null_vectors']} null vectors in the destination")
    if report.get("embedding_type") != "vector":
        problems.append(f"embedding arrived as {report.get('embedding_type')}, not vector: type override missing")
    if report.get("embedding_dims") != EMBEDDING_DIMENSION:
        problems.append(f"vector dimension {report.get('embedding_dims')}, expected {EMBEDDING_DIMENSION}")
    present = {index.get("name") for index in report.get("indexes") or []}
    missing = set(index_names) - present
    if missing:
        problems.append(f"indexes missing: {sorted(missing)}")
    if problems:
        raise AssertionError("; ".join(problems))
