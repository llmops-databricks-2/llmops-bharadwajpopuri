# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Document preparation for the Evidence Curator: parse the PDFs, chunk them two ways, embed, write `paper_chunks`."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Process papers
# MAGIC
# MAGIC The course's "parse → chunk → embed → Delta with Change Data Feed" step, on the PMC corpus.
# MAGIC
# MAGIC | Step | Here | Course reference |
# MAGIC |---|---|---|
# MAGIC | Parse | `ai_parse_document` on the volume's PDFs, result stored as a JSON string in `parsed_papers`; only files not parsed before (parsing is billed per page) | `DataProcessor.parse_pdfs_with_ai` |
# MAGIC | Chunk | two strategies side by side, `element` (the course's one chunk per text element) and `section` (section-aware packing with sentence overlap, tables kept, reference lists dropped) | `DataProcessor._extract_chunks` / `_clean_chunk` |
# MAGIC | Embed | `embedding_service` (`course_ops.gateway.embed`: GTE Large, 1,024 dimensions) through Unity Gateway, in batches, with the gateway's token usage recorded | `ai_query(embedding_endpoint, text)` |
# MAGIC | Store | `paper_chunks`, one row per chunk with its provenance (paper, section, page, element ids) and the paper's metadata for filtering, Change Data Feed on | `arxiv_chunks_table` |
# MAGIC
# MAGIC Both strategies land in the one table with a `strategy` column, so the Lakebase copy can serve
# MAGIC either and the retrieval experiments compare them with a filter rather than a second index.
# MAGIC The table is overwritten on each run: the corpus is a snapshot and the chunking is deterministic.

# COMMAND ----------

import json
import time
from datetime import UTC, datetime

from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils, display
from loguru import logger
from pyspark.sql import SparkSession

from evidence_curator.chunking import STRATEGIES
from evidence_curator.config import load_config
from evidence_curator.gateway import embed_texts, gateway_client
from evidence_curator.pipeline import (
    CHUNKS_SCHEMA,
    attach_embeddings,
    chunk_length_report,
    chunk_rows,
    chunk_tuples,
    chunks_table_checks,
    parse_new_pdfs_sql,
    parsed_documents,
    processing_summary,
)

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("strategies", ",".join(STRATEGIES))
env = dbutils.widgets.get("env")
strategies = [s.strip() for s in dbutils.widgets.get("strategies").split(",") if s.strip()]

cfg = load_config("../../project_config.yml", env=env)
schema_name = cfg.full_schema_name
pdf_dir = f"/Volumes/{cfg.catalog}/{cfg.schema}/{cfg.volume}/pmc_papers"
papers_table = f"{schema_name}.papers"
parsed_table = f"{schema_name}.parsed_papers"
chunks_table = f"{schema_name}.paper_chunks"
processed = int(time.strftime("%Y%m%d%H%M", time.gmtime()))
logger.info(
    f"Configuration loaded for {schema_name}; strategies {strategies}; embedding service {cfg.embedding_service}"
)

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Parse the PDFs that have not been parsed yet
# MAGIC
# MAGIC Same table shape as the course (`path`, `parsed_content` as a JSON string, `processed`). Only
# MAGIC paths absent from the table are parsed, so re-running costs nothing (`pipeline.parse_new_pdfs_sql`).

# COMMAND ----------

create_sql, insert_sql = parse_new_pdfs_sql(pdf_dir, parsed_table, processed)
spark.sql(create_sql)
before = spark.table(parsed_table).count()
spark.sql(insert_sql)
parsed = spark.table(parsed_table)
parsed_total = parsed.count()
logger.info(f"{parsed_total - before} PDFs parsed in this run; {parsed_total} parsed documents in {parsed_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inspect the parser's output before chunking
# MAGIC
# MAGIC What element types the parser found per paper. A paper with almost no `text` elements, or with
# MAGIC an error status in its JSON, is a parsing problem to look at before it becomes a chunking problem.

# COMMAND ----------

papers = {row["pmcid"]: row.asDict() for row in spark.table(papers_table).collect()}
documents, skipped = parsed_documents((row.asDict() for row in parsed.collect()), papers)
for path in skipped:
    logger.info(f"  skipping {path}: not in {papers_table}")
for doc in documents:
    logger.info(f"  {doc.describe()}")
assert documents, "no parsed documents matched the papers table"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Chunk with both strategies

# COMMAND ----------

rows = chunk_rows(documents, papers, strategies)
for strategy, stats in chunk_length_report(rows, strategies).items():
    logger.info(f"{strategy:<8} chunks: {json.dumps(stats)} (limit = 8,192 tokens at 4 chars/token)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Embed through the gateway
# MAGIC
# MAGIC `course_ops.gateway.embed` embeds the chunk text in batches; `usage.prompt_tokens` is the model's
# MAGIC own count of what it was sent. The same service embeds queries at search time, so documents and
# MAGIC questions share one vector space. The gateway's tokens-per-minute limit is waited out inside
# MAGIC `embed_texts` (waits and budgets from `project_config.yml`, `gateway:`); the hits, the waiting
# MAGIC time and the splits land in the usage summary, the batch-throughput measurement the lecture asked for.

# COMMAND ----------

client = gateway_client(WorkspaceClient())
started = time.perf_counter()
vectors, usage = embed_texts(
    client, cfg.embedding_service, [r["text"] for r in rows], settings=cfg.gateway, log_every=10
)
logger.info(
    f"embedded {usage.n_texts} chunks in {usage.n_calls} calls, {usage.prompt_tokens} prompt tokens, "
    f"{usage.latency_s} s in calls ({time.perf_counter() - started:.0f} s wall), dimension {usage.dimension}; "
    f"rate limit: {usage.rate_limit_hits} hits, {usage.rate_limit_wait_s} s waited, {usage.batch_splits} batch splits"
)
attach_embeddings(rows, vectors, cfg.embedding_service, datetime.now(UTC))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write `paper_chunks` with Change Data Feed

# COMMAND ----------

df = spark.createDataFrame(chunk_tuples(rows), schema=CHUNKS_SCHEMA)
df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(chunks_table)
spark.sql(f"ALTER TABLE {chunks_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
logger.info(f"Wrote {df.count()} rows to {chunks_table}; Change Data Feed enabled")

display(
    spark.sql(
        f"""
        SELECT strategy, kind, COUNT(*) AS n_chunks, COUNT(DISTINCT pmcid) AS n_papers,
               MIN(n_chars) AS min_chars, PERCENTILE(n_chars, 0.5) AS p50_chars,
               PERCENTILE(n_chars, 0.95) AS p95_chars, MAX(n_chars) AS max_chars
        FROM {chunks_table}
        GROUP BY ALL
        ORDER BY ALL
        """
    )
)

# COMMAND ----------

# Sanity checks: keys unique, every row embedded with the configured service, provenance present.
chunks = spark.table(chunks_table)
n_chunks = chunks.count()
assert chunks.select("id").distinct().count() == n_chunks, "chunk id is not unique"
for condition, message in chunks_table_checks(chunks_table, cfg.embedding_service):
    assert chunks.filter(condition).count() == 0, message
assert {r["strategy"] for r in chunks.select("strategy").distinct().collect()} == set(strategies)
logger.info(f"OK: {n_chunks} chunks from {len(documents)} papers, {len(strategies)} strategies, in {chunks_table}")

# COMMAND ----------

summary = processing_summary(
    parsed_total, parsed_total - before, documents, rows, strategies, usage, time.perf_counter() - started, chunks_table
)
dbutils.notebook.exit(json.dumps(summary))
