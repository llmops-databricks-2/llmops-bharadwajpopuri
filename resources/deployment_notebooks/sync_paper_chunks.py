# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Lakebase synchronisation for the Evidence Curator: mirror `paper_chunks` into pgvector and verify it."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Sync paper chunks to Lakebase
# MAGIC
# MAGIC The course's notebook 2.5 for this project: `paper_chunks` (Delta, Change Data Feed on) becomes a
# MAGIC *synced table* in the student's Lakebase project through a managed, triggered pipeline, keyed on
# MAGIC `id`, with `embedding` declared `vector(1024)` so pgvector's operators apply. Delta stays the source
# MAGIC of truth; the Postgres copy is never written directly.
# MAGIC
# MAGIC Creation sequence, as the lecture notes give it:
# MAGIC
# MAGIC 1. validate the source: stable non-null unique `id`, populated vectors, Change Data Feed enabled;
# MAGIC 2. install the `vector` extension in the target database;
# MAGIC 3. create the synced table (or trigger one update of the existing one) and wait for *that* update;
# MAGIC 4. create the indexes the queries rely on (GIN for full text, HNSW for cosine);
# MAGIC 5. inspect the destination itself: `pg_typeof(embedding)`, row count, null vectors, `pg_indexes`.
# MAGIC
# MAGIC Cost note: the project's compute scales to zero after five idle minutes; the sync pipeline is
# MAGIC triggered, so it only runs when this notebook (or the job) asks for an update.

# COMMAND ----------

import json

from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from loguru import logger
from pyspark.sql import SparkSession

from evidence_curator.config import load_config
from evidence_curator.pipeline import SOURCE_CHECKS, sync_status, verify_destination
from evidence_curator.vector_store import LakebaseChunkStore, SearchFilters

dbutils.widgets.text("env", "dev")
env = dbutils.widgets.get("env")

cfg = load_config("../../project_config.yml", env=env)
spark = SparkSession.builder.getOrCreate()
w = WorkspaceClient()
store = LakebaseChunkStore(cfg, workspace=w)
logger.info(f"Source {store.source_table_full_name} → synced table {store.synced_table_id} in {store.project_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Validate the source table

# COMMAND ----------

source = spark.table(store.source_table_full_name)
n_source = source.count()
assert n_source > 0, "the source table is empty: run process_papers first"
assert source.select("id").distinct().count() == n_source, "ids are not unique: the primary key would be ambiguous"
for condition, message in SOURCE_CHECKS:
    assert source.filter(condition).count() == 0, message
properties = {r["key"]: r["value"] for r in spark.sql(f"SHOW TBLPROPERTIES {store.source_table_full_name}").collect()}
if properties.get("delta.enableChangeDataFeed") != "true":
    # A table copied between workspaces can arrive without the property; the sync pipeline reads the feed.
    spark.sql(f"ALTER TABLE {store.source_table_full_name} SET TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')")
    logger.info("Change Data Feed was off on the source table: enabled it")
logger.info(f"source OK: {n_source} rows, unique ids, vectors present, Change Data Feed on")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2–3. Extension, then create or update the synced table

# COMMAND ----------

endpoint_name, host = store.resolve_endpoint()
logger.info(f"branch {store.branch_name}; endpoint {endpoint_name}; database {store.database}")
store.ensure_extension()
logger.info("pgvector extension present")

existing = store.get_synced_table()
logger.info("synced table exists" if existing else "synced table missing: creating it")
table = store.create_or_update(timeout_s=1800)
status = sync_status(table)
logger.info(json.dumps(status, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4–5. Indexes, then inspect the database itself

# COMMAND ----------

index_names = store.ensure_indexes(hnsw=True)
report = store.inspect()
logger.info(json.dumps(report, indent=2))
verify_destination(report, index_names, n_source)
logger.info(
    f"OK: {report['table']} holds {report['row_count']} rows as vector(1024) with indexes "
    f"{sorted(index['name'] for index in report['indexes'])}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Smoke test: one semantic query through the same embedding service

# COMMAND ----------

for row in store.search(
    "weight regain after stopping treatment", num_results=3, filters=SearchFilters(strategy="section")
):
    logger.info(f"{row['score']:.3f}  {row['id']:<32} {row['section'] or '':<30} {row['text'][:90]}")

# COMMAND ----------

summary = {**status, "synced_table": status["name"], "source_rows": n_source, "destination": report}
dbutils.notebook.exit(json.dumps(summary, default=str))
