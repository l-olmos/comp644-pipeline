# Chat-archive threads: a big-data pipeline over long chat histories (COMP 644)

When a chat archive grows to tens of thousands of conversations, the conversations that belong to one train of
thought get scattered. This project builds a pipeline that ingests a large public chat-history dataset, measures
how well search and conversation linking hold up as the archive grows, groups conversations into threads, and
processes new conversations as they arrive.

## Status of the five required components

| Component | Status | Where |
|---|---|---|
| 1. Data ingestion & storage (≥ 1 GB raw → Parquet) | Built: S + M (3.0 GB raw) → JSON Lines → 4 Parquet tables; schema in `docs/schema.md`. Tested on S; M run pending | `pipeline/ingest/`, `docs/schema.md` |
| 2. Distributed processing (Spark, ≥ 2 non-trivial transformations) | Done: window functions (session dedup, earliest date, use counts), joins (Parquet tables, stream-static join, published summaries/facts), pandas UDF (lexical overlap), iterative-join thread grouping | `pipeline/ingest/`, `pipeline/ml/`, `pipeline/threads/`, `chatscale/chatscale/spark_eda.py` |
| 3. Streaming simulation (Spark Structured Streaming) | Built: day-by-day replay; windowed weekly counts; stream-static join + foreachBatch thread assignment, scored against ground truth | `pipeline/stream/` |
| 4. Machine learning (MLlib, with metrics) | Done: link classifier (LogisticRegression, GBT; 5-fold CV grouped by question; AUC-ROC/PR, precision/recall, Link R@5) and KMeans threads (silhouette, pair recall) | `pipeline/ml/` |
| 5. Dashboard / report | Done: one self-contained HTML page made from `results/` (data, linking by size, many vs one person, streaming, MLlib models, grouping, diagnosis) | `pipeline/report/make_dashboard.py` → `results/dashboard.html` |

## Datasets (public)

- **LongMemEval** (Wu et al., ICLR 2025), cleaned release: <https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned>
  - `longmemeval_s_cleaned.json` (~278 MB): 500 questions, 19,195 distinct chat sessions.
  - `longmemeval_m_cleaned.json` (~2.7 GB): same format, ~500 sessions per question. Needed for the 1 GB minimum.
- **Published summaries and user facts** for every session (Llama 3.1 8B, released by the LongMemEval authors); joined
  to the sessions in Spark.

Data files, embedding caches and results of private runs are not committed (see `.gitignore`).

## Architecture

```mermaid
flowchart LR
  A[LongMemEval S + M JSON<br/>published summaries/facts] -->|PySpark ingest, explicit schema| B[(Parquet:<br/>questions, sessions, messages)]
  B -->|Spark jobs: clean, join, window, UDF| C[(Parquet: cleaned tables,<br/>aggregates)]
  C --> D[Embeddings<br/>bge-small, cached .npz]
  D --> E[Linking + threads<br/>numpy / Spark graph]
  D --> F[MLlib: link classifier,<br/>clustering]
  B -->|replay by date| G[Structured Streaming:<br/>assign new chats to threads]
  E --> H[Dashboard / report]
  F --> H
  G --> H
```

## Setup

Python 3.10+, Java 17+ (for Spark).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e "chatscale[spark]" scipy
# data
mkdir -p data && cd data
wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json
cd ..
```

## Running what exists

```bash
# 1. Ingestion: raw S + M (in ~/Downloads by default) -> data/landing (JSON Lines) -> data/parquet
bash pipeline/ingest/run_ingest.sh            # DATA=/other/folder MEM=6g to change defaults

# 3. Streaming: session vectors from Parquet + embedding cache, then replay arrivals day by day
bash pipeline/stream/run_stream.sh            # CACHE=~/code/chatscale_cache by default

# 4. ML: MLlib link classifier + KMeans, then v2 (rare words, many vs one person); ~12 min
bash pipeline/ml/run_ml.sh

# 5. Dashboard from results/ -> results/dashboard.html (open in a browser)
python pipeline/report/make_dashboard.py
```

```bash
# Spark: load, clean, join, explore -> Parquet, tables, charts
chatscale spark-eda --data data/longmemeval_s_cleaned.json --out out/eda

# Retrieval benchmark across archive sizes (1K..100K messages)
chatscale run --data data/longmemeval_s_cleaned.json --formats raw --cache .cache

# Conversation linking (multi-session questions as ground truth), then threads in Spark
python pipeline/threads/thread_links.py data/longmemeval_s_cleaned.json CACHE_DIR out/threads
python pipeline/threads/thread_graph_spark.py data/longmemeval_s_cleaned.json CACHE_DIR out/threads
```

`CACHE_DIR` is chatscale's embedding cache (`.cache` above, made by `chatscale run`; the thread scripts only read it).
Summary/fact formats also need the published extractions (`chatscale fetch` / `import-expansions`).

## Results so far

- Retrieval: finding the right conversation in the top 5 with plain message search falls from 0.92 (1K messages)
  to 0.46 (100K).
- Linking (`results/thread_links/`): given one conversation of a multi-session question, the share of its related
  conversations found in the top 5 at 100K messages (~9,700 candidates): 0.35 comparing message by message, 0.28
  comparing averaged conversations, 0.24 by shared words, 0.0005 by chance.
- Grouping links into threads with plain connected components chains into one component of 35% of all
  sessions; a better grouping rule is the next step.
