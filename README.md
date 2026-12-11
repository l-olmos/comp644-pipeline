# Finding related conversations in large chat archives (COMP 644)

A Spark pipeline that finds which conversations in a chat archive belong together, and measures how well that works as the archive grows. It ingests a public chat-history dataset into Parquet, cleans it with Spark, replays it as a stream, and trains MLlib models that link related conversations.

## Dataset

LongMemEval (Wu et al., ICLR 2025), cleaned release on Hugging Face: <https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned>

- `longmemeval_s_cleaned.json` (0.28 GB): 500 questions, about 50 chat sessions each
- `longmemeval_m_cleaned.json` (2.74 GB): the same questions, about 500 sessions each

Data files and embedding caches are not committed (see `.gitignore`). Schema decisions are in `docs/schema.md`.

## Architecture

```mermaid
flowchart LR
  A[LongMemEval S + M<br/>3.0 GB JSON] -->|JSON Lines + PySpark ingest| B[(Parquet tables:<br/>questions, sessions, messages)]
  B -->|window functions, joins,<br/>pandas UDF, TF-IDF| C[Cleaned sessions<br/>and pair features]
  D[bge-small embeddings<br/>cached] --> C
  C --> E[MLlib: link classifiers,<br/>KMeans]
  B -->|replay by date| F[Structured Streaming:<br/>new chats join threads]
  D --> F
  E --> G[results/ and dashboard]
  F --> G
```

## Setup

Python 3.10+ and Java 17+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e "chatscale[spark]" scipy
mkdir -p ~/Downloads && cd ~/Downloads
wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json
cd -
# embeddings (bge-small), cached for the later steps
chatscale run --data ~/Downloads/longmemeval_s_cleaned.json --formats raw --cache ~/code/chatscale_cache
```

## Run

```bash
bash pipeline/ingest/run_ingest.sh          # raw JSON -> JSON Lines -> Parquet
bash pipeline/stream/run_stream.sh          # Structured Streaming replay
bash pipeline/ml/run_ml.sh                  # MLlib classifiers and KMeans
python pipeline/report/make_dashboard.py    # results/dashboard.html
```

## Results

- Comparing conversations message by message finds 93% of related conversations in the top 5 with 1,000 messages, falling to 35% with 100,000.
- MLlib gradient-boosted trees reach recall@5 of 0.33 in a mixed archive of many people and 0.88 in one person's archive.
- Streaming keeps 64% of related pairs in the same thread, against 1% by chance.
