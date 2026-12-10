#!/usr/bin/env bash
# Ingestion & storage: raw LongMemEval S + M -> landing JSON Lines -> Parquet.
# Run from anywhere:  bash pipeline/ingest/run_ingest.sh
# Options (environment): DATA=folder with the raw files (default ~/Downloads), MEM=Spark driver memory (default 4g)
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA=${DATA:-$HOME/Downloads}
MEM=${MEM:-4g}
mkdir -p data/landing data/parquet

for n in s m; do
  src="$DATA/longmemeval_${n}_cleaned.json"
  dst="data/landing/longmemeval_${n}.jsonl"
  if [ ! -f "$dst" ]; then
    echo "== landing $src"
    python pipeline/ingest/to_jsonl.py "$src" "$dst"
  fi
done

echo "== Spark ingest (driver memory $MEM)"
python pipeline/ingest/ingest_spark.py data/parquet \
  s=data/landing/longmemeval_s.jsonl m=data/landing/longmemeval_m.jsonl --memory "$MEM" 2>&1 \
  | grep -v "WARN\|log4j\|NativeCodeLoader" | tee data/ingest.log
echo "== done: data/parquet/ingest_report.json"
