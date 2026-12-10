#!/usr/bin/env bash
# Streaming simulation. Needs data/parquet from run_ingest.sh and chatscale's embedding cache.
# Options (environment): CACHE (default ~/code/chatscale_cache), MEM (default 4g), DELAY seconds between day files (0.2)
set -euo pipefail
cd "$(dirname "$0")/../.."
CACHE=${CACHE:-$HOME/code/chatscale_cache}
MEM=${MEM:-4g}
DELAY=${DELAY:-0.2}
filter() { grep -v "WARN\|log4j\|NativeCodeLoader\|setLogLevel"; }
python pipeline/stream/prepare_vectors.py data/parquet "$CACHE" data/stream --memory "$MEM" 2>&1 | filter
python pipeline/stream/stream_threads.py data/parquet data/stream data/stream --delay "$DELAY" --memory "$MEM" 2>&1 \
  | filter | tee data/stream.log
mkdir -p results/stream && cp data/stream/stream_report.json data/stream/weekly_arrivals.csv data/stream/batches.csv results/stream/
echo "== done: results/stream/"
