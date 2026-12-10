#!/usr/bin/env bash
# ML step (MLlib link classifier + KMeans). Needs data/parquet and data/stream/session_vectors.parquet
# (run_ingest.sh, run_stream.sh) and chatscale's embedding cache. About 5-10 minutes.
set -euo pipefail
cd "$(dirname "$0")/../.."
CACHE=${CACHE:-$HOME/code/chatscale_cache}
MEM=${MEM:-4g}
[ "${SKIP_V1:-0}" = 1 ] || python pipeline/ml/link_classifier.py data/parquet data/stream "$CACHE" data/ml --memory "$MEM" 2>&1 \
  | grep -v "WARN\|log4j\|NativeCodeLoader\|setLogLevel" | tee data/ml.log
mkdir -p results/ml && { [ "${SKIP_V1:-0}" = 1 ] || cp data/ml/ml_report.json results/ml/; }
echo "== done: results/ml/ml_report.json"

# v2: TF-IDF / rare words / names-numbers, two-signal candidate pool, many-people vs one-person evaluation
python pipeline/ml/link_classifier_v2.py data/parquet data/stream "$CACHE" data/ml --memory "$MEM" 2>&1 \
  | grep -v "WARN\|log4j\|NativeCodeLoader\|setLogLevel" | tee data/ml_v2.log
cp data/ml/ml_v2_report.json results/ml/
echo "== done: results/ml/ml_v2_report.json"
