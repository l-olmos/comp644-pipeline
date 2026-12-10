"""Embedding backends and the on-disk embedding cache.

Backends (all return L2-normalized float32 arrays):

* ``fastembed`` (default): ONNX runtime, CPU-only, no PyTorch. Works on
  Windows, macOS and Linux. Default model BAAI/bge-small-en-v1.5 (384-dim).
  ``--onnx-provider dml|cuda`` uses a GPU if the matching onnxruntime is installed.
* ``st``: sentence-transformers. Uses a GPU when one exists. Needed to match the
  paper's 1.5B Stella retriever (``--embed-model dunzhang/stella_en_1.5B_v5``).
* ``hash``: hashed bag of words. No download, runs anywhere instantly. A lexical
  baseline and the backend the tests use. Not a semantic model.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ONNX_PROVIDERS = {"cpu": None, "cuda": ["CUDAExecutionProvider"], "dml": ["DmlExecutionProvider"]}


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


class HashEmbedder:
    name = "hash"

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.model_id = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "little")
            v[h % self.dim] += 1.0
        return np.log1p(v)

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim)))

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed_docs(texts)


class FastEmbedder:
    name = "fastembed"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32,
                 provider: str = "cpu", threads: int | None = None):
        from fastembed import TextEmbedding
        kwargs = {"model_name": model, "threads": threads}
        if ONNX_PROVIDERS[provider]:
            kwargs["providers"] = ONNX_PROVIDERS[provider]
        self.model = TextEmbedding(**kwargs)
        self.model_id = model
        self.batch_size = batch_size
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model.lower() else ""

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack(list(self.model.embed(texts, batch_size=self.batch_size))))

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed_docs([self.query_prefix + t for t in texts])


class STEmbedder:
    name = "st"
    chunk = 1024          # texts handed over per call; a GPU wants large batches

    def __init__(self, model: str, batch_size: int = 128):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model, trust_remote_code=True)
        self.model_id = model
        self.batch_size = batch_size
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model.lower() else ""

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.model.encode(texts, batch_size=self.batch_size, show_progress_bar=False))

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        if "stella" in self.model_id.lower():
            return _normalize(self.model.encode(texts, prompt_name="s2p_query", batch_size=self.batch_size))
        return self.embed_docs([self.query_prefix + t for t in texts])


def make_embedder(backend: str, model: str | None, provider: str = "cpu", threads: int | None = None):
    if backend == "hash":
        return HashEmbedder()
    if backend == "fastembed":
        return FastEmbedder(model or "BAAI/bge-small-en-v1.5", provider=provider, threads=threads)
    if backend == "st":
        return STEmbedder(model or "BAAI/bge-small-en-v1.5")
    raise ValueError(f"unknown embedder backend {backend!r}")


# ---------------------------------------------------------------- cache

class EmbedCache:
    """Store of one vector per distinct text, per model, as self-contained chunk files.

    Each embedded chunk is written as one .npz file holding its keys (text hashes),
    vectors and seconds together, first to a temporary name and then renamed. A chunk
    is therefore either complete or absent: keys and vectors can never drift out of
    step, even on a network drive such as Google Drive or after a crash. Any run with
    the same model reuses what is stored, whatever its sizes or question limit.

    (Versions before 0.7.1 appended to three separate files, which could fall out of
    step on Google Drive. Those caches are not read; the folder name changed.)
    """

    def __init__(self, cache_dir: Path, model_id: str):
        self.dir = cache_dir / (re.sub(r"[^A-Za-z0-9._-]", "_", model_id) + "-v2")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim: int | None = None
        self.index: dict[str, int] = {}
        self.vecs = np.zeros((0, 0), np.float32)
        self.secs = np.zeros(0, np.float32)
        self.skipped: list[str] = []
        self._pending: list = []
        self._rows = 0
        self._load()

    def _load(self) -> None:
        keys, vecs, secs = [], [], []
        for path in sorted(self.dir.glob("chunk-*.npz")):
            try:
                with np.load(path, allow_pickle=False) as z:
                    k, v, sc = z["keys"], z["vecs"], z["secs"]
                ok = v.ndim == 2 and len(k) == len(v) == len(sc) and (self.dim is None or v.shape[1] == self.dim)
            except Exception:
                ok = False
            if not ok:
                self.skipped.append(path.name)
                continue
            self.dim = self.dim or int(v.shape[1])
            keys.extend(k.tolist()); vecs.append(v.astype(np.float32)); secs.append(sc.astype(np.float32))
        if vecs:
            self.vecs, self.secs = np.concatenate(vecs), np.concatenate(secs)
            self.index = {k: i for i, k in enumerate(keys)}        # a repeated key keeps its last vector
            self._rows = len(self.vecs)

    def append(self, keys: list[str], vecs: np.ndarray, secs: np.ndarray) -> None:
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        secs = np.asarray(secs, dtype=np.float32)
        if self.dim is None:
            self.dim = int(vecs.shape[1])
            self.vecs = np.zeros((0, self.dim), np.float32)
        name = f"chunk-{time.time_ns():020d}-{os.getpid()}"
        tmp = self.dir / f"{name}.tmp.npz"
        np.savez(tmp, keys=np.asarray(keys), vecs=vecs, secs=secs)
        os.replace(tmp, self.dir / f"{name}.npz")
        for i, k in enumerate(keys):
            self.index[k] = self._rows + i
        self._rows += len(keys)
        self._pending.append((vecs, secs))

    def materialize(self) -> None:
        if self._pending:
            self.vecs = np.concatenate([self.vecs] + [v for v, _ in self._pending])
            self.secs = np.concatenate([self.secs] + [s for _, s in self._pending])
            self._pending = []


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()[:24]


def _fmt_time(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 5400 else f"{seconds / 60:.0f} min"


def embed_cached(embedder, texts: list[str], cache_dir: Path, tag: str, log=print,
                 max_chars: int = 2000, chunk: int | None = None, verify: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Embed texts, reusing and extending the on-disk cache.

    Returns (vectors, seconds): one vector and one embedding-time figure per text.

    Texts are clipped to ``max_chars`` first. The default (2,000 characters) is
    about the 512-token limit of the default model, so it drops little the model
    would have read anyway, but avoids tokenizing very long messages in full.
    New texts are embedded longest-first in length-sorted chunks: similar lengths
    share a batch, so short messages are not padded out to the longest one.
    """
    chunk = chunk or getattr(embedder, "chunk", 128)
    clipped = [(t[:max_chars] if t.strip() else "(empty)") for t in texts]
    keys = [_key(t) for t in clipped]
    cache = EmbedCache(cache_dir, f"{embedder.model_id}-c{max_chars}")

    todo: dict[str, str] = {}
    for k, t in zip(keys, clipped):
        if k not in cache.index and k not in todo:
            todo[k] = t
    log(f"  {tag}: {len(texts):,} records, {len(set(keys)):,} distinct, "
        f"{len(todo):,} to embed ({len(set(keys)) - len(todo):,} cached)")

    if todo:
        items = sorted(todo.items(), key=lambda kv: -len(kv[1]))
        total_chars = sum(len(t) for _, t in items) or 1
        done_chars, t0, last_log = 0, time.perf_counter(), 0.0
        for i in range(0, len(items), chunk):
            part = items[i:i + chunk]
            c0 = time.perf_counter()
            vecs = embedder.embed_docs([t for _, t in part])
            per = (time.perf_counter() - c0) / len(part)
            cache.append([k for k, _ in part], vecs, np.full(len(part), per, np.float32))
            done_chars += sum(len(t) for _, t in part)
            el = time.perf_counter() - t0
            if el - last_log > 20 or i + chunk >= len(items):
                last_log = el
                n = min(i + chunk, len(items))
                eta = el * (total_chars - done_chars) / done_chars
                log(f"  {tag}: {n:,}/{len(items):,} embedded ({n / el:.0f}/s so far), "
                    f"about {_fmt_time(eta)} left. Safe to stop; progress is saved.")
        cache.materialize()

    rows = np.fromiter((cache.index[k] for k in keys), dtype=np.int64, count=len(keys))
    if verify:
        _verify(embedder, cache, clipped, keys, set(todo), tag, verify, log)
    return cache.vecs[rows], cache.secs[rows].astype(np.float64)


def _verify(embedder, cache: "EmbedCache", clipped, keys, fresh: set, tag: str, n: int, log) -> None:
    """Re-embed a sample of texts that came from the cache and check they still match.

    A cache that has fallen out of step returns vectors that belong to other texts,
    which silently ruins every result, so this stops the run instead.
    """
    seen, sample = set(), []
    for k, t in zip(keys, clipped):
        if k not in fresh and k not in seen:
            seen.add(k); sample.append((k, t))
    if not sample:
        return
    rng = np.random.default_rng(0)
    pick = [sample[i] for i in sorted(rng.choice(len(sample), size=min(n, len(sample)), replace=False))]
    new = embedder.embed_docs([t for _, t in pick])
    old = cache.vecs[[cache.index[k] for k, _ in pick]]
    cos = np.sum(new * old, axis=1)
    bad = int((cos < 0.98).sum())
    if bad > max(1, len(pick) // 50):
        raise SystemExit(
            f"Embedding cache check FAILED for {tag}: {bad} of {len(pick)} re-embedded texts do not match their "
            f"cached vectors, so the cache in {cache.dir} is damaged and results would be wrong. "
            "Delete that folder and run again; it will re-embed.")
    log(f"  {tag}: cache check passed ({len(pick)} cached texts re-embedded, lowest similarity {cos.min():.4f})")
