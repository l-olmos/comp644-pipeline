"""Build per-question chat histories at controlled sizes.

A history of N messages is the question's evidence sessions plus the shortest
prefix of a fixed random order of filler sessions that brings the total to at
least N messages. Because every size uses a prefix of the same order, histories
are nested: 1K is contained in 10K, which is contained in 50K, and so on. Only
the evidence is guaranteed to be present at every size; everything else is filler.

Two filler modes:

shared (default)   every question uses the same filler order. All questions at
                   size N share one set of filler sessions, so only about N
                   messages (plus evidence) ever need embedding or extraction.
per-question       every question gets its own order (seeded by question id).
                   More varied, but together the histories cover almost the
                   whole pool, so preprocessing costs far more.
"""
from __future__ import annotations

import hashlib
import random

from .data import Pool, Question

FILLER_MODES = ["shared", "per-question"]


def _rng_for(tag: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{tag}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def filler_order(pool: Pool, q: Question, seed: int, mode: str) -> list[str]:
    order = list(pool.filler_keys)
    _rng_for(q.qid if mode == "per-question" else "shared", seed).shuffle(order)
    return order


def build_histories(pool: Pool, q: Question, sizes: list[int], seed: int = 0,
                    mode: str = "shared", order: list[str] | None = None) -> dict[int, list[str]]:
    """Return {size: [session keys]} for one question. Sizes count messages."""
    if order is None:
        order = filler_order(pool, q, seed, mode)

    out: dict[int, list[str]] = {}
    keys = list(q.evidence_keys)
    total = sum(pool.sessions[k].n_messages for k in keys)
    i = 0
    for size in sorted(sizes):
        while total < size and i < len(order):
            k = order[i]
            keys.append(k)
            total += pool.sessions[k].n_messages
            i += 1
        if total < size:
            raise ValueError(
                f"Filler pool too small for {size:,} messages "
                f"(pool has {pool.filler_messages:,} filler messages). "
                "Add longmemeval_m.json with --data, or use smaller --sizes."
            )
        out[size] = list(keys)
    return out


def build_all(pool: Pool, questions: list[Question], sizes: list[int], seed: int, mode: str) -> dict[str, dict[int, list[str]]]:
    shared = filler_order(pool, questions[0], seed, "shared") if mode == "shared" and questions else None
    return {q.qid: build_histories(pool, q, sizes, seed, mode, order=shared) for q in questions}
