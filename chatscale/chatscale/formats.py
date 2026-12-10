"""The four memory formats, each turned into a table of searchable records.

raw      one record per message. Points to the exact turn.
summary  one record per session. Points only to the session.
facts    one record per extracted fact. Points to the turn the model cited, if valid.
hybrid   raw messages plus facts as extra search keys; results are collapsed to
         unique source turns, so what comes back is always original text.
         (LongMemEval's "fact-augmented key expansion".)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import Pool

FORMATS = ["raw", "summary", "facts", "hybrid"]


@dataclass
class Records:
    name: str
    texts: list[str]
    session: list[str]              # pool key per record
    turn: np.ndarray                # turn index per record, -1 = session-level only
    by_session: dict[str, np.ndarray] = field(default_factory=dict)
    extract_seconds: dict[str, float] = field(default_factory=dict)   # per session
    vectors: np.ndarray | None = None

    def finalize(self) -> "Records":
        tmp: dict[str, list[int]] = {}
        for i, s in enumerate(self.session):
            tmp.setdefault(s, []).append(i)
        self.by_session = {s: np.asarray(v, dtype=np.int64) for s, v in tmp.items()}
        self.text_bytes = np.fromiter((len(t.encode()) for t in self.texts), dtype=np.int64, count=len(self.texts))
        return self


def build_raw(pool: Pool, keys: list[str], roles: str) -> Records:
    texts, sess, turns = [], [], []
    for k in keys:
        for i, t in enumerate(pool.sessions[k].turns):
            if roles == "user" and t.role != "user":
                continue
            texts.append(t.content); sess.append(k); turns.append(i)
    return Records("raw", texts, sess, np.asarray(turns, dtype=np.int64)).finalize()


def build_summary(keys: list[str], summaries: dict[str, dict]) -> Records:
    texts, sess, secs = [], [], {}
    for k in keys:
        rec = summaries[k]
        texts.append(rec["summary"] or "(empty summary)"); sess.append(k)
        secs[k] = rec.get("seconds", 0.0)
    r = Records("summary", texts, sess, np.full(len(texts), -1, dtype=np.int64), extract_seconds=secs)
    return r.finalize()


def build_facts(keys: list[str], facts: dict[str, dict]) -> Records:
    texts, sess, turns, secs = [], [], [], {}
    for k in keys:
        rec = facts[k]
        secs[k] = rec.get("seconds", 0.0)
        for f in rec["facts"]:
            texts.append(f["fact"]); sess.append(k)
            turns.append(-1 if f.get("turn") is None else int(f["turn"]))
    r = Records("facts", texts, sess, np.asarray(turns, dtype=np.int64), extract_seconds=secs)
    return r.finalize()


def build_hybrid(raw: Records, facts: Records) -> Records:
    keep = facts.turn >= 0                      # a fact key must point to a real turn
    texts = raw.texts + [t for t, ok in zip(facts.texts, keep) if ok]
    sess = raw.session + [s for s, ok in zip(facts.session, keep) if ok]
    turns = np.concatenate([raw.turn, facts.turn[keep]])
    r = Records("hybrid", texts, sess, turns, extract_seconds=dict(facts.extract_seconds))
    r.finalize()
    if raw.vectors is not None and facts.vectors is not None:
        r.vectors = np.concatenate([raw.vectors, facts.vectors[keep]])
    return r
