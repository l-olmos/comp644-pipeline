"""Load LongMemEval files and build one shared pool of chat sessions.

LongMemEval gives every question its own haystack (~40 sessions in _S, ~500 in _M).
We pool every session across all questions so that we can build histories of any
size. A session counts as *evidence* for a question when its id is in that
question's ``answer_session_ids``. Evidence sessions are never reused as filler for
other questions, because they describe a specific simulated user and would plant
conflicting personal facts in someone else's history.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Turn:
    role: str
    content: str
    has_answer: bool = False


@dataclass
class Session:
    key: str            # unique key in the pool (usually the LongMemEval session id)
    date: str
    turns: list[Turn]

    @property
    def n_messages(self) -> int:
        return len(self.turns)


@dataclass
class Question:
    qid: str
    qtype: str
    question: str
    answer: str
    question_date: str
    evidence_keys: list[str]        # pool keys of this question's evidence sessions
    # evidence turns as (session_key, turn_index)
    evidence_turns: list[tuple[str, int]] = field(default_factory=list)


FILLER_SOURCES = ["all", "generic"]
GENERIC_PREFIXES = ("sharegpt", "ultrachat")


@dataclass
class Pool:
    sessions: dict[str, Session]
    filler_keys: list[str]          # sorted, deterministic
    questions: list[Question]
    source_files: list[str]
    dataset_hash: str
    filler_source: str = "all"

    def restrict_filler(self, source: str) -> "Pool":
        """generic: use only ShareGPT/UltraChat sessions as filler, no simulated personal sessions.

        LongMemEval's simulated personal sessions come from many different simulated users, so
        pooling them puts many people's parallel personal facts into one history. Generic filler
        keeps every history to one person's facts plus impersonal chats.
        """
        if source == "generic":
            self.filler_keys = [k for k in self.filler_keys if k.lower().startswith(GENERIC_PREFIXES)]
        elif source != "all":
            raise ValueError(f"unknown filler source {source!r}")
        self.filler_source = source
        return self

    @property
    def filler_messages(self) -> int:
        return sum(self.sessions[k].n_messages for k in self.filler_keys)


def _hash_turns(turns: list[dict]) -> str:
    h = hashlib.sha1()
    for t in turns:
        h.update(t["role"].encode())
        h.update(b"\0")
        h.update(t["content"].encode())
        h.update(b"\1")
    return h.hexdigest()[:10]


def load_pool(paths: list[str | Path], include_abstention: bool = False) -> Pool:
    sessions: dict[str, Session] = {}
    content_hash: dict[str, str] = {}
    evidence_keys_all: set[str] = set()
    questions: list[Question] = []
    file_hasher = hashlib.sha1()

    def add_session(sid: str, date: str, turns: list[dict]) -> str:
        """Insert a session, return its pool key (disambiguating id collisions)."""
        h = _hash_turns(turns)
        key = sid
        if key in content_hash and content_hash[key] != h:
            key = f"{sid}#{h}"
        if key not in sessions:
            sessions[key] = Session(
                key=key,
                date=date,
                turns=[Turn(t["role"], t["content"], bool(t.get("has_answer", False))) for t in turns],
            )
            content_hash[key] = h
        return key

    for path in paths:
        raw = Path(path).read_bytes()
        file_hasher.update(raw)
        entries = json.loads(raw)
        for e in entries:
            is_abs = e["question_id"].endswith("_abs")
            answer_ids = set(e.get("answer_session_ids", []))
            ev_keys: list[str] = []
            ev_turns: list[tuple[str, int]] = []
            for sid, date, turns in zip(e["haystack_session_ids"], e["haystack_dates"], e["haystack_sessions"]):
                key = add_session(sid, date, turns)
                if sid in answer_ids:
                    ev_keys.append(key)
                    evidence_keys_all.add(key)
                    for i, t in enumerate(turns):
                        if t.get("has_answer"):
                            ev_turns.append((key, i))
            if is_abs and not include_abstention:
                continue
            if not ev_keys:
                continue
            questions.append(Question(
                qid=e["question_id"], qtype=e["question_type"], question=e["question"],
                answer=str(e["answer"]), question_date=e["question_date"],
                evidence_keys=ev_keys, evidence_turns=ev_turns,
            ))

    filler = sorted(k for k in sessions if k not in evidence_keys_all and "answer" not in k)
    return Pool(
        sessions=sessions, filler_keys=filler, questions=questions,
        source_files=[str(p) for p in paths], dataset_hash=file_hasher.hexdigest()[:12],
    )
