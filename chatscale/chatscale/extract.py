"""LLM extraction of session summaries and attributed facts.

This is the slow, optional step. Results are appended to JSONL caches so a run
can stop and resume. Normal users never run it: they download a precomputed
bundle (see ``bundle.py``) made by someone who ran it once.

Works with any OpenAI-compatible chat endpoint, e.g. Ollama
(http://localhost:11434/v1), llama.cpp server, LM Studio, vLLM, or a hosted API.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .data import Pool, Session

PROMPT_VERSION = "v2"

# Small local models usually run with a 4K-8K context window, so long messages are
# clipped. Evidence is almost always in user turns, which are kept longer.
MAX_USER_CHARS = 1500
MAX_ASSISTANT_CHARS = 600
MAX_SESSION_CHARS = 12000

# Both prompts start with the same header and numbered conversation and put the
# task last. Small models follow an instruction better when it comes after the
# material, and a server that caches prompt prefixes (llama.cpp, Ollama) reuses
# the conversation it already processed for the summary when it gets the facts
# request.
HEADER = "Below is a conversation between a human user and an AI assistant. Messages are numbered.\n\n"

SUMMARY_TASK = (
    "\n\nTask: summarize the conversation above in 2 to 4 sentences. Cover the main topics and the key "
    "information, focusing on what the user mentioned or asked for.\n\nSummary:"
)

_FACT_RULES = (
    "Rules:\n"
    "- Write one fact per line in this form: [message number] fact\n"
    "- The message number is the number of the message the fact comes from.\n"
    "- Each fact is one complete sentence that makes sense on its own. Write \"The user\" or "
    "\"The assistant\", never \"I\" or \"you\". Keep names, numbers, places and dates.\n"
    "- Write at most 12 facts.\n"
)

EXAMPLE_FACTS = [
    "The user adopted a beagle named Pretzel in 2019.",
    "The user is planning a trip to Lisbon in May.",
    "The assistant recommended the Alfama district for a first visit to Lisbon.",
]

FACTS_TASKS = {
    # facts from both speakers (the default)
    "both": (
        "\n\nTask: list the facts from the conversation above that would be worth remembering later.\n"
        "Include:\n"
        "- what the user said about themselves: personal details, life events, experiences, plans, "
        "preferences, things they own, people they know\n"
        "- what the user asked for or is working on\n"
        "- specific answers, recommendations or names the assistant gave\n"
        + _FACT_RULES +
        "- Almost every conversation has at least a few facts. Write NONE only if it contains nothing specific.\n"
        "Example of the form:\n"
        f"[1] {EXAMPLE_FACTS[0]}\n[1] {EXAMPLE_FACTS[1]}\n[2] {EXAMPLE_FACTS[2]}\n\nFacts:"
    ),
    # facts about the user only, as in the LongMemEval paper
    "user": (
        "\n\nTask: list everything the user revealed about themselves in the conversation above.\n"
        "Include personal details, life events, experiences, plans, preferences, things they own and "
        "people they know, with any specific numbers, names, places and dates.\n"
        + _FACT_RULES +
        "- Write NONE only if the user shared nothing about themselves.\n"
        "Example of the form:\n"
        f"[1] {EXAMPLE_FACTS[0]}\n[1] {EXAMPLE_FACTS[1]}\n\nFacts:"
    ),
}
FACT_VARIANTS = list(FACTS_TASKS)


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + " [...]"


def render_dialogue(s: Session) -> str:
    lines, used = [], 0
    for i, t in enumerate(s.turns):
        limit = MAX_USER_CHARS if t.role == "user" else MAX_ASSISTANT_CHARS
        body = _clip(t.content.replace("\n", " "), limit)
        line = f"[{i + 1}] {t.role}: {body}"
        if used + len(line) > MAX_SESSION_CHARS:
            lines.append("(remaining messages omitted)")
            break
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


def summary_prompt(s: Session) -> str:
    return HEADER + render_dialogue(s) + SUMMARY_TASK


def facts_prompt(s: Session, variant: str = "both") -> str:
    return HEADER + render_dialogue(s) + FACTS_TASKS[variant]


def prompt_hash(variant: str = "both") -> str:
    text = HEADER + SUMMARY_TASK + FACTS_TASKS[variant] + PROMPT_VERSION
    return hashlib.sha1(text.encode()).hexdigest()[:8]


# ---------------------------------------------------------------- clients

class ChatClient:
    def __init__(self, endpoint: str, model: str, api_key: str | None = None, timeout: int = 600):
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def chat(self, messages: list[dict], max_tokens: int) -> str:
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0,
                           "max_tokens": max_tokens}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"].strip()
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")


class MockClient:
    """Rule-based stand-in for tests. Its output is NOT valid for results."""
    model = "mock"

    def chat(self, messages: list[dict], max_tokens: int) -> str:
        text = messages[-1]["content"]
        dialogue = text[len(HEADER):].split("\n\nTask:", 1)[0]
        turns = re.findall(r"^\[(\d+)\] (user|assistant): (.*)$", dialogue, flags=re.M)
        if text.endswith("Facts:"):
            lines = []
            for n, _, body in turns:
                for sent in re.split(r"(?<=[.!?])\s+", body):
                    if re.search(r"\b(I|I'm|I've|my|My)\b", sent) and len(sent) > 15:
                        lines.append(f"[{n}] {sent[:200]}")
            return "\n".join(lines[:12]) or "NONE"
        return " ".join(body for _, role, body in turns if role == "user")[:400]


# ---------------------------------------------------------------- parsing

_FACT_LINE = re.compile(r"^(?:[-*•]\s*|\d+[.)]\s+)?\[\s*(?:message\s*)?(\d+)\s*\]\s*[:\-–]?\s*(.+)$", re.I)
_EXAMPLES = {e.lower() for e in EXAMPLE_FACTS}


def parse_facts(raw: str, n_turns: int, roles: list[str] | None = None) -> list[dict]:
    """Parse the model's reply into [{"fact", "turn", "speaker"}].

    Expected form is one ``[message number] fact`` per line. A JSON list of
    objects is also accepted. ``turn`` is a 0-based index, or None when the model
    gave no valid message number. ``speaker`` comes from that message's role.
    """
    text = raw.replace("```json", "").replace("```", "").strip()

    items: list[tuple[object, str, object]] | None = None
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start:end + 1])
            if isinstance(data, list) and all(isinstance(x, (dict, str)) for x in data):
                items = [(None, x, None) if isinstance(x, str)
                         else (x.get("turn"), str(x.get("fact", "")), x.get("speaker")) for x in data]
        except json.JSONDecodeError:
            pass
    if items is None:
        items = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.upper().strip(".") == "NONE" or line.endswith(":"):
                continue
            m = _FACT_LINE.match(line)
            if m:
                items.append((m.group(1), m.group(2), None))
            else:
                items.append((None, re.sub(r"^(?:[-*•]\s*|\d+[.)]\s+)", "", line), None))

    facts = []
    for turn, fact, said_by in items:
        fact = fact.strip()
        if len(fact) < 8 or fact.lower() in _EXAMPLES:      # noise, or the prompt's own example echoed back
            continue
        try:
            turn = int(turn) - 1                             # prompts number messages from 1
            if not 0 <= turn < n_turns:
                turn = None
        except (TypeError, ValueError):
            turn = None
        speaker = roles[turn] if (roles and turn is not None) else said_by
        if speaker not in ("user", "assistant"):
            speaker = None
        facts.append({"fact": fact, "turn": turn, "speaker": speaker})
    return facts


# ---------------------------------------------------------------- driver

def _load_done(path: Path) -> set[str]:
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["session"])
                except (json.JSONDecodeError, KeyError):
                    pass   # partial last line from an interrupted run
    return done


def extract_facts(client, s: Session, variant: str = "both") -> tuple[list[dict], str]:
    raw = client.chat([{"role": "user", "content": facts_prompt(s, variant)}], 700)
    return parse_facts(raw, len(s.turns), [t.role for t in s.turns]), raw


def extract_one(client, s: Session, variant: str = "both") -> tuple[dict, dict]:
    t0 = time.perf_counter()
    summary = client.chat([{"role": "user", "content": summary_prompt(s)}], 300)
    t1 = time.perf_counter()
    facts, raw = extract_facts(client, s, variant)
    t2 = time.perf_counter()
    return (
        {"session": s.key, "summary": summary, "seconds": round(t1 - t0, 3)},
        {"session": s.key, "facts": facts, "raw": raw, "seconds": round(t2 - t1, 3)},
    )


def _ensure_trailing_newline(path: Path) -> None:
    """A run killed mid-write can leave a partial last line; keep it from merging with the next record."""
    if path.exists() and path.stat().st_size:
        with path.open("rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")


def _set_aside_if_stale(out_dir: Path, model: str, variant: str, log) -> None:
    """Extractions made with another model or prompt must not be mixed with new ones."""
    meta_path = out_dir / "extraction_meta.json"
    if not meta_path.exists():
        return
    try:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    if old.get("model") == model and old.get("prompt_hash") == prompt_hash(variant):
        return
    tag = f"old-{old.get('prompt_hash', 'unknown')}"
    moved = 0
    for name in ("summaries.jsonl", "facts.jsonl"):
        f = out_dir / name
        if f.exists() and f.stat().st_size:
            f.replace(out_dir / f"{tag}-{name}")
            moved += 1
    if moved:
        log(f"existing extractions used a different model or prompt; set aside as {tag}-*.jsonl and starting fresh")


def run_extraction(pool: Pool, keys: list[str], out_dir: Path, client, workers: int = 1, log=print,
                   max_consecutive_failures: int = 20, max_sessions: int | None = None,
                   variant: str = "both") -> int:
    """Extract every session in ``keys`` that is not done yet. Returns how many failed.

    Each finished session is written and flushed at once, so stopping loses only
    the requests in flight. A request that keeps failing is skipped and retried on
    the next run; many failures in a row mean the server is down, so the run stops.
    """
    from .system import hardware_info

    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path, fact_path = out_dir / "summaries.jsonl", out_dir / "facts.jsonl"
    model = getattr(client, "model", "?")
    _set_aside_if_stale(out_dir, model, variant, log)
    _ensure_trailing_newline(sum_path); _ensure_trailing_newline(fact_path)
    done = _load_done(sum_path) & _load_done(fact_path)
    todo = [k for k in keys if k not in done]
    log(f"{len(keys) - len(todo):,} sessions already extracted, {len(todo):,} to go")
    if max_sessions is not None:
        todo = todo[:max_sessions]
        log(f"this run is limited to {len(todo):,} sessions (--max-sessions)")

    meta = {"model": model, "prompt_version": PROMPT_VERSION, "facts_variant": variant,
            "prompt_hash": prompt_hash(variant), "dataset_hash": pool.dataset_hash,
            "workers": workers, "hardware": hardware_info(),
            "note": "seconds per session are wall time per request on this hardware, "
                    "measured while `workers` requests ran at once"}
    (out_dir / "extraction_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not todo:
        return 0

    started, ok, failed, streak = time.time(), 0, 0, 0
    ex = ThreadPoolExecutor(workers)
    try:
        with sum_path.open("a", encoding="utf-8") as fs, fact_path.open("a", encoding="utf-8") as ff:
            futures = {ex.submit(extract_one, client, pool.sessions[k], variant): k for k in todo}
            for fut in as_completed(futures):
                try:
                    srec, frec = fut.result()
                except Exception as e:                      # network/server error after retries
                    failed += 1; streak += 1
                    log(f"  failed on session {futures[fut]}: {type(e).__name__}: {e}")
                    if streak >= max_consecutive_failures:
                        raise SystemExit(f"{streak} requests failed in a row; is the model server still running? "
                                         "Progress is saved. Fix the server and rerun the same command.")
                    continue
                streak = 0; ok += 1
                fs.write(json.dumps(srec) + "\n"); fs.flush()
                ff.write(json.dumps(frec) + "\n"); ff.flush()
                if ok % 25 == 0 or ok + failed == len(todo):
                    rate = ok / max(time.time() - started, 1e-9)
                    left = (len(todo) - ok - failed) / rate
                    log(f"  {ok:,}/{len(todo):,} sessions  ({rate * 60:.0f}/min, about "
                        f"{left / 3600:.1f} h left). Safe to stop; progress is saved.")
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    if failed:
        log(f"{failed:,} sessions failed and were skipped. Rerun the same command to retry them.")
    return failed


def load_extractions(ext_dir: Path) -> tuple[dict[str, dict], dict[str, dict], dict]:
    summaries, facts = {}, {}
    for name, target in (("summaries.jsonl", summaries), ("facts.jsonl", facts)):
        with (ext_dir / name).open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    target[r["session"]] = r
                except (json.JSONDecodeError, KeyError):
                    pass   # blank or partial line from an interrupted run
    meta_path = ext_dir / "extraction_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return summaries, facts, meta
