"""Import the summaries and user facts released by the LongMemEval authors.

The LongMemEval repository links a download of the "key expansion" outputs the
paper used: session summaries and user facts written by Llama 3.1 8B for every
session in the benchmark. Importing them replaces the slow LLM extraction step.

Format of the released files (from the repository's code): each is a JSON
object. Session-level files map a session id to a summary string or a list of
facts. Turn-level fact files map ``<session id>_<turn number>`` to a list of
facts for that user message. Session ids have any ``answer_`` or ``noans_``
prefix removed. The file name says which kind it is (``session-summ``,
``turn-userfact``, ``session-userfact``).
"""
from __future__ import annotations

import json
import tarfile
import zipfile
from pathlib import Path

from .data import Pool
from .system import hardware_info

KINDS = ["session-summ", "turn-userfact", "session-userfact"]
SOURCE_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct (LongMemEval release)"


def _iter_json(src: Path):
    if src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            for name in z.namelist():
                if name.lower().endswith(".json") and not name.startswith("__MACOSX"):
                    yield name, z.read(name)
    elif src.is_file() and tarfile.is_tarfile(src):
        with tarfile.open(src) as t:
            for m in t.getmembers():
                if m.isfile() and m.name.lower().endswith(".json") and "__MACOSX" not in m.name:
                    yield m.name, t.extractfile(m).read()
    elif src.is_dir():
        for f in sorted(src.rglob("*.json")):
            yield str(f.relative_to(src)), f.read_bytes()
    elif src.is_file():
        yield src.name, src.read_bytes()
    else:
        raise SystemExit(f"{src} not found")


def load_expansions(src: Path, log=print) -> dict[str, dict]:
    found: dict[str, dict] = {k: {} for k in KINDS}
    for name, blob in _iter_json(src):
        kind = next((k for k in KINDS if k in name), None)
        if kind is None:
            continue
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            log(f"  skipped {name}: not valid JSON")
            continue
        if isinstance(data, dict):
            found[kind].update(data)
            log(f"  {name}: {len(data):,} {kind} entries")
    return found


def _as_list(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):                      # a list stored as a JSON string
            try:
                return _as_list(json.loads(s))
            except json.JSONDecodeError:
                pass
        return [s] if s else []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return []


def release_id(pool_key: str) -> str:
    return pool_key.split("#")[0].replace("answer_", "").replace("noans_", "")


def import_expansions(pool: Pool, src: Path, out_dir: Path, force: bool = False, log=print) -> dict:
    exp = load_expansions(src, log)
    summ, turn_facts, sess_facts = exp["session-summ"], exp["turn-userfact"], exp["session-userfact"]
    if not summ and not turn_facts and not sess_facts:
        raise SystemExit(f"no session-summ / turn-userfact / session-userfact JSON files found in {src}")
    use_turn = bool(turn_facts)

    evidence = {k for q in pool.questions for k in q.evidence_keys}
    stats = {"sessions": 0, "with_summary": 0, "with_fact_entry": 0, "facts": 0,
             "evidence": 0, "evidence_with_summary": 0, "evidence_with_facts": 0}
    sum_rows, fact_rows = [], []
    for key, s in pool.sessions.items():
        rid = release_id(key)
        summary = " ".join(_as_list(summ.get(rid)))
        facts, has_entry = [], False
        if use_turn:
            for i, t in enumerate(s.turns):
                tk = f"{rid}_{i + 1}"
                if t.role == "user" and tk in turn_facts:
                    has_entry = True
                    facts += [{"fact": f, "turn": i, "speaker": "user"} for f in _as_list(turn_facts[tk])]
        elif rid in sess_facts:
            has_entry = True
            facts = [{"fact": f, "turn": None, "speaker": "user"} for f in _as_list(sess_facts[rid])]

        stats["sessions"] += 1
        stats["with_summary"] += bool(summary)
        stats["with_fact_entry"] += has_entry
        stats["facts"] += len(facts)
        if key in evidence:
            stats["evidence"] += 1
            stats["evidence_with_summary"] += bool(summary)
            stats["evidence_with_facts"] += bool(facts)
        sum_rows.append({"session": key, "summary": summary, "seconds": 0.0, "missing": not summary})
        fact_rows.append({"session": key, "facts": facts, "seconds": 0.0, "missing": not has_entry})

    covered = {r["session"] for r, fr in zip(sum_rows, fact_rows) if not r["missing"] and not fr["missing"]}
    stats["questions"] = len(pool.questions)
    stats["questions_fully_covered"] = sum(all(k in covered for k in q.evidence_keys) for q in pool.questions)
    n = stats["sessions"]
    log(f"sessions in this dataset:      {n:,}")
    log(f"  with a released summary:     {stats['with_summary']:,} ({stats['with_summary'] / n:.1%})")
    log(f"  with released fact entries:  {stats['with_fact_entry']:,} ({stats['with_fact_entry'] / n:.1%})")
    log(f"evidence sessions:             {stats['evidence']:,}, "
        f"{stats['evidence_with_summary']:,} with a summary, {stats['evidence_with_facts']:,} with at least one fact")
    log(f"questions whose evidence sessions all have a summary and facts: "
        f"{stats['questions_fully_covered']} of {stats['questions']} (only these are scored, so formats stay comparable)")
    log(f"facts imported:                {stats['facts']:,} "
        f"({'attributed to user messages' if use_turn else 'session-level, no message attribution'})")

    coverage = min(stats["with_summary"], stats["with_fact_entry"]) / n
    if coverage < 0.9 and not force:
        raise SystemExit(
            f"only {coverage:.0%} of this dataset's sessions are covered by the release, so it does not match "
            "this dataset file well. Nothing was written. Use --force to import anyway "
            "(sessions without an entry get an empty summary and no facts).")

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summaries.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in sum_rows)
    with (out_dir / "facts.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in fact_rows)
    meta = {"model": SOURCE_MODEL, "source": "LongMemEval released key-expansion outputs",
            "prompt_version": "longmemeval-release", "prompt_hash": "lme-release",
            "facts_variant": "user-turn" if use_turn else "user-session",
            "dataset_hash": pool.dataset_hash, "coverage": stats, "hardware": hardware_info(),
            "note": "extraction time is not known for imported data, so extract_s is 0; "
                    "sessions without a released entry have an empty summary and no facts"}
    (out_dir / "extraction_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"wrote {out_dir}. Ready for `chatscale run`.")
    return stats
