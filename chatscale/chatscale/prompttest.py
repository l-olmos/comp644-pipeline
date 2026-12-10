"""Try the fact-extraction prompts on a small sample before a long extraction run.

Runs each prompt variant on the same sessions (half evidence sessions spread
over the question types, half filler) and reports whether the facts point back
to the labeled evidence messages. Nothing is written to the extraction files.
"""
from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from .archive import filler_order
from .data import Pool
from .extract import FACT_VARIANTS, extract_facts


def pick_sessions(pool: Pool, n: int, seed: int) -> tuple[list[str], list[str], dict[str, set[int]]]:
    """Return (evidence session keys, filler session keys, {evidence key: evidence turn indexes})."""
    by_type = defaultdict(list)
    for q in pool.questions:
        if q.evidence_turns:
            by_type[q.qtype].append(q)
    ev_turns: dict[str, set[int]] = {}
    want, depth = n // 2, 0
    while len(ev_turns) < want and depth < max((len(v) for v in by_type.values()), default=0):
        for qtype in sorted(by_type):
            if depth < len(by_type[qtype]) and len(ev_turns) < want:
                q = by_type[qtype][depth]
                key = q.evidence_turns[0][0]
                ev_turns.setdefault(key, set()).update(i for k, i in q.evidence_turns if k == key)
        depth += 1
    filler = filler_order(pool, pool.questions[0], seed, "shared")[:n - len(ev_turns)]
    return list(ev_turns), filler, ev_turns


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b:.0%})" if b else "n/a"


def run_prompt_test(pool: Pool, client, n: int = 24, workers: int = 4, seed: int = 0,
                    variants: list[str] | None = None, log=print) -> dict:
    variants = variants or FACT_VARIANTS
    ev_keys, filler_keys, ev_turns = pick_sessions(pool, n, seed)
    keys = ev_keys + filler_keys
    log(f"testing {len(variants)} prompt variants on {len(ev_keys)} evidence and {len(filler_keys)} filler sessions")
    results = {}

    for variant in variants:
        def one(k):
            t0 = time.perf_counter()
            facts, raw = extract_facts(client, pool.sessions[k], variant)
            return k, facts, raw, time.perf_counter() - t0

        t0 = time.perf_counter()
        with ThreadPoolExecutor(workers) as ex:
            out = {k: (facts, raw, secs) for k, facts, raw, secs in ex.map(one, keys)}
        wall = time.perf_counter() - t0

        all_facts = [f for k in keys for f in out[k][0]]
        cited = {"user": [0, 0], "assistant": [0, 0]}
        for k in ev_keys:
            got = {f["turn"] for f in out[k][0]}
            for i in ev_turns[k]:
                role = pool.sessions[k].turns[i].role
                cited[role][1] += 1
                cited[role][0] += i in got
        res = {
            "evidence_with_facts": sum(bool(out[k][0]) for k in ev_keys), "n_evidence": len(ev_keys),
            "filler_with_facts": sum(bool(out[k][0]) for k in filler_keys), "n_filler": len(filler_keys),
            "facts_per_evidence": sum(len(out[k][0]) for k in ev_keys) / max(len(ev_keys), 1),
            "facts_per_filler": sum(len(out[k][0]) for k in filler_keys) / max(len(filler_keys), 1),
            "valid_turn": sum(f["turn"] is not None for f in all_facts), "n_facts": len(all_facts),
            "cited": cited, "sessions_per_min": len(keys) / wall * 60,
        }
        results[variant] = res

        log(f"\n===== variant: {variant} =====")
        log(f"evidence sessions with facts:        {_pct(res['evidence_with_facts'], res['n_evidence'])}")
        log(f"filler sessions with facts:          {_pct(res['filler_with_facts'], res['n_filler'])}")
        log(f"facts per session:                   evidence {res['facts_per_evidence']:.1f}, filler {res['facts_per_filler']:.1f}")
        log(f"facts with a valid message number:   {_pct(res['valid_turn'], res['n_facts'])}")
        log(f"evidence messages cited (user):      {_pct(*cited['user'])}")
        log(f"evidence messages cited (assistant): {_pct(*cited['assistant'])}")
        log(f"speed (facts only):                  {res['sessions_per_min']:.0f} sessions/min")
        for k in ev_keys[:2]:
            s = pool.sessions[k]
            log(f"\n  evidence session {k}")
            for i in sorted(ev_turns[k])[:2]:
                log(f"    evidence [{i + 1}] {s.turns[i].role}: {s.turns[i].content[:220]!r}")
            for f in out[k][0][:8]:
                log(f"    fact [{'?' if f['turn'] is None else f['turn'] + 1}] {f['fact'][:200]}")
            if not out[k][0]:
                log(f"    no facts; raw reply was {out[k][1][:200]!r}")
        if filler_keys:
            k = filler_keys[0]
            log(f"\n  filler session {k}")
            for f in out[k][0][:5]:
                log(f"    fact [{'?' if f['turn'] is None else f['turn'] + 1}] {f['fact'][:200]}")
            if not out[k][0]:
                log(f"    no facts; raw reply was {out[k][1][:200]!r}")
    return results
