"""Slow learner v1: a small scorer that lives through the archive in date order.

It learns only from the archive itself (no labels, no LLM) and sits on top of the
frozen bge-small vectors that chatscale already caches:

    q' = q + Wq q          (question side)
    m' = m + Wm m          (message side)
    score = q' . m'

Both matrices start at zero, so an untrained learner IS plain (flat) search, and
weight decay keeps pulling it back there. Training uses pairs taken from the
archive, in the order the archive was written (session dates):

    reply   a user message -> the assistant reply that followed it
    near    a message -> another message at most --window turns away in the same session

Each pair says "the second message is what the first one should find". Other
pairs in the same batch serve as the things it should not find (in-batch
negatives, InfoNCE). With replay, every step mixes new pairs with a sample of
older ones, so old material keeps being rehearsed as new material arrives.

Controls (same code, one change each):
    shuffled-order   pairs in random order instead of date order
    no-replay        only new pairs each step
    shuffled-pairs   every anchor gets a random message instead of its real partner:
                     if this still "helps", the gain is not from the signals
                     (e.g. it is from learning what kind of text tends to be relevant)

Learning rate is chosen per run on held-out pairs from filler sessions only (never
on benchmark questions). The learner is trained once per archive size on the whole
archive at that size: the shared filler plus every benchmark question's evidence
sessions. Each question is then scored on its own history, exactly as `run` does.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .archive import build_all
from .data import Pool
from .embed import embed_cached
from .formats import Records, build_raw
from .run import _rank
from .strategies import _mcnemar_p, _write_csv
from .system import hardware_info, peak_rss_mb
from .updates import _when

KU = "knowledge-update"


@dataclass
class Variant:
    name: str
    signals: tuple[str, ...] = ("reply", "near")
    order: str = "date"            # date | shuffled
    replay: bool = True
    shuffle_pairs: bool = False


VARIANTS = {
    "learner": Variant("learner"),
    "reply-only": Variant("reply-only", signals=("reply",)),
    "near-only": Variant("near-only", signals=("near",)),
    "shuffled-order": Variant("shuffled-order", order="shuffled"),
    "no-replay": Variant("no-replay", replay=False),
    "shuffled-pairs": Variant("shuffled-pairs", shuffle_pairs=True),
}
DEFAULT_VARIANTS = "learner,shuffled-pairs,no-replay,reply-only,near-only,shuffled-order"


# ---------------------------------------------------------------- pairs

def archive_order(pool: Pool, keys) -> list[str]:
    """Sessions in the order they were written (date, then key for ties)."""
    return sorted(keys, key=lambda k: (_when(pool.sessions[k].date), k))


def make_pairs(pool: Pool, rec: Records, ordered: list[str], signals, window: int = 2):
    """(anchor record, positive record, session position) for every training pair, in archive order."""
    a, p, pos = [], [], []
    for si, k in enumerate(ordered):
        idx = rec.by_session.get(k)
        if idx is None or len(idx) < 2:
            continue
        turns = pool.sessions[k].turns
        n = len(idx)
        for i in range(n):
            if "reply" in signals and i + 1 < n and turns[i].role == "user" and turns[i + 1].role == "assistant":
                a.append(idx[i]); p.append(idx[i + 1]); pos.append(si)
            if "near" in signals:
                for j in range(max(0, i - window), min(n, i + window + 1)):
                    if j != i and not ("reply" in signals and j == i + 1 and turns[i].role == "user"
                                       and turns[j].role == "assistant"):
                        a.append(idx[i]); p.append(idx[j]); pos.append(si)
    return np.asarray(a, np.int64), np.asarray(p, np.int64), np.asarray(pos, np.int64)


# ---------------------------------------------------------------- model

class Adapter:
    def __init__(self, dim: int):
        self.Wq = np.zeros((dim, dim), np.float32)
        self.Wm = np.zeros((dim, dim), np.float32)

    def q(self, X: np.ndarray) -> np.ndarray:
        return X + X @ self.Wq.T

    def m(self, X: np.ndarray) -> np.ndarray:
        return X + X @ self.Wm.T

    def state(self) -> dict:
        return {"Wq": self.Wq, "Wm": self.Wm}


def _step_grads(ad: Adapter, A: np.ndarray, P: np.ndarray, tau: float, groups: np.ndarray | None = None):
    """InfoNCE loss and gradients for one batch (anchors A find positives P; other rows are negatives).

    Rows from the same session (same ``groups`` value) are not used as each other's negatives:
    a message's neighbours are all valid partners, so treating them as wrong answers would
    teach the learner to tell turn offsets apart instead of what belongs together.
    """
    Qa, Mp = ad.q(A), ad.m(P)
    S = (Qa @ Mp.T) / tau
    if groups is not None:
        same = groups[:, None] == groups[None, :]
        np.fill_diagonal(same, False)
        S[same] = -np.inf
    S -= S.max(axis=1, keepdims=True)
    E = np.exp(S)
    prob = E / E.sum(axis=1, keepdims=True)
    B = len(A)
    loss = float(-np.log(np.clip(np.diag(prob), 1e-12, None)).mean())
    G = prob
    G[np.arange(B), np.arange(B)] -= 1.0
    G /= B * tau
    dQa, dMp = G @ Mp, G.T @ Qa
    return loss, dQa.T @ A, dMp.T @ P


class _Adam:
    def __init__(self, shapes, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.wd, self.b1, self.b2, self.eps, self.t = lr, wd, b1, b2, eps, 0
        self.m = [np.zeros(s, np.float32) for s in shapes]
        self.v = [np.zeros(s, np.float32) for s in shapes]

    def step(self, params, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for P, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            P -= self.lr * ((m / c1) / (np.sqrt(v / c2) + self.eps) + self.wd * P)   # decoupled decay -> flat


def train(V: np.ndarray, a: np.ndarray, p: np.ndarray, variant: Variant, *, lr: float, wd: float,
          tau: float, batch: int, new_per_step: int, seed: int, val=None, log=None,
          groups: np.ndarray | None = None) -> tuple[Adapter, list[dict]]:
    """One pass through the pairs in archive order (or shuffled), with replay of everything seen so far."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(a))
    if variant.order == "shuffled":
        rng.shuffle(order)
    a, p = a[order], p[order]
    if variant.shuffle_pairs:
        p = p[rng.permutation(len(p))]
    ad = Adapter(V.shape[1])
    opt = _Adam([ad.Wq.shape, ad.Wm.shape], lr, wd)
    curve, losses = [], []
    n_steps = max(1, int(np.ceil(len(a) / new_per_step)))
    marks = set(np.linspace(0, n_steps - 1, 6).round().astype(int).tolist())
    for s in range(n_steps):
        lo, hi = s * new_per_step, min(len(a), (s + 1) * new_per_step)
        sel = np.arange(lo, hi)
        if variant.replay and lo > 0 and batch > len(sel):
            sel = np.concatenate([sel, rng.integers(0, lo, batch - len(sel))])
        loss, gq, gm = _step_grads(ad, V[a[sel]], V[p[sel]], tau, None if groups is None else groups[a[sel]])
        opt.step([ad.Wq, ad.Wm], [gq, gm])
        losses.append(loss)
        if s in marks:
            pt = {"step": s + 1, "of": n_steps, "train_loss": round(float(np.mean(losses[-50:])), 4)}
            if val is not None:
                pt["val_r1"] = val_recall(ad, V, *val, groups=groups)
            curve.append(pt)
            if log:
                log(f"    step {s + 1:,}/{n_steps:,}  " + "  ".join(f"{k} {v}" for k, v in pt.items()
                                                                  if k not in ("step", "of")))
    return ad, curve


def val_recall(ad: Adapter | None, V, a, p, groups: np.ndarray | None = None, n_cand: int = 1000) -> float:
    """Held-out pairs: how often an anchor's own partner is the top match among n_cand partners
    (partners from the anchor's own session other than its own are left out, as in training)."""
    hits, total = 0, 0
    for i in range(0, len(a), n_cand):
        A, P = V[a[i:i + n_cand]], V[p[i:i + n_cand]]
        if len(A) < 50:
            break
        S = (ad.q(A) @ ad.m(P).T) if ad is not None else A @ P.T
        if groups is not None:
            g = groups[a[i:i + n_cand]]
            same = g[:, None] == g[None, :]
            np.fill_diagonal(same, False)
            S[same] = -np.inf
        hits += int((S.argmax(axis=1) == np.arange(len(A))).sum()); total += len(A)
    return round(hits / max(total, 1), 4)


# ---------------------------------------------------------------- question vectors

def query_vectors(embedder, questions, cache_dir: Path, log=print) -> np.ndarray:
    """Embed the questions once and keep them next to the message cache."""
    path = Path(cache_dir) / f"queries-{embedder.model_id.replace('/', '_')}.npz"
    have = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            have = dict(zip(z["keys"].tolist(), z["vecs"]))
    keys = [hashlib.sha1(q.question.encode()).hexdigest()[:24] for q in questions]
    todo = [i for i, k in enumerate(keys) if k not in have]
    if todo:
        vecs = embedder.embed_queries([questions[i].question for i in todo])
        for i, v in zip(todo, vecs):
            have[keys[i]] = np.asarray(v, np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=np.asarray(list(have)), vecs=np.stack(list(have.values())))
    log(f"  question vectors: {len(questions) - len(todo)} cached, {len(todo)} embedded")
    return np.stack([have[k] for k in keys])


# ---------------------------------------------------------------- run

def run_learner(pool: Pool, sizes: list[int], embedder, out_root: Path, cache_dir: Path, *,
                variants: list[str], seed: int = 0, limit: int | None = None, filler: str = "shared",
                max_chars: int = 2000, all_questions: bool = False, k: int = 5, window: int = 2,
                tau: float = 0.05, batch: int = 256, new_per_step: int = 128,
                lrs=(3e-4, 1e-3, 3e-3), wd: float = 0.01, val_share: float = 0.05,
                train_only: bool = False, log=print) -> Path:
    t_start = time.time()
    sizes = sorted(sizes)
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; choose from {', '.join(VARIANTS)}")
    questions = pool.questions[:limit] if limit else pool.questions
    if not all_questions:     # the 398-question set of the format comparison: knowledge-update left out
        questions = [q for q in questions if q.qtype != KU]
    log(f"{len(questions)} questions, sizes {sizes}, variants {variants}, filler {filler}/{pool.filler_source}")
    histories = build_all(pool, questions, sizes, seed, filler)
    needed = sorted({key for h in histories.values() for key in h[sizes[-1]]})
    rec = build_raw(pool, needed, "all")
    rec.vectors, _ = embed_cached(embedder, rec.texts, cache_dir, "raw", log=log, max_chars=max_chars)
    V = np.ascontiguousarray(rec.vectors, dtype=np.float32)
    sess_id = {key: i for i, key in enumerate(needed)}
    groups = np.fromiter((sess_id[key] for key in rec.session), dtype=np.int64, count=len(rec.session))
    Q = None if train_only else query_vectors(embedder, questions, cache_dir, log)

    evidence = {key for q in questions for key in q.evidence_keys}
    out_dir = out_root / datetime.now().strftime("learn-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, train_rows, curves = [], [], {}

    for size in sizes:
        archive = archive_order(pool, {key for h in histories.values() for key in h[size]})
        pos_of = {key: i for i, key in enumerate(archive)}
        # held-out pairs for choosing the learning rate: a few filler sessions, never evidence
        rng = np.random.default_rng(seed)
        fill = [key for key in archive if key not in evidence]
        held = set(rng.choice(fill, size=max(1, int(len(fill) * val_share)), replace=False).tolist()) if fill else set()
        n_msgs = sum(pool.sessions[key].n_messages for key in archive)
        log(f"\n== size {size:,}: archive of {len(archive):,} sessions, {n_msgs:,} messages "
            f"({len(held):,} filler sessions held out for choosing the learning rate)")
        rec_v = rec  # one record table for all sizes; indices are shared

        adapters: dict[str, Adapter] = {}
        for vname in variants:
            var = VARIANTS[vname]
            tr = [key for key in archive if key not in held]
            a, p, _ = make_pairs(pool, rec_v, tr, var.signals, window)
            va, vp, _ = make_pairs(pool, rec_v, archive_order(pool, held), var.signals, window)
            perm = np.random.default_rng(seed + 1).permutation(len(va))[:5000]
            val = (va[perm], vp[perm])
            flat_val = val_recall(None, V, *val, groups=groups)
            best = None
            for lr in lrs:
                t0 = time.perf_counter()
                log(f"  {vname}: {len(a):,} pairs ({'+'.join(var.signals)}, {var.order} order, "
                    f"replay {'on' if var.replay else 'off'}{', partners shuffled' if var.shuffle_pairs else ''}), lr {lr:g}")
                ad, curve = train(V, a, p, var, lr=lr, wd=wd, tau=tau, batch=batch, new_per_step=new_per_step,
                                  seed=seed, val=val, log=log, groups=groups)
                score = curve[-1].get("val_r1", 0.0)
                secs = time.perf_counter() - t0
                train_rows.append({"size": size, "variant": vname, "lr": lr, "pairs": len(a),
                                   "val_r1": score, "val_r1_flat": flat_val,
                                   "train_s": round(secs, 1), "chosen": False})
                curves[f"{size}/{vname}/{lr:g}"] = curve
                if best is None or score > best[0]:
                    best = (score, lr, ad, len(train_rows) - 1)
            train_rows[best[3]]["chosen"] = True
            adapters[vname] = best[2]
            log(f"  {vname}: chose lr {best[1]:g} (held-out recall@1 {best[0]:.4f} vs flat {flat_val:.4f})")
            np.savez(out_dir / f"adapter-{size}-{vname}.npz", **best[2].state())

        if train_only:
            continue

        # ---- score every question on its own history
        Mv = {v: adapters[v].m(V) for v in variants}
        Qv = {v: adapters[v].q(Q) for v in variants}
        for qi, q in enumerate(questions):
            hist = histories[q.qid][size]
            idx = np.concatenate([rec.by_session[key] for key in hist if key in rec.by_session])
            ev_s, ev_t = set(q.evidence_keys), set(q.evidence_turns)
            first_ev = min(pos_of[key] for key in q.evidence_keys) / max(len(archive) - 1, 1)
            row = {"qid": q.qid, "qtype": q.qtype, "size": size, "records": int(len(idx)),
                   "evidence_position": round(first_ev, 4)}
            for name, M, qv in [("flat", V, Q[qi])] + [(v, Mv[v], Qv[v][qi]) for v in variants]:
                top = _rank(rec, idx, M[idx] @ qv, k, collapse_turns=False)
                got_s = {rec.session[r] for r in top}
                got_t = {(rec.session[r], int(rec.turn[r])) for r in top}
                row[f"{name}:sess@{k}"] = float(bool(got_s & ev_s))
                row[f"{name}:turn@{k}"] = float(bool(got_t & ev_t)) if ev_t else None
            rows.append(row)

    _write_csv(out_dir / "training.csv", train_rows)
    (out_dir / "training_curves.json").write_text(json.dumps(curves, indent=1), encoding="utf-8")
    if not train_only:
        with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summary = summarize(rows, variants, sizes, k)
        for name, table in summary.items():
            _write_csv(out_dir / f"{name}.csv", table)
        _print_summary(summary["summary"], log)
    meta = {"chatscale_version": __version__, "finished": datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": round(time.time() - t_start, 1), "peak_rss_mb": round(peak_rss_mb(), 1),
            "hardware": hardware_info(), "data_files": pool.source_files, "dataset_hash": pool.dataset_hash,
            "n_questions": len(questions), "all_questions": all_questions, "sizes": sizes, "seed": seed,
            "filler": filler, "filler_source": pool.filler_source, "embedder": embedder.model_id,
            "variants": {v: VARIANTS[v].__dict__ for v in variants}, "k": k, "window": window, "tau": tau,
            "batch": batch, "new_per_step": new_per_step, "lrs": list(lrs), "weight_decay": wd,
            "val_share": val_share, "train_only": train_only}
    (out_dir / "learn_meta.json").write_text(json.dumps(meta, indent=2, default=list), encoding="utf-8")
    log(f"done in {meta['wall_seconds']}s, peak RAM {meta['peak_rss_mb']} MB -> {out_dir}")
    return out_dir


# ---------------------------------------------------------------- summaries

def _paired(rows, a: str, b: str, metric: str):
    pairs = [(r[f"{a}:{metric}"], r[f"{b}:{metric}"]) for r in rows if r.get(f"{a}:{metric}") is not None]
    if not pairs:
        return None
    gained = sum(1 for x, y in pairs if x and not y)
    lost = sum(1 for x, y in pairs if y and not x)
    return {"n": len(pairs), "base": round(np.mean([y for _, y in pairs]), 4),
            "value": round(np.mean([x for x, _ in pairs]), 4),
            "gain": round(np.mean([x for x, _ in pairs]) - np.mean([y for _, y in pairs]), 4),
            "gained": gained, "lost": lost, "p": _mcnemar_p(gained, lost)}


def summarize(rows, variants, sizes, k):
    out = {"summary": [], "by_type": [], "forgetting": []}
    for size in sizes:
        rs = [r for r in rows if r["size"] == size]
        for v in ["flat"] + list(variants):
            for metric in (f"sess@{k}", f"turn@{k}"):
                d = _paired(rs, v, "flat", metric)
                if d:
                    out["summary"].append({"size": size, "variant": v, "metric": metric, **d})
        for qt in sorted({r["qtype"] for r in rs}):
            sub = [r for r in rs if r["qtype"] == qt]
            for v in variants:
                d = _paired(sub, v, "flat", f"sess@{k}")
                out["by_type"].append({"size": size, "qtype": qt, "variant": v, **d})
        for lo, hi, name in ((0, 1 / 3, "early"), (1 / 3, 2 / 3, "middle"), (2 / 3, 1.01, "late")):
            sub = [r for r in rs if lo <= r["evidence_position"] < hi]
            for v in variants:
                d = _paired(sub, v, "flat", f"sess@{k}")
                if d:
                    out["forgetting"].append({"size": size, "evidence": name, "variant": v, **d})
    return out


def _print_summary(table, log):
    log("\nSession / turn recall@5, each variant vs flat on the same questions (McNemar p):")
    for r in table:
        if r["variant"] == "flat":
            log(f"  {r['size']:>7,}  {'flat':15s} {r['metric']:8s} {r['value']:.3f}")
        else:
            log(f"  {r['size']:>7,}  {r['variant']:15s} {r['metric']:8s} {r['value']:.3f}  "
                f"({r['gain']:+.3f}; +{r['gained']} / -{r['lost']}; p={r['p']})")
