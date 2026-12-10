"""Command-line interface: chatscale {info,run,strategies,report,fetch,import-expansions,extract,prompt-test,spark-eda,spark-results,pack}."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .archive import FILLER_MODES, build_all


def _sizes(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        part = part.strip().lower().replace("_", "")
        mult = 1000 if part.endswith("k") else 1
        out.append(int(float(part.rstrip("k")) * mult))
    return out


def _add_data_args(p):
    p.add_argument("--data", nargs="+", required=True,
                   help="LongMemEval JSON file(s), e.g. longmemeval_s_cleaned.json [longmemeval_m_cleaned.json]")
    p.add_argument("--sizes", type=_sizes, default=_sizes("1k,10k,50k,100k"), help="history sizes in messages")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--filler", default="shared", choices=FILLER_MODES,
                   help="shared: all questions use the same filler sessions (far less preprocessing); "
                        "per-question: each question gets its own")
    p.add_argument("--limit", type=int, default=None, help="only use the first N questions (for quick tests)")
    p.add_argument("--filler-source", default="all", choices=["all", "generic"],
                   help="all: any non-evidence session can be filler; generic: only ShareGPT/UltraChat sessions, "
                        "so a history holds no other simulated person's personal chats")


def _load(args):
    from .data import load_pool
    print(f"loading {', '.join(args.data)} ...", flush=True)
    pool = load_pool(args.data).restrict_filler(getattr(args, "filler_source", "all"))
    print(f"{len(pool.questions)} answerable questions, {len(pool.sessions):,} sessions, "
          f"{pool.filler_messages:,} filler messages available (filler source: {pool.filler_source}; "
          f"dataset id {pool.dataset_hash})", flush=True)
    return pool


def _needed_sessions(pool, args) -> list[str]:
    qs = pool.questions[:args.limit] if args.limit else pool.questions
    return [k for tier in _sessions_by_size(pool, args).values() for k in tier]


def _sessions_by_size(pool, args) -> dict[int, list[str]]:
    """Sessions each size adds beyond the smaller sizes, smallest size first.

    Extraction follows this order, so if it stops early the smaller sizes are
    already complete and can be run on their own.
    """
    qs = pool.questions[:args.limit] if args.limit else pool.questions
    hist = build_all(pool, qs, args.sizes, args.seed, args.filler)
    seen, tiers = set(), {}
    for size in sorted(args.sizes):
        tier = []
        for q in qs:
            for k in hist[q.qid][size]:
                if k not in seen:
                    seen.add(k); tier.append(k)
        tiers[size] = tier
    return tiers


def main(argv=None):
    ap = argparse.ArgumentParser(prog="chatscale", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="check the data and how many sessions each size needs")
    _add_data_args(p)
    p.add_argument("--extractions", type=Path, default=Path("extractions"),
                   help="if this folder has extractions, show which sizes they already cover")

    p = sub.add_parser("run", help="run the benchmark")
    _add_data_args(p)
    p.add_argument("--formats", default="raw,summary,facts,hybrid")
    p.add_argument("--extractions", type=Path, default=Path("extractions"))
    p.add_argument("--embedder", default="fastembed", choices=["fastembed", "st", "hash"])
    p.add_argument("--embed-model", default=None)
    p.add_argument("--onnx-provider", default="cpu", choices=["cpu", "cuda", "dml"],
                   help="fastembed only: cuda (NVIDIA, needs fastembed-gpu) or dml (any Windows GPU, needs onnxruntime-directml)")
    p.add_argument("--threads", type=int, default=None, help="fastembed CPU threads (default: all)")
    p.add_argument("--max-chars", type=int, default=2000,
                   help="clip each record to this many characters before embedding (2000 is about the model's 512-token limit)")
    p.add_argument("--roles", default="all", choices=["all", "user"],
                   help="which messages the raw format indexes (the paper used 'user')")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--all-questions", action="store_true",
                   help="keep questions whose evidence sessions lack a summary or facts (by default they are left out "
                        "so every format is scored on the same questions)")

    p = sub.add_parser("report", help="make plots and report.md for a finished run")
    p.add_argument("run_dir", type=Path)

    p = sub.add_parser("fetch", help="download/unpack a precomputed extraction bundle")
    p.add_argument("source", help="URL or path of a .tar.gz bundle")
    p.add_argument("--extractions", type=Path, default=Path("extractions"))
    p.add_argument("--sha256", default=None)

    p = sub.add_parser("import-expansions",
                       help="use the summaries and facts released by the LongMemEval authors (no LLM needed)")
    p.add_argument("source", type=Path, help="the downloaded .zip, or the folder it unpacks to")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--extractions", type=Path, default=Path("extractions"))
    p.add_argument("--force", action="store_true", help="import even if the release covers under 90%% of sessions")

    p = sub.add_parser("extract", help="(slow, optional) build summaries and facts with a local LLM")
    _add_data_args(p)
    p.add_argument("--endpoint", default="http://localhost:11434/v1",
                   help="OpenAI-compatible base URL (default: Ollama), or 'mock' for tests")
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-sessions", type=int, default=None,
                   help="stop after this many new sessions (for a trial run)")
    p.add_argument("--facts", default="both", choices=["both", "user"],
                   help="both: facts from the user and the assistant; user: only facts about the user (as in the paper)")
    p.add_argument("--extractions", type=Path, default=Path("extractions"))

    p = sub.add_parser("prompt-test", help="try the fact prompts on a small sample before a long extraction")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--endpoint", default="http://localhost:11434/v1")
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n", type=int, default=24, help="sessions to test (half evidence, half filler)")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("spark-eda", help="PySpark: load, clean, join and explore the data; writes Parquet, tables, charts")
    p.add_argument("--data", required=True, help="LongMemEval JSON file")
    p.add_argument("--extractions", type=Path, default=None, help="imported summaries and facts, to measure coverage")
    p.add_argument("--out", type=Path, default=Path("eda"))
    p.add_argument("--no-parquet", action="store_true")

    p = sub.add_parser("spark-results", help="PySpark: aggregate a finished run's results by size, format and question type")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", type=Path, default=None)

    p = sub.add_parser("strategies", help="compare ways of choosing the 5 raw messages, and diagnose why flat search misses")
    _add_data_args(p)
    p.add_argument("--extractions", type=Path, default=Path("extractions"),
                   help="needed for summary>raw and summary>user; also keeps the question set the same as `run`")
    p.add_argument("--strategies", default=None, help="comma-separated subset of: " + ", ".join(
        ["flat", "user-only", "vote", "summary>raw", "vote>raw", "summary>user",
         "rerank30", "rerank100", "vote>rerank", "rerank30+ctx", "rerank100+ctx"]))
    p.add_argument("--keep", type=int, default=30, help="conversations kept by the first level (default 30)")
    p.add_argument("--vote-m", type=int, default=3, help="a conversation's vote is the mean of its m best messages")
    p.add_argument("--embedder", default="fastembed", choices=["fastembed", "st", "hash"])
    p.add_argument("--embed-model", default=None)
    p.add_argument("--onnx-provider", default="cpu", choices=["cpu", "cuda", "dml"])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-chars", type=int, default=2000)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--all-questions", action="store_true")
    p.add_argument("--reranker", default=None,
                   help="cross-encoder model for rerank30/rerank100/vote>rerank, e.g. BAAI/bge-reranker-base "
                        "(GPU recommended) or cross-encoder/ms-marco-MiniLM-L-6-v2 (small, CPU-friendly); "
                        "'lexical' = word overlap, no model")
    p.add_argument("--check-run", type=Path, default=None,
                   help="a finished `run` folder with the same settings: checks that flat equals its raw numbers")

    p = sub.add_parser("why", help="diagnose why flat search misses: score gap, hubs, what wins, misses to read, "
                                   "optional LLM judge")
    _add_data_args(p)
    p.add_argument("--extractions", type=Path, default=Path("extractions"),
                   help="keeps the question set the same as `run`")
    p.add_argument("--embedder", default="fastembed", choices=["fastembed", "st", "hash"])
    p.add_argument("--embed-model", default=None)
    p.add_argument("--onnx-provider", default="cpu", choices=["cpu", "cuda", "dml"])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-chars", type=int, default=2000)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--all-questions", action="store_true")
    p.add_argument("--sample", type=int, default=20, help="misses to write out in full for reading")
    p.add_argument("--judge-model", default=None,
                   help="LLM that picks 5 of the top candidates, e.g. qwen2.5:7b on Ollama (off by default)")
    p.add_argument("--judge-endpoint", default="http://localhost:11434/v1", help="OpenAI-compatible base URL")
    p.add_argument("--judge-n", type=int, default=30, help="candidates shown to the judge")
    p.add_argument("--judge-limit", type=int, default=120, help="questions judged (random sample)")

    p = sub.add_parser("updates", help="knowledge-update questions: is the current version of a changed fact found?")
    _add_data_args(p)
    p.add_argument("--embedder", default="fastembed", choices=["fastembed", "st", "hash"])
    p.add_argument("--embed-model", default=None)
    p.add_argument("--onnx-provider", default="cpu", choices=["cpu", "cuda", "dml"])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-chars", type=int, default=2000)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--tau", type=float, default=0.8,
                   help="similarity at which a newer message counts as being about the same thing as an older one")
    p.add_argument("--candidates", type=int, default=30, help="most similar messages checked for superseding")

    p = sub.add_parser("learn", help="slow learner v1: learn from the archive in date order, then compare with flat search")
    _add_data_args(p)
    p.add_argument("--embedder", default="fastembed", choices=["fastembed", "st", "hash"])
    p.add_argument("--embed-model", default=None)
    p.add_argument("--onnx-provider", default="cpu", choices=["cpu", "cuda", "dml"])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-chars", type=int, default=2000)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--variants", default="learner,shuffled-pairs,no-replay,reply-only,near-only,shuffled-order",
                   help="comma list from: learner, reply-only, near-only, shuffled-order, no-replay, shuffled-pairs")
    p.add_argument("--all-questions", action="store_true", help="include the 72 knowledge-update questions")
    p.add_argument("--window", type=int, default=2, help="'near' pairs: messages at most this many turns apart")
    p.add_argument("--lrs", default="3e-4,1e-3,3e-3", help="learning rates to try (chosen on held-out filler pairs)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--train-only", action="store_true", help="train and save adapters; skip question scoring")

    p = sub.add_parser("pack", help="pack extractions into a shareable bundle")
    p.add_argument("--extractions", type=Path, default=Path("extractions"))
    p.add_argument("--out", type=Path, default=Path("chatscale-extractions.tar.gz"))

    args = ap.parse_args(argv)

    if args.cmd == "info":
        pool = _load(args)
        for s in args.sizes:
            ok = s <= pool.filler_messages
            print(f"  {s:>9,} messages: {'ok' if ok else 'TOO LARGE for this pool'}")
        ok_sizes = [s for s in args.sizes if s <= pool.filler_messages]
        if ok_sizes:
            args.sizes = ok_sizes
            keys = _needed_sessions(pool, args)
            msgs = sum(pool.sessions[k].n_messages for k in keys)
            print(f"with --filler {args.filler}, sizes up to {max(ok_sizes):,} use {len(keys):,} distinct sessions "
                  f"({msgs:,} messages to embed; the same sessions need extraction)")
            if (args.extractions / "facts.jsonl").exists():
                from .extract import load_extractions
                summaries, facts, _ = load_extractions(args.extractions)
                have, need, got = set(summaries) & set(facts), 0, 0
                print(f"extractions in {args.extractions}:")
                for size, tier in _sessions_by_size(pool, args).items():
                    need += len(tier); got += sum(k in have for k in tier)
                    state = "complete, ready to run" if got == need else f"{need - got:,} sessions missing"
                    print(f"  {size:>9,} messages: {got:,}/{need:,} sessions ({state})")

    elif args.cmd == "run":
        from .embed import make_embedder
        from .run import run_benchmark
        pool = _load(args)
        formats = [f.strip() for f in args.formats.split(",") if f.strip()]
        embedder = make_embedder(args.embedder, args.embed_model, args.onnx_provider, args.threads)
        out = run_benchmark(pool, args.sizes, formats, embedder, args.extractions, args.out, args.cache,
                            roles=args.roles, seed=args.seed, limit=args.limit, filler=args.filler,
                            max_chars=args.max_chars, all_questions=args.all_questions,
                            log=lambda m: print(m, flush=True))
        if not args.no_report:
            from .report import make_report
            print(f"report: {make_report(out)}")

    elif args.cmd == "report":
        from .report import make_report
        print(f"report: {make_report(args.run_dir)}")

    elif args.cmd == "fetch":
        from .bundle import fetch
        meta = fetch(args.source, args.extractions, args.sha256)
        print(f"unpacked into {args.extractions} (model {meta.get('model')}, dataset {meta.get('dataset_hash')})")

    elif args.cmd == "import-expansions":
        from .importer import import_expansions
        pool = _load(args)
        import_expansions(pool, args.source, args.extractions, force=args.force,
                          log=lambda m: print(m, flush=True))

    elif args.cmd == "extract":
        from .extract import ChatClient, MockClient, run_extraction
        pool = _load(args)
        client = MockClient() if args.endpoint == "mock" else ChatClient(args.endpoint, args.model)
        keys = _needed_sessions(pool, args)
        print(f"{len(keys):,} sessions needed for sizes up to {max(args.sizes):,} (--filler {args.filler})", flush=True)
        failed = run_extraction(pool, keys, args.extractions, client, workers=args.workers,
                                max_sessions=args.max_sessions, variant=args.facts,
                                log=lambda m: print(m, flush=True))
        if failed:
            sys.exit(1)

    elif args.cmd == "prompt-test":
        from .extract import ChatClient, MockClient
        from .prompttest import run_prompt_test
        pool = _load(args)
        client = MockClient() if args.endpoint == "mock" else ChatClient(args.endpoint, args.model)
        run_prompt_test(pool, client, n=args.n, workers=args.workers, seed=args.seed,
                        log=lambda m: print(m, flush=True))

    elif args.cmd == "spark-eda":
        from .spark_eda import prepare_and_explore
        prepare_and_explore(args.data, str(args.out), str(args.extractions) if args.extractions else None,
                            write_parquet=not args.no_parquet, log=lambda m: print(m, flush=True))

    elif args.cmd == "spark-results":
        from .spark_eda import analyze_results
        analyze_results(str(args.run_dir), str(args.out) if args.out else None, log=lambda m: print(m, flush=True))

    elif args.cmd == "strategies":
        from .embed import make_embedder
        from .strategies import make_reranker, run_strategies
        pool = _load(args)
        embedder = make_embedder(args.embedder, args.embed_model, args.onnx_provider, args.threads)
        strats = [s.strip() for s in args.strategies.split(",")] if args.strategies else None
        run_strategies(pool, args.sizes, embedder, args.extractions, args.out, args.cache, strategies=strats,
                       keep=args.keep, vote_m=args.vote_m, seed=args.seed, limit=args.limit, filler=args.filler,
                       max_chars=args.max_chars, all_questions=args.all_questions, check_run=args.check_run,
                       reranker=make_reranker(args.reranker), log=lambda m: print(m, flush=True))

    elif args.cmd == "learn":
        from .embed import make_embedder
        from .learner import run_learner
        pool = _load(args)
        embedder = make_embedder(args.embedder, args.embed_model, args.onnx_provider, args.threads)
        run_learner(pool, args.sizes, embedder, args.out, args.cache,
                    variants=[v.strip() for v in args.variants.split(",") if v.strip()],
                    seed=args.seed, limit=args.limit, filler=args.filler, max_chars=args.max_chars,
                    all_questions=args.all_questions, window=args.window,
                    lrs=tuple(float(x) for x in args.lrs.split(",")), wd=args.weight_decay,
                    train_only=args.train_only, log=lambda m: print(m, flush=True))

    elif args.cmd == "why":
        from .embed import make_embedder
        from .why import run_why
        pool = _load(args)
        embedder = make_embedder(args.embedder, args.embed_model, args.onnx_provider, args.threads)
        judge = None
        if args.judge_model:
            from .extract import ChatClient
            judge = ChatClient(args.judge_endpoint, args.judge_model)
        run_why(pool, args.sizes, embedder, args.extractions, args.out, args.cache, seed=args.seed, limit=args.limit,
                filler=args.filler, max_chars=args.max_chars, all_questions=args.all_questions, judge=judge,
                judge_n=args.judge_n, judge_limit=args.judge_limit, sample=args.sample,
                log=lambda m: print(m, flush=True))

    elif args.cmd == "updates":
        from .embed import make_embedder
        from .updates import run_updates
        pool = _load(args)
        embedder = make_embedder(args.embedder, args.embed_model, args.onnx_provider, args.threads)
        run_updates(pool, args.sizes, embedder, None, args.out, args.cache, seed=args.seed, limit=args.limit,
                    filler=args.filler, max_chars=args.max_chars, tau=args.tau, n_cand=args.candidates,
                    log=lambda m: print(m, flush=True))

    elif args.cmd == "pack":
        from .bundle import pack
        digest = pack(args.extractions, args.out)
        print(f"wrote {args.out}\nsha256 {digest}")


if __name__ == "__main__":
    sys.exit(main())
