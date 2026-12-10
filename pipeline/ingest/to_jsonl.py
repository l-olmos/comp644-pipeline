"""Landing step: turn a LongMemEval file (one big JSON array) into JSON Lines, one question per line.

Why: Spark can only read a single JSON array with multiLine=true, which parses the whole file in one task
(LongMemEval M is 2.7 GB). JSON Lines splits across tasks. This streams the array with the standard library's
raw_decode, so memory stays at about one question (~6 MB for M), not the whole file.

Usage: python to_jsonl.py INPUT.json OUTPUT.jsonl
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CHUNK = 8 << 20


def iter_array(path: Path):
    dec = json.JSONDecoder()
    buf, pos, started = "", 0, False
    with path.open("r", encoding="utf-8") as f:
        while True:
            # skip whitespace, '[' and ','
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n,":
                    pos += 1
                if pos < len(buf) and not started:
                    if buf[pos] != "[":
                        raise ValueError("expected a JSON array")
                    started, pos = True, pos + 1
                    continue
                break
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                obj, end = dec.raw_decode(buf, pos)
                yield obj
                buf, pos = buf[end:], 0
            except json.JSONDecodeError:
                more = f.read(CHUNK)
                if not more:
                    if buf[pos:].strip() in ("", "]"):
                        return
                    raise
                buf = buf[pos:] + more
                pos = 0


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for obj in iter_array(src):
            out.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                print(f"  {n} questions ({time.time() - t0:.0f} s)", flush=True)
    tmp.replace(dst)
    print(f"{src.name}: {n} questions -> {dst} ({dst.stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
