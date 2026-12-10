"""Pack and unpack precomputed extraction bundles.

A bundle is a .tar.gz holding summaries.jsonl, facts.jsonl and
extraction_meta.json (model, prompt hash, dataset hash). Whoever runs the slow
extraction once publishes the bundle (e.g. as a GitHub release asset); everyone
else downloads it with ``chatscale fetch`` and goes straight to ``chatscale run``.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

FILES = ["summaries.jsonl", "facts.jsonl", "extraction_meta.json"]


def pack(ext_dir: Path, out_file: Path) -> str:
    for f in FILES:
        if not (ext_dir / f).exists():
            raise SystemExit(f"missing {ext_dir / f}")
    with tarfile.open(out_file, "w:gz") as tar:
        for f in FILES:
            tar.add(ext_dir / f, arcname=f)
    digest = hashlib.sha256(out_file.read_bytes()).hexdigest()
    out_file.with_suffix(out_file.suffix + ".sha256").write_text(f"{digest}  {out_file.name}\n", encoding="utf-8")
    return digest


def fetch(src: str, ext_dir: Path, sha256: str | None = None) -> dict:
    ext_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "bundle.tar.gz"
        if src.startswith(("http://", "https://")):
            with urllib.request.urlopen(src) as r, local.open("wb") as f:
                shutil.copyfileobj(r, f)
        else:
            shutil.copy(src, local)
        if sha256 and hashlib.sha256(local.read_bytes()).hexdigest() != sha256.lower():
            raise SystemExit("checksum mismatch: the bundle is corrupted or not the one expected")
        with tarfile.open(local) as tar:
            members = [m for m in tar.getmembers() if m.name in FILES and m.isfile()]
            for m in members:
                tar.extract(m, ext_dir)
    return json.loads((ext_dir / "extraction_meta.json").read_text(encoding="utf-8"))
