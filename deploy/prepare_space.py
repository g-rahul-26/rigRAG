"""Assemble a clean folder to upload to a Hugging Face Space (Streamlit, CPU-only).

    python -m deploy.prepare_space                 # -> ../hf_space (next to the project folder)
    python -m deploy.prepare_space --out D:/x/hf_space --no-index

What goes in: the app code, the CPU requirements, a README with the Space settings, and (by default)
a FRESHLY built search index (data/processed + data/index), so the Space starts in seconds.
What never goes in: .env / API keys, the LLM cache, the virtualenv, eval results, tests.
API keys go in the Space's Settings -> "Variables and secrets", never in files.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CODE = ["app", "generation", "retrieval", "ingest", ".streamlit", "docs", "config.py", "pipeline.py"]
SPACE_HEADER = """---
title: RegRAG
emoji: 📜
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.67.0
python_version: "3.12"
app_file: app/streamlit_app.py
pinned: false
short_description: Cited answers about RBI KYC Directions
---

"""
SPACE_GITIGNORE = ".env\n.env.*\ndata/cache/\n__pycache__/\n*.pyc\n"
SECRET_PATTERNS = re.compile(r"gsk_[A-Za-z0-9]{10,}|nvapi-[A-Za-z0-9_-]{10,}|AIza[0-9A-Za-z_-]{20,}|"
                             r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|"
                             r"^\s*(GROQ|GEMINI|NVIDIA|HF)_(API_)?(KEY|TOKEN)\s*=\s*\S+", re.M)
NEVER = {".env", "llm_cache.sqlite"}


def _ignore(_dir, names):
    return [n for n in names if n in NEVER or n == "__pycache__" or n.endswith(".pyc")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "hf_space"))
    ap.add_argument("--no-index", action="store_true", help="don't include an index; the Space builds it on first start "
                                                           "(then data/raw PDFs are copied instead)")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    if ROOT in out.parents or out == ROOT:
        sys.exit("--out must be OUTSIDE the project folder (so the bundle is never committed to GitHub)")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for item in CODE:
        src = ROOT / item
        (shutil.copytree(src, out / item, ignore=_ignore) if src.is_dir() else shutil.copy2(src, out / item))
    shutil.copy2(ROOT / "deploy" / "requirements-space.txt", out / "requirements.txt")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(SPACE_HEADER + readme, encoding="utf-8")
    (out / ".gitignore").write_text(SPACE_GITIGNORE, encoding="utf-8")
    shutil.copy2(ROOT / ".env.example", out / ".env.example")

    from config import settings

    if args.no_index:
        shutil.copytree(settings.raw_dir, out / "data" / "raw")
        print("No index included: the Space will build it from data/raw on first start (a few minutes).")
    else:
        # Build a CLEAN index into the bundle (the local one keeps old collections from earlier rebuilds).
        from ingest.build_index import build

        print("Building a clean index for the Space ...")
        build(settings.raw_dir, out / "data" / "processed", out / "data" / "index", settings.embed_model)
        local = (settings.processed_dir / "chunks.jsonl").read_text(encoding="utf-8")
        bundled = (out / "data" / "processed" / "chunks.jsonl").read_text(encoding="utf-8")
        if local != bundled:
            print("WARNING: bundled chunks differ from data/processed - was the chunker changed since the last build?")

    # ---- safety checks: no .env, no keys anywhere in the bundle ----
    problems = [str(p.relative_to(out)) for p in out.rglob("*") if p.name in NEVER]
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".txt", ".toml", ".json", ".jsonl", ".example", ".cfg", ".yaml", ""}:
            text = p.read_text(encoding="utf-8", errors="ignore")
            if p.name != ".env.example" and SECRET_PATTERNS.search(text):
                problems.append(f"possible API key in {p.relative_to(out)}")
    if problems:
        shutil.rmtree(out)
        sys.exit("STOPPED - bundle deleted because of: " + "; ".join(problems))

    files = [p for p in out.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files) / 1e6
    big = [f"{p.relative_to(out)} ({p.stat().st_size / 1e6:.1f} MB)" for p in files if p.stat().st_size > 10e6]
    print(f"\nSpace bundle ready: {out}\n  {len(files)} files, {size:.1f} MB; no .env, no API keys found.")
    if big:
        print("  Large files (uploaded via Git LFS/Xet automatically by huggingface_hub): " + ", ".join(big))


if __name__ == "__main__":
    main()
