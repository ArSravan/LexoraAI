"""Pre-compute the embeddings of the sample documents, for the public demo.

    python -m scripts.build_demo_seed                    # about 3-5 minutes with the real model; writes deploy_seed/embeddings.sqlite

The public demo starts on a small machine whose storage is erased whenever it restarts. Embedding the three sample documents
(about a thousand passages) there would take minutes and a lot of memory. This script does it once, on your machine, into a
throw-away storage folder, and keeps only the resulting embedding cache (a few MB). When the demo starts, that file is copied into
place (services/cloud.py), indexing finds every embedding already there, and the embedding model is only needed for questions.

The file is valid for the embedding model that made it and for the same passages; if either changes, the entries are simply not
found and the passages are embedded as usual.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(pdfs: list[Path], out: Path) -> dict:
    previous = os.environ.get("LEXORA_STORAGE_DIR")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["LEXORA_STORAGE_DIR"] = tmp
        try:
            from config import get_settings
            get_settings.cache_clear()
            from retrieval import vector_store
            from scripts.search_pdf import ensure_indexed
            ensure_indexed(pdfs)
            vector_store.close_clients()                      # release ChromaDB's files before the folder is deleted
            cache = Path(tmp) / "cache" / "embeddings.sqlite"
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache, out)
        finally:
            get_settings.cache_clear()
            if previous is None:
                os.environ.pop("LEXORA_STORAGE_DIR", None)
            else:
                os.environ["LEXORA_STORAGE_DIR"] = previous
            get_settings.cache_clear()
    with sqlite3.connect(out) as c:
        n = c.execute("SELECT COUNT(*) FROM emb").fetchone()[0]
    return {"file": str(out), "entries": n, "megabytes": round(out.stat().st_size / 1e6, 2), "documents": [p.name for p in pdfs]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", nargs="*", type=Path, help="default: every PDF in sample_docs/")
    ap.add_argument("--out", type=Path, default=ROOT / "deploy_seed" / "embeddings.sqlite")
    a = ap.parse_args(argv)
    pdfs = a.pdfs or sorted((ROOT / "sample_docs").glob("*.pdf"))
    if not pdfs:
        print("No PDFs found: run python -m scripts.download_sample_docs first.")
        return 2
    r = build(pdfs, a.out)
    print(f"wrote {r['file']}: {r['entries']} embeddings, {r['megabytes']} MB, from {', '.join(r['documents'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
