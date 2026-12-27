"""Download the knowledge-base PDFs listed in data/sources.yaml into data/raw/.

Usage:
    python scripts/download_corpus.py            # download missing files
    python scripts/download_corpus.py --force    # re-download everything

Each download is checked to be a real PDF (the %PDF header) before it is kept,
so an HTML error page can never end up in the corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "sources.yaml"
RAW = ROOT / "data" / "raw"
USER_AGENT = "Mozilla/5.0 (MediBot corpus downloader)"


def fetch(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args()

    docs = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["documents"]
    RAW.mkdir(parents=True, exist_ok=True)
    failures = 0

    for doc in docs:
        target = RAW / doc["file"]
        if not doc.get("url"):
            state = "present" if target.exists() else "MISSING (add it to data/raw by hand)"
            print(f"  manual   {doc['id']:<26} {state}")
            failures += 0 if target.exists() else 1
            continue
        if target.exists() and not args.force:
            print(f"  cached   {doc['id']:<26} {target.stat().st_size / 1e6:5.1f} MB")
            continue
        try:
            data = fetch(doc["url"])
        except Exception as exc:  # network errors are reported, not fatal for the others
            print(f"  FAILED   {doc['id']:<26} {exc}")
            failures += 1
            continue
        if not data.startswith(b"%PDF"):
            print(f"  FAILED   {doc['id']:<26} response is not a PDF ({data[:40]!r})")
            failures += 1
            continue
        target.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()[:12]
        print(f"  saved    {doc['id']:<26} {len(data) / 1e6:5.1f} MB  sha256 {digest}")

    print(f"\n{len(docs) - failures}/{len(docs)} documents available in {RAW}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
