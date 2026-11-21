"""Download and extract MovieLens datasets into data/raw/.

Usage:
    python scripts/download_data.py                  # ml-latest-small (default)
    python scripts/download_data.py ml-32m
    python scripts/download_data.py ml-32m --force   # re-download even if present

The MovieLens license forbids redistribution, so data is fetched from GroupLens
instead of being committed to the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

try:
    # Verify TLS via the OS trust store (Windows CryptoAPI / macOS Keychain) instead of
    # OpenSSL's static snapshot. Windows fetches missing root CAs on demand, which
    # Python's default SSL context cannot do.
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

BASE_URL = "https://files.grouplens.org/datasets/movielens"
DATASETS = ("ml-latest-small", "ml-25m", "ml-32m")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CHUNK_SIZE = 1 << 20  # 1 MiB: stream to disk instead of holding the archive in RAM


def fetch_expected_md5(name: str) -> str | None:
    """Return the published MD5 checksum, or None if GroupLens doesn't provide one."""
    try:
        with urllib.request.urlopen(f"{BASE_URL}/{name}.zip.md5", timeout=30) as resp:
            # Formats vary ("<hash>  file", "MD5 (file) = <hash>"): pick the 32-hex-char token
            text = resp.read().decode()
    except urllib.error.URLError:
        return None
    hex32 = re.compile(r"[0-9a-fA-F]{32}")
    return next((tok.lower() for tok in text.split() if hex32.fullmatch(tok)), None)


def download(url: str, dest: Path) -> str:
    """Stream `url` to `dest` and return the file's MD5 digest."""
    md5 = hashlib.md5()
    tmp = dest.with_suffix(dest.suffix + ".part")

    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(CHUNK_SIZE):
            f.write(chunk)
            md5.update(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 / total
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)", end="")
    print()

    tmp.replace(dest)  # atomic rename: no half-written zip if interrupted
    return md5.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", nargs="?", default="ml-latest-small", choices=DATASETS)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--keep-zip", action="store_true", help="keep the archive after extraction")
    args = parser.parse_args()

    name: str = args.dataset
    target_dir = RAW_DIR / name
    zip_path = RAW_DIR / f"{name}.zip"

    if target_dir.exists() and not args.force:
        print(f"[skip] {target_dir.relative_to(PROJECT_ROOT)} already exists (use --force to redo)")
        return 0

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if target_dir.exists():
        shutil.rmtree(target_dir)

    print(f"[download] {BASE_URL}/{name}.zip")
    actual_md5 = download(f"{BASE_URL}/{name}.zip", zip_path)

    expected_md5 = fetch_expected_md5(name)
    if expected_md5 is None:
        print("[warn] no published checksum found, skipping integrity check")
    elif actual_md5 != expected_md5:
        zip_path.unlink()
        print(f"[error] checksum mismatch: expected {expected_md5}, got {actual_md5}")
        return 1
    else:
        print("[ok] checksum verified")

    print(f"[extract] -> {RAW_DIR.relative_to(PROJECT_ROOT)}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)  # archives contain a top-level <name>/ folder

    if not args.keep_zip:
        zip_path.unlink()

    print("[done] files:")
    for csv in sorted(target_dir.glob("*.csv")):
        print(f"  {csv.name:<14} {csv.stat().st_size / 1e6:8.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
