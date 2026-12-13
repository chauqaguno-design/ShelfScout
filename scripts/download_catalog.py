"""Download the TechJam M0 snapshot and build the local catalog."""

import gzip
import hashlib
import shutil
import sys
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "data" / "techjam"
REPO = "TechJam2026/techjam-conversational-search"
RELEASE = f"https://github.com/{REPO}/releases/download/participant-kit"
RAW = f"https://raw.githubusercontent.com/{REPO}/main"


def fetch(url: str, name: str, expected: str) -> Path:
    path = KIT / name
    if path.is_file():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == expected:
                return path
        print(f"{name}: cached SHA256 mismatch, downloading again", file=sys.stderr)

    with urlopen(url, timeout=120) as response:
        data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: SHA256 mismatch, expected {expected}, got {actual}")
    path.write_bytes(data)
    return path


def download_kit() -> Path:
    KIT.mkdir(parents=True, exist_ok=True)
    # Pin the small files too, so a change on main cannot silently change M0.
    manifest = fetch(
        f"{RELEASE}/SHA256SUMS", "SHA256SUMS",
        "cd04b5f52cc06b61b0bd54ad93dc89bab6b0f2ec33d0725c79ed3c193e4de9e9",
    )
    sums = {name: sha for sha, name in map(str.split, manifest.read_text().splitlines())}
    name = "catalog.jsonl.gz"
    archive = fetch(f"{RELEASE}/{name}", name, sums[name])
    print(f"{name}: SHA256 OK ({sums[name]})", file=sys.stderr)
    fetch(
        f"{RAW}/data/public_set.jsonl", "public_set.jsonl",
        "857259f7a438e6188ac63e18995b6ff4489bfcfc4a716a798b9a2aa0ee8f7579",
    )
    fetch(
        f"{RAW}/evaluator/local_evaluator.py", "local_evaluator.py",
        "79a5ea06f9a1b8c5036f30efa85dc1f36b8f6b06eb8feb8f545dfa767bc45564",
    )
    fetch(
        f"{RAW}/starter/agent.py", "starter_agent.py",
        "cd0fdade2d743aaf220b93a6cd3bfa7fb1b9b9065d2fbd174128ed2b0f1b812d",
    )
    catalog = KIT / "catalog.jsonl"
    with gzip.open(archive, "rb") as source, catalog.open("wb") as target:
        shutil.copyfileobj(source, target)
    return catalog


def main() -> None:
    sys.path.insert(0, str(ROOT / "backend"))
    from app.db import connect_db, get_catalog_coverage, import_catalog_jsonl, init_db

    catalog = download_kit()
    with closing(connect_db(ROOT / "data" / "shelfscout.db")) as conn:
        init_db(conn)
        # Rebuilding deletes products and would cascade to their SKUs.
        if not conn.execute("SELECT 1 FROM products LIMIT 1").fetchone():
            import_catalog_jsonl(conn, catalog)
        stats = get_catalog_coverage(conn)
        indexed = conn.execute("SELECT count(*) FROM products_fts").fetchone()[0]
        if stats.total_products != 50_000 or indexed != 50_000:
            raise ValueError(f"Expected 50000 products, got {stats.total_products}, FTS {indexed}")

    report = stats.model_dump_json(indent=2)
    output = ROOT / "docs" / "catalog_coverage_m0.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
