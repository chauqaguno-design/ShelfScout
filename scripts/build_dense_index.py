"""Build the local product index without fetching models or changing SQLite."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import settings  # noqa: E402
from app.dense import OnnxEmbedder, catalog, digest  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.threads <= 0:
        parser.error("batch size and threads must be positive")
    start = perf_counter()
    conn = sqlite3.connect(settings.database_path.resolve().as_uri() + "?mode=ro", uri=True)
    ids, fingerprint, docs = catalog(conn, documents=True)
    conn.close()
    model = OnnxEmbedder(settings.embedding_model_dir, args.threads)
    n = len(ids)
    matrix = np.empty((n, 384), dtype=np.float16 if args.fp16 else np.float32)
    order = sorted(range(n), key=lambda i: len(docs[i]))
    for i in range(0, n, args.batch_size):
        batch = order[i : i + args.batch_size]
        matrix[batch] = model.encode([docs[j] for j in batch])
        if i % (16 * args.batch_size) == 0 or i + len(batch) == n:
            print(f"{i + len(batch)}/{n}   {perf_counter() - start:.2f}s", flush=True)
    if not n or not np.isfinite(matrix).all():
        raise ValueError("Empty or invalid embeddings")
    out = settings.dense_index_dir
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        np.save(stage / "embeddings.npy", matrix)
        (stage / "asins.json").write_text(json.dumps(ids), encoding="utf-8")
        manifest = dict(
            **model.metadata(),
            dtype=str(matrix.dtype),
            row_count=n,
            catalog_fingerprint=fingerprint,
            embeddings_sha256_prefix=digest(stage / "embeddings.npy"),
            build_seconds=round(perf_counter() - start, 3),
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for name in ("embeddings.npy", "asins.json", "manifest.json"):
            (stage / name).replace(out / name)
            print(name, (out / name).stat().st_size, "bytes")
    print(f"Total {perf_counter() - start:.3f}s")


if __name__ == "__main__":
    main()
