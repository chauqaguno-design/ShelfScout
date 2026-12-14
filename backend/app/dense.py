"""CPU-only retrieval. Import optional dependencies only when a model is used."""

import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()[:16]


def catalog(conn, documents=False):
    """Bind the exact ASIN order and source fields to a consistent SQLite snapshot."""
    sha = hashlib.sha256()
    ids, docs = [], []
    for row in conn.execute(
        """SELECT parent_asin,title,categories_json,store,features_json,details_json,
                  price_usd,average_rating FROM products ORDER BY parent_asin"""
    ):
        asin, title, categories, store, features, details, *_ = row
        sha.update(json.dumps(list(row), ensure_ascii=False).encode())
        ids.append(asin)
        if documents:
            docs.append(
                product_doc(
                    title, json.loads(categories), store, json.loads(features), json.loads(details)
                )
            )
    return ids, sha.hexdigest(), docs


def product_doc(title, categories, store, features, details):
    attrs = {k.casefold(): str(v)[:36] for k, v in details.items() if v}
    parts = [title[:170], " > ".join(categories[-3:]), store or attrs.get("brand")]
    parts.extend(attrs.get(k) for k in ("material", "color", "style", "department"))
    parts.extend(str(f)[:64] for f in features[:2])
    return " | ".join(dict.fromkeys(p for p in parts if p))


class _Onnx:
    def __init__(self, directory: Path, threads=4):
        self.directory = Path(directory)
        self.model = self.directory / "model.onnx"
        self.tokenizer = self.directory / "tokenizer.json"
        self.threads = threads
        self.session = None

    def load(self):
        if self.session is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            tok = Tokenizer.from_file(str(self.tokenizer))
            tok.enable_truncation(max_length=128)
            tok.enable_padding()
            self.tok = tok
            self.session = ort.InferenceSession(
                str(self.model), options, providers=["CPUExecutionProvider"]
            )
        return self

    def _run(self, inputs):
        self.load()
        tokens = self.tok.encode_batch(inputs)
        feed = {
            key: np.asarray([getattr(t, attr) for t in tokens], dtype=np.int64)
            for key, attr in (
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            )
        }
        inputs = {i.name: feed[i.name] for i in self.session.get_inputs()}
        return self.session.run(None, inputs)[0], feed["attention_mask"]


class OnnxEmbedder(_Onnx):
    def metadata(self):
        return dict(
            model_name="all-MiniLM-L6-v2",
            model_sha256_prefix=digest(self.model),
            tokenizer_sha256_prefix=digest(self.tokenizer),
            dim=384,
            pooling="mean",
            normalized=True,
            template_version="v1",
        )

    def encode(self, texts):
        hidden, mask = self._run(texts)
        weights = mask[..., None].astype(np.float32)
        vectors = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class OnnxCrossEncoder(_Onnx):
    def __init__(self, directory, threads=4):
        super().__init__(directory, threads)
        base = self.directory / "onnx"
        quantized = base / "model_quantized.onnx"
        self.model = quantized if quantized.is_file() else base / "model.onnx"

    def score(self, query, docs):
        logits, _ = self._run([(query, doc) for doc in docs])
        return logits.ravel()


class DenseCatalogIndex:
    def __init__(self, directory, embedder):
        self.directory = Path(directory)
        self.embedder = embedder
        self.degraded_reason = "index_not_loaded"

    def load(self, conn):
        try:
            manifest = json.loads((self.directory / "manifest.json").read_text("utf-8"))
            ids = json.loads((self.directory / "asins.json").read_text("utf-8"))
            source = self.directory / "embeddings.npy"
            if (
                len(ids) != manifest["row_count"]
                or len(ids) != conn.execute("SELECT count(*) FROM products").fetchone()[0]
            ):
                raise ValueError("row_count mismatch")
            expected, fingerprint, _ = catalog(conn)
            if ids != expected or fingerprint != manifest["catalog_fingerprint"]:
                raise ValueError("catalog_fingerprint or ASIN order mismatch")
            if digest(source) != manifest.get("embeddings_sha256_prefix"):
                raise ValueError("embedding checksum mismatch")
            if any(manifest[k] != v for k, v in self.embedder.metadata().items()):
                raise ValueError("model or template mismatch")
            matrix = np.load(source, allow_pickle=False)
            if (
                matrix.shape != (len(ids), 384)
                or str(matrix.dtype) != manifest["dtype"]
                or matrix.dtype not in (np.float16, np.float32)
                or not np.isfinite(matrix).all()
            ):
                raise ValueError("invalid embedding matrix")
            self.ids = ids
            self.rows = {asin: i for i, asin in enumerate(ids)}
            self.matrix = matrix.astype(np.float32, copy=False)
            self.embedder.load()
            self.degraded_reason = None
        except Exception as exc:
            self.degraded_reason = f"index: {type(exc).__name__}: {exc}"
        return self

    def search(self, vector, eligible_asins=None, limit=100):
        mask = None
        if eligible_asins is not None:
            mask = np.zeros(len(self.ids), dtype=bool)
            mask[[self.rows[a] for a in eligible_asins if a in self.rows]] = True
            if not mask.any():
                return []
        if mask is not None and mask.sum() < len(mask) // 10:
            subset = np.flatnonzero(mask)
            scores = self.matrix[subset] @ vector
            order = subset[np.argsort(-scores, kind="stable")[:limit]]
        else:
            scores = self.matrix @ vector
            if mask is not None:
                scores[~mask] = -np.inf
                limit = min(limit, int(mask.sum()))
            order = np.argsort(-scores, kind="stable")[:limit]
        return [self.ids[i] for i in order]
