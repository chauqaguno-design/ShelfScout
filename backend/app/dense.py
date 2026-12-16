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
    cols = {r[1] for r in conn.execute("PRAGMA table_info(products)")}
    is_zh = (
        "currency" in cols
        and conn.execute("SELECT 1 FROM products WHERE currency='CNY' LIMIT 1").fetchone() is not None
    )
    price_col = "price_cny" if is_zh else "price_usd"
    sha = hashlib.sha256()
    ids, docs = [], []
    for row in conn.execute(
        f"""SELECT parent_asin,title,categories_json,store,features_json,details_json,
                   {price_col},average_rating FROM products ORDER BY parent_asin"""
    ):
        asin, title, categories, store, features, details, *_ = row
        sha.update(json.dumps(list(row), ensure_ascii=False).encode())
        ids.append(asin)
        if documents:
            doc_fn = product_doc_zh if is_zh else product_doc
            docs.append(
                doc_fn(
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


def product_doc_zh(title, categories, store, features, details):
    parts = [title[:120], " > ".join(categories[-3:])]
    brand = details.get("品牌") or details.get("Brand") or ""
    if brand:
        parts.append(str(brand)[:32])
    elif store:
        parts.append(store[:32])
    for key in ("材质", "刀身材质", "面料", "颜色", "风格", "适用人群", "适用场景", "功能", "功效", "款式"):
        if details.get(key):
            parts.append(f"{key}:{str(details[key])[:24]}")
    for feat in features[:3]:
        parts.append(str(feat)[:40])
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


class OnnxBgeM3Embedder(_Onnx):
    def __init__(self, directory: Path, threads=4):
        super().__init__(directory, threads)
        quantized = self.directory / "model_quantized.onnx"
        self.model = quantized if quantized.is_file() else self.directory / "model.onnx"

    def load(self):
        if self.session is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.add_session_config_entry("session.intra_op_allow_spinning", "0")
            tok = Tokenizer.from_file(str(self.tokenizer))
            tok.enable_truncation(max_length=128)
            tok.enable_padding(pad_id=1, pad_token="<pad>")
            self.tok = tok
            self.session = ort.InferenceSession(
                str(self.model), options, providers=["CPUExecutionProvider"]
            )
            outputs = [o.name for o in self.session.get_outputs()]
            self._output_name = "dense_vecs" if "dense_vecs" in outputs else outputs[0]
        return self

    def metadata(self):
        return dict(
            model_name="BAAI/bge-m3-onnx-int8",
            model_sha256_prefix=digest(self.model),
            tokenizer_sha256_prefix=digest(self.tokenizer),
            dim=1024,
            pooling="cls",
            normalized=True,
            template_version="zh-v1",
        )

    def encode(self, texts):
        self.load()
        tokens = self.tok.encode_batch(texts)
        feed = {
            "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
            "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
        }
        inputs = {i.name: feed[i.name] for i in self.session.get_inputs()}
        out = self.session.run([self._output_name], inputs)[0].astype(np.float32)
        if out.ndim == 3:
            out = out[:, 0, :]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)


def build_embedder(directory: Path, *, locale: str = "en", threads: int = 4):
    path = Path(directory)
    if locale == "zh" or "bge-m3" in path.name.lower() or (path / "model_quantized.onnx").is_file():
        return OnnxBgeM3Embedder(path, threads)
    return OnnxEmbedder(path, threads)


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
            expected_meta = self.embedder.metadata()
            if any(manifest[k] != v for k, v in expected_meta.items()):
                raise ValueError("model or template mismatch")
            matrix = np.load(source, allow_pickle=False)
            if (
                matrix.shape != (len(ids), expected_meta["dim"])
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

    def search(self, vector, eligible_asins=None, limit=100, *, min_score: float | None = None):
        mask = None
        if eligible_asins is not None:
            mask = np.zeros(len(self.ids), dtype=bool)
            mask[[self.rows[a] for a in eligible_asins if a in self.rows]] = True
            if not mask.any():
                return []
        if mask is not None and mask.sum() < len(mask) // 10:
            subset = np.flatnonzero(mask)
            scores = self.matrix[subset] @ vector
            if min_score is not None:
                keep = scores >= min_score
                if not keep.any():
                    return []
                subset, scores = subset[keep], scores[keep]
            order = subset[np.argsort(-scores, kind="stable")[:limit]]
        else:
            scores = self.matrix @ vector
            if mask is not None:
                scores[~mask] = -np.inf
                limit = min(limit, int(mask.sum()))
            if min_score is not None:
                valid = np.flatnonzero(scores >= min_score)
                if not len(valid):
                    return []
                order = valid[np.argsort(-scores[valid], kind="stable")[:limit]]
            else:
                order = np.argsort(-scores, kind="stable")[:limit]
        return [self.ids[i] for i in order]
