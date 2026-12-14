import json
from contextlib import closing

import numpy as np
import pytest

from app.config import settings
from app.db import connect_db, import_catalog_jsonl
from app.dense import DenseCatalogIndex, OnnxCrossEncoder, OnnxEmbedder, catalog, digest
from app.retrieval import fuse, search_products
from app.schemas import PreferenceLedger, SearchFilters, TraceStep
from app.tools import TOOL_SCHEMAS, execute_tool


@pytest.fixture()
def conn(tmp_path):
    path = tmp_path / "items.jsonl"
    rows = [
        dict(
            parent_asin=f"A{i:03}",
            title="Red Shoe" if i < 110 else "Blue Shoe",
            categories=["Shoes"],
            price=10 if i < 135 else 99,
        )
        for i in range(140)
    ]
    rows.append(dict(parent_asin="PIN", title="Blue Shoe Lapel Pin", price=1))
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    with closing(connect_db(tmp_path / "db")) as db:
        import_catalog_jsonl(db, path)
        yield db


class Encoder:
    def load(self):
        return self

    def metadata(self):
        return {"dim": 384}

    def encode(self, texts):
        return np.eye(len(texts), 384, dtype="float32")


@pytest.fixture()
def index(conn, tmp_path):
    ids, fingerprint, _ = catalog(conn)
    matrix = np.zeros((len(ids), 384), dtype="float32")
    matrix[:, 1] = 1
    matrix[:110] = matrix[-1] = Encoder().encode([""])[0]
    np.save(tmp_path / "embeddings.npy", matrix)
    (tmp_path / "asins.json").write_text(json.dumps(ids))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(
                row_count=len(ids),
                dim=384,
                dtype="float32",
                catalog_fingerprint=fingerprint,
                embeddings_sha256_prefix=digest(tmp_path / "embeddings.npy"),
            )
        )
    )
    loaded = DenseCatalogIndex(tmp_path, Encoder()).load(conn)
    assert loaded.degraded_reason is None
    return loaded


def test_exact_pre_filter(conn, index):
    v = index.embedder.encode(["shoe"])[0]
    assert index.search(v, set()) == []
    assert index.search(v, {"A112", "A110", "unknown"}) == ["A110", "A112"]
    r = search_products(
        conn, SearchFilters(query="shoe", color="blue", max_price_usd=20), top_k=30, retriever=index
    )
    assert r.eligible_count == r.total_candidates == 25
    assert [i.product.parent_asin for i in r.items] == [f"A{i:03}" for i in range(110, 135)]
    assert all(i.dense_rank == i.fts_or_rank for i in r.items)


def test_empty_eligible_never_encodes(conn, index, monkeypatch):
    monkeypatch.setattr(index.embedder, "encode", lambda _: pytest.fail("empty filter encoded"))
    r = search_products(conn, SearchFilters(query="shoe", max_price_usd=0), retriever=index)
    assert not r.items and r.eligible_count == r.total_candidates == 0
    assert r.stage_ms["embed_ms"] == r.stage_ms["dense_ms"] == 0


def test_fusion_collapses_duplicate_votes():
    legs = [["A", "B"], ["A", "B"], ["B", "X", "A"]]
    assert fuse(*legs)[0][0] == "B"
    assert fuse(*legs, "three_way_flat")[0][0] == "A"


def test_missing_or_stale(conn, index, tmp_path):
    conn.execute("UPDATE products SET title='Different' WHERE parent_asin='A001'")
    assert "fingerprint" in index.load(conn).degraded_reason
    (tmp_path / "manifest.json").unlink()
    r = search_products(conn, SearchFilters(query="shoe"), retriever=index.load(conn))
    assert r.retrieval_mode == "fts_only" and "manifest.json" in r.degraded_reason and r.items


def test_top_twenty_only_and_failure(conn, index):
    class Reverse:
        def score(self, query, docs):
            assert len(docs) == 20 and all("Blue" in d and "Pin" not in d for d in docs)
            return list(range(len(docs)))

    filters = SearchFilters(query="shoe", color="blue", max_price_usd=20)
    result = search_products(conn, filters, retriever=index, reranker=Reverse(), top_k=30)
    assert result.retrieval_mode == "hybrid_rerank"
    assert result.items[0].product.parent_asin == "A129"
    assert result.items[0].rerank_score == 19
    assert result.items[20].product.parent_asin == "A130"
    assert result.items[20].rerank_score is None
    result = search_products(
        conn, filters, retriever=index, reranker=OnnxCrossEncoder(index.directory)
    )
    assert result.retrieval_mode == "hybrid_rrf" and "rerank" in result.degraded_reason


def test_trace_and_contract(conn, index):
    trace = TraceStep(step=1, kind="tool_call", name="search_catalog")
    execute_tool(
        conn,
        trace.name,
        {"query": "blue shoe"},
        PreferenceLedger(),
        compare=None,
        event=trace,
        retriever=index,
    )
    assert len(TOOL_SCHEMAS) == 8
    assert trace.retrieval_mode == "hybrid_rrf" and trace.eligible_count == 140
    assert trace.total_candidates >= 100
    assert trace.stage_ms.keys() == {"filter_ms", "fts_ms", "embed_ms", "dense_ms", "rerank_ms"}


def test_local_onnx():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    embed = OnnxEmbedder(settings.embedding_model_dir)
    ce = OnnxCrossEncoder(settings.reranker_model_dir)
    if not all(p.is_file() for p in (embed.model, embed.tokenizer, ce.model, ce.tokenizer)):
        pytest.skip("local ONNX files absent")
    vectors = embed.encode(["Sun Hat", "Sun Hat Lapel Pin"])
    assert vectors.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    hat, pin = ce.score("Sun Hat", ["Sun Hat", "Sun Hat Lapel Pin"])
    assert hat > pin


def test_runtime_dense_failure_keeps_lexical(conn, index, monkeypatch):
    def broken(_):
        raise RuntimeError("inference unavailable")

    monkeypatch.setattr(index.embedder, "encode", broken)
    f = SearchFilters(query="blue shoe", max_price_usd=20)
    r = search_products(conn, f, retriever=index)
    assert r.retrieval_mode == "fts_only" and "inference unavailable" in r.degraded_reason
    assert r.items == search_products(conn, f, channels="lexical").items


def test_reordered_asins_refused(conn, index):
    path = index.directory / "asins.json"
    path.write_text(json.dumps(index.ids[::-1]))
    assert "ASIN" in index.load(conn).degraded_reason


def test_frozen_pool_is_complete():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]

    def read(path):
        return json.loads((root / path).read_text("utf8"))

    cases = read("data/eval/retrieval_benchmark.json")
    labels = read("data/eval/retrieval_qrels.json")["judgments"]
    result = read("docs/eval_retrieval_ablation.json")
    assert len(cases) == len(labels) == 130 and sum(q["split"] == "test" for q in cases) == 100
    for case in cases:
        key = case["id"]
        arms = result["runs"]
        assert (key in arms["flat"]) == (case["split"] == "dev")
        pool = {a for arm in arms.values() if key in arm for a in arm[key]["ids"][:10]}
        assert pool == set(labels[key]) and set(labels[key].values()) <= {0, 1, 2}
        assert set(arms["E3"][key]["ids"]) == set(arms["E4"][key]["ids"])
        if case["bucket"] == "verified_zero_hit":
            assert not pool and result["zero_check"]["passes"][key] == 0
