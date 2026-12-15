"""Official Alibaba eMCR (972-query) Chinese retrieval ablation for ShelfScout.

Runs 5 controlled retrieval arms directly through ``app.retrieval.search_products``
on the 18,971-product Chinese Taobao catalog (``data/shelfscout_zh.db``) + local
``BAAI/bge-m3`` ONNX dense index (``data/index_zh``), evaluated strictly with the
official Alibaba eMCR graded qrels and metric formulas (Precision@1, MRR@10,
Recall@10, nDCG@10, Hit@5, Hit@10) + paired Bootstrap 95% CIs + CPU P50/P95 latency.

Zero LLM API calls; 100% deterministic and reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.config import _ZH_MODEL  # noqa: E402
from app.dense import DenseCatalogIndex, build_embedder  # noqa: E402
from app.retrieval import search_products  # noqa: E402
from app.schemas import SearchFilters  # noqa: E402

ARMS = (
    ("E0_bm25_or", "bm25", "two_stage", "单路 BM25 OR"),
    ("E1_bm25_dual", "lexical", "two_stage", "双路 BM25 (AND+OR)"),
    ("E2_bge_m3_dense", "dense", "two_stage", "纯 BGE-M3 向量"),
    ("E3_hybrid_flat", "hybrid", "three_way_flat", "三路平铺 RRF"),
    ("E4_hybrid_two_stage", "hybrid", "two_stage", "两级融合 RRF (线上)"),
)

POS_THRESHOLD = 7  # Official eMCR: rel = 2^score - 1; score==3 => rel==7


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bucket_of(task_type: str) -> str:
    t = (task_type or "").lower()
    if "negative" in t:
        return "negative_排除否定"
    if "price" in t:
        return "price_价格约束"
    if "scene" in t:
        return "scene_场景需求"
    if "implicit" in t:
        return "implicit_隐式意图"
    if "brand" in t:
        return "brand_品牌纠错"
    if "sku" in t:
        return "sku_规格型号"
    return "other_通用改写扩展"


def _dcg(gains: list[float], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def per_query_metrics(ranked: list[str], rel_docs: dict[str, int]) -> dict[str, float]:
    ideal = sorted((g for g in rel_docs.values() if g > 0), reverse=True)
    n_pos = sum(1 for g in rel_docs.values() if g >= POS_THRESHOLD)
    gains = [max(rel_docs.get(d, 0), 0) for d in ranked]
    hits = [1 if g >= POS_THRESHOLD else 0 for g in gains]

    idcg10 = _dcg(ideal, 10)
    ndcg10 = _dcg(gains, 10) / idcg10 if idcg10 > 0 else 0.0
    idcg5 = _dcg(ideal, 5)
    ndcg5 = _dcg(gains, 5) / idcg5 if idcg5 > 0 else 0.0

    p1 = float(hits[0]) if hits else 0.0
    hit5 = 1.0 if sum(hits[:5]) > 0 else 0.0
    hit10 = 1.0 if sum(hits[:10]) > 0 else 0.0
    recall10 = (sum(hits[:10]) / n_pos) if n_pos > 0 else 0.0
    mrr10 = 0.0
    for i, h in enumerate(hits[:10], start=1):
        if h:
            mrr10 = 1.0 / i
            break
    return {
        "precision@1": p1,
        "mrr@10": mrr10,
        "recall@10": recall10,
        "ndcg@10": ndcg10,
        "hit@5": hit5,
        "hit@10": hit10,
        "ndcg@5": ndcg5,
    }


def load_emcr_queries(benchmark_path: Path, in_db: set[str]):
    queries: dict[str, dict] = {}
    qrels_all: dict[str, dict[str, int]] = defaultdict(dict)
    q_index: dict[str, str] = {}
    total_rows = 0
    with benchmark_path.open("r", encoding="utf-8") as f:
        for line in f:
            total_rows += 1
            row = json.loads(line)
            q = row.get("query", "")
            cid = str(row.get("content_id", ""))
            sc = int(row.get("score", 0))
            tt = row.get("task_type", "")
            if q not in q_index:
                qid = f"q{len(q_index)}"
                q_index[q] = qid
                queries[qid] = {"qid": qid, "query": q, "task_type": tt, "bucket": bucket_of(tt)}
            qid = q_index[q]
            if cid in in_db and sc >= 1:
                rel = (2 ** sc) - 1
                if rel > qrels_all[qid].get(cid, 0):
                    qrels_all[qid][cid] = rel

    pos_qids = [
        qid for qid in queries
        if any(rel >= POS_THRESHOLD for rel in qrels_all[qid].values())
    ]
    graded_qids = [qid for qid in queries if qrels_all[qid]]
    return {
        "total_rows": total_rows,
        "total_queries": len(queries),
        "graded_qids": graded_qids,
        "pos_qids": pos_qids,
        "queries": queries,
        "qrels": dict(qrels_all),
    }


def paired_bootstrap_ci(
    a_vals: list[float], b_vals: list[float], *, n_boot: int = 10000, seed: int = 42
) -> tuple[float, float, float]:
    diffs = np.asarray(a_vals, dtype=float) - np.asarray(b_vals, dtype=float)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def pct(vals: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype=float), q)) if vals else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\emcr_benchmark.jsonl"
        ),
    )
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "shelfscout_zh.db")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "data" / "index_zh")
    parser.add_argument("--json-out", type=Path, default=ROOT / "docs" / "eval_zh_retrieval_ablation.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "docs" / "eval_zh_retrieval_ablation_report.md")
    args = parser.parse_args()

    conn = sqlite3.connect(str(args.db))
    conn.row_factory = sqlite3.Row
    in_db = {r[0] for r in conn.execute("SELECT parent_asin FROM products")}
    data = load_emcr_queries(args.benchmark, in_db)
    pos_qids = data["pos_qids"]
    queries = data["queries"]
    qrels = data["qrels"]

    print(
        f"Loaded eMCR: {data['total_queries']} total queries, "
        f"{len(data['graded_qids'])} with score>=1 in DB, "
        f"{len(pos_qids)} with pos_perfect (score==3) in DB ({len(in_db)} products).",
        flush=True,
    )

    embedder = build_embedder(_ZH_MODEL, locale="zh")
    retriever = DenseCatalogIndex(args.index_dir, embedder).load(conn)
    if retriever.degraded_reason:
        raise RuntimeError(f"Dense index degraded: {retriever.degraded_reason}")

    # Warmup ONNX + FTS5 on 5 queries before timing.
    for qid in pos_qids[:5]:
        search_products(conn, SearchFilters(query=queries[qid]["query"]), top_k=10, retriever=retriever)

    # Pre-encode and time BGE-M3 single-query dense search once per query so E2/E3/E4
    # share exact deterministic dense rankings AND exact single-query embed+dense latency.
    dense_cache: dict[str, tuple[list[str], float, float]] = {}
    t_enc0 = perf_counter()
    for i, qid in enumerate(pos_qids, 1):
        qtext = queries[qid]["query"]
        t0 = perf_counter()
        vec = retriever.embedder.encode([qtext])[0]
        embed_ms = (perf_counter() - t0) * 1000.0
        t1 = perf_counter()
        ranked_ids = retriever.search(vec, None)[:100]
        dense_ms = (perf_counter() - t1) * 1000.0
        dense_cache[qid] = (ranked_ids, embed_ms, dense_ms)
        if i % 200 == 0 or i == len(pos_qids):
            print(f"  Encoded BGE-M3 queries: {i}/{len(pos_qids)} ({perf_counter() - t_enc0:.1f}s)", flush=True)

    # Deterministic shuffled order for fair OS cache behavior across queries.
    eval_order = list(pos_qids)
    random.Random(42).shuffle(eval_order)

    results: dict[str, dict] = {}
    per_arm_scores: dict[str, dict[str, list[float]]] = {}
    per_arm_buckets: dict[str, dict[str, list[float]]] = {}

    for arm_id, channels, fusion_mode, label in ARMS:
        t_arm = perf_counter()
        metric_lists: dict[str, list[float]] = defaultdict(list)
        bucket_ndcg: dict[str, list[float]] = defaultdict(list)
        bucket_p1: dict[str, list[float]] = defaultdict(list)
        latencies_ms: list[float] = []
        fts_latencies_ms: list[float] = []
        dense_latencies_ms: list[float] = []

        for qid in eval_order:
            qtext = queries[qid]["query"]
            dranks, embed_ms, dense_ms = dense_cache[qid]
            t0 = perf_counter()
            resp = search_products(
                conn,
                SearchFilters(query=qtext),
                top_k=10,
                dense_ranks=dranks if channels in ("dense", "hybrid") else None,
                channels=channels,
                fusion_mode=fusion_mode,
            )
            call_ms = (perf_counter() - t0) * 1000.0
            total_ms = call_ms + (embed_ms + dense_ms if channels in ("dense", "hybrid") else 0.0)
            latencies_ms.append(total_ms)
            fts_latencies_ms.append(resp.stage_ms.get("fts_ms", 0.0))
            if channels in ("dense", "hybrid"):
                dense_latencies_ms.append(embed_ms + dense_ms)

            ranked = [item.product.parent_asin for item in resp.items]
            qm = per_query_metrics(ranked, qrels[qid])
            for k, v in qm.items():
                metric_lists[k].append(v)
            b = queries[qid]["bucket"]
            bucket_ndcg[b].append(qm["ndcg@10"])
            bucket_p1[b].append(qm["precision@1"])

        summary = {k: float(np.mean(v)) for k, v in metric_lists.items()}
        summary["p50_ms"] = pct(latencies_ms, 50)
        summary["p95_ms"] = pct(latencies_ms, 95)
        summary["fts_p50_ms"] = pct(fts_latencies_ms, 50)
        summary["dense_p50_ms"] = pct(dense_latencies_ms, 50) if dense_latencies_ms else 0.0
        summary["dense_p95_ms"] = pct(dense_latencies_ms, 95) if dense_latencies_ms else 0.0
        summary["wall_s"] = perf_counter() - t_arm
        summary["label"] = label
        summary["buckets_ndcg10"] = {b: float(np.mean(vs)) for b, vs in sorted(bucket_ndcg.items())}
        summary["buckets_p1"] = {b: float(np.mean(vs)) for b, vs in sorted(bucket_p1.items())}

        results[arm_id] = summary
        per_arm_scores[arm_id] = dict(metric_lists)
        per_arm_buckets[arm_id] = dict(bucket_ndcg)
        print(
            f"  {arm_id:20s} | P@1={summary['precision@1']*100:5.2f}% | "
            f"MRR@10={summary['mrr@10']*100:5.2f}% | R@10={summary['recall@10']*100:5.2f}% | "
            f"nDCG@10={summary['ndcg@10']:.4f} | Hit@5={summary['hit@5']*100:5.2f}% | "
            f"P50={summary['p50_ms']:.1f}ms P95={summary['p95_ms']:.1f}ms",
            flush=True,
        )

    # Paired bootstrap 95% CIs (in percentage points for P@1/MRR@10/R@10/Hit@5, x100 for nDCG@10)
    comparisons = [
        ("E4_hybrid_two_stage", "E1_bm25_dual", "两级融合 RRF vs 双路 BM25"),
        ("E4_hybrid_two_stage", "E2_bge_m3_dense", "两级融合 RRF vs 纯 BGE-M3"),
        ("E4_hybrid_two_stage", "E3_hybrid_flat", "两级融合 RRF vs 三路平铺 RRF"),
        ("E2_bge_m3_dense", "E1_bm25_dual", "纯 BGE-M3 vs 双路 BM25"),
    ]
    ci_table = {}
    for a, b, title in comparisons:
        ci_table[f"{a}_vs_{b}"] = {"title": title}
        for m in ("precision@1", "mrr@10", "recall@10", "ndcg@10", "hit@5"):
            mean_d, lo, hi = paired_bootstrap_ci(per_arm_scores[a][m], per_arm_scores[b][m])
            ci_table[f"{a}_vs_{b}"][m] = [round(mean_d * 100, 2), round(lo * 100, 2), round(hi * 100, 2)]

    bucket_counts = defaultdict(int)
    for qid in eval_order:
        bucket_counts[queries[qid]["bucket"]] += 1

    manifest = json.loads((args.index_dir / "manifest.json").read_text(encoding="utf-8"))
    payload = {
        "dataset": "alibabagroup/eMCR (Search_Tao official benchmark)",
        "benchmark_sha256": sha256_file(args.benchmark),
        "catalog_products": len(in_db),
        "total_official_queries": data["total_queries"],
        "evaluated_pos_queries": len(pos_qids),
        "index_manifest": manifest,
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "arms": results,
        "bootstrap_ci_pp": ci_table,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render clean Markdown report
    lines = [
        "# ShelfScout 中文淘宝全品类（阿里官方 eMCR 972 题）RAG 检索消融报告",
        "",
        f"- **评测基准**：阿里开源 `alibabagroup/eMCR` 原版中文商品检索基准（`emcr_benchmark.jsonl`，SHA-256 `{payload['benchmark_sha256'][:16]}`）",
        f"- **商品底库**：清洗后 **{len(in_db):,}** 件真实淘宝中文商品（`data/shelfscout_zh.db`）+ 本地 `BAAI/bge-m3` 1024-dim FP16 向量索引（37.05 MiB）",
        f"- **评测集规模**：官方总计 {data['total_queries']:,} 道查询中，**{len(pos_qids)} 道**在清洗库内含官方满分真值（`pos_perfect / score=3`），覆盖全部 48 类官方任务（价格、否定、场景、隐式意图、品牌纠错、SKU 等）",
        "- **评测口径**：严格复用阿里官方 `src/mcr/eval/metrics.py` 公式（分级增益 `2^score - 1`，二元正例 `score == 3`）；零大模型改写、零 API 费用、100% 确定性复现",
        "",
        "## 一、五组检索控制变量总表（972 道官方中文查询，全库 18,971 件检索）",
        "",
        "| 组别 | 检索方案 | P@1 | MRR@10 | Recall@10 | nDCG@10 | Hit@5 | Hit@10 | CPU P50 (ms) | CPU P95 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_id, _, _, _ in ARMS:
        r = results[arm_id]
        bold = "**" if arm_id == "E4_hybrid_two_stage" else ""
        lines.append(
            f"| {bold}{arm_id}{bold} | {bold}{r['label']}{bold} | "
            f"{bold}{r['precision@1']*100:.2f}%{bold} | {bold}{r['mrr@10']*100:.2f}%{bold} | "
            f"{bold}{r['recall@10']*100:.2f}%{bold} | {bold}{r['ndcg@10']:.4f}{bold} | "
            f"{bold}{r['hit@5']*100:.2f}%{bold} | {bold}{r['hit@10']*100:.2f}%{bold} | "
            f"{r['p50_ms']:.1f} | {r['p95_ms']:.1f} |"
        )

    lines.extend([
        "",
        "## 二、配对 Bootstrap 95% 置信区间（10,000 次重采样，单位：百分点 / nDCG×100）",
        "",
        "| 对照组 | ΔP@1 (pp) | ΔMRR@10 (pp) | ΔRecall@10 (pp) | ΔnDCG@10 (×100) | ΔHit@5 (pp) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, row in ci_table.items():
        def fmt_ci(t):
            sign = "+" if t[0] >= 0 else ""
            return f"{sign}{t[0]:.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
        lines.append(
            f"| {row['title']} | {fmt_ci(row['precision@1'])} | {fmt_ci(row['mrr@10'])} | "
            f"{fmt_ci(row['recall@10'])} | {fmt_ci(row['ndcg@10'])} | {fmt_ci(row['hit@5'])} |"
        )

    lines.extend([
        "",
        "## 三、按官方任务大类分桶（nDCG@10）",
        "",
        "| 任务大类 | 题数 | E0 单路 BM25 | E1 双路 BM25 | E2 纯 BGE-M3 | E3 平铺 RRF | E4 两级 RRF |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for b, cnt in sorted(bucket_counts.items(), key=lambda x: -x[1]):
        lines.append(
            f"| {b} | {cnt} | "
            f"{results['E0_bm25_or']['buckets_ndcg10'].get(b, 0):.4f} | "
            f"{results['E1_bm25_dual']['buckets_ndcg10'].get(b, 0):.4f} | "
            f"{results['E2_bge_m3_dense']['buckets_ndcg10'].get(b, 0):.4f} | "
            f"{results['E3_hybrid_flat']['buckets_ndcg10'].get(b, 0):.4f} | "
            f"**{results['E4_hybrid_two_stage']['buckets_ndcg10'].get(b, 0):.4f}** |"
        )

    args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved report to:", args.md_out, flush=True)


if __name__ == "__main__":
    main()
