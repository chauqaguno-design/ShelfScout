"""Full 972-query Alibaba eMCR E6 ablation: LLM Listwise Reranking over E5b Top-10.

Measures the pure ranking lift of adding a single lightweight DeepSeek listwise
rerank call over the Top-10 candidates returned by E5b (mirroring how ShelfScout's
online lead agent inspects the Top-10 catalog summaries before selecting picks),
without modifying any production backend code.

Strict zero-leakage protocol:
- DeepSeek ONLY sees the raw user query and the 10 compact candidate summaries
  (price, category, brand, title, concise details). No qrels, no task_type.
- Both E5b Top-10 candidate pools and LLM rerank results are cached to JSONL for
  100% reproducibility and zero-waste resumption.
- Evaluated with exact official Alibaba eMCR formulas + 10,000x Bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from app.config import _ZH_MODEL, settings  # noqa: E402
from app.db import connect_db, get_product  # noqa: E402
from app.dense import DenseCatalogIndex, build_embedder  # noqa: E402
from app.retrieval import search_products  # noqa: E402
from app.schemas import SearchFilters  # noqa: E402
from eval_zh_agentic_retrieval import build_filters  # noqa: E402
from eval_zh_retrieval_ablation import (  # noqa: E402
    load_emcr_queries,
    paired_bootstrap_ci,
    pct,
    per_query_metrics,
)

RERANK_SYSTEM = """你是中文电商导购精排器。给定用户的中文购物查询和最多 10 个候选商品（编号 1..N），请严格按与用户全部需求的综合契合度从高到低重排所有编号，只输出 JSON：{"order": [编号数组]}。

排序准则（优先级从高到低）：
1. 主商品身份精准：必须买对用户真正想要的主商品；把答非所问、把搭配/背景词当主商品（如问搭配秀禾服的头饰却给秀禾服）、或把配件当主商品的候选排到后面。
2. 硬约束与否定排除：严格遵守用户的价格上限/区间、品牌、材质与“不要/不含/排除”否定条件；若用户要求现货/马上发货，标题含“不发货/仅询价”的排到后面；若用户排除某功能或材质，含该排除项的排到后面。
3. 细粒度功能与场景匹配：优先把完全满足具体功能（如蓝牙同步、档位、适用场景、材质规格）的商品排在首位。

只输出合法 JSON 对象 {"order": [...]}，必须包含去重后的有效整数编号。"""


def compact_candidate_line(idx: int, prod) -> str:
    price = f"¥{prod.price_cny:g}" if prod.price_cny is not None else "未知价"
    cat = prod.categories[-1] if prod.categories else ""
    brand = prod.details.get("品牌") or prod.details.get("Brand") or ""
    # Keep up to 4 concise non-redundant key specs + 1 short OCR/feature snippet
    specs = []
    for k, v in prod.details.items():
        if k in ("品牌", "Brand", "品类") or not v:
            continue
        specs.append(f"{k}:{str(v)[:20]}")
        if len(specs) >= 4:
            break
    spec_str = " ".join(specs)
    ocr_hint = ""
    if prod.features:
        ocr_hint = str(prod.features[0])[:60]
    parts = [f"[{idx}] {price}"]
    if brand:
        parts.append(f"品牌:{brand[:16]}")
    if cat:
        parts.append(f"类目:{cat[:16]}")
    parts.append(prod.title[:70])
    if spec_str:
        parts.append(f"属性({spec_str})")
    if ocr_hint:
        parts.append(f"详情({ocr_hint})")
    return " | ".join(parts)


def rerank_one(client: OpenAI, model: str, qid: str, query_text: str, cand_lines: list[str], n: int) -> dict:
    if n <= 1:
        return {
            "qid": qid,
            "order": list(range(1, n + 1)),
            "rerank_ms": 0.0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
        }
    user_msg = f"用户查询：{query_text}\n\n候选商品：\n" + "\n".join(cand_lines)
    t0 = perf_counter()
    last_err = None
    for _ in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_tokens=120,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": RERANK_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                timeout=30.0,
            )
            ms = (perf_counter() - t0) * 1000.0
            raw = (resp.choices[0].message.content or "{}").strip()
            obj = json.loads(raw)
            raw_order = obj.get("order") if isinstance(obj, dict) else []
            order: list[int] = []
            if isinstance(raw_order, list):
                for x in raw_order:
                    try:
                        xi = int(x)
                    except Exception:
                        continue
                    if 1 <= xi <= n and xi not in order:
                        order.append(xi)
            # Append any omitted indices in original E5b rank order
            for xi in range(1, n + 1):
                if xi not in order:
                    order.append(xi)
            usage = resp.usage
            cached = 0
            if usage and getattr(usage, "prompt_tokens_details", None):
                cached = int(getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0)
            return {
                "qid": qid,
                "order": order,
                "rerank_ms": round(ms, 2),
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
                "cached_tokens": cached,
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    return {
        "qid": qid,
        "order": list(range(1, n + 1)),
        "rerank_ms": round((perf_counter() - t0) * 1000.0, 2),
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "error": last_err,
    }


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
    parser.add_argument(
        "--parse-cache",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\emcr_972_llm_parsed.jsonl"
        ),
    )
    parser.add_argument(
        "--e5b-pool-cache",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\emcr_972_e5b_top10.jsonl"
        ),
    )
    parser.add_argument(
        "--rerank-cache",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\emcr_972_e6_rerank.jsonl"
        ),
    )
    parser.add_argument(
        "--prev-json",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\eval_zh_retrieval_ablation_full_with_e5.json"
        ),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\eval_zh_retrieval_ablation_full_with_e6.json"
        ),
    )
    parser.add_argument("--md-out", type=Path, default=ROOT / "docs" / "eval_zh_retrieval_ablation_report.md")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    if not settings.deepseek_api_key.strip():
        raise SystemExit("DEEPSEEK_API_KEY is missing in .env")

    conn = connect_db(args.db)
    in_db = {r[0] for r in conn.execute("SELECT parent_asin FROM products")}
    data = load_emcr_queries(args.benchmark, in_db)
    pos_qids = data["pos_qids"]
    queries = data["queries"]
    qrels = data["qrels"]

    parses = {
        json.loads(line)["qid"]: json.loads(line).get("parsed") or {}
        for line in args.parse_cache.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    # Step 1: Collect (or load cached) exact E1, E4, E5b Top-10 ranked ASIN lists
    pools: dict[str, dict] = {}
    if args.e5b_pool_cache.exists():
        for line in args.e5b_pool_cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                pools[rec["qid"]] = rec

    missing_pools = [qid for qid in pos_qids if qid not in pools]
    if missing_pools:
        print(f"Building E1/E4/E5b Top-10 pool cache for {len(missing_pools)} queries...", flush=True)
        embedder = build_embedder(_ZH_MODEL, locale="zh")
        retriever = DenseCatalogIndex(args.index_dir, embedder).load(conn)
        if retriever.degraded_reason:
            raise RuntimeError(f"Dense index degraded: {retriever.degraded_reason}")

        # Pre-encode distinct query texts (raw + rewritten) ONCE to make local retrieval blazing fast!
        t0 = perf_counter()
        text_set = set()
        for qid in missing_pools:
            raw_q = queries[qid]["query"]
            strict_f, _ = build_filters(raw_q, parses[qid])
            text_set.add(raw_q)
            text_set.add(strict_f.query)
        unique_texts = sorted(text_set)
        vec_map = {}
        batch = 32
        for i in range(0, len(unique_texts), batch):
            chunk = unique_texts[i : i + batch]
            vecs = embedder.encode(chunk)
            for txt, v in zip(chunk, vecs):
                vec_map[txt] = retriever.search(v, None)[:100]
        print(f"  Pre-encoded {len(unique_texts)} unique queries in {perf_counter() - t0:.1f}s", flush=True)

        t1 = perf_counter()
        with args.e5b_pool_cache.open("a", encoding="utf-8") as pf:
            for idx, qid in enumerate(missing_pools, 1):
                raw_q = queries[qid]["query"]
                strict_f, relaxed_f = build_filters(raw_q, parses[qid])

                r1 = search_products(conn, SearchFilters(query=raw_q), top_k=10, channels="lexical")
                r4 = search_products(
                    conn, SearchFilters(query=raw_q), top_k=10,
                    dense_ranks=vec_map[raw_q], channels="hybrid", fusion_mode="two_stage",
                )
                r5a = search_products(
                    conn, strict_f, top_k=10,
                    dense_ranks=vec_map[strict_f.query], channels="hybrid", fusion_mode="two_stage",
                )
                ranked_5b = [i.product.parent_asin for i in r5a.items]
                if len(ranked_5b) < 10 and (strict_f.brand or strict_f.material):
                    r_rel = search_products(
                        conn, relaxed_f, top_k=10,
                        dense_ranks=vec_map[strict_f.query], channels="hybrid", fusion_mode="two_stage",
                    )
                    for item in r_rel.items:
                        if item.product.parent_asin not in ranked_5b:
                            ranked_5b.append(item.product.parent_asin)
                if len(ranked_5b) < 10:
                    r_rew = search_products(
                        conn, SearchFilters(query=strict_f.query), top_k=10,
                        dense_ranks=vec_map[strict_f.query], channels="hybrid", fusion_mode="two_stage",
                    )
                    for item in r_rew.items:
                        if item.product.parent_asin not in ranked_5b:
                            ranked_5b.append(item.product.parent_asin)
                rec = {
                    "qid": qid,
                    "e1": [i.product.parent_asin for i in r1.items],
                    "e4": [i.product.parent_asin for i in r4.items],
                    "e5b": ranked_5b[:10],
                }
                pools[qid] = rec
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if idx % 250 == 0 or idx == len(missing_pools):
                    print(f"  Pool built: {idx}/{len(missing_pools)} ({perf_counter() - t1:.1f}s)", flush=True)

    # Step 2: Run (or resume) 16-worker DeepSeek Listwise Rerank over E5b Top-10
    reranks: dict[str, dict] = {}
    if args.rerank_cache.exists():
        for line in args.rerank_cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if "qid" in rec and "error" not in rec:
                    reranks[rec["qid"]] = rec

    todo = [qid for qid in pos_qids if qid not in reranks]
    print(f"E6 Listwise Rerank: {len(reranks)} cached, {len(todo)} to rerank via {settings.deepseek_model} (workers={args.workers})", flush=True)

    if todo:
        # Build compact candidate strings on main thread (SQLite connection safety)
        prod_cache = {}
        prompts_todo: list[tuple[str, str, list[str], int]] = []
        for qid in todo:
            asins = pools[qid]["e5b"]
            lines = []
            for i, asin in enumerate(asins, 1):
                if asin not in prod_cache:
                    prod_cache[asin] = get_product(conn, asin)
                prod = prod_cache[asin]
                if prod:
                    lines.append(compact_candidate_line(i, prod))
                else:
                    lines.append(f"[{i}] {asin}")
            prompts_todo.append((qid, queries[qid]["query"], lines, len(asins)))

        client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
        lock = threading.Lock()
        done_n = 0
        t_rr = perf_counter()
        with args.rerank_cache.open("a", encoding="utf-8") as rf:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(rerank_one, client, settings.deepseek_model, qid, qt, cl, n): qid
                    for qid, qt, cl, n in prompts_todo
                }
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        reranks[rec["qid"]] = rec
                        rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        rf.flush()
                        done_n += 1
                        if done_n % 100 == 0 or done_n == len(prompts_todo):
                            print(f"  Reranked {done_n}/{len(prompts_todo)} ({perf_counter() - t_rr:.1f}s)", flush=True)

    # Step 3: Score E1, E4, E5b, E6 identically
    tot_prompt = sum(reranks[q].get("prompt_tokens", 0) for q in pos_qids)
    tot_cached = sum(reranks[q].get("cached_tokens", 0) for q in pos_qids)
    tot_comp = sum(reranks[q].get("completion_tokens", 0) for q in pos_qids)
    tot_uncached = max(0, tot_prompt - tot_cached)
    est_cost_usd = (tot_cached * 0.028 + tot_uncached * 0.28 + tot_comp * 0.42) / 1_000_000.0
    rr_ms_list = [float(reranks[q].get("rerank_ms", 0.0)) for q in pos_qids]
    rr_errors = sum(1 for q in pos_qids if "error" in reranks[q])
    print(
        f"E6 Rerank LLM stats: prompt={tot_prompt:,} (cached={tot_cached:,}, {100*tot_cached/max(1,tot_prompt):.1f}%), "
        f"comp={tot_comp:,}, est_cost=${est_cost_usd:.4f}, errors={rr_errors}, "
        f"P50={pct(rr_ms_list,50):.0f}ms P95={pct(rr_ms_list,95):.0f}ms",
        flush=True,
    )

    arms_scores: dict[str, dict[str, list[float]]] = {
        k: defaultdict(list) for k in ("E1_bm25_dual", "E4_bare_hybrid", "E5b_agentic_backoff", "E6_listwise_rerank")
    }
    arms_buckets: dict[str, dict[str, list[float]]] = {
        k: defaultdict(list) for k in arms_scores
    }
    arms_buckets_p1: dict[str, dict[str, list[float]]] = {
        k: defaultdict(list) for k in arms_scores
    }

    for qid in pos_qids:
        b = queries[qid]["bucket"]
        e5b_ids = pools[qid]["e5b"]
        order = reranks[qid]["order"]
        e6_ids = [e5b_ids[i - 1] for i in order if 1 <= i <= len(e5b_ids)]
        for arm_id, ranked_ids in (
            ("E1_bm25_dual", pools[qid]["e1"]),
            ("E4_bare_hybrid", pools[qid]["e4"]),
            ("E5b_agentic_backoff", e5b_ids),
            ("E6_listwise_rerank", e6_ids),
        ):
            qm = per_query_metrics(ranked_ids, qrels[qid])
            for mk, mv in qm.items():
                arms_scores[arm_id][mk].append(mv)
            arms_buckets[arm_id][b].append(qm["ndcg@10"])
            arms_buckets_p1[arm_id][b].append(qm["precision@1"])

    summary_arms = {}
    for arm_id in ("E1_bm25_dual", "E4_bare_hybrid", "E5b_agentic_backoff", "E6_listwise_rerank"):
        s = {mk: float(np.mean(vs)) for mk, vs in arms_scores[arm_id].items()}
        s["buckets_ndcg10"] = {b: float(np.mean(vs)) for b, vs in sorted(arms_buckets[arm_id].items())}
        s["buckets_p1"] = {b: float(np.mean(vs)) for b, vs in sorted(arms_buckets_p1[arm_id].items())}
        summary_arms[arm_id] = s
        print(
            f"  {arm_id:22s} | P@1={s['precision@1']*100:5.2f}% | "
            f"MRR@10={s['mrr@10']*100:5.2f}% | R@10={s['recall@10']*100:5.2f}% | "
            f"nDCG@10={s['ndcg@10']:.4f} | Hit@5={s['hit@5']*100:5.2f}% | Hit@10={s['hit@10']*100:5.2f}%",
            flush=True,
        )

    comparisons = [
        ("E6_listwise_rerank", "E5b_agentic_backoff", "E6 (主模型精排) vs E5b (LLM 预过滤+退避)"),
        ("E6_listwise_rerank", "E4_bare_hybrid", "E6 (主模型精排) vs E4 (裸两级 RRF)"),
        ("E6_listwise_rerank", "E1_bm25_dual", "E6 (主模型精排) vs E1 (裸双路 BM25)"),
    ]
    ci_e6 = {}
    for a, b, title in comparisons:
        ci_e6[f"{a}_vs_{b}"] = {"title": title}
        for m in ("precision@1", "mrr@10", "recall@10", "ndcg@10", "hit@5"):
            mean_d, lo, hi = paired_bootstrap_ci(arms_scores[a][m], arms_scores[b][m])
            ci_e6[f"{a}_vs_{b}"][m] = [round(mean_d * 100, 2), round(lo * 100, 2), round(hi * 100, 2)]

    prev_data = json.loads(args.prev_json.read_text(encoding="utf-8"))
    out_payload = {
        **prev_data,
        "e6_rerank_meta": {
            "model": settings.deepseek_model,
            "prompt_tokens": tot_prompt,
            "cached_tokens": tot_cached,
            "completion_tokens": tot_comp,
            "est_cost_usd": round(est_cost_usd, 4),
            "errors": rr_errors,
            "rerank_p50_ms": round(pct(rr_ms_list, 50), 1),
            "rerank_p95_ms": round(pct(rr_ms_list, 95), 1),
        },
        "e6_arms": summary_arms,
        "e6_bootstrap_ci_pp": ci_e6,
    }
    args.json_out.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Append Section 5 to docs/eval_zh_retrieval_ablation_report.md (idempotent)
    md = args.md_out.read_text(encoding="utf-8")
    marker = "\n## 五、主模型 Listwise 精排重排"
    if marker in md:
        md = md.split(marker)[0]

    def fmt_ci(t):
        sign = "+" if t[0] >= 0 else ""
        return f"{sign}{t[0]:.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"

    sec5 = [
        "",
        "## 五、主模型 Listwise 精排重排（E6：模拟线上主 Agent 审阅 Top-10 选品，全量 972 题）",
        "",
        f"- **实验协议**：不修改任何后端检索代码，直接在 `E5b` 返回的 Top-10 商品摘要（价格、品牌、类目、标题、核心属性与首条详情）上叠加 1 步 `{settings.deepseek_model}` Listwise 精排重排（`temperature=0.0`，零真值泄露），衡量主模型最后一公里精排的真实净收益。",
        f"- **实测开销**：全量 972 题 Listwise 精排 P50 / P95 为 **{pct(rr_ms_list,50):.0f} / {pct(rr_ms_list,95):.0f} ms**，Prefix Cache 命中率 **{100*tot_cached/max(1,tot_prompt):.1f}%**，972 题总估算 API 成本 **\\${est_cost_usd:.4f}**（错误数 {rr_errors}）。",
        "",
        "| 组别 | 完整阶梯方案（972 道阿里官方中文查询） | P@1 | MRR@10 | Recall@10 | nDCG@10 | Hit@5 | Hit@10 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_id, label in (
        ("E1_bm25_dual", "E1 · 裸双路 BM25（纯词法基线）"),
        ("E4_bare_hybrid", "E4 · 裸两级 RRF（BM25 + BGE-M3）"),
        ("E5b_agentic_backoff", "E5b · DeepSeek 约束预过滤 + 渐进退避 + 两级 RRF"),
        ("E6_listwise_rerank", "**E6 · E5b Top-10 + 主模型 Listwise 精排重排**"),
    ):
        r = summary_arms[arm_id]
        b0 = "**" if arm_id == "E6_listwise_rerank" else ""
        sec5.append(
            f"| {b0}{arm_id}{b0} | {label} | {b0}{r['precision@1']*100:.2f}%{b0} | "
            f"{b0}{r['mrr@10']*100:.2f}%{b0} | {b0}{r['recall@10']*100:.2f}%{b0} | "
            f"{b0}{r['ndcg@10']:.4f}{b0} | {b0}{r['hit@5']*100:.2f}%{b0} | "
            f"{b0}{r['hit@10']*100:.2f}%{b0} |"
        )

    sec5.extend([
        "",
        "### E6 精排配对 Bootstrap 95% 置信区间（10,000 次重采样）",
        "",
        "| 对照组 | ΔP@1 (pp) | ΔMRR@10 (pp) | ΔRecall@10 (pp) | ΔnDCG@10 (×100) | ΔHit@5 (pp) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for _, row in ci_e6.items():
        sec5.append(
            f"| {row['title']} | {fmt_ci(row['precision@1'])} | {fmt_ci(row['mrr@10'])} | "
            f"{fmt_ci(row['recall@10'])} | {fmt_ci(row['ndcg@10'])} | {fmt_ci(row['hit@5'])} |"
        )

    sec5.extend([
        "",
        "### 按任务大类分桶对比（P@1 / nDCG@10：E1 BM25 → E4 裸 RRF → E6 主模型精排）",
        "",
        "| 任务大类 | 题数 | E1 P@1 | E4 P@1 | E5b P@1 | **E6 P@1** | E4 nDCG@10 | **E6 nDCG@10** |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    bucket_counts = prev_data["bucket_counts"]
    for b, cnt in sorted(bucket_counts.items(), key=lambda x: -x[1]):
        p1_1 = summary_arms["E1_bm25_dual"]["buckets_p1"].get(b, 0.0) * 100
        p1_4 = summary_arms["E4_bare_hybrid"]["buckets_p1"].get(b, 0.0) * 100
        p1_5 = summary_arms["E5b_agentic_backoff"]["buckets_p1"].get(b, 0.0) * 100
        p1_6 = summary_arms["E6_listwise_rerank"]["buckets_p1"].get(b, 0.0) * 100
        n4 = summary_arms["E4_bare_hybrid"]["buckets_ndcg10"].get(b, 0.0)
        n6 = summary_arms["E6_listwise_rerank"]["buckets_ndcg10"].get(b, 0.0)
        sec5.append(
            f"| {b} | {cnt} | {p1_1:.1f}% | {p1_4:.1f}% | {p1_5:.1f}% | **{p1_6:.1f}%** | {n4:.4f} | **{n6:.4f}** |"
        )

    args.md_out.write_text(md.rstrip() + "\n" + "\n".join(sec5) + "\n", encoding="utf-8")
    print("Updated report with Section 5 (E6):", args.md_out, flush=True)


if __name__ == "__main__":
    main()
