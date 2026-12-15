"""Full 972-query Alibaba eMCR Agentic Retrieval ablation (E5).

Compares bare retrieval arms (E0–E4) against ShelfScout's LLM structured filter
extraction + deterministic SQLite Pre-filter + BM25/BGE-M3 two-stage RRF (E5)
across ALL 972 official Alibaba eMCR queries that have score==3 ground truth in
``data/shelfscout_zh.db``.

Strict zero-leakage protocol:
- DeepSeek ONLY sees the raw ``query`` text (no task_type, no anchor, no qrels).
- Every parsed query is cached to ``--parse-cache`` JSONL for full reproducibility
  and zero-waste resumption.
- Evaluated with the exact official Alibaba eMCR metric definitions
  (Precision@1, MRR@10, Recall@10, nDCG@10, Hit@5, Hit@10) + 10,000x Bootstrap CI.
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
from app.db import connect_db  # noqa: E402
from app.dense import DenseCatalogIndex, build_embedder  # noqa: E402
from app.retrieval import search_products  # noqa: E402
from app.schemas import SearchFilters  # noqa: E402
from eval_zh_retrieval_ablation import (  # noqa: E402
    load_emcr_queries,
    paired_bootstrap_ci,
    pct,
    per_query_metrics,
)

SYSTEM_PROMPT = """你是中文电商搜索查询解析器。把用户的中文购物查询拆成结构化检索条件，只输出严格 JSON 对象，不要输出任何额外解释。

字段说明（未提及的字段设为 null 或空数组）：
- "query": string，必填。保留正向商品核心词（品类、品牌、型号、核心属性、适用场景转换后的具体商品词），移除价格上限/下限短语和“不要/不含/排除”之后的否定词。
- "min_price_cny": number | null。仅当用户明确给出最低价或价格区间下限时填写；如说“300元左右”可填 200（宽松下限）。
- "max_price_cny": number | null。仅当用户明确给出最高预算（如“200元以内/不超过500/500以下”）时填写精确数字；如说“300元左右”可填 400（宽松上限）。
- "brand": string | null。仅当用户明确指定具体品牌名（修正明显错别字）时填写，否则 null。
- "material": string | null。仅当用户明确要求某单一核心材质（如“纯棉”“不锈钢”“真皮”“紫檀木”“玻璃”）时填写，不要填复合描述。
- "excluded_terms": string[]。用户明确排斥的属性/成分/材质/功能词（如“不含热敷”->["热敷"]，“不要仿皮蟒蛇皮”->["仿皮","蟒蛇皮"]，“不要塑料”->["塑料"]）；仅提取简短精准的实体/属性词，不要把整句长描述放进去，如果排除的是抽象风格或主观评价则留空数组。

原则：宁可少填过严过滤，不要误杀目标商品；重点做好正向 query 清洗改写、明确价格区间和精准排除词提取。"""


def parse_one(client: OpenAI, model: str, qid: str, query_text: str) -> dict:
    t0 = perf_counter()
    last_err = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_tokens=220,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": query_text},
                ],
                timeout=30.0,
            )
            ms = (perf_counter() - t0) * 1000.0
            raw = (resp.choices[0].message.content or "{}").strip()
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                parsed = {}
            usage = resp.usage
            cached = 0
            if usage and getattr(usage, "prompt_tokens_details", None):
                cached = int(getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0)
            return {
                "qid": qid,
                "raw_query": query_text,
                "parsed": parsed,
                "llm_ms": round(ms, 2),
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
                "cached_tokens": cached,
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    return {
        "qid": qid,
        "raw_query": query_text,
        "parsed": {"query": query_text},
        "llm_ms": round((perf_counter() - t0) * 1000.0, 2),
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "error": last_err,
    }


def _clean_num(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        x = float(val)
        return x if 0 < x <= 500000 else None
    except Exception:
        return None


def _clean_str(val, max_len: int = 40) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s[:max_len] if s else None


def build_filters(raw_query: str, parsed: dict) -> tuple[SearchFilters, SearchFilters]:
    """Return (strict_filters, relaxed_filters) built strictly from parsed fields."""
    q = _clean_str(parsed.get("query"), 160) or raw_query
    min_p = _clean_num(parsed.get("min_price_cny"))
    max_p = _clean_num(parsed.get("max_price_cny"))
    if min_p is not None and max_p is not None and min_p > max_p:
        min_p, max_p = None, max_p
    brand = _clean_str(parsed.get("brand"), 32)
    material = _clean_str(parsed.get("material"), 24)
    raw_excl = parsed.get("excluded_terms")
    excl: list[str] = []
    if isinstance(raw_excl, list):
        for item in raw_excl:
            s = _clean_str(item, 16)
            if s and len(s) <= 8 and s not in excl:
                excl.append(s)

    strict = SearchFilters(
        query=q,
        min_price_usd=min_p,
        max_price_usd=max_p,
        brand=brand,
        material=material,
        must_exclude=excl,
    )
    # Relaxed keeps rewritten query + explicit numeric price + exclusions, drops brand/material
    relaxed = SearchFilters(
        query=q,
        min_price_usd=min_p,
        max_price_usd=max_p,
        must_exclude=excl,
    )
    return strict, relaxed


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
        "--base-json",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\eval_zh_retrieval_ablation.json"
        ),
    )
    parser.add_argument(
        "--parse-cache",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\emcr_972_llm_parsed.jsonl"
        ),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path(
            r"C:\Users\13286\.gemini\antigravity\brain\e4939b9c-951e-4a06-af35-e2f12c1444d9\scratch\eval_zh_retrieval_ablation_full_with_e5.json"
        ),
    )
    parser.add_argument("--md-out", type=Path, default=ROOT / "docs" / "eval_zh_retrieval_ablation_report.md")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    if not settings.deepseek_api_key.strip():
        raise SystemExit("DEEPSEEK_API_KEY is missing in .env")

    conn = connect_db(args.db)
    in_db = {r[0] for r in conn.execute("SELECT parent_asin FROM products")}
    data = load_emcr_queries(args.benchmark, in_db)
    pos_qids = data["pos_qids"]
    queries = data["queries"]
    qrels = data["qrels"]

    # Load existing cached LLM parses (resumable!)
    cached_parses: dict[str, dict] = {}
    if args.parse_cache.exists():
        for line in args.parse_cache.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "qid" in rec and "error" not in rec:
                cached_parses[rec["qid"]] = rec

    todo = [qid for qid in pos_qids if qid not in cached_parses]
    print(f"eMCR 972 queries: {len(cached_parses)} cached, {len(todo)} to parse via {settings.deepseek_model} (workers={args.workers})", flush=True)

    if todo:
        client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
        lock = threading.Lock()
        t_start = perf_counter()
        done_count = 0
        args.parse_cache.parent.mkdir(parents=True, exist_ok=True)
        with args.parse_cache.open("a", encoding="utf-8") as cf:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(parse_one, client, settings.deepseek_model, qid, queries[qid]["query"]): qid
                    for qid in todo
                }
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        cached_parses[rec["qid"]] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_count += 1
                        if done_count % 100 == 0 or done_count == len(todo):
                            print(
                                f"  Parsed {done_count}/{len(todo)} ({perf_counter() - t_start:.1f}s)",
                                flush=True,
                            )

    # Token & cost summary (DeepSeek V3 pricing: $0.028/1M cached in, $0.28/1M uncached in, $0.42/1M out)
    tot_prompt = sum(cached_parses[q].get("prompt_tokens", 0) for q in pos_qids)
    tot_cached = sum(cached_parses[q].get("cached_tokens", 0) for q in pos_qids)
    tot_comp = sum(cached_parses[q].get("completion_tokens", 0) for q in pos_qids)
    tot_uncached = max(0, tot_prompt - tot_cached)
    est_cost_usd = (tot_cached * 0.028 + tot_uncached * 0.28 + tot_comp * 0.42) / 1_000_000.0
    llm_ms_list = [float(cached_parses[q].get("llm_ms", 0.0)) for q in pos_qids]
    parse_errors = sum(1 for q in pos_qids if "error" in cached_parses[q])
    print(
        f"LLM parse stats: prompt={tot_prompt:,} (cached={tot_cached:,}, {100*tot_cached/max(1,tot_prompt):.1f}%), "
        f"comp={tot_comp:,}, est_cost=${est_cost_usd:.4f}, errors={parse_errors}, "
        f"LLM P50={pct(llm_ms_list,50):.0f}ms P95={pct(llm_ms_list,95):.0f}ms",
        flush=True,
    )

    # Load production BGE-M3 dense index
    embedder = build_embedder(_ZH_MODEL, locale="zh")
    retriever = DenseCatalogIndex(args.index_dir, embedder).load(conn)
    if retriever.degraded_reason:
        raise RuntimeError(f"Dense index degraded: {retriever.degraded_reason}")

    # Warmup
    for qid in pos_qids[:5]:
        search_products(conn, SearchFilters(query=queries[qid]["query"]), top_k=10, retriever=retriever)

    # Re-run E1 (dual BM25) and E4 (bare two-stage hybrid) alongside E5a (strict 1-shot) & E5b (resilient backoff)
    # on the EXACT same pos_qids order so paired Bootstrap 95% CIs are 100% aligned!
    arms_scores: dict[str, dict[str, list[float]]] = {
        k: defaultdict(list) for k in ("E1_bm25_dual", "E4_bare_hybrid", "E5a_agentic_strict", "E5b_agentic_backoff")
    }
    arms_buckets: dict[str, dict[str, list[float]]] = {
        k: defaultdict(list) for k in ("E1_bm25_dual", "E4_bare_hybrid", "E5a_agentic_strict", "E5b_agentic_backoff")
    }
    arms_lat: dict[str, list[float]] = {k: [] for k in arms_scores}
    e5a_zero_hits = 0
    e5b_backoff_used = 0
    e5_has_price = 0
    e5_has_excl = 0

    t_eval = perf_counter()
    for idx, qid in enumerate(pos_qids, 1):
        raw_q = queries[qid]["query"]
        b = queries[qid]["bucket"]
        parsed = cached_parses[qid].get("parsed") or {}
        strict_f, relaxed_f = build_filters(raw_q, parsed)
        if strict_f.max_price_usd is not None or strict_f.min_price_usd is not None:
            e5_has_price += 1
        if strict_f.must_exclude:
            e5_has_excl += 1

        # E1: Dual BM25 bare
        t0 = perf_counter()
        r1 = search_products(conn, SearchFilters(query=raw_q), top_k=10, channels="lexical")
        arms_lat["E1_bm25_dual"].append((perf_counter() - t0) * 1000.0)

        # E4: Bare Two-Stage Hybrid RRF
        t0 = perf_counter()
        r4 = search_products(conn, SearchFilters(query=raw_q), top_k=10, retriever=retriever, channels="hybrid", fusion_mode="two_stage")
        arms_lat["E4_bare_hybrid"].append((perf_counter() - t0) * 1000.0)

        # E5a: LLM Structured Pre-filter + Two-Stage Hybrid RRF (strict 1-shot, zero backoff)
        t0 = perf_counter()
        r5a = search_products(conn, strict_f, top_k=10, retriever=retriever, channels="hybrid", fusion_mode="two_stage")
        t5a_ms = (perf_counter() - t0) * 1000.0
        arms_lat["E5a_agentic_strict"].append(t5a_ms)
        if not r5a.items:
            e5a_zero_hits += 1

        # E5b: Agentic Pre-filter + graceful backfill/backoff when strict filter yields <10 candidates
        t0 = perf_counter()
        ranked_5b = [item.product.parent_asin for item in r5a.items]
        used_backoff = False
        if len(ranked_5b) < 10 and (strict_f.brand or strict_f.material):
            r_rel = search_products(conn, relaxed_f, top_k=10, retriever=retriever, channels="hybrid", fusion_mode="two_stage")
            for item in r_rel.items:
                if item.product.parent_asin not in ranked_5b:
                    ranked_5b.append(item.product.parent_asin)
            used_backoff = True
        if len(ranked_5b) < 10:
            # Backfill tail with rewritten-query hybrid (preserving top strict-compliant items first)
            r_rew = search_products(
                conn, SearchFilters(query=strict_f.query), top_k=10, retriever=retriever, channels="hybrid", fusion_mode="two_stage"
            )
            for item in r_rew.items:
                if item.product.parent_asin not in ranked_5b:
                    ranked_5b.append(item.product.parent_asin)
            used_backoff = True
        ranked_5b = ranked_5b[:10]
        if used_backoff:
            e5b_backoff_used += 1
        arms_lat["E5b_agentic_backoff"].append(t5a_ms + (perf_counter() - t0) * 1000.0)

        for arm_id, ranked_ids in (
            ("E1_bm25_dual", [i.product.parent_asin for i in r1.items]),
            ("E4_bare_hybrid", [i.product.parent_asin for i in r4.items]),
            ("E5a_agentic_strict", [i.product.parent_asin for i in r5a.items]),
            ("E5b_agentic_backoff", ranked_5b),
        ):
            qm = per_query_metrics(ranked_ids, qrels[qid])
            for mk, mv in qm.items():
                arms_scores[arm_id][mk].append(mv)
            arms_buckets[arm_id][b].append(qm["ndcg@10"])

        if idx % 200 == 0 or idx == len(pos_qids):
            print(f"  Evaluated {idx}/{len(pos_qids)} ({perf_counter() - t_eval:.1f}s)", flush=True)

    summary_arms = {}
    for arm_id in ("E1_bm25_dual", "E4_bare_hybrid", "E5a_agentic_strict", "E5b_agentic_backoff"):
        s = {mk: float(np.mean(vs)) for mk, vs in arms_scores[arm_id].items()}
        s["ret_p50_ms"] = pct(arms_lat[arm_id], 50)
        s["ret_p95_ms"] = pct(arms_lat[arm_id], 95)
        s["buckets_ndcg10"] = {b: float(np.mean(vs)) for b, vs in sorted(arms_buckets[arm_id].items())}
        summary_arms[arm_id] = s
        print(
            f"  {arm_id:20s} | P@1={s['precision@1']*100:5.2f}% | "
            f"MRR@10={s['mrr@10']*100:5.2f}% | R@10={s['recall@10']*100:5.2f}% | "
            f"nDCG@10={s['ndcg@10']:.4f} | Hit@5={s['hit@5']*100:5.2f}% | Hit@10={s['hit@10']*100:5.2f}% | "
            f"RetP95={s['ret_p95_ms']:.1f}ms",
            flush=True,
        )

    comparisons = [
        ("E5b_agentic_backoff", "E4_bare_hybrid", "E5b (LLM 预过滤+退避) vs E4 (裸两级 RRF)"),
        ("E5b_agentic_backoff", "E1_bm25_dual", "E5b (LLM 预过滤+退避) vs E1 (裸双路 BM25)"),
        ("E5a_agentic_strict", "E4_bare_hybrid", "E5a (LLM 严格预过滤) vs E4 (裸两级 RRF)"),
    ]
    ci_new = {}
    for a, b, title in comparisons:
        ci_new[f"{a}_vs_{b}"] = {"title": title}
        for m in ("precision@1", "mrr@10", "recall@10", "ndcg@10", "hit@5", "hit@10"):
            mean_d, lo, hi = paired_bootstrap_ci(arms_scores[a][m], arms_scores[b][m])
            ci_new[f"{a}_vs_{b}"][m] = [round(mean_d * 100, 2), round(lo * 100, 2), round(hi * 100, 2)]

    base_data = json.loads(args.base_json.read_text(encoding="utf-8"))
    out_payload = {
        **base_data,
        "agentic_meta": {
            "model": settings.deepseek_model,
            "prompt_tokens": tot_prompt,
            "cached_tokens": tot_cached,
            "completion_tokens": tot_comp,
            "est_cost_usd": round(est_cost_usd, 4),
            "parse_errors": parse_errors,
            "llm_p50_ms": round(pct(llm_ms_list, 50), 1),
            "llm_p95_ms": round(pct(llm_ms_list, 95), 1),
            "queries_with_price_filter": e5_has_price,
            "queries_with_excluded_terms": e5_has_excl,
            "e5a_zero_hit_queries": e5a_zero_hits,
            "e5b_backoff_used_queries": e5b_backoff_used,
        },
        "agentic_arms": summary_arms,
        "agentic_bootstrap_ci_pp": ci_new,
    }
    args.json_out.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Append Section 4 to docs/eval_zh_retrieval_ablation_report.md (idempotent replace if re-run)
    md = args.md_out.read_text(encoding="utf-8")
    marker = "\n## 四、Agentic Retrieval 消融"
    if marker in md:
        md = md.split(marker)[0]

    def fmt_ci(t):
        sign = "+" if t[0] >= 0 else ""
        return f"{sign}{t[0]:.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"

    sec4 = [
        "",
        "## 四、Agentic Retrieval 消融：挂 DeepSeek 结构化约束解析 + SQLite Pre-filter（全量 972 题）",
        "",
        f"- **零泄露协议**：`{settings.deepseek_model}` 仅见原始中文查询文本（无任务标签、无候选商品、无真值），结构化拆出正向改写 `query`、数值价格区间、`brand`/`material` 与否定 `excluded_terms`，再送入 ShelfScout 同一套 `search_products()`（SQLite Pre-filter + BM25/BGE-M3 两级 RRF）。",
        f"- **实测开销**：全量 972 题共触发价格预过滤 **{e5_has_price}** 题、否定排除 **{e5_has_excl}** 题；Prefix Cache 命中率 **{100*tot_cached/max(1,tot_prompt):.1f}%**，972 题总估算 API 成本 **\\${est_cost_usd:.4f}**；LLM 解析 P50 / P95 为 **{pct(llm_ms_list,50):.0f} / {pct(llm_ms_list,95):.0f} ms**。",
        f"- **严格过滤 vs 渐进退避对照**：`E5a`（1-shot 严格 Pre-filter，无退避，其中 {e5a_zero_hits} 题严格条件零命中）与 `E5b`（当严格过滤不足 10 条时先放宽品牌/材质、再以改写正向词补齐尾部的线上渐进策略，保持合规商品严格居前）。",
        "",
        "| 组别 | 方案（972 道官方中文查询） | P@1 | MRR@10 | Recall@10 | nDCG@10 | Hit@5 | Hit@10 | 检索 P95 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_id, label in (
        ("E1_bm25_dual", "裸双路 BM25（无 LLM）"),
        ("E4_bare_hybrid", "裸两级 RRF（BM25+BGE-M3，无 LLM）"),
        ("E5a_agentic_strict", "E5a · DeepSeek 严格 Pre-filter + 两级 RRF（无退避）"),
        ("E5b_agentic_backoff", "**E5b · DeepSeek Pre-filter + 渐进退避 + 两级 RRF**"),
    ):
        r = summary_arms[arm_id]
        b0 = "**" if arm_id == "E5b_agentic_backoff" else ""
        sec4.append(
            f"| {b0}{arm_id}{b0} | {label} | {b0}{r['precision@1']*100:.2f}%{b0} | "
            f"{b0}{r['mrr@10']*100:.2f}%{b0} | {b0}{r['recall@10']*100:.2f}%{b0} | "
            f"{b0}{r['ndcg@10']:.4f}{b0} | {b0}{r['hit@5']*100:.2f}%{b0} | "
            f"{b0}{r['hit@10']*100:.2f}%{b0} | {r['ret_p95_ms']:.1f} |"
        )

    sec4.extend([
        "",
        "### Agentic 配对 Bootstrap 95% 置信区间（10,000 次重采样）",
        "",
        "| 对照组 | ΔP@1 (pp) | ΔMRR@10 (pp) | ΔRecall@10 (pp) | ΔnDCG@10 (×100) | ΔHit@5 (pp) | ΔHit@10 (pp) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for _, row in ci_new.items():
        sec4.append(
            f"| {row['title']} | {fmt_ci(row['precision@1'])} | {fmt_ci(row['mrr@10'])} | "
            f"{fmt_ci(row['recall@10'])} | {fmt_ci(row['ndcg@10'])} | "
            f"{fmt_ci(row['hit@5'])} | {fmt_ci(row['hit@10'])} |"
        )

    sec4.extend([
        "",
        "### 按任务大类分桶提升（nDCG@10：裸 BM25 → 裸两级 RRF → E5b Agentic Pre-filter）",
        "",
        "| 任务大类 | 题数 | E1 裸 BM25 | E4 裸两级 RRF | E5a 严格 Pre-filter | E5b Agentic+退避 | E5b 相对 E4 变化 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    bucket_counts = base_data["bucket_counts"]
    for b, cnt in sorted(bucket_counts.items(), key=lambda x: -x[1]):
        v1 = summary_arms["E1_bm25_dual"]["buckets_ndcg10"].get(b, 0.0)
        v4 = summary_arms["E4_bare_hybrid"]["buckets_ndcg10"].get(b, 0.0)
        v5a = summary_arms["E5a_agentic_strict"]["buckets_ndcg10"].get(b, 0.0)
        v5b = summary_arms["E5b_agentic_backoff"]["buckets_ndcg10"].get(b, 0.0)
        diff = (v5b - v4) * 100
        sign = "+" if diff >= 0 else ""
        sec4.append(
            f"| {b} | {cnt} | {v1:.4f} | {v4:.4f} | {v5a:.4f} | **{v5b:.4f}** | {sign}{diff:.2f} |"
        )

    args.md_out.write_text(md.rstrip() + "\n" + "\n".join(sec4) + "\n", encoding="utf-8")
    print("Updated report:", args.md_out, flush=True)


if __name__ == "__main__":
    main()
