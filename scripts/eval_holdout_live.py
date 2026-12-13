"""Run real DeepSeek ShoppingLeadAgent on official untouched TikTok TechJam local_evaluator."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

import app.agent as agent_mod  # noqa: E402
from app.agent import ShoppingLeadAgent  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import clear_user_memories, connect_db, init_db, load_recent_asins  # noqa: E402
from app.llm import DeepSeekClient  # noqa: E402
from app.tools import execute_tool as _orig_execute_tool  # noqa: E402
from scripts.run_baseline import DOCS, KIT, load_module  # noqa: E402

_ATTR_ALIAS = {
    "category": "category", "品类": "category", "类目": "category", "类型": "category",
    "material": "material", "材质": "material", "面料": "material",
    "color": "color", "颜色": "color", "配色": "color",
    "size": "size", "尺码": "size", "大小": "size", "尺寸": "size",
    "style": "style", "风格": "style", "款式": "style", "版型": "style",
    "brand": "brand", "品牌": "brand",
    "budget": "budget", "预算": "budget", "价格": "budget", "价位": "budget",
    "feature": "feature", "功能": "feature", "特点": "feature", "特性": "feature",
    "use_case": "use_case", "用途": "use_case", "场景": "use_case",
    "other": "other",
}


def _map_attribute(raw: str | None, asked: set[str]) -> str | None:
    if not raw:
        return None
    key = raw.strip().lower()
    mapped = _ATTR_ALIAS.get(key)
    if not mapped:
        for alias, target in _ATTR_ALIAS.items():
            if alias in key:
                mapped = target
                break
    mapped = mapped or "other"
    if mapped in asked and mapped != "other":
        return None
    return mapped


def _execute_tool_top10(conn, name, args, ledger, **kwargs):
    if name == "search_catalog" and isinstance(args, dict):
        args = {**args, "top_k": max(int(args.get("top_k", 10) or 10), 10)}
    return _orig_execute_tool(conn, name, args, ledger, **kwargs)


class LiveTechJamAgent:
    """Thin adapter connecting real ShoppingLeadAgent(DeepSeek) to untouched local_evaluator."""

    def __init__(self, db_path: Path, max_steps: int = 4) -> None:
        self.db_path = db_path
        self.max_steps = max_steps
        self.asked: set[str] = set()
        self.cached_tokens = 0
        self.turn_latencies_ms: list[int] = []
        self.turns_run = 0
        self.errors: list[str] = []

    def reset(self, session_id: str, user_profile: dict) -> None:
        self.asked = set()

    def respond(self, session_id: str, user_message: str, turn: int, top_k: int) -> dict:
        t0 = perf_counter()
        with closing(connect_db(self.db_path)) as conn:
            client = DeepSeekClient()
            with closing(client.client):
                agent = ShoppingLeadAgent(
                    conn, client, max_steps=self.max_steps, usd_to_cny=settings.usd_to_cny_rate
                )
                try:
                    res = agent.run_turn(session_id, user_message)
                except Exception as exc:
                    self.errors.append(f"T{turn}:{type(exc).__name__}")
                    raise
                recent = load_recent_asins(conn, session_id).get("recent_search", [])
        self.turns_run += 1
        self.turn_latencies_ms.append(round((perf_counter() - t0) * 1000))
        self.cached_tokens += res.usage.cached_tokens
        ordered = list(dict.fromkeys([*(p.parent_asin for p in res.products), *recent]))[:top_k]
        ask = _map_attribute(res.ask_attribute, self.asked)
        if ask:
            self.asked.add(ask)
        return {
            "message": res.reply,
            "ask_attribute": ask,
            "recommendations": [{"parent_asin": asin} for asin in ordered],
            "usage": {
                "prompt_tokens": res.usage.prompt_tokens,
                "completion_tokens": res.usage.completion_tokens,
            },
        }


def _eval_one(args_tuple):
    evaluator, db_path, sample, index, max_steps = args_tuple
    adapter = LiveTechJamAgent(db_path, max_steps=max_steps)
    res = evaluator.evaluate(adapter, [sample], *index)
    session = res["sessions"][0]
    usage = res["reported_token_usage"]
    return {
        "session": session,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": adapter.cached_tokens,
        "completion_tokens": usage["completion_tokens"],
        "turns_run": adapter.turns_run,
        "latency_ms": sum(adapter.turn_latencies_ms),
        "errors": adapter.errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["holdout", "dev", "full"], default="holdout")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DOCS / "eval_holdout_live_deepseek.json")
    args = parser.parse_args()
    if not settings.deepseek_api_key:
        parser.error("DEEPSEEK_API_KEY is required")

    load_module("starter.agent", "starter_agent.py")
    evaluator = load_module("local_evaluator", "local_evaluator.py")
    samples = evaluator.load_jsonl(KIT / "public_set.jsonl")
    by_id = {row["sample_id"]: row for row in samples}
    split_ids = json.loads((DOCS / "split_seed42.json").read_text(encoding="utf-8"))
    chosen = samples if args.split == "full" else [by_id[i] for i in split_ids[args.split]]
    if args.limit > 0:
        chosen = chosen[: args.limit]
    index = evaluator.catalog_index(KIT / "catalog.jsonl")

    agent_mod.execute_tool = _execute_tool_top10
    t_start = perf_counter()
    try:
        with TemporaryDirectory() as tmp:
            tmp_db = Path(tmp) / "holdout_eval.db"
            uri = settings.database_path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as src, closing(connect_db(tmp_db)) as dst:
                src.backup(dst)
                init_db(dst)
                clear_user_memories(dst)
                with dst:
                    for table in ("orders", "quote_snapshots", "sessions", "traces", "skus"):
                        dst.execute(f"DELETE FROM {table}")
            jobs = [(evaluator, tmp_db, s, index, args.max_steps) for s in chosen]
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_eval_one, jobs))
    finally:
        agent_mod.execute_tool = _orig_execute_tool

    sessions = [r["session"] for r in rows]
    overall = evaluator.metric_summary(sessions)
    efficiency = max(0.0, min(1.0, (11.0 - float(overall["mttc"])) / 10.0))
    tech_score = 0.50 * overall["hit_rate_at_10"] + 0.30 * overall["mrr"] + 0.20 * efficiency
    grouped: dict[str, list[dict]] = defaultdict(list)
    for s in sessions:
        grouped[s["scenario_type"]].append(s)

    prompt_t = sum(r["prompt_tokens"] for r in rows)
    cached_t = sum(r["cached_tokens"] for r in rows)
    comp_t = sum(r["completion_tokens"] for r in rows)
    turns_total = sum(r["turns_run"] for r in rows)
    cost = (cached_t * 0.07 + max(0, prompt_t - cached_t) * 0.27 + comp_t * 1.10) / 1e6
    error_sessions = [
        {"sample_id": r["session"]["sample_id"], "errors": r["errors"]}
        for r in rows
        if r["errors"]
    ]
    report = {
        "model": settings.deepseek_model,
        "split": args.split,
        "sample_count": len(sessions),
        "wall_time_sec": round(perf_counter() - t_start, 2),
        "notes": (
            "Evaluated using untouched official TikTok TechJam 2026 local_evaluator.py. "
            "Adapter sets default search_catalog top_k=10 to match evaluator TOP_K=10 "
            "and maps Chinese attribute aliases to official ALLOWED_ATTRIBUTES."
        ),
        **overall,
        "efficiency": round(efficiency, 6),
        "recommended_technical_score": round(tech_score, 6),
        "scenario_metrics": {k: evaluator.metric_summary(grouped[k]) for k in sorted(grouped)},
        "telemetry": {
            "total_turns": turns_total,
            "avg_turns_per_session": round(turns_total / len(sessions), 2),
            "avg_turn_latency_ms": round(
                sum(r["latency_ms"] for r in rows) / max(1, turns_total), 1
            ),
            "total_prompt_tokens": prompt_t,
            "total_cached_tokens": cached_t,
            "total_completion_tokens": comp_t,
            "prefix_cache_hit_rate": round(cached_t / prompt_t, 4) if prompt_t else 0.0,
            "estimated_cost_usd": round(cost, 6),
            "error_session_count": len(error_sessions),
        },
        "error_sessions": error_sessions,
        "sessions": sessions,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"SPLIT={args.split} ({len(sessions)} sessions) | "
        f"Hit@10={report['hit_rate_at_10']:.4f} | MRR={report['mrr']:.4f} | "
        f"MTTC={report['mttc']:.3f} | TechScore={report['recommended_technical_score']:.4f} | "
        f"Cache={report['telemetry']['prefix_cache_hit_rate']:.1%} | "
        f"Cost=${report['telemetry']['estimated_cost_usd']:.4f} | "
        f"Errors={len(error_sessions)} | Time={report['wall_time_sec']}s"
    )


if __name__ == "__main__":
    main()
