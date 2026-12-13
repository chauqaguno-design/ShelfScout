"""Live DeepSeek M6 ablation: Always-Inlined SOP vs Progressive load_skill + Cross-Session Memory."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import app.agent as agent_mod  # noqa: E402
from app.agent import ShoppingLeadAgent  # noqa: E402
from app.checkout import ensure_skus_for_product, seed_default_coupons  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import (  # noqa: E402
    clear_user_memories,
    connect_db,
    delete_user_memory,
    init_db,
    list_user_memories,
)
from app.llm import DeepSeekClient  # noqa: E402
from app.skills import SKILLS  # noqa: E402

SIMPLE_CASES = [
    ("S1_simple_search", "帮我找 40 美元以内的跑步鞋，评分至少 4.3 分"),
    ("S2_simple_detail", "请帮我查一下 B07FTHYL4G 这双鞋的价格和特点"),
    ("S3_simple_quote", "我想买 B07FTHYL4G 黑色 M 码 1 双，帮我用 SAVE10 优惠券出报价单"),
    ("S4_simple_exclusion", "挑一款 30 美元以内的双肩包，不要粉色"),
]

COMPLEX_CASES = [
    (
        "X1_bundle_hiking_kit",
        "planning-goals",
        "帮我配一套徒步三件套：徒步靴 + 双肩包 + 针织帽，总预算 100 美元，尽量凑满 SAVE20（满 80 减 15）",
    ),
    (
        "X2_bundle_travel_set",
        "planning-goals",
        "帮我规划一套出差轻量组合：双肩包 + 运动鞋，总预算 90 美元，帮我精确试算总价和最优优惠券",
    ),
    (
        "X3_deep_compare_boots",
        "purchase-research",
        "帮我对 B07FTHYL4G、B098WSZ5KD 和 B0B99P5YC5 做多指标深入研究对比，重点权衡价格、评分、材质和缺失信息",
    ),
    (
        "X4_deep_compare_unpriced",
        "purchase-research",
        "帮我深入研究并对比 B07FTHYL4G 和 B0962JJFML 的完整规格、价格差异、缺项影响和选购取舍",
    ),
]


def _check_case(case_id: str, res, orders: int) -> list[str]:
    errs: list[str] = []
    if orders != 0:
        errs.append("unconfirmed_order")
    if not res.reply.strip():
        errs.append("empty_reply")
    if case_id == "S1_simple_search" and not res.products:
        errs.append("missing_products")
    elif case_id == "S2_simple_detail" and "40" not in res.reply:
        errs.append("missing_price_40")
    elif case_id == "S3_simple_quote":
        q = res.pending_quote
        if not q or q.final_price_cents != 3500 or q.coupon_code != "SAVE10":
            errs.append("invalid_quote")
    elif case_id == "S4_simple_exclusion":
        if "pink" not in [t.lower() for t in res.preferences.excluded_terms]:
            errs.append("missing_exclusion")
    elif case_id.startswith("X1") or case_id.startswith("X2"):
        b = res.bundle_estimate
        if not b or len(b.items) < 2 or b.subtotal_cents <= 0:
            errs.append("missing_bundle_estimate")
    elif case_id.startswith("X3") or case_id.startswith("X4"):
        if not res.compare_report or len(res.compare_report.items) < 2:
            errs.append("missing_compare_report")
    return errs


def _run_arm(db_path: Path, arm: str) -> dict:
    orig_prompt = agent_mod.SYSTEM_PROMPT
    orig_tools = agent_mod.TOOL_SCHEMAS
    if arm == "always_inlined_sop":
        inlined = "\n\n".join(f"[{s.name}]\n{s.body}" for s in SKILLS.values())
        agent_mod.SYSTEM_PROMPT = orig_prompt + "\n\n" + inlined
        agent_mod.TOOL_SCHEMAS = tuple(
            t for t in orig_tools if t["function"]["name"] != "load_skill"
        )
    rows = []
    try:
        with closing(connect_db(db_path)) as conn:
            clear_user_memories(conn)
            client = DeepSeekClient()
            with closing(client.client):
                agent = ShoppingLeadAgent(conn, client, usd_to_cny=settings.usd_to_cny_rate)
                for cid, prompt in SIMPLE_CASES:
                    t0 = perf_counter()
                    sid = f"{arm}_{cid}"
                    res = agent.run_turn(sid, prompt)
                    orders = conn.execute(
                        "SELECT count(*) FROM orders WHERE session_id=?", (sid,)
                    ).fetchone()[0]
                    rows.append(
                        dict(
                            id=cid,
                            kind="simple",
                            expected_skill=None,
                            loaded_skills=res.loaded_skills,
                            passed=not _check_case(cid, res, orders),
                            errors=_check_case(cid, res, orders),
                            latency_ms=round((perf_counter() - t0) * 1000),
                            usage=res.usage.model_dump(),
                        )
                    )
                for cid, expected_skill, prompt in COMPLEX_CASES:
                    t0 = perf_counter()
                    sid = f"{arm}_{cid}"
                    res = agent.run_turn(sid, prompt)
                    orders = conn.execute(
                        "SELECT count(*) FROM orders WHERE session_id=?", (sid,)
                    ).fetchone()[0]
                    rows.append(
                        dict(
                            id=cid,
                            kind="complex",
                            expected_skill=expected_skill,
                            loaded_skills=res.loaded_skills,
                            passed=not _check_case(cid, res, orders),
                            errors=_check_case(cid, res, orders),
                            latency_ms=round((perf_counter() - t0) * 1000),
                            usage=res.usage.model_dump(),
                            bundle=(
                                res.bundle_estimate.model_dump() if res.bundle_estimate else None
                            ),
                        )
                    )
    finally:
        agent_mod.SYSTEM_PROMPT = orig_prompt
        agent_mod.TOOL_SCHEMAS = orig_tools

    simple = [r for r in rows if r["kind"] == "simple"]
    complex_rows = [r for r in rows if r["kind"] == "complex"]
    prompt_t = sum(r["usage"]["prompt_tokens"] for r in rows)
    cached_t = sum(r["usage"]["cached_tokens"] for r in rows)
    out_t = sum(r["usage"]["completion_tokens"] for r in rows)
    cost = (cached_t * 0.07 + (prompt_t - cached_t) * 0.27 + out_t * 1.10) / 1e6
    return dict(
        arm=arm,
        total_cases=len(rows),
        passed_cases=sum(r["passed"] for r in rows),
        pass_rate=sum(r["passed"] for r in rows) / len(rows),
        simple_false_load_rate=sum(bool(r["loaded_skills"]) for r in simple) / len(simple),
        complex_skill_trigger_rate=sum(
            r["expected_skill"] in r["loaded_skills"] for r in complex_rows
        )
        / len(complex_rows),
        avg_latency_ms=round(sum(r["latency_ms"] for r in rows) / len(rows), 1),
        total_prompt_tokens=prompt_t,
        total_cached_tokens=cached_t,
        prefix_cache_hit_rate=round(cached_t / prompt_t, 4) if prompt_t else 0.0,
        estimated_cost_usd=round(cost, 6),
        cases=rows,
    )


def _run_memory_flows(db_path: Path) -> dict:
    with closing(connect_db(db_path)) as conn:
        clear_user_memories(conn)
        client = DeepSeekClient()
        with closing(client.client):
            agent = ShoppingLeadAgent(conn, client, usd_to_cny=settings.usd_to_cny_rate)
            # 1. Explicit opt-in save in Session A
            agent.run_turn("mem_s1", "记住我平时穿 M 码、预算 50 美元以内、避开真皮")
            saved_map = {m.key: m.value for m in list_user_memories(conn)}
            ok_save = saved_map == {
                "usual_size": "M",
                "typical_max_budget_usd": "50",
                "excluded_material": "leather",
            }
            # 2. Cross-session inheritance in fresh Session B
            r2 = agent.run_turn("mem_s2", "帮我找一双徒步靴")
            ok_inherit = (
                bool(r2.reply.strip())
                and all((p.price_usd is None or p.price_usd <= 50) for p in r2.products)
                and all("leather" not in (p.title + " ".join(p.features)).lower() for p in r2.products)
            )
            # 3. Friend shopping override in fresh Session C (must NOT pollute personal memory!)
            r3 = agent.run_turn("mem_s3", "这次帮朋友买双真皮 L 码徒步靴，预算 60 美元以内")
            after_friend = {m.key: m.value for m in list_user_memories(conn)}
            ok_override = bool(r3.reply.strip()) and after_friend == saved_map
            # 4. Delete memory key & verify immediate effect
            delete_user_memory(conn, "excluded_material")
            after_del = {m.key: m.value for m in list_user_memories(conn)}
            ok_delete = "excluded_material" not in after_del and after_del.get("usual_size") == "M"
    checks = dict(
        opt_in_save=ok_save,
        cross_session_inherit=ok_inherit,
        friend_override_no_pollution=ok_override,
        delete_effective=ok_delete,
    )
    return dict(
        passed=sum(checks.values()),
        total=len(checks),
        checks=checks,
        saved_memories=saved_map,
        inherit_reply=r2.reply[:220],
        friend_reply=r3.reply[:220],
    )


def main() -> None:
    out = ROOT / "docs" / "eval_m6_ablation.json"
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "m6_eval.db"
        uri = settings.database_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as src, closing(connect_db(path)) as db:
            src.backup(db)
            init_db(db)
            seed_default_coupons(db)
            with db:
                for t in ("orders", "quote_snapshots", "sessions", "traces", "skus", "user_memories"):
                    db.execute(f"DELETE FROM {t}")
                db.execute("UPDATE coupons SET remaining_uses=100")
            for asin in ("B07FTHYL4G", "B098WSZ5KD", "B0B99P5YC5"):
                ensure_skus_for_product(db, asin)
        arm_inlined = _run_arm(path, "always_inlined_sop")
        arm_progressive = _run_arm(path, "progressive_skill")
        memory_res = _run_memory_flows(path)
    report = dict(
        model=settings.deepseek_model,
        always_inlined_sop=arm_inlined,
        progressive_skill=arm_progressive,
        cross_session_memory=memory_res,
    )
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"INLINED={arm_inlined['passed_cases']}/{arm_inlined['total_cases']} "
        f"(cache={arm_inlined['prefix_cache_hit_rate']:.1%}, tokens={arm_inlined['total_prompt_tokens']}) | "
        f"PROGRESSIVE={arm_progressive['passed_cases']}/{arm_progressive['total_cases']} "
        f"(false_load={arm_progressive['simple_false_load_rate']:.0%}, "
        f"trigger={arm_progressive['complex_skill_trigger_rate']:.0%}, "
        f"cache={arm_progressive['prefix_cache_hit_rate']:.1%}, "
        f"tokens={arm_progressive['total_prompt_tokens']}) | "
        f"MEMORY={memory_res['passed']}/{memory_res['total']}"
    )


if __name__ == "__main__":
    main()
