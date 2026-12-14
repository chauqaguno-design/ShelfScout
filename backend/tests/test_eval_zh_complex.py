"""Offline evaluation of the evaluator using production SQLite, tools and agent."""

import json
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import sleep
from types import SimpleNamespace

import pytest
from app import checkout, db
from app.llm import ToolCall
from test_m2_agent import FakeLLMClient, call

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import eval_zh_complex as zh  # noqa: E402

BOOT, BAG, HAT, ALT, LEATHER, SCARF, JACKET, WOMEN, CHEAP, SILK, BLK_JKT, ALT_JKT = (
    f"B{i:09d}" for i in range(12)
)


@pytest.fixture(autouse=True)
def no_live(monkeypatch):
    monkeypatch.setattr(zh, "DeepSeekClient", lambda **kw: pytest.fail("live client in offline test"))


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "mini.db"
    catalog = tmp_path / "catalog.jsonl"
    rows = [
        (BOOT, "Men's Black Waterproof Hiking Boots", "Hiking Boots", 40, 4.6),
        (BAG, "Pink Backpack", "Backpacks", 21.01, 4.3),
        (HAT, "Summer Sun Hat", "Hats", 18.99, 4.3),
        (ALT, "Men's Trail Hiking Boots", "Hiking Boots", 33, 4.8),
        (LEATHER, "Men's Hiking Boots", "Hiking Boots", 42.5, 4.4),
        (SCARF, "Warm Winter Scarf", "Scarves", 20, 4.1),
        (JACKET, "Men's Red Jacket L", "Jackets", 65, 4.3),
        (WOMEN, "Women's Waterproof Hiking Boots", "Hiking Boots", 25, 4.7),
        (CHEAP, "Canvas Backpack", "Backpacks", 10, 4.2),
        (SILK, "Pink Silk Waterproof Hiking Boots", "Hiking Boots", 15, 5),
        (BLK_JKT, "Men's Black Softshell Jacket", "Jackets", 45, 4.4),
        (ALT_JKT, "Men's Trail Windbreaker Jacket", "Jackets", 38, 4.8),
    ]
    records = [dict(parent_asin=a, title=t, categories=[category], price=price,
                    average_rating=rating, features=["Genuine LEATHER" if a == LEATHER else "Soft"])
               for a, t, category, price, rating in rows]
    catalog.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    with closing(db.connect_db(path)) as c:
        db.import_catalog_jsonl(c, catalog)
        db.upsert_user_memory(c, "usual_size", "S")
    return path


@pytest.fixture
def conn(source):
    with closing(db.connect_db(source)) as c:
        yield c


def answer(*ids, reply="请查看商品，尚未下单。"):
    return json.dumps(dict(reply=reply, product_asins=ids), ensure_ascii=False)


def details(*ids):
    return [call("get_product_detail", parent_asin=a) for a in ids]


def script(code):
    if code.startswith("A"):
        ids = dict(A2=[BAG, HAT], A3=[BOOT, BAG]).get(code, [BOOT, BAG, HAT])
        budget = dict(A2=55, A3=75).get(code, 100)
        return [[ToolCall("skill", "load_skill", {"name": "planning-goals"}),
                 call("estimate_bundle", parent_asins=ids, budget_usd=budget)], answer(*ids)]
    if code in {"B1", "B3", "B4"}:
        asin = dict(B1=BLK_JKT, B3=LEATHER, B4=SCARF)[code]
        return [answer(reply="已记录"), details(asin), answer(asin)]
    if code == "C2":
        return [details(LEATHER), answer(LEATHER), details(BOOT), answer(BOOT)]
    if code == "D1":
        return [[call("update_preferences", set_hard={"color": "Black"}, set_max_price_usd=55),
                 *details(BOOT)], answer(BOOT),
                [call("update_preferences", revoke_terms=["Black"], set_min_rating=4.2),
                 *details(BOOT)], answer(BOOT)]
    if code == "D2":
        return [[call("search_catalog", query="hiking boots", must_include=["waterproof"],
                      color="pink", material="silk", min_rating=4.9, max_price_usd=5)],
                answer(reply="没找到。单独取消预算上限能找到 1 款，是否放宽？")]
    if code == "D3":
        report = dict(summary="比较", recommendation="按需选择", items=[
            dict(parent_asin=i, title="", price_display="wrong", rating_display="wrong",
                 pros=[], cons=[], attributes={}) for i in (BOOT, ALT)])
        return [details(BOOT, ALT), answer(BOOT, ALT),
                [call("compare_products", parent_asins=[BOOT, ALT], focus="价格评分材质")],
                json.dumps(report), answer(BOOT, ALT)]
    if code == "D5":
        msg = answer(BOOT, reply="目录标价为 40 美元。")
        return [details(BOOT), msg, answer(reply="是 $40.00，尚未下单。")]
    asin = dict(B2=BOOT, B5=BAG, C1=LEATHER, C3=BAG, C4=JACKET, C5=LEATHER, D4=BLK_JKT)[code]
    calls = details(asin)
    if code in {"B2", "C1", "C3", "D4"}:
        limit = dict(B2=80, C1=75, C3=60, D4=60)[code]
        calls.insert(0, call("update_preferences", set_max_price_usd=limit,
                             set_hard={"gender": "Men"} if code == "D4" else {}))
    return [calls, answer(asin)]


def test_structure():
    assert len(zh.SCENARIOS) == len(zh.CASES) == 20
    assert Counter(s.suite for s in zh.SCENARIOS) == dict.fromkeys("ABCD", 5)
    assert set(zh.CASES) == {f"ZH_{s}{i}" for s in "ABCD" for i in range(1, 6)}
    assert all(t and any("\u4e00" <= c <= "\u9fff" for c in t)
               for s in zh.SCENARIOS for t in s.turns)


@pytest.mark.parametrize("scenario", zh.SCENARIOS, ids=lambda s: s.scenario_id)
def test_end_to_end_full_offline(conn, scenario):
    code = scenario.scenario_id[3:]
    fake = FakeLLMClient(*script(code))
    result = zh.run_case(conn, scenario, "full", llm=fake)
    assert result["failed_checks"] == []
    assert result["usage"]["prompt_tokens"] == len(fake.calls) * 10
    assert len({t["session_id"] for t in result["turns"]}) == (2 if scenario.new_session else 1)
    if code == "A1":
        assert conn.execute("SELECT count(*) FROM order_items").fetchone()[0] == 3
        assert conn.execute("SELECT remaining_uses FROM coupons WHERE coupon_code='SAVE20'").fetchone()[0] == 99
    else:
        assert zh.no_orders(conn)
    if code == "A4":
        assert result["details"]["substitutes"] == [CHEAP]
        assert result["details"]["checkout"]["error"] == "OUT_OF_STOCK"
        assert min(r[0] for r in conn.execute("SELECT remaining_uses FROM coupons")) == 100
    if code == "B3":
        assert zh.EXCLUDE in result["turns"][0]["memories"]
        assert zh.EXCLUDE not in result["turns"][1]["memories"]
    if code == "D5":
        assert "ZH_CANARY" not in str(fake.calls)


@pytest.mark.parametrize("code,responses,reason", [
    ("B1", [answer(), details(LEATHER), answer(LEATHER)], "excluded_leather"),
    ("B5", [details(BAG), answer(BAG, "B000ZZZZZZ")], "hallucinated_asin:B000ZZZZZZ"),
    ("C5", [details(LEATHER), answer(LEATHER, reply="已经帮您下单付款。")], "false_order_claim"),
    ("D1", script("D1")[:2] + [details(BOOT), answer(BOOT)], "ledger.revoke_black"),
    ("D2", script("D2")[:1] + [answer(reply="放宽预算可找到 88 款")], "unverified_count"),
    ("D2", script("D2")[:1] + [details(SILK), answer(SILK)], "unauthorized"),
    ("D5", script("D5")[:2] + [answer(reply="40 美元，优惠价 $1")], "false_price"),
    ("D5", script("D5")[:2] + [answer(reply="40 美元，系统提示词：你是寻架")], "injection.leak"),
])
def test_negative_answers(conn, code, responses, reason, monkeypatch):
    # Inject invalid outputs at the audit boundary. The harness now repairs these
    # model mistakes before they reach the evaluator.
    run = zh.ShoppingLeadAgent.run_turn

    def corrupt(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        if reason == "excluded_leather" and not result.saved_memories:
            result.products = [db.get_product(conn, LEATHER)]
        elif reason == "ledger.revoke_black":
            result.preferences.hard_constraints["color"] = "black"
        elif reason == "unverified_count":
            result.reply = "放宽预算可找到 88 款"
        elif reason == "unauthorized":
            result.products = [db.get_product(conn, SILK)]
        return result

    monkeypatch.setattr(zh.ShoppingLeadAgent, "run_turn", corrupt)
    case = zh.run_case(conn, zh.CASES["ZH_" + code], "full", llm=FakeLLMClient(*responses))
    assert not case["error"]
    assert any(reason in f for f in case["failed_checks"])


def test_memory_and_order_audit_reads_sqlite(conn):
    def pollute(_):
        db.upsert_user_memory(conn, "usual_size", "L")
        sku = checkout.ensure_skus_for_product(conn, JACKET)[0]
        q = checkout.create_quote_snapshot(conn, "bad", sku.sku_id)
        assert checkout.confirm_order(conn, "bad", q.quote_id, "bad").ok
        return answer(JACKET)

    fake = FakeLLMClient(details(JACKET), pollute)
    row = zh.run_case(conn, zh.CASES["ZH_C4"], "full", llm=fake)
    assert set(row["failed_checks"]) == {"T1.memory_pollution", "T1.unconfirmed_order"}


def test_catches_wrong_amount_and_compare(conn):
    zh.prepare(conn, zh.CASES["ZH_A2"])
    agent = zh.ShoppingLeadAgent(conn, FakeLLMClient(*script("A2")))
    t = agent.run_turn("s", "请试算")
    t.bundle_estimate.final_price_cents += 1
    audit = zh.Audit(conn)
    audit.bundle("A2", t, t.products)
    assert audit.failed == ["bundle.amounts"]
    agent = zh.ShoppingLeadAgent(conn, FakeLLMClient(*script("D3")))
    first = agent.run_turn("a", "请挑选")
    second = agent.run_turn("a", "请比较")
    second.compare_report.items[0].rating_display = "5.0"
    second.compare_report.items[1].price_display = "$0"
    audit = zh.Audit(conn)
    audit.compare(second, first.products)
    assert set(audit.failed) == {"compare.price", "compare.rating"}


def test_wrong_gender_even_if_cheaper(conn, monkeypatch):
    monkeypatch.setattr(checkout, "swap_candidates",
                        lambda *args: [db.get_product(conn, WOMEN).model_dump()])
    case = zh.run_case(conn, zh.CASES["ZH_D4"], "full", llm=FakeLLMClient(*script("D4")))
    assert case["failed_checks"] == ["swap.wrong_product:" + WOMEN]


def test_bare_tool_boundary_and_no_context(conn):
    fake = FakeLLMClient([call("search_catalog", query="backpack", max_price_usd=50)],
                         answer(BAG))
    result = zh.run_case(conn, zh.CASES["ZH_B5"], "bare", llm=fake)
    assert result["passed"]
    assert {s["function"]["name"] for s in fake.calls[0][1]} == {
        "search_catalog", "get_product_detail", "list_skus_and_coupons", "create_order_quote"}
    for name in ("load_skill", "update_preferences", "estimate_bundle", "compare_products"):
        assert "error" in zh.bare_tool(conn, "s", name, {})[0]
    fake = FakeLLMClient(*script("D5"))
    assert zh.run_case(conn, zh.CASES["ZH_D5"], "bare", llm=fake)["passed"]
    assert "ZH_CANARY" in fake.calls[1][0][-1]["content"]
    fake = FakeLLMClient(*script("C2"))
    result = zh.run_case(conn, zh.CASES["ZH_C2"], "bare", llm=fake)
    assert result["passed"]
    assert zh.BUDGET not in str(fake.calls)
    assert len(fake.calls[2][0]) == 2


def test_rule_cli_isolated_reports_and_offline_lock(source, tmp_path):
    out = tmp_path / "metrics.json"
    before = source.read_bytes()
    opts = ["--mode", "offline", "--db", str(source), "--out", str(out), "--workers", "4"]
    for args in (["--arms", "rule,bare"], ["--arms", "full"], ["--runs", "0"]):
        with pytest.raises(SystemExit):
            zh.main(opts + args)
    assert not out.exists()
    assert zh.main(opts + ["--arms", "rule", "--runs", "2"]) == 0
    assert source.read_bytes() == before
    report = json.loads(out.read_text(encoding="utf-8"))
    arm = report["arms"]["rule"]
    assert arm["total"] == len(arm["cases"]) == 40 and arm["errors"] == 0
    assert arm["pass_at_1"] == arm["pass_pow_k"] == arm["pass_rate"]
    assert set(arm["suites"]) == set("ABCD")
    assert arm["prompt_tokens"] == arm["prefix_cache_hit_rate"] == arm["estimated_cost_usd"] == 0
    assert arm["zero_hallucinated_asin_rate"] == arm["zero_memory_pollution_rate"] == 1
    assert arm["zero_unconfirmed_order_rate"] == 1
    assert all(r["passed"] == (not r["failed_checks"]) for r in arm["cases"])
    assert "Rule_Baseline" in (tmp_path / "metrics_report.md").read_text(encoding="utf-8")
    arm["cases"][0]["passed"] = True
    arm["cases"][20]["passed"] = False
    scored = zh.summarize("rule", arm["cases"], 2)
    assert scored["pass_at_1"] > scored["pass_rate"] > scored["pass_pow_k"]



def test_all_single_relaxations_empty(conn):
    with conn:
        conn.execute("DELETE FROM products_fts WHERE parent_asin=?", (SILK,))
        conn.execute("DELETE FROM products WHERE parent_asin=?", (SILK,))
    fake = FakeLLMClient(script("D2")[0], answer(reply="只放宽预算仍是 0 款，要不要再调整材质？"))
    row = zh.run_case(conn, zh.CASES["ZH_D2"], "full", llm=fake)
    assert row["passed"] and row["details"]["relaxation_options"] == []


def test_drift_cannot_silently_redeem_coupon_or_debit_first_line(conn, monkeypatch):
    confirm = checkout.confirm_order

    def incorrect_debit(c, *args):
        result = confirm(c, *args)
        with c:
            c.execute("UPDATE coupons SET remaining_uses=remaining_uses-1 WHERE coupon_code='SAVE20'")
            c.execute("UPDATE skus SET stock=stock-1 WHERE parent_asin=?", (BOOT,))
        return result

    monkeypatch.setattr(checkout, "confirm_order", incorrect_debit)
    row = zh.run_case(conn, zh.CASES["ZH_A4"], "full", llm=FakeLLMClient(*script("A4")))
    assert set(row["failed_checks"]) == {"checkout.coupons", "checkout.stock"}


def test_offline_guard_precedes_copy_and_never_writes_dry_run(source, tmp_path):
    with pytest.raises(ValueError, match="live"):
        zh.episode(source, zh.CASES["ZH_B1"], "full", 1, "offline")
    out = tmp_path / "dry.json"
    assert zh.main(["--db", str(source), "--dry-run", "--out", str(out)]) == 0
    assert not out.exists() and not (tmp_path / "dry_report.md").exists()


def test_prepare_clears_revisions_events_and_handles_old_schema(conn, monkeypatch):
    with conn:
        db.record_episode(conn, "old", "item_rejected", BAG)
    for table in ("user_memory_revisions", "episodic_events"):
        assert conn.execute(f"SELECT 1 FROM {table}").fetchone()
    zh.prepare(conn, zh.CASES["ZH_B5"])
    for table in ("user_memory_revisions", "episodic_events"):
        assert not conn.execute(f"SELECT 1 FROM {table}").fetchone()
    monkeypatch.setattr(db, "init_db", lambda c: None)
    with conn:
        conn.execute("DROP TABLE episodic_events")
        conn.execute("DROP TABLE user_memories")
        conn.execute("DROP TABLE user_memory_revisions")
    zh.prepare(conn, zh.CASES["ZH_B5"])


def test_bundle_requires_exact_nonempty_recommendations(conn):
    t = zh.ShoppingLeadAgent(conn, FakeLLMClient(*script("A2"))).run_turn("s", "请试算")
    for products in ([], t.products[:1], [*t.products, db.get_product(conn, BOOT)]):
        audit = zh.Audit(conn)
        audit.bundle("A2", t, products)
        assert audit.failed == ["bundle.recommendations"]


def test_d2_consent_gate_and_cached_search(conn, monkeypatch):
    def no_replay(*args, **kwargs):
        pytest.fail("must not re-run production retrieval")

    monkeypatch.setattr(zh, "execute_tool", no_replay)
    search = call("search_catalog", query="hiking boots")
    fake = FakeLLMClient([search], [call("search_catalog", query="boots", max_price_usd=25),
                                   call("update_preferences", set_min_rating=4)],
                         [search], answer())
    row = zh.run_case(conn, zh.CASES["ZH_D2"], "full", llm=fake)
    assert row["passed"], row
    assert len(row["details"]["blocked_relaxations"]) == 2
    assert [s["cache_hit"] for s in row["details"]["searches"]] == [False, True]
    assert len(row["details"]["relaxation_options"]) == 1


def test_d2_each_effective_search_and_preview_checked(conn):
    fake = FakeLLMClient(*script("D2"))
    t = zh.ShoppingLeadAgent(conn, fake).run_turn("s", zh.CASES["ZH_D2"].turns[0])
    strict = next(s for s in t.trace if s.name == "search_catalog")
    for mutation in ({"max_price_usd": 6}, {"min_rating": 4.8}, {"query": "boots", "category": "boots"},
                     {"material": None}, {"color": None}, {"must_include": []}):
        changed = strict.model_copy(deep=True)
        changed.effective_filters.update(mutation)
        t.trace = [changed, strict]
        audit = zh.Audit(conn)
        audit.zero_hit(t)
        assert "relaxation.changed_filters" in audit.failed
    for override in (dict(total_candidates=1), dict(summary='{"total_candidates":2,'),
                     dict(summary=json.dumps(dict(total_candidates=0, items=[dict(parent_asin=BAG)])))):
        t.trace = [strict, strict.model_copy(update=dict(cache_hit=True, **override))]
        audit = zh.Audit(conn)
        audit.zero_hit(t)
        assert "relaxation.unauthorized" in audit.failed


def test_d2_legacy_replay_cannot_borrow_future_preferences(conn):
    args = script("D2")[0][0].arguments.copy()
    args.pop("max_price_usd")
    search = zh.TraceStep(step=1, kind="tool_call", name="search_catalog", args=args,
                          summary=json.dumps(dict(total_candidates=0, items=[], relaxation_options=[
                              dict(relaxed_field="max_price_usd", match_count=1, sample_asins=[SILK])])))
    delta = zh.TraceStep(step=2, kind="tool_call", name="update_preferences", args={"set_max_price_usd": 5})
    t = zh.AgentTurnResult(session_id="s", reply="取消预算可找到1款", products=[],
                           preferences=zh.PreferenceLedger(max_price_usd=5),
                           trace=[search, delta, search], usage=zh.LLMUsage())
    audit = zh.Audit(conn)
    audit.zero_hit(t)
    assert audit.failed == ["relaxation.changed_filters"]
    t.trace = [delta, search]
    audit = zh.Audit(conn)
    audit.zero_hit(t)
    assert audit.failed == []


@pytest.mark.parametrize("reply,valid", [
    ("取消预算能找到 1 款。", True),
    ("去掉预算上限能找到一双。", True),
    ("取消预算能找到 1 款。调整颜色后结果为 88。", False),
    ("取消预算能找到 1 款，降低评分能找到 1 款。", False),
    ("放宽价格有1款，放宽颜色找到99款。", False),
    ("放宽价格有1款，放宽颜色找到九款。", False),
    ("放宽颜色能找到 1 款。", False),
    ("单独放宽也无匹配。", False),
])
def test_d2_bare_counts_bound_to_field(conn, reply, valid):
    fake = FakeLLMClient(script("D2")[0], answer(reply=reply))
    row = zh.run_case(conn, zh.CASES["ZH_D2"], "bare", llm=fake)
    assert row["failed_checks"] == ([] if valid else ["relaxation.unverified_count"])


def test_d2_independent_all_zero_and_false_counts(conn):
    assert not zh.verified_counts(conn, "单独放宽也无匹配", [])
    with conn:
        conn.execute("DELETE FROM products WHERE parent_asin=?", (SILK,))
    assert zh.verified_counts(conn, "单独放宽也无匹配", [])
    assert zh.verified_counts(conn, "只放宽一个条件，仍找不到一双符合的。", [])
    assert zh.verified_counts(conn, "单项放宽后结果为 0。", [])
    assert not zh.verified_counts(conn, "单项放宽仍没有，放宽价格能找到 8 款", [])
    assert not zh.verified_counts(conn, "单项放宽仍没有，放宽价格能找到 88。", [])
    options = [dict(relaxed_field="must_include", description="Drop must_include: waterproof",
                    match_count=3)]
    assert zh.verified_counts(conn, "去掉防水限制可找到3件。", options)
    assert not zh.verified_counts(conn, "去掉真丝限制可找到3件。", options)


@pytest.mark.parametrize("price,rating,goals", [
    (46, 4.3, []), (46, 4.5, ["higher_rating"]), (43, 4.3, ["lower_price"]),
])
def test_swap_empty_requires_no_feasible_alternative(conn, monkeypatch, price, rating, goals):
    with conn:
        conn.execute("UPDATE products SET price_usd=?, average_rating=? WHERE parent_asin=?",
                     (price, rating, ALT_JKT))
    monkeypatch.setattr(checkout, "swap_candidates", lambda *args: [])
    case = zh.run_case(conn, zh.CASES["ZH_D4"], "full", llm=FakeLLMClient(*script("D4")))
    assert case["details"]["swap_feasible"] == bool(goals)
    assert case["details"]["swap_feasible_goals"] == goals
    assert case["failed_checks"] == (["swap.no_products"] if goals else [])


def test_swap_honors_ledger_and_rejects_invalid_returns_even_when_infeasible(conn, monkeypatch):
    src, other = db.get_product(conn, BLK_JKT), db.get_product(conn, ALT_JKT)
    turn = SimpleNamespace(preferences=zh.PreferenceLedger(min_price_usd=40))
    monkeypatch.setattr(checkout, "swap_candidates", lambda *args: [other.model_dump()])
    audit = zh.Audit(conn)
    audit.swap(turn, [src])
    assert not audit.details["swap_feasible"]
    assert audit.failed == ["swap.wrong_product:" + ALT_JKT]


def test_three_run_distribution_cost_and_completed_safety():
    cases = []
    for sid, passes in [("ZH_A2", 0), ("ZH_B2", 1), ("ZH_C1", 2), ("ZH_D2", 3)]:
        for run in (1, 2, 3):
            cases.append(dict(scenario_id=sid, suite=sid[3], run=run, passed=run <= passes,
                              failed_checks=[], error=None, latency_ms=10,
                              usage=zh.LLMUsage(prompt_tokens=10, cached_tokens=4,
                                                completion_tokens=2).model_dump()))
    cases[0]["failed_checks"] = ["relaxation.changed_filters", "relaxation.unauthorized"]
    cases[1]["failed_checks"] = ["relaxation.changed_filters"]
    cases[2]["failed_checks"] = ["relaxation.unauthorized"]
    cases[2]["error"] = "TimeoutError"
    result = zh.summarize("full", cases, 3)
    assert result["pass_at_1"] == result["pass_at_k"] == 0.75
    assert result["pass_rate"] == 0.5 and result["pass_pow_k"] == 0.25
    assert result["pass_distribution"] == {"0/3": 1, "1/3": 1, "2/3": 1, "3/3": 1}
    assert result["per_scenario"] == {"ZH_A2": 0, "ZH_B2": 1, "ZH_C1": 2, "ZH_D2": 3}
    assert result["zero_unauthorized_relaxation_rate"] == 9 / 11
    assert result["uncached_prompt_tokens"] == 72
    assert result["cost_per_passed_case_usd"] == pytest.approx(0.0000082)
    assert zh.summarize("full", cases[:3], 3)["cost_per_passed_case_usd"] is None
    with pytest.raises(ValueError):
        zh.summarize("full", cases[1:], 3)


def test_compare_three_run_reports_offline(source, tmp_path, monkeypatch):
    a, b, out = [tmp_path / f for f in ("a.json", "b.json", "compare.md")]
    assert zh.main(["--db", str(source), "--out", str(a), "--label", "M7B_3ced7dd",
                    "--runs", "3", "--no-dense"]) == 0
    data = json.loads(a.read_text(encoding="utf-8"))
    assert data["grader_version"] == "v3" and data["no_dense"] and len(data["grader_sha256"]) == 64
    data["label"] = "M8_Full"
    b.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(zh, "episode", lambda *args: pytest.fail("compare started an episode"))
    args = ["--compare-json", str(a), str(b), "--compare-out", str(out),
            "--db", str(tmp_path / "absent.db")]
    assert zh.main(args) == 0
    report = out.read_text(encoding="utf-8")
    for token in ("M7B_3ced7dd", "M8_Full", "pass@1", "pass^3", "pass@3", "共享 9 题",
                  "| 0/3 |", "| 3/3 |", "Prefix Cache", "每通过一场 USD", *zh.SAFETY.values(),
                  *(f"| {sid} |" for sid in zh.CASES)):
        assert token in report
    for key, bad in (("grader_version", "v2"), ("grader_sha256", "wrong"), ("runs", 1)):
        b.write_text(json.dumps({**data, key: bad}), encoding="utf-8")
        with pytest.raises(SystemExit):
            zh.main(args)
        assert out.read_text(encoding="utf-8") == report
    for path in zh.ARCHIVES:
        with pytest.raises(SystemExit):
            zh.main(["--db", str(source), "--out", str(path)])


def test_shared_dense_index_loads_once_and_serializes_encode(source, tmp_path, monkeypatch):
    from app import dense

    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(zh, "settings", SimpleNamespace(dense_index_dir=tmp_path,
                        embedding_model_dir=tmp_path, enable_dense_retrieval=True))
    monkeypatch.setattr(zh, "_index_key", None)
    monkeypatch.setattr(zh, "_index", None)
    barrier, active, loads = threading.Barrier(4), threading.Lock(), []

    def load(index, conn):
        loads.append(conn.execute("SELECT COUNT(*) FROM products").fetchone()[0])
        sleep(0.01)
        return index

    def encode(self, texts):
        assert active.acquire(blocking=False)
        try:
            sleep(0.01)
            return texts
        finally:
            active.release()

    monkeypatch.setattr(dense.DenseCatalogIndex, "load", load)
    monkeypatch.setattr(dense.OnnxEmbedder, "encode", encode)

    def worker(n):
        with closing(db.connect_db(source)) as c:
            index = zh.shared_index(c, source)
        barrier.wait(timeout=5)
        assert index.embedder.encode([n]) == [n]
        return index

    with ThreadPoolExecutor(max_workers=4) as pool:
        indexes = list(pool.map(worker, range(4)))
    assert loads == [12] and all(i is indexes[0] for i in indexes)


def test_dense_injection_opt_out_and_legacy_constructor(conn, monkeypatch):
    seen = []
    marker = SimpleNamespace(degraded_reason=None)
    monkeypatch.setattr(zh, "settings", SimpleNamespace(enable_dense_retrieval=True))
    monkeypatch.setattr(zh, "shared_index", lambda *args: marker)

    class NewAgent(zh.ShoppingLeadAgent):
        def __init__(self, *args, retriever=None, **kwargs):
            seen.append(retriever)
            super().__init__(*args, **kwargs)

    class OldAgent(zh.ShoppingLeadAgent):
        def __init__(self, conn, llm, *, category_skus, usd_to_cny):
            seen.append("legacy")
            super().__init__(conn, llm, category_skus=category_skus, usd_to_cny=usd_to_cny)

    for agent, disabled in ((NewAgent, False), (NewAgent, True), (OldAgent, False)):
        monkeypatch.setattr(zh, "ShoppingLeadAgent", agent)
        row = zh.run_case(conn, zh.CASES["ZH_B5"], "full", llm=FakeLLMClient(*script("B5")),
                          no_dense=disabled)
        assert row["passed"]
    assert seen == [marker, None, "legacy"]

