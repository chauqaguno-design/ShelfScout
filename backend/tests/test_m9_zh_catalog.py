"""Unit and integration tests for M9 Chinese Taobao (eMCR) + BGE-M3 dual-locale support."""

from __future__ import annotations

import json
import sqlite3

from fastapi.testclient import TestClient

from app import checkout, constraints, db, memory, preferences
from app.agent import ShoppingLeadAgent
from app.llm import LLMResponse
from app.main import create_app
from app.retrieval import search_products
from app.schemas import LLMUsage, PreferenceLedger, ProductRecord, SearchFilters
from app.tools import TOOL_SCHEMAS, TOOL_SCHEMAS_ZH, execute_tool


def _seed_zh_db(conn: sqlite3.Connection) -> None:
    db.init_db(conn)
    items = [
        (
            "a0011223344556677",
            "十八子作菜刀厨师专用不锈钢切片刀家用厨房刀具",
            196.0,
            "十八子刀具总店",
            ["日用百货", "厨用刀具", "菜刀"],
            ["品牌: 十八子作", "刀身材质: 400系列不锈钢", "是否开刃: 是"],
            ["阳江十八子作不锈钢切片刀锋利耐用"],
            {"品牌": "十八子作", "刀身材质": "400系列不锈钢", "适用场景": "家用"},
            "https://hf-mirror.com/datasets/alibabagroup/eMCR/resolve/main/data/images/part_0/a0011223344556677.jpg",
        ),
        (
            "a0011223344556678",
            "王麻子不锈钢家用切片刀轻巧菜刀",
            98.0,
            "王麻子旗舰店",
            ["日用百货", "厨用刀具", "菜刀"],
            ["品牌: 王麻子", "刀身材质: 不锈钢"],
            ["轻巧家用切菜切片不锈钢菜刀"],
            {"品牌": "王麻子", "刀身材质": "不锈钢"},
            "",
        ),
        (
            "d4000000000000001",
            "五红谷物燕麦片官方旗舰店即食冲饮营养早餐代餐粉",
            128.0,
            "谷物官方旗舰店",
            ["饮食", "冲调饮品", "代餐粉"],
            ["品牌: 五红谷物", "特点: 0添加蔗糖"],
            ["配料纯谷物，0添加蔗糖，不含人工香精，适合上班族早餐"],
            {"品牌": "五红谷物", "口味": "原味"},
            "",
        ),
        (
            "d4000000000000002",
            "甜味早餐冲饮谷物代餐粉",
            59.0,
            "普通零食铺",
            ["饮食", "冲调饮品", "代餐粉"],
            ["口味: 甜味"],
            ["配料：小麦粉、白砂糖、蔗糖、食用香精"],
            {"口味": "香甜"},
            "",
        ),
        (
            "d8000000000000001",
            "膳魔师316不锈钢便携保温杯男女办公水杯",
            168.0,
            "膳魔师官方旗舰店",
            ["餐饮烹饪用具", "杯具", "保温杯"],
            ["品牌: 膳魔师", "材质: 316不锈钢"],
            ["长效保温，便携办公车载水杯"],
            {"品牌": "膳魔师", "材质": "316不锈钢"},
            "",
        ),
        (
            "d8000000000000002",
            "时尚人造革PU皮复古女包单肩包",
            188.0,
            "潮流箱包馆",
            ["箱包", "女包", "单肩包"],
            ["材质: PU人造革"],
            ["时尚仿皮材质轻便通勤"],
            {"材质": "PU人造革"},
            "",
        ),
        (
            "d8000000000000003",
            "头层牛皮商务男士双肩包真皮电脑背包",
            420.0,
            "皮具旗舰店",
            ["箱包", "双肩包"],
            ["材质: 头层牛皮"],
            ["头层牛皮真皮防水商务双肩包"],
            {"材质": "头层牛皮"},
            "",
        ),
    ]
    for cid, title, price, store, cats, feats, desc, det, img in items:
        cat_t = " ".join(cats)
        feat_t = " ".join(feats)
        det_t = " ".join(f"{k} {v}" for k, v in det.items())
        desc_t = " ".join(desc)
        raw = " ".join((title, cat_t, store, feat_t, det_t, desc_t))
        conn.execute(
            """INSERT INTO products (
                parent_asin, title, price_usd, price_cny, currency, image_url, store,
                categories_json, features_json, description_json, details_json,
                average_rating, rating_number, raw_text
            ) VALUES (?, ?, NULL, ?, 'CNY', ?, ?, ?, ?, ?, ?, NULL, 0, ?)""",
            (
                cid,
                title,
                price,
                img,
                store,
                json.dumps(cats, ensure_ascii=False),
                json.dumps(feats, ensure_ascii=False),
                json.dumps(desc, ensure_ascii=False),
                json.dumps(det, ensure_ascii=False),
                raw,
            ),
        )
        conn.execute(
            "INSERT INTO products_fts VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                cid,
                db.tokenize_zh(title),
                db.tokenize_zh(cat_t),
                db.tokenize_zh(feat_t),
                db.tokenize_zh(det_t),
                db.tokenize_zh(store),
                db.tokenize_zh(desc_t),
            ),
        )
    checkout.seed_default_coupons(conn, locale="zh")
    conn.commit()


def test_zh_negative_polarity_and_material_constraints():
    sugar_free = ProductRecord(
        parent_asin="d4000000000000001",
        title="五红谷物燕麦片即食早餐代餐粉",
        currency="CNY",
        price_cny=128.0,
        categories=["饮食", "冲调饮品", "代餐粉"],
        description=["配料纯谷物，0添加蔗糖，不含人工香精"],
    )
    sugary = ProductRecord(
        parent_asin="d4000000000000002",
        title="甜味早餐冲饮谷物代餐粉",
        currency="CNY",
        price_cny=59.0,
        categories=["饮食", "冲调饮品", "代餐粉"],
        description=["配料：小麦粉、白砂糖、蔗糖、食用香精"],
    )
    filt = SearchFilters(query="代餐粉", max_price_usd=200.0, must_exclude=["蔗糖", "香精"])
    assert constraints.validate_candidate(sugar_free, filt).status == "PASS"
    bad = constraints.validate_candidate(sugary, filt)
    assert bad.status == "FAIL"
    assert "excluded:蔗糖" in bad.reasons and "excluded:香精" in bad.reasons

    pu_bag = ProductRecord(
        parent_asin="d8000000000000002",
        title="时尚人造革PU皮复古女包",
        currency="CNY",
        price_cny=188.0,
        categories=["箱包", "女包"],
    )
    real_bag = ProductRecord(
        parent_asin="d8000000000000003",
        title="头层牛皮商务双肩包",
        currency="CNY",
        price_cny=420.0,
        categories=["箱包", "双肩包"],
    )
    req_leather = SearchFilters(query="包", material="真皮")
    assert constraints.validate_candidate(pu_bag, req_leather).status == "FAIL"
    assert constraints.validate_candidate(real_bag, req_leather).status == "PASS"


def test_zh_retrieval_and_m95_quote_gated_tools():
    conn = db.connect_db(":memory:")
    _seed_zh_db(conn)
    assert db.detect_catalog_locale(conn) == "zh"

    res = search_products(
        conn,
        SearchFilters(query="不锈钢菜刀", category="菜刀", max_price_usd=200.0, material="不锈钢"),
        top_k=5,
    )
    assert len(res.items) == 2
    assert all(item.product.currency == "CNY" and item.product.price_usd is None for item in res.items)
    assert all((item.product.price_cny or 999) <= 200.0 for item in res.items)

    # M9.5: zh path no longer runs NL regex pre-parsing in sync_user / explicit_changes.
    assert memory.explicit_changes("记住我平时预算 300 元以内，避开蔗糖。", locale="zh") == []
    ledger = PreferenceLedger()
    preferences.sync_user(ledger, "帮我配一套菜刀和保温杯，总预算 350 元，不要塑料。", {}, locale="zh")
    assert ledger == PreferenceLedger()

    # M9.5: explicit LLM manage_user_memory tool with verbatim quote gating + third-party block.
    turn_self = preferences.TurnConstraints(
        shopping_for="self",
        memories={},
        locale="zh",
        user_message="记住我平时预算 300 元以内，避开蔗糖。",
    )
    p_set, _ = execute_tool(
        conn,
        "manage_user_memory",
        {"action": "set", "key": "typical_max_budget_cny", "value": "300", "source_quote": "平时预算 300 元以内"},
        ledger,
        compare=None,
        turn=turn_self,
    )
    assert p_set["ok"] is True and p_set["fact"]["value"] == "300"

    # Forged quote or browse-only message must be rejected deterministically.
    turn_browse = preferences.TurnConstraints(
        shopping_for="self",
        memories=turn_self.memories,
        locale="zh",
        user_message="我随便看看 200 元以内的不锈钢菜刀，先不用记住我的偏好。",
    )
    p_blocked, _ = execute_tool(
        conn,
        "manage_user_memory",
        {"action": "set", "key": "typical_max_budget_cny", "value": "200", "source_quote": "200 元以内"},
        ledger,
        compare=None,
        turn=turn_browse,
    )
    assert p_blocked.get("code") == "MEMORY_POLICY_BLOCKED"

    # Third-party scope strictly blocks memory writes.
    turn_gift = preferences.TurnConstraints(
        shopping_for="third_party",
        memories=turn_self.memories,
        locale="zh",
        user_message="帮朋友买双肩包，他平时预算 500 元。",
    )
    p_gift, _ = execute_tool(
        conn,
        "manage_user_memory",
        {"action": "set", "key": "typical_max_budget_cny", "value": "500", "source_quote": "平时预算 500 元"},
        ledger,
        compare=None,
        turn=turn_gift,
    )
    assert p_gift.get("code") == "THIRD_PARTY_ISOLATION"

    # M9.5: Verbatim quote authorization unlocks explicit budget raise / category switch,
    # while blocking silent relaxation when user said "先别替我改条件".
    ledger_s = PreferenceLedger(category="帽子", max_price_usd=100.0, hard_constraints={"material": "纯棉"})
    turn_forbid = preferences.TurnConstraints(
        shopping_for="self", memories={}, locale="zh",
        user_message="要是没有，先别替我改条件。",
    )
    p_deny, _ = execute_tool(
        conn,
        "update_preferences",
        {"set_max_price_cny": 200, "user_authorization_quote": "先别替我改条件"},
        ledger_s,
        compare=None,
        turn=turn_forbid,
    )
    assert p_deny.get("code") == "CONSENT_REQUIRED"

    turn_allow = preferences.TurnConstraints(
        shopping_for="self", memories={}, locale="zh",
        user_message="帽子不看了，换电饭煲，预算提高到 300 元。",
    )
    p_ok, _ = execute_tool(
        conn,
        "update_preferences",
        {"set_category": "电饭煲", "set_max_price_cny": 300, "user_authorization_quote": "换电饭煲，预算提高到 300 元"},
        ledger_s,
        compare=None,
        turn=turn_allow,
    )
    assert "error" not in p_ok
    assert ledger_s.category == "电饭煲" and ledger_s.max_price_usd == 300.0
    assert "material" not in ledger_s.hard_constraints  # stale hat constraint auto-cleared!


def test_zh_open_vocabulary_generalization():
    # Unenumerated open-vocabulary items (露营帐篷, 钛合金, 电饭煲) work without hardcoded dicts.
    tent = ProductRecord(
        parent_asin="d9999999999999991",
        title="牧高笛户外全自动防雨帐篷双人公园露营装备",
        currency="CNY",
        price_cny=259.0,
        categories=["运动户外", "露营", "帐篷"],
        details={"材质": "涂银防晒牛津布", "支架": "玻璃纤维"},
    )
    assert constraints.validate_candidate(
        tent, SearchFilters(query="露营帐篷", category="露营帐篷", max_price_usd=300.0)
    ).status == "PASS"

    # Chained negation ("0添加蔗糖、香精、防腐剂") is exempted cleanly.
    soy = ProductRecord(
        parent_asin="d9999999999999992",
        title="纯豆浆粉原味无蔗糖早餐冲饮",
        currency="CNY",
        price_cny=99.0,
        categories=["饮食", "冲调饮品"],
        description=["配料只有大豆，0添加蔗糖、香精、色素、防腐剂"],
    )
    assert constraints.validate_candidate(
        soy, SearchFilters(query="豆浆粉", max_price_usd=150.0, must_exclude=["蔗糖", "香精", "防腐剂"])
    ).status == "PASS"


def test_zh_tools_cny_contract_and_en_unchanged():
    assert len(TOOL_SCHEMAS) == 8
    assert len(TOOL_SCHEMAS_ZH) == 9
    zh_names = {t["function"]["name"] for t in TOOL_SCHEMAS_ZH}
    assert "manage_user_memory" in zh_names and "confirm_order" not in zh_names
    zh_search = next(t for t in TOOL_SCHEMAS_ZH if t["function"]["name"] == "search_catalog")
    assert "max_price_cny" in zh_search["function"]["parameters"]["properties"]
    assert "max_price_usd" not in zh_search["function"]["parameters"]["properties"]

    conn = db.connect_db(":memory:")
    _seed_zh_db(conn)
    ledger = PreferenceLedger()
    payload, products = execute_tool(
        conn,
        "search_catalog",
        {"query": "代餐粉", "max_price_cny": 200, "must_exclude": ["蔗糖", "香精"]},
        ledger,
        compare=None,
    )
    assert len(products) == 1
    assert products[0].parent_asin == "d4000000000000001"
    assert "price_cny" in payload["items"][0]
    assert "price_usd" not in payload["items"][0]

    bundle, _ = execute_tool(
        conn,
        "estimate_bundle",
        {"parent_asins": ["a0011223344556677", "d8000000000000001"], "budget_cny": 350},
        ledger,
        compare=None,
    )
    # 196 + 168 = 364 -> SAVE40 (满300减40) -> 324 <= 350!
    assert bundle["subtotal_cents"] == 36400
    assert bundle["best_coupon_code"] == "SAVE40"
    assert bundle["discount_cents"] == 4000
    assert bundle["final_price_cents"] == 32400
    assert bundle["within_budget"] is True


def test_zh_api_health_swap_and_id_prefetch(tmp_path):
    db_path = tmp_path / "zh.db"
    conn = db.connect_db(db_path)
    _seed_zh_db(conn)
    conn.close()

    class StubLLM:
        def __init__(self):
            self.seen_schemas = None
            self.seen_messages = None

        def chat(self, messages, tools=None, response_format=None):
            self.seen_schemas = tools
            self.seen_messages = messages
            return LLMResponse(
                content=json.dumps(
                    {
                        "reply": "已为您查到十八子作菜刀，标价 ¥196.00。",
                        "ask_attribute": None,
                        "product_asins": ["a0011223344556677"],
                        "suggestions": [],
                    },
                    ensure_ascii=False,
                ),
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=100, cached_tokens=50, completion_tokens=30),
            )

    llm = StubLLM()
    conn = db.connect_db(db_path)
    agent = ShoppingLeadAgent(conn, llm, category_skus=True)
    res = agent.run_turn("s1", "查一下商品 a0011223344556677 的价格和材质")
    assert llm.seen_schemas is TOOL_SCHEMAS_ZH
    assert any("目录精确命中" in m["content"] for m in llm.seen_messages if m["role"] == "user")
    assert res.products and res.products[0].parent_asin == "a0011223344556677"
    conn.close()

    app = create_app(db_path=db_path, llm_factory=lambda: StubLLM(), category_skus=True)
    client = TestClient(app)
    health = client.get("/api/health").json()
    assert health["catalog_locale"] == "zh"
    assert health["currency"] == "CNY"
    assert health["total_products"] == 7
    assert health["priced_products"] == 7

    # Swap lower_price works cleanly even when average_rating is None
    swapped = client.post(
        "/api/sessions/s1/swap",
        json={"parent_asin": "a0011223344556677", "goal": "lower_price", "exclude_asins": []},
    )
    assert swapped.status_code == 200
    cands = swapped.json()["candidates"]
    assert len(cands) == 1 and cands[0]["parent_asin"] == "a0011223344556678"
    assert cands[0]["price_delta_usd"] == -98.0

    # Putting CNY memory works
    mem = client.put("/api/memories/typical_max_budget_cny", json={"value": "300"})
    assert mem.status_code == 200 and mem.json()["value"] == "300"


def test_zh_bundle_blocks_single_sku_quote_and_clears_on_single_cat():
    from app.preferences import TurnConstraints

    conn = db.connect_db(":memory:")
    _seed_zh_db(conn)
    skus = checkout.ensure_skus_for_product(conn, "a0011223344556677", category_aware=True)
    ledger = PreferenceLedger()
    turn = TurnConstraints(locale="zh", user_message="配一套菜刀和炒锅，总预算 350 元")
    execute_tool(
        conn,
        "update_preferences",
        {"set_bundle_budget_cny": 350, "clear_category": True},
        ledger,
        compare=None,
        turn=turn,
    )
    assert ledger.bundle_budget_usd == 350.0
    blocked, _ = execute_tool(
        conn,
        "create_order_quote",
        {"sku_id": skus[0].sku_id, "quantity": 1},
        ledger,
        compare=None,
        session_id="s-bundle",
        turn=turn,
    )
    assert blocked.get("code") == "USE_ESTIMATE_BUNDLE"
    assert conn.execute("SELECT COUNT(*) FROM quote_snapshots").fetchone()[0] == 0

    # Switching back to a single category clears bundle_budget_usd so single-item quote works.
    turn2 = TurnConstraints(locale="zh", user_message="只买一把 200 元以内的菜刀")
    execute_tool(
        conn,
        "update_preferences",
        {"set_category": "菜刀", "set_max_price_cny": 200, "user_authorization_quote": "只买一把 200 元以内的菜刀"},
        ledger,
        compare=None,
        turn=turn2,
    )
    assert ledger.bundle_budget_usd is None
    quote, _ = execute_tool(
        conn,
        "create_order_quote",
        {"sku_id": skus[0].sku_id, "quantity": 1},
        ledger,
        compare=None,
        session_id="s-bundle",
        turn=turn2,
    )
    assert "quote_id" in quote


def test_zh_grounding_retry_recovers_ungrounded_asins(tmp_path):
    from app.llm import ToolCall

    db_path = tmp_path / "zh_retry.db"
    conn = db.connect_db(db_path)
    _seed_zh_db(conn)

    class RetryStubLLM:
        def __init__(self):
            self.step = 0

        def chat(self, messages, tools=None, response_format=None):
            self.step += 1
            if self.step == 1:
                # Model tries to recommend from memory without calling search_catalog.
                return LLMResponse(
                    content=json.dumps(
                        {"reply": "推荐十八子作菜刀。", "product_asins": ["a0011223344556677"]},
                        ensure_ascii=False,
                    ),
                    tool_calls=[],
                    usage=LLMUsage(prompt_tokens=80, cached_tokens=40, completion_tokens=20),
                )
            if self.step == 2:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c1", "search_catalog", {"query": "不锈钢菜刀", "max_price_cny": 200})],
                    usage=LLMUsage(prompt_tokens=90, cached_tokens=40, completion_tokens=20),
                )
            return LLMResponse(
                content=json.dumps(
                    {"reply": "已核实推荐十八子作菜刀（¥196）。", "product_asins": ["a0011223344556677"]},
                    ensure_ascii=False,
                ),
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=120, cached_tokens=60, completion_tokens=25),
            )

    agent = ShoppingLeadAgent(conn, RetryStubLLM(), category_skus=True)
    res = agent.run_turn("s-retry", "再给我推荐一款 200 元以内的不锈钢菜刀")
    assert any(st.kind == "guard" and st.name == "grounding_retry" for st in res.trace)
    assert [p.parent_asin for p in res.products] == ["a0011223344556677"]
    conn.close()


def test_parse_recovers_single_trailing_reply_json_after_long_preamble():
    from app.agent import _parse

    # Preamble MUST exceed 40 chars to exercise the start > 40 recovery branch + whitespace after '{'.
    long_preamble = (
        "补充一下前几款不锈钢家用菜刀的规格、品牌与人民币满减券核实情况，综合排序后下面输出最终结构化答复：\n\n"
    )
    assert len(long_preamble) > 40
    payload = '{\n  "reply": "已为你筛选 2 款菜刀",\n  "product_asins": ["a0011223344556677"]\n}'
    parsed = _parse(long_preamble + payload)
    assert parsed["reply"] == "已为你筛选 2 款菜刀"
    assert parsed["product_asins"] == ["a0011223344556677"]


def test_astra_p0_and_p1_security_and_retrieval_fixes():
    from app import context as ctx_mod
    from app.llm import ToolCall
    from app.preferences import TurnConstraints, filters_for, verify_relaxation_quote

    # P0 #2: Self-return takes precedence over negated third-party phrase ("不帮朋友看了，现在帮我自己")
    conn = db.connect_db(":memory:")
    _seed_zh_db(conn)
    stub = type("Stub", (), {
        "chat": lambda self, messages, tools=None, response_format=None: LLMResponse(
            content='{"reply":"好的，已切换。","product_asins":[]}', tool_calls=[], usage=LLMUsage()
        )
    })()
    agent = ShoppingLeadAgent(conn, stub, category_skus=True)
    agent.run_turn("s-scope", "帮朋友看看 300 元以内的真皮双肩包。")
    assert db.load_state(conn, "s-scope").shopping_for == "third_party"
    agent.run_turn("s-scope", "好了，不帮朋友看了，现在帮我自己挑双肩包。")
    assert db.load_state(conn, "s-scope").shopping_for == "self"

    # P0 #3: Full search_products() path finds "玻璃茶杯...带盖耐热" when material="耐热玻璃"
    desc_ocr = ["段1", "段2", "段3", "段4", "段5含食用香精"]
    raw_cup = "玻璃茶杯茶水分离带盖耐热无铅水杯子 水杯 玻璃杯 " + " ".join(desc_ocr)
    conn.execute(
        """INSERT INTO products (
            parent_asin, title, price_usd, price_cny, currency, image_url, store,
            categories_json, features_json, description_json, details_json,
            average_rating, rating_number, raw_text
        ) VALUES (?, ?, NULL, ?, 'CNY', '', '玻璃馆', ?, '[]', ?, '{}', NULL, 0, ?)""",
        (
            "d1e7d1ca0131183ad",
            "玻璃茶杯茶水分离带盖耐热无铅水杯子",
            89.7,
            json.dumps(["水杯", "玻璃杯"], ensure_ascii=False),
            json.dumps(desc_ocr, ensure_ascii=False),
            raw_cup,
        ),
    )
    conn.execute(
        "INSERT INTO products_fts VALUES (?, ?, ?, '', '', '玻璃馆', ?)",
        (
            "d1e7d1ca0131183ad",
            db.tokenize_zh("玻璃茶杯茶水分离带盖耐热无铅水杯子"),
            db.tokenize_zh("水杯 玻璃杯"),
            db.tokenize_zh(" ".join(desc_ocr)),
        ),
    )
    conn.commit()
    res_glass = search_products(
        conn, SearchFilters(query="耐热玻璃水杯", max_price_usd=100.0, material="耐热玻璃")
    )
    assert any(i.product.parent_asin == "d1e7d1ca0131183ad" for i in res_glass.items)

    # P0 #4: Full OCR (segment 5+) is checked for exclusions, AND Chinese key {"材质":"不锈钢"} maps to filters.material
    res_excl = search_products(
        conn, SearchFilters(query="耐热玻璃水杯", max_price_usd=100.0, must_exclude=["香精"])
    )
    assert all(i.product.parent_asin != "d1e7d1ca0131183ad" for i in res_excl.items)
    f_zh_key = filters_for(PreferenceLedger(hard_constraints={"材质": "不锈钢", "颜色": "黑色", "品牌": "十八子作"}))
    assert f_zh_key.material == "不锈钢" and f_zh_key.color == "黑色" and f_zh_key.brand == "十八子作"

    # P0 #5: Authorization gates block bundle budget jump, unrelated quote "再看看", and negated memory retract
    led = PreferenceLedger(bundle_budget_usd=200.0)
    t_no_auth = TurnConstraints(locale="zh", user_message="再看看")
    r_bundle, _ = execute_tool(conn, "update_preferences", {"set_bundle_budget_cny": 999}, led, compare=None, turn=t_no_auth)
    assert r_bundle.get("code") == "CONSENT_REQUIRED" and led.bundle_budget_usd == 200.0

    led_single = PreferenceLedger(max_price_usd=200.0)
    r_fake, _ = execute_tool(
        conn,
        "update_preferences",
        {"set_max_price_cny": 1000, "user_authorization_quote": "再看看"},
        led_single,
        compare=None,
        turn=t_no_auth,
    )
    assert r_fake.get("code") == "CONSENT_REQUIRED" and led_single.max_price_usd == 200.0
    assert verify_relaxation_quote("预算放宽到 300 元", "好吧，预算放宽到 300 元", conflict="max_price_usd", new_budget=300.0)

    db.upsert_user_memory(conn, "typical_max_budget_cny", "200", source="explicit", source_quote="预算200")
    t_neg_mem = TurnConstraints(locale="zh", user_message="不要忘掉我的预算记忆")
    r_mem, _ = execute_tool(
        conn,
        "manage_user_memory",
        {"action": "retract", "key": "typical_max_budget_cny", "source_quote": "忘掉我的预算记忆"},
        PreferenceLedger(),
        compare=None,
        turn=t_neg_mem,
    )
    assert r_mem.get("code") == "MEMORY_POLICY_BLOCKED"

    # P1 #4: revoke_terms=["max_price_cny"] actually revokes max_price_usd when authorized
    led_rev = PreferenceLedger(max_price_usd=200.0)
    t_rev = TurnConstraints(locale="zh", user_message="预算不限了，随便看看")
    execute_tool(
        conn,
        "update_preferences",
        {"revoke_terms": ["max_price_cny"], "user_authorization_quote": "预算不限了"},
        led_rev,
        compare=None,
        turn=t_rev,
    )
    assert led_rev.max_price_usd is None

    # P1 #5: compact_tool_payload preserves price_cny
    compacted = json.loads(
        ctx_mod.compact_tool_payload("search_catalog", {"items": [{"parent_asin": "a0011223344556677", "price_cny": 196.0}]})
    )
    assert compacted["items"][0]["price_cny"] == 196.0

    # P1 #3: Reversed batch [search_catalog, update_preferences] runs update_preferences first
    class ReversedBatchLLM:
        def __init__(self):
            self.n = 0

        def chat(self, messages, tools=None, response_format=None):
            self.n += 1
            if self.n == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall("c_search", "search_catalog", {"query": "不锈钢菜刀", "max_price_cny": 200}),
                        ToolCall("c_pref", "update_preferences", {"set_category": "菜刀", "set_max_price_cny": 200}),
                    ],
                    usage=LLMUsage(),
                )
            return LLMResponse(
                content='{"reply":"已找到十八子作菜刀。","product_asins":["a0011223344556677"]}',
                tool_calls=[],
                usage=LLMUsage(),
            )

    res_batch = ShoppingLeadAgent(conn, ReversedBatchLLM(), category_skus=True).run_turn("s-batch", "找 200 元以内不锈钢菜刀")
    assert [p.parent_asin for p in res_batch.products] == ["a0011223344556677"]


def test_zh_consent_required_and_zero_hit_emit_interactive_clarification():
    from app.llm import ToolCall

    conn = db.connect_db(":memory:")
    _seed_zh_db(conn)
    db.upsert_user_memory(conn, "typical_max_budget_cny", "150", source="explicit", source_quote="平时预算150")
    # Seed session with temporary ¥100 hat ledger (simulating E09 T5 -> T6)
    state = db.load_state(conn, "s-clarify")
    state.ledger = PreferenceLedger(category="帽子", max_price_usd=100.0)
    db.save_state(conn, "s-clarify", state)

    class ClarifyStubLLM:
        def __init__(self):
            self.n = 0

        def chat(self, messages, tools=None, response_format=None):
            self.n += 1
            if self.n == 1:
                # Model tries to clear ¥100 temp budget -> CONSENT_REQUIRED with clarification_options!
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("c1", "update_preferences", {
                        "set_category": "菜刀",
                        "set_max_price_cny": None,
                        "user_authorization_quote": "帽子算了，还是给我挑菜刀",
                    })],
                    usage=LLMUsage(),
                )
            return LLMResponse(
                content=json.dumps({
                    "reply": "上一轮看帽子设了 100 元上限，切回菜刀需要恢复平时 150 元预算吗？",
                    "ask_attribute": "max_price_cny",
                    "product_asins": [],
                    "suggestions": [],
                }, ensure_ascii=False),
                tool_calls=[],
                usage=LLMUsage(),
            )

    res = ShoppingLeadAgent(conn, ClarifyStubLLM(), category_skus=True).run_turn("s-clarify", "帽子算了，还是给我挑菜刀")
    assert "恢复平时 150 元预算吗" in res.reply
    assert res.ask_attribute == "max_price_cny"
    assert any("150" in opt for opt in res.suggestions)

    # Zero-hit search emits ask_attribute="relaxation" + clickable suggestions
    class ZeroHitStubLLM:
        def __init__(self):
            self.n = 0

        def chat(self, messages, tools=None, response_format=None):
            self.n += 1
            if self.n == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall("z1", "search_catalog", {"query": "菜刀", "category": "菜刀", "material": "纯真丝", "max_price_cny": 120})],
                    usage=LLMUsage(),
                )
            return LLMResponse(content='{"reply":"暂无","product_asins":[]}', tool_calls=[], usage=LLMUsage())

    res_zero = ShoppingLeadAgent(conn, ZeroHitStubLLM(), category_skus=True).run_turn("s-zero", "找 120 元以内纯真丝菜刀")
    assert res_zero.ask_attribute == "relaxation"
    assert len(res_zero.suggestions) >= 1 and all(len(s) <= 24 for s in res_zero.suggestions)


def test_zh_stagnation_breaker_and_graceful_tool_free_wrap_up():
    from app.llm import ToolCall

    conn = db.connect_db(":memory:")
    _seed_zh_db(conn)
    db.upsert_user_memory(conn, "typical_max_budget_cny", "150", source="explicit", source_quote="平时预算150")
    state = db.load_state(conn, "s-stag")
    state.ledger = PreferenceLedger(category="帽子", max_price_usd=100.0)
    db.save_state(conn, "s-stag", state)

    # 1) Stagnation breaker trips on 2nd consecutive error step (instead of burning 12 steps)
    #    and executes a tool-free wrap-up call (tools=None) to produce a clean clarification reply.
    class StagnantStubLLM:
        def __init__(self):
            self.calls = []

        def chat(self, messages, tools=None, response_format=None):
            self.calls.append((messages, tools))
            if tools is not None:
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall(f"e{len(self.calls)}", "update_preferences", {"set_max_price_cny": 500})],
                    usage=LLMUsage(),
                )
            return LLMResponse(
                content=json.dumps({
                    "reply": "当前预算上限为 100 元，需要恢复平时 150 元还是放宽到其他金额？",
                    "ask_attribute": "max_price_cny",
                    "product_asins": [],
                    "suggestions": ["预算恢复到 150 元", "继续按 100 元以内"],
                }, ensure_ascii=False),
                tool_calls=[],
                usage=LLMUsage(),
            )

    llm_stag = StagnantStubLLM()
    res_stag = ShoppingLeadAgent(conn, llm_stag, category_skus=True).run_turn("s-stag", "继续看看")
    # Only 2 tool turns + 1 tool-free wrap-up (total 3 calls, not 12!)
    assert len(llm_stag.calls) == 3 and llm_stag.calls[-1][1] is None
    guard_names = {t.name for t in res_stag.trace if t.kind == "guard"}
    assert {"stagnation_breaker", "graceful_wrap_up"} <= guard_names
    assert "恢复平时 150 元" in res_stag.reply and res_stag.ask_attribute == "max_price_cny"

    # 2) Remaining-steps nudge fires at remaining==2 and max_steps triggers tool-free wrap-up
    #    so the model still curates products cleanly instead of dumping raw fallback text.
    class BudgetCapStubLLM:
        def __init__(self):
            self.calls = []

        def chat(self, messages, tools=None, response_format=None):
            self.calls.append((messages, tools))
            if tools is not None:
                q = ["不锈钢菜刀", "切片菜刀", "家用菜刀"][len(self.calls) - 1]
                return LLMResponse(
                    content="",
                    tool_calls=[ToolCall(f"s{len(self.calls)}", "search_catalog", {"query": q, "max_price_cny": 200})],
                    usage=LLMUsage(),
                )
            return LLMResponse(
                content=json.dumps({
                    "reply": "综合筛选后最推荐十八子作不锈钢切片刀（¥196）。",
                    "ask_attribute": None,
                    "product_asins": ["a0011223344556677"],
                    "suggestions": [],
                }, ensure_ascii=False),
                tool_calls=[],
                usage=LLMUsage(),
            )

    conn2 = db.connect_db(":memory:")
    _seed_zh_db(conn2)
    llm_cap = BudgetCapStubLLM()
    res_cap = ShoppingLeadAgent(conn2, llm_cap, max_steps=3, category_skus=True).run_turn("s-cap", "挑一把 200 元以内不锈钢菜刀")
    assert any("仅剩最后 2 次工具调用预算" in m["content"] for m in llm_cap.calls[1][0] if m["role"] == "user")
    assert llm_cap.calls[-1][1] is None
    assert {"max_steps", "graceful_wrap_up"} <= {t.name for t in res_cap.trace if t.kind == "guard"}
    assert "最推荐十八子作" in res_cap.reply and [p.parent_asin for p in res_cap.products] == ["a0011223344556677"]


def test_zh_structured_material_veto_and_compound_head_and_sku_keys():
    from app.preferences import TurnConstraints, filters_for
    from app.schemas import TraceStep

    # 1) SEO title says "不锈钢", structured spec says "刀身材质: 铁" -> MUST VETO!
    iron_spam = ProductRecord(
        parent_asin="d50eb70c2d16ea052",
        title="赵学林菜刀家用手工锻打老式菜刀不锈钢厨师专用切片刀",
        currency="CNY",
        price_cny=36.4,
        categories=["厨房刀具", "菜刀"],
        details={"刀身材质": "铁", "品牌": "无品牌"},
    )
    assert constraints.validate_candidate(
        iron_spam, SearchFilters(query="不锈钢菜刀", category="菜刀", max_price_usd=200.0, material="不锈钢")
    ).status == "FAIL"

    # Real stainless knife passes; secondary part "手柄材质: 木质" does NOT falsely veto.
    real_pot = ProductRecord(
        parent_asin="dd1525bf2346a7106",
        title="316不锈钢奶锅汤锅辅食锅",
        currency="CNY",
        price_cny=29.7,
        categories=["锅具", "奶锅"],
        details={"锅体材质": "316不锈钢", "手柄材质": "木质"},
    )
    assert constraints.validate_candidate(
        real_pot, SearchFilters(query="不锈钢锅", category="锅", max_price_usd=200.0, material="不锈钢")
    ).status == "PASS"

    # 2) Compound >=4-char material ("耐热玻璃") allows base material ("玻璃") while <=3-char "纯真丝" stays strict.
    glass_cup = ProductRecord(
        parent_asin="d1e7d1ca0131183ad",
        title="玻璃茶杯茶水分离带盖耐热无铅办公室水杯子",
        currency="CNY",
        price_cny=89.7,
        categories=["水杯", "玻璃杯"],
        details={},
    )
    assert constraints.validate_candidate(
        glass_cup, SearchFilters(query="耐热玻璃水杯", max_price_usd=100.0, material="耐热玻璃")
    ).status == "PASS"
    tin_spam = ProductRecord(
        parent_asin="d1b007cea723fd186",
        title="水晶玻璃高脚香槟杯",
        currency="CNY",
        price_cny=82.6,
        categories=["水杯"],
        details={"材质": "999纯锡"},
    )
    assert constraints.validate_candidate(
        tin_spam, SearchFilters(query="玻璃杯", max_price_usd=100.0, material="耐热玻璃")
    ).status == "FAIL"
    assert constraints.validate_candidate(
        glass_cup, SearchFilters(query="纯真丝水杯", max_price_usd=100.0, material="纯真丝")
    ).status != "PASS"

    # 3) Chinese SKU keys ("尺码", "鞋码") must NOT leak into catalog must_include.
    ledger = PreferenceLedger(category="外套", max_price_usd=260.0, hard_constraints={"color": "黑色", "尺码": "L", "鞋码": "42"})
    f = filters_for(ledger)
    assert f.must_include == [] and f.color == "黑色"

    # 4) Chinese tool & trace outputs use max_price_cny instead of max_price_usd.
    conn = db.connect_db(":memory:")
    _seed_zh_db(conn)
    turn = TurnConstraints(locale="zh", user_message="找一把 200 元以内的不锈钢菜刀")
    led2 = PreferenceLedger()
    out, _ = execute_tool(conn, "update_preferences", {"set_category": "菜刀", "set_max_price_cny": 200}, led2, compare=None, turn=turn)
    assert out.get("max_price_cny") == 200.0 and "max_price_usd" not in out
    ev = TraceStep(step=1, kind="tool_call", name="search_catalog")
    execute_tool(conn, "search_catalog", {"query": "不锈钢菜刀"}, led2, compare=None, turn=turn, event=ev)
    assert ev.effective_filters.get("max_price_cny") == 200.0 and "max_price_usd" not in ev.effective_filters
