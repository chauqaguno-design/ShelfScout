"""Offline harness tests. All catalog, memory and checkout data live in tmp_path."""

import json
from contextlib import closing
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from test_m2_agent import FakeLLMClient, call

from app import db, tools
from app.agent import ShoppingLeadAgent
from app.cache import InMemoryCache
from app.config import settings
from app.constraints import validate_candidate
from app.memory import is_self_shopping_return, is_third_party_shopping
from app.schemas import PreferenceLedger, ProductRecord, SearchFilters


@pytest.fixture
def conn(tmp_path):
    catalog = tmp_path / "mini.jsonl"
    rows = [
        ("BASE", "Men's Black Jacket", "Windbreakers", 50, 4.1),
        ("GOOD", "Men's Black Jacket", "Softshells", 34, 4.6),
        ("HIDE", "Men's Black Leather Jacket", "Softshells", 29, 5),
        ("OTHER", "Women's Black Jacket", "Fleece", 25, 4.3),
        ("COST", "Men's Black Jacket", "Fleece", 45, 4.9),
        ("POOR", "Men's Black Jacket", "Fleece", 20, 3.0),
        ("FAKE", "Black Synthetic Leather Hiking Boots", "Boots", 12, 5),
        ("REAL", "Black Waterproof Leather Hiking Boots", "Boots", 30, 4.7),
        ("DAMP", "Black Water Resistant Hiking Boots", "Boots", 17, 4.7),
        ("DRY", "Black Waterproof Hiking Boots", "Boots", 24, 4.6),
        ("PINK", "Pink Waterproof Hiking Boots", "Boots", 18, 4.8),
        ("MISSING", "Black Waterproof Hiking Boots", "Boots", None, 5),
        ("PIN", "Sun Hat Lapel Pin", "Brooches & Pins", 4, 5),
        ("HAT", "Summer Sun Hat", "Hats", 11, 4.8),
        ("PACK", "Blue Backpack", "Backpacks", 25, 4.7),
    ]
    catalog.write_text(
        "\n".join(
            json.dumps(
                dict(
                    parent_asin=a,
                    title=t,
                    categories=["Jackets", c] if "Jacket" in t else [c],
                    price=p,
                    average_rating=r,
                )
            )
            for a, t, c, p, r in rows
        ),
        encoding="utf8",
    )
    with closing(db.connect_db(tmp_path / "test.db")) as c:
        db.import_catalog_jsonl(c, catalog)
        yield c


def defaults(conn):
    db.upsert_user_memory(conn, "typical_max_budget_usd", "40")
    db.upsert_user_memory(conn, "excluded_material", "leather")


def ids(result):
    return {p.parent_asin for p in result.products}


def payloads(fake):
    return [json.loads(m["content"]) for m in fake.calls[-1][0] if m["role"] == "tool"]


def test_defaults_locks_and_clear(conn):
    defaults(conn)
    search = call("search_catalog", query="jacket")
    llm = FakeLLMClient(
        [
            call("update_preferences", set_max_price_usd=90),
            call("search_catalog", max_price_usd=60),
            search,
        ],
        "bad json",
        [search],
        "bad json",
        [search],
        "bad json",
        [search],
        "bad json",
    )
    agent = ShoppingLeadAgent(conn, llm)
    first = agent.run_turn("s", "挑一件黑色夹克")
    assert ids(first) == {"GOOD", "OTHER", "POOR"}
    assert first.preferences.max_price_usd is None and not first.preferences.excluded_terms
    a, b, results = payloads(llm)
    assert a["code"] == b["code"] == "CONSENT_REQUIRED"
    assert results["applied_memory_defaults"] == {
        "typical_max_budget_usd": 40,
        "excluded_material": "leather",
    }
    assert results["shopping_for"] == "self" and not results["overridden_memory_keys"]
    effective = next(t.effective_filters for t in first.trace if t.effective_filters)
    assert effective["max_price_usd"] == 40 and effective["must_exclude"] == ["leather"]
    unlimited = agent.run_turn("s", "这次预算放开")
    assert "BASE" in ids(unlimited) and "HIDE" not in ids(unlimited)
    assert "max_price_usd" in unlimited.preferences.cleared_fields
    assert payloads(llm)[0]["overridden_memory_keys"] == ["typical_max_budget_usd"]
    assert "BASE" in ids(ShoppingLeadAgent(conn, llm).run_turn("s", "再看看"))
    reset = agent.run_turn("s", "预算改成 45 美元")
    assert reset.preferences.max_price_usd == 45 and not reset.preferences.cleared_fields
    assert "COST" in ids(reset) and "BASE" not in ids(reset)
    assert {m.key: m.value for m in db.list_user_memories(conn)}["typical_max_budget_usd"] == "40"
    assert PreferenceLedger.model_validate_json('{"category":"boots"}').cleared_fields == []


@pytest.mark.parametrize("message", ["真皮也可以", "改要真皮"])
def test_revoke_exclusion_and_hard_material(conn, message):
    defaults(conn)
    change = call("update_preferences", revoke_terms=["Leather"])
    search = call("search_catalog", query="boots")
    fake = FakeLLMClient("好", [change, search], "bad json")
    agent = ShoppingLeadAgent(conn, fake)
    assert agent.run_turn("s", "找靴子，不要真皮").preferences.excluded_terms == ["leather"]
    result = agent.run_turn("s", message)
    assert "REAL" in ids(result) and not result.preferences.excluded_terms
    assert ("FAKE" in ids(result)) == ("也可以" in message)
    assert "excluded_material" in payloads(fake)[1]["overridden_memory_keys"]
    ledger = PreferenceLedger(excluded_terms=["Leather", "silk"])
    tools.execute_tool(conn, change.name, change.arguments, ledger, compare=None)
    assert ledger.excluded_terms == ["silk"]


def test_scope_restores_history_ledger_and_defaults(conn):
    defaults(conn)
    cache = InMemoryCache()
    search = call("search_catalog", query="jacket")
    fake = FakeLLMClient(*[[search], "bad json"] * 4)
    agent = ShoppingLeadAgent(conn, fake, cache=cache)
    original = agent.run_turn("s", "本人专属，黑色夹克，评分至少4.5")
    assert ids(original) == {"GOOD"}
    gift = agent.run_turn("s", "帮室友买真皮夹克，预算 75 美元")
    assert ids(gift) == {"HIDE"} and "本人专属" not in str(fake.calls[2])
    assert not payloads(fake)[0]["applied_memory_defaults"]
    assert json.loads(cache.get("shelfscout:session:s"))["shopping_for"] == "third_party"
    assert db.load_session(conn, "s")[0] == original.preferences
    follow = ShoppingLeadAgent(conn, fake).run_turn("s", "再便宜点，记住我平时穿 L")
    assert not follow.saved_memories and ids(follow) == {"HIDE"}
    assert "本人专属" not in str(fake.calls[4]) and "帮室友" in str(fake.calls[4])
    assert payloads(fake)[0]["shopping_for"] == "third_party"
    restored = ShoppingLeadAgent(conn, fake, cache=cache).run_turn("s", "下面给自己看")
    assert restored.preferences == original.preferences and ids(restored) == {"GOOD"}
    assert "帮室友" not in str(fake.calls[6]) and "本人专属" in str(fake.calls[6])
    assert payloads(fake)[0]["shopping_for"] == "self"


def test_scopes():
    for text in "帮朋友 帮室友 帮爸妈 帮父亲 帮妈妈 给父亲 给朋友 送闺蜜 送人 代购".split():
        assert is_third_party_shopping(text)
    for text in "给自己买 帮我自己挑 回到我自己的需求 下面给自己看".split():
        assert is_self_shopping_return(text)


@pytest.mark.parametrize(
    "title,filters,status",
    [
        *(
            (f"{kind} Leather", dict(material="genuine leather"), "FAIL")
            for kind in ("Synthetic", "Faux", "PU", "Vegan", "Not Genuine")
        ),
        ("Boots", dict(material="leather"), "UNKNOWN"),
        ("Water Resistant", dict(must_include=["waterproof"]), "UNKNOWN"),
        ("Not waterproof", dict(must_include=["waterproof"]), "FAIL"),
        ("Boots", dict(max_price_usd=50), "UNKNOWN"),
        ("Boots", dict(min_rating=4), "UNKNOWN"),
        ("Sun Hat Lapel Pin", dict(query="sun hat"), "FAIL"),
        ("Boot Brush", dict(category="boots"), "FAIL"),
        ("Wool jacket", dict(must_exclude=["wool"]), "FAIL"),
        ("Waterproof Leather", dict(material="leather", must_include=["waterproof"]), "PASS"),
    ],
)
def test_verdict(title, filters, status):
    product = ProductRecord(parent_asin="X", title=title)
    verdict = validate_candidate(product, SearchFilters(**filters))
    assert verdict.status == status and bool(verdict.reasons) == (status != "PASS")


@pytest.mark.parametrize(
    "answer", [None, "not json", '{"reply":"推荐 PIN","product_asins":["PIN"]}']
)
def test_bundle_dominates_earlier_results(conn, answer):
    defaults(conn)
    calls = [
        call("search_catalog", query="jacket"),
        call("estimate_bundle", parent_asins=["PACK", "HAT"]),
    ]
    fake = FakeLLMClient(calls, answer)
    result = ShoppingLeadAgent(conn, fake, max_steps=1 if answer is None else 2).run_turn(
        "s", "给我配双肩包和遮阳帽，总共55美元以内"
    )
    assert ids(result) == {"PACK", "HAT"} and "PIN" not in result.reply
    assert result.bundle_estimate.budget_usd == 55
    assert result.bundle_estimate.final_price_cents == 3100
    assert "$31.00" in result.reply and "SAVE10" in result.reply


@pytest.mark.parametrize("items", [["PACK", "PIN"], ["PACK"], ["PACK", "MISSING"]])
def test_invalid_bundle_never_recommended(conn, items):
    fake = FakeLLMClient([call("estimate_bundle", parent_asins=items)], '{"reply":"达标"}')
    result = ShoppingLeadAgent(conn, fake).run_turn("s", "双肩包和帽子搭一套，总预算50美元")
    assert not result.bundle_estimate and not result.products and "达标" not in result.reply


def test_details_cannot_bypass_validation(conn):
    fake = FakeLLMClient(
        [call("get_product_detail", parent_asin=i) for i in ("REAL", "FAKE", "MISSING")],
        '{"reply":"推荐 FAKE 和 MISSING","product_asins":["REAL","FAKE","MISSING"]}',
    )
    result = ShoppingLeadAgent(conn, fake).run_turn("s", "真皮徒步靴，预算 45 美元")
    assert ids(result) == {"REAL"} and "FAKE" not in result.reply and "MISSING" not in result.reply
    assert {r["asin"] for t in result.trace for r in t.rejected} == {"FAKE", "MISSING"}


def test_clean_reply_preserved_even_when_other_candidates_rejected(conn):
    fake = FakeLLMClient(
        [call("get_product_detail", parent_asin=i) for i in ("REAL", "FAKE")],
        '{"reply":"为你精选真皮款 REAL（$40.00），材质已核实。","product_asins":["REAL"],"suggestions":["看规格库存"]}',
    )
    result = ShoppingLeadAgent(conn, fake).run_turn("s", "真皮徒步靴，预算 45 美元")
    assert ids(result) == {"REAL"}
    assert "为你精选真皮款 REAL" in result.reply
    assert result.suggestions == ["看规格库存"]


def test_zero_hit_gate_counts_and_cache(conn):
    search = call("search_catalog", query="hiking boots")
    clauses = [
        call("update_preferences", revoke_terms=[v])
        for v in ("black", "leather", "waterproof", "max_price_usd")
    ]
    fake = FakeLLMClient(
        [
            search,
            *clauses,
            call("update_preferences", set_min_rating=3),
            call("search_catalog", min_rating=3),
            call("search_catalog", max_price_usd=70),
            call("search_catalog", color="pink"),
            call("search_catalog", query="trekking boots"),
            search,
        ],
        '{"reply":"可放宽，推荐 DRY，88 件","product_asins":["DRY"]}',
    )
    with patch.object(tools, "search_products", wraps=tools.search_products) as retrieve:
        result = ShoppingLeadAgent(conn, fake).run_turn(
            "s", "黑色防水徒步靴，预算 5 美元，不要真皮，评分 4.5 以上"
        )
    first, *blocked, rewritten, repeated = payloads(fake)
    assert first == repeated and rewritten["total_candidates"] == first["total_candidates"] == 0
    assert retrieve.call_count == 2 and sum(t.cache_hit for t in result.trace) == 1
    assert len(blocked) == 8 and all(p["code"] == "CONSENT_REQUIRED" for p in blocked)
    assert "sample_asins" not in str(fake.calls) and "DRY" not in str(first)
    # Dropping only the price cap allows DRY and MISSING. Every other limit remains.
    options = first["relaxation_options"]
    assert [(o["relaxed_field"], o["match_count"]) for o in options] == [("max_price_usd", 2)]
    assert not result.products and "2件" in result.reply and "DRY" not in result.reply


@pytest.mark.parametrize("goal", ["lower_price", "higher_rating"])
def test_swap_levels(conn, tmp_path, monkeypatch, goal):
    monkeypatch.setattr(settings, "database_path", tmp_path / "test.db")
    monkeypatch.setattr(settings, "redis_url", "")
    from app.main import create_app

    defaults(conn)
    ledger = PreferenceLedger(category="jacket", min_rating=4)
    with conn:
        db.save_session(conn, "s", ledger, [])
    req = dict(parent_asin="BASE", goal=goal)
    with TestClient(create_app(llm_factory=FakeLLMClient, cache=InMemoryCache())) as client:

        def swap():
            return client.post("/api/sessions/s/swap", json=req).json()["candidates"]

        (candidate,) = swap()
        assert candidate["parent_asin"] == "GOOD"
        assert "同大类" in candidate["preserved_constraints"][0]
        ledger.category = "Windbreaker"
        with conn:
            db.save_session(conn, "s", ledger, [])
        assert not swap()
        with conn:
            conn.execute("""INSERT INTO products(parent_asin,title,price_usd,average_rating,categories_json)
                            VALUES ('NEAR','Men Black Jacket',38,4.4,'["Jackets","Windbreakers"]')""")
        (candidate,) = swap()
        assert candidate["parent_asin"] == "NEAR"
        assert "同类目" in candidate["preserved_constraints"][0]


def test_unauthorized_changes_are_atomic_and_explicit_cancellation_wins(conn):
    defaults(conn)
    search = call("search_catalog", query="black jacket")
    fake = FakeLLMClient(
        [call("update_preferences", set_max_price_usd=40, exclude_terms=["leather"]), search],
        "bad json",
        [
            call("update_preferences", revoke_terms=["leather"], add_soft=["wool"]),
            call("update_preferences", set_max_price_usd=None),
            call("search_catalog", must_exclude=[]),
            call("search_catalog", max_price_usd=90),
            search,
        ],
        "bad json",
        [search],
        "bad json",
    )
    agent = ShoppingLeadAgent(conn, fake)
    first = agent.run_turn("s", "帮我挑黑色夹克")
    assert not first.preferences.excluded_terms and first.preferences.max_price_usd is None
    second = agent.run_turn("s", "如果预算放宽到90美元，会有几件？")
    assert all(p["code"] == "CONSENT_REQUIRED" for p in payloads(fake)[:-1])
    assert second.preferences == first.preferences and ids(second) == ids(first)
    assert "BASE" in ids(agent.run_turn("s", "这次不限预算"))


def test_authorized_changes_and_tighter_tool_limits(conn):
    defaults(conn)
    search = call("search_catalog", query="jacket")
    llm = FakeLLMClient(
        [search],
        "bad json",
        [call("search_catalog", query="jacket", max_price_usd=46, min_rating=4.5)],
        "bad json",
        [search],
        "bad json",
    )
    agent = ShoppingLeadAgent(conn, llm)
    agent.run_turn("s", "黑色夹克，评分至少4.6")
    second = agent.run_turn("s", "预算放宽到60美元，评分降到4.1，颜色随便")
    assert second.preferences.max_price_usd == 60 and second.preferences.min_rating == 4.1
    assert not second.preferences.hard_constraints and not second.preferences.excluded_terms
    assert ids(second) == {"GOOD", "COST"}
    assert "BASE" in ids(agent.run_turn("s", "还有吗"))


def test_bundle_search_scopes_and_later_bad_estimate(conn):
    defaults(conn)
    llm = FakeLLMClient(
        [
            call("update_preferences", set_category="boots", set_max_price_usd=60),
            call("search_catalog", query="boots"),
            call("search_catalog", query="backpack"),
            call("estimate_bundle", parent_asins=["DRY", "PACK"]),
            call("estimate_bundle", parent_asins=["DAMP", "PACK"]),
        ],
        "bad json",
    )
    result = ShoppingLeadAgent(conn, llm).run_turn("s", "防水靴子和双肩包搭一套，总预算60美元")
    boot, bag = [t.effective_filters for t in result.trace if t.effective_filters]
    assert boot["must_include"] == ["waterproof"] and "must_include" not in bag
    assert bag["max_price_usd"] == 60.0 and not result.preferences.max_price_usd
    assert ids(result) == {"DRY", "PACK"} and result.bundle_estimate.final_price_cents == 4400


def test_identical_search_stops_loop_and_cache_expires(conn):
    search = [call("search_catalog", query="hat")]
    llm = FakeLLMClient(search, search, search, search, "bad json")
    agent = ShoppingLeadAgent(conn, llm)
    with patch.object(tools, "search_products", wraps=tools.search_products) as retrieve:
        first = agent.run_turn("s", "找帽子")
        assert retrieve.call_count == 1 and ids(first) == {"HAT"}
        assert any(t.name == "duplicate_search" for t in first.trace)
        assert any(r["asin"] == "PIN" for t in first.trace for r in t.rejected)
        agent.run_turn("s", "再找找")
        assert retrieve.call_count == 2


def test_no_verified_evidence(conn):
    fake = FakeLLMClient('{"reply":"推荐 NOPE","product_asins":["NOPE"]}', "推荐 NOPE")
    agent = ShoppingLeadAgent(conn, fake)
    for _ in range(2):
        result = agent.run_turn("s", "找件夹克")
        assert not result.products and "NOPE" not in result.reply


def test_compound_hiking_boot_blocks_snow_work_and_jotter():
    snow = ProductRecord(parent_asin="S", title="Winter Snow Boots Waterproof", categories=["Boots"])
    jotter = ProductRecord(parent_asin="J", title="Leather Jotters", categories=["Boots", "Chukka"])
    vest = ProductRecord(parent_asin="V", title="Heated Vest Jacket", categories=["Jackets", "Vests"])
    hike = ProductRecord(parent_asin="H", title="Men's Hiking Boots", categories=["Boots"])
    assert validate_candidate(snow, SearchFilters(category="hiking boot")).status == "UNKNOWN"
    assert validate_candidate(jotter, SearchFilters(category="hiking boot")).status == "FAIL"
    assert validate_candidate(vest, SearchFilters(category="jacket")).status == "FAIL"
    assert validate_candidate(hike, SearchFilters(category="hiking boot")).status == "PASS"


def test_sku_level_size_does_not_block_catalog_search(conn):
    llm = FakeLLMClient(
        [call("update_preferences", set_hard={"size": "L", "color": "black"}),
         call("search_catalog", query="jacket")],
        '{"reply":"已找到黑色夹克 GOOD，下单时选 L 码即可。","product_asins":["GOOD"]}',
    )
    result = ShoppingLeadAgent(conn, llm).run_turn("s", "挑一件 L 码黑色夹克，预算 50 美元")
    assert result.preferences.hard_constraints.get("size") == "L"
    assert "GOOD" in ids(result)


def test_explicit_empty_product_asins_is_respected(conn):
    llm = FakeLLMClient(
        [call("search_catalog", query="jacket")],
        '{"reply":"这批夹克都不够轻薄，暂不推荐。","product_asins":[]}',
    )
    result = ShoppingLeadAgent(conn, llm).run_turn("s", "找一件超轻夹克，预算 50 美元")
    assert result.products == [] and "暂不推荐" in result.reply
