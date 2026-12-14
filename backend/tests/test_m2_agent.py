import json
from contextlib import closing

import pytest

from app.agent import ShoppingLeadAgent
from app.cache import InMemoryCache
from app.db import connect_db, get_product, import_catalog_jsonl, load_session
from app.llm import LLMResponse, ToolCall
from app.schemas import CompareReport, LLMUsage


@pytest.fixture
def db(tmp_path):
    rows = [
        dict(parent_asin="A", title="Leather Bag", price=20, details={"Color": "red"}),
        dict(parent_asin="B", title="Canvas Bag", price=40, details={"Color": "blue"}),
        dict(parent_asin="C", title="Travel Bag", description=["Large capacity"]),
        dict(parent_asin="D", title="Bag", price=22, features=["LEATHER handle"]),
    ]
    path = tmp_path / "bags.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with closing(connect_db(tmp_path / "test.db")) as conn:
        import_catalog_jsonl(conn, path)
        yield conn


class FakeLLMClient:
    def __init__(self, *script):
        self.script = iter(script)
        self.calls = []

    def chat(self, messages, tools=None, response_format=None):
        self.calls.append((messages, tools, response_format))
        answer = next(self.script)
        if callable(answer):
            answer = answer(json.loads(messages[-1]["content"]))
        usage = LLMUsage(prompt_tokens=10, cached_tokens=6, completion_tokens=2, latency_ms=3)
        if isinstance(answer, str):
            return LLMResponse(answer, usage=usage)
        return LLMResponse(tool_calls=answer, usage=usage)


def call(name, **args):
    return ToolCall("id-" + name, name, args)


def test_revoke_persist_and_exclude(db):
    seed = call("update_preferences", set_hard={"material": "Leather"}, add_soft=["leather"])
    change = call("update_preferences", revoke_terms=["leather"], exclude_terms=["leather"])
    search = call("search_catalog", query="bag")
    llm = FakeLLMClient([seed], "记好了", [change, search], "已排除", [search], "仍排除")
    agent = ShoppingLeadAgent(db, llm)
    agent.run_turn("s", "喜欢真皮")
    turn = agent.run_turn("s", "不要真皮")
    assert [p.parent_asin for p in turn.products] == ["B", "C"]
    assert json.loads(llm.calls[3][0][-1]["content"])["total_candidates"] == 2
    ledger, _ = load_session(db, "s")
    assert not ledger.hard_constraints and not ledger.soft_preferences
    assert ledger.revoked_history == ledger.excluded_terms == ["leather"]
    again = ShoppingLeadAgent(db, llm).run_turn("s", "再找找")
    assert again.preferences == ledger and again.products == turn.products
    assert "excluded_terms" in llm.calls[4][0][-1]["content"]


def test_zero_match(db):
    def explain(data):
        assert data["total_candidates"] == 0 and not data["items"]
        options = data["relaxation_options"]
        assert [(o["relaxed_field"], o["match_count"]) for o in options] == [
            ("material", 2),
            ("max_price_usd", 1),
            ("max_price_usd", 1),
        ]
        assert all("sample_asins" not in o for o in options)
        return f"去掉材质限制可找到{options[0]['match_count']}件"

    llm = FakeLLMClient([call("search_catalog", material="canvas", max_price_usd=30)], explain)
    result = ShoppingLeadAgent(db, llm).run_turn("s", "30 美元以内的帆布包")
    assert "去掉材质限制可找到2件" in result.reply and not result.products


def test_isolated_compare_and_usage(db):
    items = [
        dict(
            parent_asin=i,
            title=i,
            price_display="$99",
            rating_display="5",
            pros=[],
            cons=[],
            attributes={"Color": "red"},
        )
        for i in ("B", "C")
    ]
    report = dict(summary="两款包", items=items, recommendation="B")
    compare = call("compare_products", parent_asins=["B", "C"], focus="颜色和价格")
    llm = FakeLLMClient("好", [compare], "```json\n" + json.dumps(report) + "\n```", "比较完毕")
    agent = ShoppingLeadAgent(db, llm)
    agent.run_turn("s", "前一轮独有信息")
    result = agent.run_turn("s", "比较 B 和 C")
    messages, tools, fmt = llm.calls[2]
    assert tools is None and fmt == {"type": "json_object"}
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "前一轮独有信息" not in json.dumps(messages, ensure_ascii=False)
    products = [get_product(db, i) for i in ("B", "C")]
    data = json.loads(messages[1]["content"])
    assert data == {"focus": "颜色和价格", "products": [p.model_dump() for p in products]}
    assert result.products == products and isinstance(result.compare_report, CompareReport)
    first, second = result.compare_report.items
    assert first.attributes["Color"] == "blue"
    assert second.price_display == second.attributes["Color"] == "商品详情未标注"
    assert result.usage == LLMUsage(
        prompt_tokens=30, cached_tokens=18, completion_tokens=6, latency_ms=9
    )
    row = db.execute("SELECT trace_json, usage_json FROM traces WHERE turn_index=2").fetchone()
    assert sum(t["kind"] == "subagent_compare" for t in json.loads(row[0])) == 1
    assert json.loads(row[1]) == result.usage.model_dump()


def test_compare_rejects_unknown_asin_and_counts_invalid_report(db):
    bad = call("compare_products", parent_asins=["B", "UNKNOWN"], focus="颜色")
    good = call("compare_products", parent_asins=["B", "C"], focus="颜色")
    llm = FakeLLMClient([bad], [good], '{"summary":"","items":[],"recommendation":""}', "重试")
    result = ShoppingLeadAgent(db, llm).run_turn("s", "比颜色")
    assert "UNKNOWN" in llm.calls[1][0][-1]["content"]
    assert "ASINs must match" in llm.calls[3][0][-1]["content"]
    assert result.compare_report is None and not result.products
    assert result.usage.prompt_tokens == 40


def test_repair_and_grounding(db):
    bad = call("get_product_detail", parent_asin="NONEXISTENT")
    good = call("get_product_detail", parent_asin="C")
    llm = FakeLLMClient([bad], [good], '{"reply":"旅行包","product_asins":["A","C","FAKE"]}')
    result = ShoppingLeadAgent(db, llm).run_turn("s", "查看旅行包")
    error = llm.calls[1][0][-1]
    assert error["role"] == "tool" and error["tool_call_id"] == bad.id
    assert "NONEXISTENT" in json.loads(error["content"])["error"] == result.trace[2].error
    assert json.loads(llm.calls[2][0][-1]["content"])["price_usd"] == "商品详情未标注"
    assert result.products == [get_product(db, "C")]


def test_max_steps(db):
    llm = FakeLLMClient(*[[call("search_catalog", top_k=k)] for k in range(1, 7)])
    result = ShoppingLeadAgent(db, llm).run_turn("s", "找个包")
    assert len(llm.calls) == 6 and result.trace[-1].kind == "guard"
    assert result.usage.prompt_tokens == 60 and result.reply


def test_static_prefix(db):
    cache = InMemoryCache()
    llm = FakeLLMClient([call("update_preferences", set_category="bag")], "好", "继续")
    agent = ShoppingLeadAgent(db, llm, cache=cache)
    agent.run_turn("s", "找包")
    messages, tools, _ = llm.calls[0]
    prefix = json.dumps([messages[0], tools]).encode()
    agent.run_turn("s", "继续")
    later, schemas, _ = llm.calls[2]
    assert prefix == json.dumps([later[0], schemas]).encode()
    assert len(tools) == 8 and "bag" in later[-1]["content"] and later[1]["content"] == "找包"


@pytest.mark.parametrize("message", ["   ", "a" * 2001])
def test_precheck(db, message):
    llm = FakeLLMClient()
    result = ShoppingLeadAgent(db, llm).run_turn("s", message)
    assert result.trace[0].error and not llm.calls and result.usage == LLMUsage()
