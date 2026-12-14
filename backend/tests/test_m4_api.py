import json
from contextlib import closing
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.cache import InMemoryCache
from app.config import settings
from app.db import connect_db, import_catalog_jsonl
from app.llm import LLMResponse, ToolCall

CHAT = "/api/chat/stream"
CONFIRM = "/api/checkout/confirm"
DRIFT = "/api/drill/drift"
SESSION = "/api/sessions/s"
REPLY = "已经对比两款背包，第一款的黑色中号有货，请核对报价后再确认下单。"


def scripted_llm():
    calls = [
        ToolCall("1", "update_preferences", {"set_max_price_usd": 25}),
        ToolCall("2", "search_catalog", {"query": "bag"}),
        ToolCall("3", "compare_products", {"parent_asins": ["A", "B"], "focus": "价格"}),
        ToolCall("4", "list_skus_and_coupons", {"parent_asin": "A"}),
        ToolCall("5", "create_order_quote", {"sku_id": "A-BLK-M"}),
    ]
    items = [dict(parent_asin=i, title="", price_display="", rating_display="",
                  pros=[], cons=[], attributes={}) for i in "AB"]
    llm = Mock()
    llm.chat.side_effect = [
        LLMResponse(tool_calls=calls),
        LLMResponse(json.dumps(dict(summary="价格对比", items=items, recommendation="B"))),
        LLMResponse(json.dumps(dict(reply=REPLY, product_asins=["A", "B"]))),
    ]
    return llm


@pytest.fixture
def db(tmp_path):
    rows = [("A", "Canvas Bag", 20), ("B", "Travel Bag", 18), ("C", "Bag", None), ("D", "Hat", 9)]
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text("\n".join(json.dumps(dict(parent_asin=i, title=t, price=p))
                                 for i, t, p in rows), encoding="utf-8")
    with closing(connect_db(tmp_path / "shop.db")) as conn:
        import_catalog_jsonl(conn, catalog)
        yield conn


@pytest.fixture
def cache():
    return InMemoryCache()


@pytest.fixture
def client(tmp_path, db, cache, monkeypatch):
    # Keep module-level app initialization off the developer's catalog and Redis.
    monkeypatch.setattr(settings, "database_path", tmp_path / "default.db")
    monkeypatch.setattr(settings, "redis_url", "")
    from app.main import create_app

    app = create_app(
        db_path=tmp_path / "shop.db", llm_factory=scripted_llm, cache=cache, usd_to_cny=7,
    )
    with TestClient(app) as client:
        yield client


def stream(client):
    response = client.post(CHAT, json={"session_id": "s", "message": "比较背包并报价"})
    assert response.headers["content-type"].startswith("text/event-stream")
    blocks = response.text.strip().split("\n\n")
    return [(event.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
            for event, data in (block.splitlines() for block in blocks)]


def checkout(client):
    quote_id = dict(stream(client))["quote_card"]["quote"]["quote_id"]
    return dict(session_id="s", quote_id=quote_id, idempotency_key=quote_id + "-k")


def order_count(db):
    return db.execute("SELECT count(*) FROM orders").fetchone()[0]


def test_health(client):
    data = client.get("/api/health").json()
    assert (data["status"], data["total_products"], data["priced_products"]) == ("ok", 4, 3)
    assert data["cache_backend"] == "memory" and data["usd_to_cny"] == 7


def test_chat_stream_never_orders(client, db):
    events = stream(client)
    status = [data for name, data in events if name == "status"]
    assert [s["stage"] for s in status] == [
        "thinking", "tool", "tool", "tool", "subagent", "tool", "tool", "thinking",
    ]
    assert status[2]["message"] == "正在检索商品库..." and status[-1]["step"] == 2
    deltas = [data["delta"] for name, data in events if name == "text_delta"]
    assert len(deltas) > 1 and "".join(deltas) == "A-BLK-M × 1 报价 $20.00，待您点击确认，尚未下单。"
    assert [name for name, _ in events[-4:]] == [
        "product_card", "quote_card", "trace", "done",
    ]
    data = dict(events)
    assert [p["parent_asin"] for p in data["product_card"]["products"]] == ["A"]
    assert "compare_report" not in data
    assert any(t["summary"] == "价格对比" for t in data["trace"]["steps"])
    assert data["quote_card"]["product"]["price_cny"] == 140
    assert data["quote_card"]["sku"]["stock"] == 5
    assert data["trace"]["steps"] and data["trace"]["preferences"]["max_price_usd"] == 25
    assert data["done"] == {"session_id": "s", "ok": True} and order_count(db) == 0


def test_stream_error(client, monkeypatch):
    failure = Mock(side_effect=RuntimeError("model offline"))
    monkeypatch.setattr("app.main.ShoppingLeadAgent.run_turn", failure)
    assert stream(client) == [
        ("error", {"message": "model offline"}), ("done", {"session_id": "s", "ok": False}),
    ]


@pytest.mark.parametrize("timeout", [False, True])
def test_confirm_and_replay(client, db, timeout):
    body = checkout(client)
    response = client.post(CONFIRM, json=dict(body, simulate_timeout_after_commit=timeout))
    data = response.json()
    if timeout:
        assert response.status_code == 504 and data["error_code"] == "POST_COMMIT_TIMEOUT"
        assert data["retryable"] and data["idempotency_key"] == body["idempotency_key"]
    else:
        assert response.status_code == 200 and data["ok"] and not data["idempotent_replay"]
    assert order_count(db) == 1
    order_id = db.execute("SELECT order_id FROM orders").fetchone()[0]
    if not timeout:
        assert data["order"]["order_id"] == order_id
    retry = client.post(CONFIRM, json=body)
    assert retry.status_code == 200 and retry.json()["idempotent_replay"]
    assert retry.json()["order"]["order_id"] == order_id and order_count(db) == 1
    assert db.execute("SELECT stock FROM skus WHERE sku_id='A-BLK-M'").fetchone()[0] == 4


@pytest.mark.parametrize("mode,code", [
    ("price_up", "PRICE_CHANGED"), ("stockout", "OUT_OF_STOCK"),
    ("version_bump", "VERSION_CONFLICT"),
])
def test_drift(client, db, mode, code):
    body = checkout(client)
    change = client.post(DRIFT, json={"sku_id": "A-BLK-M", "mode": mode}).json()
    assert change["after"]["version"] == change["before"]["version"] + 1
    result = client.post(CONFIRM, json=body).json()
    assert not result["ok"] and result["error_code"] == code
    assert [p["parent_asin"] for p in result["substitutes"]] == ["B"]
    assert order_count(db) == 0


def test_session_reset_and_products(client, cache):
    product = client.get("/api/products/A").json()
    assert len(product["skus"]) == 3 and product["active_coupons"]
    assert client.get("/api/products/C").json()["skus"] == []
    assert client.post(CONFIRM, json=checkout(client)).json()["ok"]
    pending = checkout(client)
    state = client.get(SESSION).json()
    assert len(state["orders"]) == 1 and len(state["recent_traces"]) == 2
    assert state["pending_quote"]["quote"]["quote_id"] == pending["quote_id"]
    assert state["preferences"]["max_price_usd"] == 25 and len(state["history"]) == 4
    assert state["recent_traces"][0]["steps"] and state["recent_traces"][0]["usage"]
    assert cache.get("shelfscout:session:s")
    assert client.post(SESSION + "/reset").json() == {"ok": True, "session_id": "s"}
    reset = client.get(SESSION).json()
    assert not reset["history"] and reset["preferences"]["max_price_usd"] is None
    assert reset["pending_quote"] is None and cache.get("shelfscout:session:s") is None
    assert reset["recent_traces"] == state["recent_traces"] and reset["orders"] == state["orders"]
    assert client.post(CONFIRM, json=pending).json()["error_code"] == "QUOTE_EXPIRED"


def test_http_errors(client):
    assert client.get("/api/products/missing").status_code == 404
    assert client.post(DRIFT, json=dict(sku_id="missing", mode="stockout")).status_code == 404
    assert client.post(CONFIRM, json=dict(checkout(client), idempotency_key="")).status_code == 400
