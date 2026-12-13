import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from unittest.mock import Mock, patch

import pytest
from pydantic_settings import DotEnvSettingsSource

from app.checkout import (
    SimulatedPostCommitTimeout, confirm_order, create_quote_snapshot, ensure_skus_for_product,
    list_active_coupons, seed_default_coupons, simulate_sku_drift,
)
from app.db import connect_db, init_db
from app.schemas import PreferenceLedger
from app.tools import TOOL_SCHEMAS, execute_tool

with patch.object(DotEnvSettingsSource, "_read_env_files", return_value={}):
    from app.agent import ShoppingLeadAgent
    from app.llm import LLMResponse, ToolCall

SKU = "A-BLK-M"


@pytest.fixture
def db(tmp_path):
    with closing(connect_db(tmp_path / "shop.db")) as conn:
        init_db(conn)
        conn.executemany("INSERT INTO products(parent_asin,title,price_usd) VALUES (?,?,?)", [
            ("A", "Canvas Bag", 7.50), ("B", "Travel Bag", 7.49), ("C", "Leather Bag", None),
            ("D", "Large Bag", 8), ("E", "Shoes", 5),
        ])
        seed_default_coupons(conn)
        assert len(ensure_skus_for_product(conn, "A")) == 3
        yield conn


def test_missing_price(db):
    msg = "该商品缺少有效价格，暂不支持报价下单"
    with pytest.raises(ValueError, match=msg):
        ensure_skus_for_product(db, "C")
    result, _ = execute_tool(db, "list_skus_and_coupons", {"parent_asin": "C"},
                             PreferenceLedger(), compare=None)
    assert result == {"error": msg}
    with pytest.raises(ValueError, match="Product not found"):
        ensure_skus_for_product(db, "unknown")


def test_coupon_threshold_and_rollback(db):
    code = "WELCOME5"
    for quantity in (0, 1.5, 6):
        with pytest.raises(ValueError):
            create_quote_snapshot(db, "s", SKU, quantity)
    with pytest.raises(ValueError, match="1500"):
        create_quote_snapshot(db, "s", SKU, 1, code)
    q = create_quote_snapshot(db, "s", SKU, 2, code)
    assert (q.subtotal_cents, q.discount_cents, q.final_price_cents) == (1500, 300, 1200)
    with db:
        db.execute("UPDATE coupons SET remaining_uses=0 WHERE coupon_code=?", (code,))
    seed_default_coupons(db)
    assert code not in [c.coupon_code for c in list_active_coupons(db)]
    with pytest.raises(ValueError, match="exhausted"):
        create_quote_snapshot(db, "s", SKU, 2, code)
    assert confirm_order(db, "s", q.quote_id, "k").error_code == "COUPON_EXHAUSTED"
    assert tuple(db.execute("SELECT stock,version FROM skus WHERE sku_id=?", (SKU,)).fetchone()) == (5, 1)
    assert db.execute("SELECT status FROM quote_snapshots").fetchone()[0] == "PENDING"
    assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 0


def test_failed_insert_rolls_back_entire_confirmation(db):
    q = create_quote_snapshot(db, "s", SKU, 2, "WELCOME5")
    db.execute("""CREATE TEMP TRIGGER fail_order BEFORE INSERT ON orders
                  BEGIN SELECT RAISE(ABORT, 'insert failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="insert failed"):
        confirm_order(db, "s", q.quote_id, "k")
    assert not db.in_transaction
    assert db.execute("SELECT status FROM quote_snapshots").fetchone()[0] == "PENDING"
    assert list_active_coupons(db)[0].remaining_uses == 100
    stock = db.execute("SELECT stock,version FROM skus WHERE sku_id=?", (SKU,)).fetchone()
    assert tuple(stock) == (5, 1)
    assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 0


def test_expired(db):
    q = create_quote_snapshot(db, "s", SKU, ttl_seconds=-1)
    assert confirm_order(db, "s", q.quote_id, "k").error_code == "QUOTE_EXPIRED"
    assert db.execute("SELECT status FROM quote_snapshots").fetchone()[0] == "EXPIRED"
    assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 0


@pytest.mark.parametrize("change,code", [
    ({"new_stock": 0}, "OUT_OF_STOCK"), ({"new_price_cents": 751}, "PRICE_CHANGED"),
    ({}, "VERSION_CONFLICT"),
])
def test_drift(db, change, code):
    q = create_quote_snapshot(db, "s", SKU, 2, "WELCOME5")
    before = simulate_sku_drift(db, SKU, **change)
    result = confirm_order(db, "s", q.quote_id, "k")
    assert not result.ok and result.error_code == code
    assert [(p.parent_asin, p.price_usd) for p in result.substitutes] == [("B", 7.49)]
    assert before in ensure_skus_for_product(db, "A")
    assert db.execute("SELECT status FROM quote_snapshots").fetchone()[0] == "DRIFTED"
    assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 0
    assert list_active_coupons(db)[0].remaining_uses == 100


@pytest.mark.parametrize("same_request", [False, True])
def test_last_unit_race(db, tmp_path, same_request):
    simulate_sku_drift(db, SKU, new_stock=1)
    quotes = [create_quote_snapshot(db, str(i), SKU) for i in range(8)]
    barrier = Barrier(8)

    def buy(q):
        with closing(connect_db(tmp_path / "shop.db")) as conn:
            barrier.wait(timeout=10)
            return confirm_order(conn, q.session_id, q.quote_id, q.session_id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(buy, [quotes[0]] * 8 if same_request else quotes))
    assert sum(r.ok and not r.idempotent_replay for r in results) == 1
    if same_request:
        assert sum(r.idempotent_replay for r in results) == 7
        assert len({r.order.order_id for r in results}) == 1
    else:
        assert sum(r.error_code == "OUT_OF_STOCK" for r in results) == 7
    assert db.execute("SELECT stock FROM skus WHERE sku_id=?", (SKU,)).fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 1


def test_timeout_retry_and_binding(db):
    q = create_quote_snapshot(db, "s", SKU, 2, "WELCOME5")
    other = create_quote_snapshot(db, "s", SKU)
    with pytest.raises(ValueError):
        confirm_order(db, "s", q.quote_id, " ")
    assert not confirm_order(db, "other", q.quote_id, "k").ok
    with pytest.raises(SimulatedPostCommitTimeout):
        confirm_order(db, "s", q.quote_id, "k", simulate_timeout_after_commit=True)
    assert not db.in_transaction
    original = db.execute("SELECT order_id FROM orders").fetchone()[0]
    retry = confirm_order(db, "s", q.quote_id, "k")
    assert retry.ok and retry.idempotent_replay and retry.order.order_id == original
    assert confirm_order(db, "s", other.quote_id, "k").error_code == "IDEMPOTENCY_CONFLICT"
    assert confirm_order(db, "other", q.quote_id, "k").error_code == "IDEMPOTENCY_CONFLICT"
    assert not confirm_order(db, "s", q.quote_id, "different").ok
    assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 1
    assert db.execute("SELECT stock FROM skus WHERE sku_id=?", (SKU,)).fetchone()[0] == 3
    assert list_active_coupons(db)[0].remaining_uses == 99


@pytest.mark.parametrize("change", [False, True])
def test_draft_only(db, change):
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert len(names) == 8 and "confirm_order" not in names
    assert "error" in execute_tool(db, "confirm_order", {}, PreferenceLedger(), compare=None)[0]
    calls = [ToolCall("a", "list_skus_and_coupons", {"parent_asin": "A"}),
             ToolCall("b", "create_order_quote", {"sku_id": SKU}),
             ToolCall("c", "create_order_quote", {"sku_id": SKU, "quantity": 2})]
    if change:
        calls.append(ToolCall("d", "update_preferences", {"set_max_price_usd": 1}))
    llm = Mock()
    llm.chat.side_effect = [LLMResponse(tool_calls=calls), LLMResponse("已查看")]
    turn = ShoppingLeadAgent(db, llm).run_turn("s", "先看报价")
    assert not any(t.error for t in turn.trace)
    if change:
        assert turn.pending_quote is None
    else:
        assert turn.pending_quote.quantity == 2 and turn.pending_quote.session_id == "s"
        assert turn.pending_quote.status == "PENDING"
    assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 0
