"""M7B offline checkout, recovery and concurrency contracts."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import checkout, db
from app.agent import _final
from app.cache import InMemoryCache
from app.config import settings
from app.schemas import PreferenceLedger
from app.tools import TOOL_SCHEMAS

BUNDLE = "/api/checkout/bundle-quote"
CONFIRM = "/api/checkout/confirm"
SESSION = "/api/sessions/s"
KIT = [("A", 1), ("B", 1), ("C", 1)]


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect_db(tmp_path / "bundle.db")) as c:
        db.init_db(c)
        checkout.seed_default_coupons(c)
        with c:
            for asin, title, zh, price, category in [
                ("A", "Trail Boots", "徒步靴", 3499, "Boots"),
                ("B", "Trail Backpack", "背包", 2588, "Bags"),
                ("C", "Sun Hat", "遮阳帽", 1999, "Hats"),
                ("D", "Trail Backpack", "轻量背包", 2000, "Bags"),
                ("E", "Leather Backpack", "皮革背包", 1500, "Bags"),
            ]:
                c.execute("""INSERT INTO products(parent_asin,title,price_usd,categories_json)
                             VALUES (?,?,?,json_array(?))""", (asin, title, price / 100, category))
                c.execute("INSERT INTO title_translations(parent_asin,title_zh) VALUES (?,?)",
                          (asin, zh))
                c.execute("""INSERT INTO skus(sku_id,parent_asin,color,size,price_cents,stock)
                             VALUES (?,?,'黑色',?,?,5)""",
                          (asin, asin, "US 9" if asin == "A" else "均码", price))
            db.save_session(c, "s", PreferenceLedger(excluded_terms=["leather"]), [])
        yield c


@pytest.fixture
def client(conn, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_path", tmp_path / "bundle.db")
    monkeypatch.setattr(settings, "redis_url", "")
    from app.main import create_app

    model = Mock(side_effect=AssertionError("No model calls during checkout"))
    with TestClient(create_app(llm_factory=model, translator_factory=model,
                               cache=InMemoryCache())) as api:
        yield api
    model.assert_not_called()


def inventory(conn):
    return {sku: (stock, version) for sku, stock, version in
            conn.execute("SELECT sku_id, stock, version FROM skus")}


def remaining(conn):
    return conn.execute("SELECT remaining_uses FROM coupons WHERE coupon_code='SAVE20'").fetchone()[0]


def race(path, quotes):
    barrier = Barrier(len(quotes))

    def buy(q):
        with closing(db.connect_db(path)) as c:
            barrier.wait(timeout=10)
            return checkout.confirm_order(c, q.session_id, q.quote_id, q.session_id)

    with ThreadPoolExecutor(max_workers=len(quotes)) as pool:
        return list(pool.map(buy, quotes))


def test_manual_confirmation_boundary():
    assert len(TOOL_SCHEMAS) == 8
    assert "confirm_order" not in {t["function"]["name"] for t in TOOL_SCHEMAS}
    reply = '{"reply":"好","suggestions":["整套下单","直接帮我下单","比较价格"]}'
    assert _final(reply, {}, [], 1)[-1] == ["比较价格"]


def test_cross_product_redemption(conn):
    summary = checkout.summarize_shortlist(conn, [db.get_product(conn, i) for i in "ABC"])
    assert summary["bundle_coupon_code"] == "SAVE20" and summary["bundle_final_cents"] == 6586
    assert summary["bundle_discount_cents"] - summary["split_discount_cents"] == 400
    assert summary["next_coupon_code"] is None
    q = checkout.create_bundle_quote_snapshot(conn, "s", KIT[::-1])
    assert (q.sku_id, q.unit_price_cents, q.sku_version) == (None, None, None)
    assert (q.subtotal_cents, q.coupon_code, q.discount_cents, q.final_price_cents) == (
        8086, "SAVE20", 1500, 6586)
    assert [i.sku_id for i in q.items] == list("ABC")
    assert conn.execute("SELECT count(*) FROM quote_snapshots").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM quote_items").fetchone()[0] == 3
    assert remaining(conn) == 100
    result = checkout.confirm_order(conn, "s", q.quote_id, "k")
    order = result.order
    assert result.ok and order.sku_id is None and order.quantity == order.item_count == 3
    assert (order.subtotal_cents, order.discount_cents, order.final_price_cents) == (8086, 1500, 6586)
    assert [i.line_subtotal_cents for i in order.items] == [3499, 2588, 1999]
    assert conn.execute("SELECT count(*) FROM orders").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM order_items").fetchone()[0] == 3
    assert all(inventory(conn)[sku] == (4, 2) for sku in "ABC") and remaining(conn) == 99


@pytest.mark.parametrize("change,code", [
    ({"new_stock": 0}, "OUT_OF_STOCK"), ({"new_price_cents": 3088}, "PRICE_CHANGED"),
    ({}, "VERSION_CONFLICT"),
])
def test_second_item_drift(conn, change, code):
    q = checkout.create_bundle_quote_snapshot(conn, "s", KIT)
    changed = checkout.simulate_sku_drift(conn, "B", **change)
    before = inventory(conn)
    result = checkout.confirm_order(conn, "s", q.quote_id, "k")
    assert not result.ok and result.error_code == code and result.current_sku == changed
    assert result.drifted_sku_id == result.drifted_parent_asin == "B"
    assert [p.parent_asin for p in result.substitutes] == ["D"]
    assert inventory(conn) == before and remaining(conn) == 100
    assert conn.execute("SELECT status FROM quote_snapshots").fetchone()[0] == "DRIFTED"
    assert not conn.execute("SELECT 1 FROM orders").fetchone()


def test_last_coupon_race(conn, tmp_path):
    # Disjoint SKUs isolate coupon contention from optimistic version checks.
    with conn:
        conn.execute("UPDATE coupons SET remaining_uses=1 WHERE coupon_code='SAVE20'")
        for n in range(6):
            conn.execute("""INSERT INTO skus(sku_id,parent_asin,size,price_cents,stock)
                            SELECT sku_id || ?, parent_asin, ?, price_cents, stock
                            FROM skus WHERE sku_id IN ('A','B','C')""", (n, str(n)))
    quotes = [checkout.create_bundle_quote_snapshot(
        conn, str(n), [(f"{sku}{n}", 1) for sku in "ABC"]) for n in range(6)]
    results = race(tmp_path / "bundle.db", quotes)
    assert sum(r.ok for r in results) == 1 and remaining(conn) == 0
    assert sum(r.error_code == "COUPON_EXHAUSTED" for r in results) == 5
    after = inventory(conn)
    for q, result in zip(quotes, results):
        assert q.coupon_code == "SAVE20"
        for line in q.items:
            assert after[line.sku_id] == ((4, 2) if result.ok else (5, 1))
    assert conn.execute("SELECT count(*) FROM orders").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM order_items").fetchone()[0] == 3


def test_last_shared_unit_race(conn, tmp_path):
    with conn:
        conn.execute("UPDATE skus SET stock=1 WHERE sku_id='B'")
    quotes = [checkout.create_bundle_quote_snapshot(conn, str(n), KIT[n:n + 2]) for n in range(2)]
    first, second = race(tmp_path / "bundle.db", quotes)
    assert first.ok != second.ok
    loser = second if first.ok else first
    assert loser.error_code == "OUT_OF_STOCK" and loser.drifted_sku_id == "B"
    after = inventory(conn)
    assert after["B"] == (0, 2)
    assert after["C" if first.ok else "A"] == (5, 1)
    assert after["A" if first.ok else "C"] == (4, 2)
    assert conn.execute("SELECT count(*) FROM orders").fetchone()[0] == 1


def post_kit(client):
    response = client.post(BUNDLE, json={
        "session_id": "s", "items": [dict(sku_id=k, quantity=v) for k, v in KIT],
    })
    response.raise_for_status()
    return response.json()


def test_timeout_replay(conn, client):
    q = post_kit(client)["quote"]
    body = dict(session_id="s", quote_id=q["quote_id"], idempotency_key="k")
    timeout = client.post(CONFIRM, json=dict(body, simulate_timeout_after_commit=True))
    assert timeout.status_code == 504 and timeout.json()["idempotency_key"] == "k"
    original = conn.execute("SELECT order_id FROM orders").fetchone()[0]
    result = client.post(CONFIRM, json=body).json()
    assert result["ok"] and result["idempotent_replay"] and result["order"]["order_id"] == original
    assert [item["sku_id"] for item in result["order"]["items"]] == list("ABC")
    assert conn.execute("SELECT count(*) FROM orders").fetchone()[0] == 1
    assert all(inventory(conn)[sku] == (4, 2) for sku in "ABC") and remaining(conn) == 99


def test_bundle_boundaries(conn):
    make = checkout.create_bundle_quote_snapshot
    q = make(conn, "s", [("A", 2), ("A", 1)], auto_best_coupon=False)
    assert q.quantity == q.items[0].quantity == 3 and q.sku_id == "A"
    assert q.item_count == len(q.items) == 1 and q.coupon_code is None
    for items in ([], [("X", 1)], [("A", 0)], [("B", True)], [("B", 1.1)],
                  [("C", 4), ("C", 2)], [(str(i), 1) for i in range(9)]):
        with pytest.raises(ValueError):
            make(conn, "s", items)
    for code in ("SAVE20", "missing"):
        with pytest.raises(ValueError):
            make(conn, "s", KIT[:2], code)
    assert conn.execute("SELECT status FROM quote_snapshots").fetchone()[0] == "PENDING"
    expired = make(conn, "s", KIT, "SAVE10", ttl_seconds=-1)
    assert expired.discount_cents == 500
    assert checkout.confirm_order(conn, "s", q.quote_id, "k").error_code == "QUOTE_EXPIRED"
    assert checkout.confirm_order(conn, "x", expired.quote_id, "k").error_code == "QUOTE_NOT_FOUND"
    assert checkout.confirm_order(conn, "s", expired.quote_id, "k").error_code == "QUOTE_EXPIRED"
    for field in ("active", "remaining_uses"):
        with conn:
            conn.execute("UPDATE coupons SET active=1, remaining_uses=1 WHERE coupon_code='SAVE20'")
            conn.execute(f"UPDATE coupons SET {field}=0 WHERE coupon_code='SAVE20'")
        with pytest.raises(ValueError):
            make(conn, "s", KIT, "SAVE20")
        assert make(conn, "s", KIT).coupon_code == "SAVE10"


def test_refresh_and_offline_replacement(conn, client):
    assert client.get("/api/products/B?translate=false").is_success
    assert client.post(BUNDLE, json=dict(session_id="s", items=[
        dict(sku_id="A", quantity=True)])).status_code == 422
    card = post_kit(client)
    assert card["product"] is card["sku"] is None
    assert [i["product"]["title_zh"] for i in card["items"]] == ["徒步靴", "背包", "遮阳帽"]
    db.init_db(conn)
    assert client.get(SESSION).json()["pending_quote"] == card
    checkout.simulate_sku_drift(conn, "B", new_stock=0)
    failure = client.post(CONFIRM, json=dict(session_id="s", quote_id=card["quote"]["quote_id"],
                                             idempotency_key="one")).json()
    assert failure["substitutes"][0]["title_zh"] == "轻量背包"
    items = [dict(sku_id=sku, quantity=1) for sku in "ADC"]
    new = client.post(BUNDLE, json=dict(session_id="s", items=items)).json()
    assert client.post(CONFIRM, json=dict(session_id="s", quote_id=new["quote"]["quote_id"],
                                          idempotency_key="two")).json()["ok"]
    db.init_db(conn)
    state = client.get(SESSION).json()
    assert state["pending_quote"] is None
    order, = state["orders"]
    assert order["coupon_code"] == "SAVE10" and order["coupon_title"]
    assert order["item_count"] == 3 and order["sku_id"] is None
    assert [i["title_zh"] for i in order["items"]] == ["徒步靴", "遮阳帽", "轻量背包"]
    assert [i["size"] for i in order["items"]] == ["US 9", "均码", "均码"]


def test_migrate_legacy_and_confirm_header_only(conn):
    # Recreate the production M7A constraints in this isolated test database.
    conn.executescript("""
        DROP TABLE order_items;
        DROP TABLE quote_items;
        DROP TABLE orders;
        DROP TABLE quote_snapshots;
        CREATE TABLE quote_snapshots (
            quote_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
            sku_id TEXT NOT NULL REFERENCES skus(sku_id), quantity INTEGER NOT NULL,
            unit_price_cents INTEGER NOT NULL, sku_version INTEGER NOT NULL, coupon_code TEXT,
            discount_cents INTEGER NOT NULL, final_price_cents INTEGER NOT NULL,
            status TEXT NOT NULL, expires_at TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE, session_id TEXT NOT NULL,
            quote_id TEXT NOT NULL REFERENCES quote_snapshots(quote_id),
            sku_id TEXT NOT NULL REFERENCES skus(sku_id), quantity INTEGER NOT NULL,
            coupon_code TEXT, subtotal_cents INTEGER NOT NULL, discount_cents INTEGER NOT NULL,
            final_price_cents INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL
        );
        INSERT INTO quote_snapshots VALUES
            ('q','s','A',2,3499,1,NULL,0,6998,'CONFIRMED','2099-01-01','old'),
            ('p','s','B',1,2588,1,NULL,0,2588,'PENDING','2099-01-01','old');
        INSERT INTO orders VALUES ('o','k','s','q','A',2,NULL,6998,0,6998,'CONFIRMED','old');
    """)
    # Failure rebuilding the second header must leave the first header intact.
    conn.execute("CREATE TABLE orders_new(dummy)")
    with pytest.raises(sqlite3.OperationalError, match="already exists"):
        db.init_db(conn)
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert "item_count" not in {r[1] for r in conn.execute("PRAGMA table_info(quote_snapshots)")}
    assert conn.execute("SELECT count(*) FROM quote_snapshots").fetchone()[0] == 2
    conn.execute("DROP TABLE orders_new")
    db.init_db(conn)
    version = conn.execute("PRAGMA schema_version").fetchone()[0]
    db.init_db(conn)
    assert conn.execute("PRAGMA schema_version").fetchone()[0] == version
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()
    assert tuple(conn.execute("SELECT subtotal_cents,item_count FROM quote_snapshots "
                              "WHERE quote_id='q'").fetchone()) == (6998, 1)
    result = checkout.confirm_order(conn, "s", "q", "k")
    assert result.idempotent_replay and result.order.created_at == "old"
    assert result.order.items[0].unit_price_cents == 3499
    with pytest.raises(sqlite3.IntegrityError, match="idempotency_key"):
        with conn:
            conn.execute("""INSERT INTO orders SELECT 'duplicate',idempotency_key,session_id,
                         quote_id,sku_id,quantity,item_count,coupon_code,subtotal_cents,
                         discount_cents,final_price_cents,status,created_at FROM orders""")
    with conn:
        conn.execute("DELETE FROM quote_items WHERE quote_id='p'")
    assert checkout.confirm_order(conn, "s", "p", "new").order.items[0].sku_id == "B"
    q = checkout.create_bundle_quote_snapshot(conn, "s", KIT)
    assert checkout.confirm_order(conn, "s", q.quote_id, "bundle").order.item_count == 3


@pytest.mark.parametrize("failure", ["stock", "detail"])
def test_rollback_after_partial_writes(conn, failure):
    q = checkout.create_bundle_quote_snapshot(conn, "s", KIT)
    before = inventory(conn)
    if failure == "stock":
        conn.execute("""CREATE TEMP TRIGGER skip_stock BEFORE UPDATE ON skus
                        WHEN OLD.sku_id='B' BEGIN SELECT RAISE(IGNORE); END""")
        result = checkout.confirm_order(conn, "s", q.quote_id, "k")
        assert result.error_code == "VERSION_CONFLICT" and result.drifted_sku_id == "B"
    else:
        conn.execute("""CREATE TEMP TRIGGER fail_line BEFORE INSERT ON order_items
                        WHEN NEW.sku_id='B' BEGIN SELECT RAISE(ABORT,'line failed'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="line failed"):
            checkout.confirm_order(conn, "s", q.quote_id, "k")
        assert conn.execute("SELECT status FROM quote_snapshots").fetchone()[0] == "PENDING"
    assert not conn.in_transaction and inventory(conn) == before and remaining(conn) == 100
    assert not conn.execute("SELECT 1 FROM orders").fetchall()
    assert not conn.execute("SELECT 1 FROM order_items").fetchall()
