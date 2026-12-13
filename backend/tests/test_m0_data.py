import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest
from app.cache import InMemoryCache, build_cache
from app.db import connect_db, get_catalog_coverage, get_product, import_catalog_jsonl, init_db


@pytest.fixture
def db(tmp_path):
    with closing(connect_db(tmp_path / "test.db")) as conn:
        yield conn


def test_connection(db):
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert db.execute("PRAGMA busy_timeout").fetchone()[0] >= 5000


def test_catalog(db, tmp_path):
    rows = [
        {"parent_asin": "A", "title": "Boots", "price": "$1,200.50", "store": "Acme",
         "average_rating": "4.6", "rating_number": "17", "categories": ["Shoes"],
         "features": ["Waterproof"], "description": ["Hiking"], "details": {"Color": "Red"}},
        {"parent_asin": "B", "title": "Hat", "price": "N/A"},
        {"parent_asin": "C", "title": "Belt", "price": 10},
        {"parent_asin": "D", "title": "Bag", "price": 25},
    ]
    path = tmp_path / "catalog.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert import_catalog_jsonl(db, path) == 4
    for table in ("products", "products_fts"):
        assert {r[0] for r in db.execute(f"SELECT parent_asin FROM {table}")} == set("ABCD")
    match = "SELECT parent_asin FROM products_fts WHERE products_fts MATCH 'waterproof AND red'"
    assert [r[0] for r in db.execute(match)] == ["A"]
    product = get_product(db, "A", usd_to_cny=7)
    assert (product.price_usd, product.price_cny) == (1200.5, 8403.5)
    assert (product.average_rating, product.rating_number) == (4.6, 17)
    for key in ("categories", "features", "description", "details", "store"):
        assert getattr(product, key) == rows[0][key]
    assert get_product(db, "B").price_usd is None
    assert get_catalog_coverage(db).model_dump() == {
        "total_products": 4, "with_price": 3, "with_rating": 1, "with_store": 1,
        "with_features": 1, "with_description": 1, "with_details": 1,
        "price_min_usd": 10, "price_median_usd": 25, "price_max_usd": 1200.5,
    }


def test_checkout_constraints(db):
    init_db(db)
    db.execute("INSERT INTO products(parent_asin, title) VALUES ('A', 'Boots')")
    db.execute("INSERT INTO skus(sku_id, parent_asin, price_cents, stock) VALUES ('s','A',500,0)")
    with pytest.raises(sqlite3.IntegrityError, match="CHECK.*stock"):
        db.execute("UPDATE skus SET stock = -1 WHERE sku_id = 's'")
    db.execute("""INSERT INTO quote_snapshots(quote_id, session_id, sku_id, quantity,
        unit_price_cents, sku_version, final_price_cents, expires_at)
        VALUES ('q','u','s',1,500,1,500,'2030-01-01')""")
    order = """INSERT INTO orders(order_id, idempotency_key, session_id, quote_id, sku_id,
        quantity, subtotal_cents, discount_cents, final_price_cents)
        VALUES (?, 'same-key','u','q','s',1,500,0,500)"""
    db.execute(order, ("o1",))
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE.*orders.idempotency_key"):
        db.execute(order, ("o2",))


def test_cache(monkeypatch):
    cache = build_cache("")
    assert isinstance(cache, InMemoryCache)
    now = 100
    monkeypatch.setattr("app.cache.time.monotonic", lambda: now)
    cache.set("k", "old", 2)
    assert not cache.set_nx("k", "new", 2)
    assert cache.get("k") == "old"
    now += 2
    assert cache.get("k") is None
    assert cache.set_nx("k", "new", 2)
    cache.delete("k")
    assert cache.get("k") is None


def test_set_nx_single_winner():
    cache, start = InMemoryCache(), Barrier(8)

    def claim(i):
        start.wait(timeout=5)
        return cache.set_nx("key", str(i), 60)

    with ThreadPoolExecutor(max_workers=8) as pool:
        wins = list(pool.map(claim, range(8)))
    assert sum(wins) == 1 and cache.get("key") == str(wins.index(True))


def test_stratified_split(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts.run_baseline import stratified_split

    counts = Counter(buying=80, browsing=80, intent_override=30, boundary=10)
    rows = [{"sample_id": str(i), "scenario_type": s} for i, s in enumerate(counts.elements())]
    splits = stratified_split(rows)
    assert splits == stratified_split(rows, seed=42)
    for name, share in (("dev", 4), ("holdout", 1)):
        actual = Counter(row["scenario_type"] for row in splits[name])
        assert actual == {s: n * share // 5 for s, n in counts.items()}
    assert len({row["sample_id"] for row in splits["dev"] + splits["holdout"]}) == 200
