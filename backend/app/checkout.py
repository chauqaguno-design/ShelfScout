"""Only explicit user confirmation may cross the SQLite order boundary."""

import re
import sqlite3
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from app.db import get_product, row_to_product
from app.retrieval import search_products
from app.schemas import (
    ConfirmOrderResult,
    CouponInfo,
    OrderRecord,
    ProductRecord,
    QuoteSnapshot,
    SearchFilters,
    SkuInfo,
)


class SimulatedPostCommitTimeout(RuntimeError):
    """The order is durable, but the caller did not receive its receipt."""


def seed_default_coupons(conn):
    with conn:
        conn.executemany(
            """INSERT INTO coupons(coupon_code, title, min_spend_cents, discount_cents)
               VALUES (?, ?, ?, ?) ON CONFLICT(coupon_code) DO NOTHING""",
            [("WELCOME5", "满15减3", 1500, 300), ("SAVE10", "满30减5", 3000, 500),
             ("SAVE20", "满80减15", 8000, 1500)],
        )


def ensure_skus_for_product(conn, parent_asin) -> list[SkuInfo]:
    row = conn.execute(
        "SELECT price_usd FROM products WHERE parent_asin=?", (parent_asin,)
    ).fetchone()
    if not row:
        raise ValueError("Product not found")
    if row[0] is None:
        raise ValueError("该商品缺少有效价格，暂不支持报价下单")
    query = "SELECT * FROM skus WHERE parent_asin=? ORDER BY rowid"
    rows = conn.execute(query, (parent_asin,)).fetchall()
    if not rows:
        variants = [("BLK-M", "Black", "M"), ("BLK-L", "Black", "L"), ("GRY-M", "Grey", "M")]
        with conn:
            conn.executemany(
                """INSERT INTO skus(sku_id, parent_asin, color, size, price_cents, stock)
                   VALUES (?, ?, ?, ?, ?, 5) ON CONFLICT(sku_id) DO NOTHING""",
                [(f"{parent_asin}-{tag}", parent_asin, color, size, round(row[0] * 100))
                 for tag, color, size in variants],
            )
        rows = conn.execute(query, (parent_asin,)).fetchall()
    return [SkuInfo(**dict(r)) for r in rows]


def list_active_coupons(conn) -> list[CouponInfo]:
    rows = conn.execute("""SELECT * FROM coupons WHERE active=1 AND remaining_uses>=1
                           ORDER BY min_spend_cents, coupon_code""")
    return [CouponInfo(**dict(row)) for row in rows]


def _sku(conn, sku_id):
    row = conn.execute("SELECT * FROM skus WHERE sku_id=?", (sku_id,)).fetchone()
    if not row:
        raise ValueError("SKU not found")
    return SkuInfo(**dict(row))


def create_quote_snapshot(
    conn, session_id, sku_id, quantity=1, coupon_code=None, ttl_seconds=180
) -> QuoteSnapshot:
    if type(quantity) is not int or quantity < 1:
        raise ValueError("Quantity must be a positive integer")
    sku = _sku(conn, sku_id)
    if sku.stock < quantity:
        raise ValueError("Insufficient stock")
    subtotal = sku.price_cents * quantity
    discount = 0
    if coupon_code is not None:
        coupon = conn.execute("SELECT * FROM coupons WHERE coupon_code=?", (coupon_code,)).fetchone()
        if not coupon or coupon["active"] != 1:
            raise ValueError("Coupon not found or inactive")
        if coupon["remaining_uses"] < 1:
            raise ValueError("Coupon exhausted")
        if subtotal < coupon["min_spend_cents"]:
            raise ValueError(f"Coupon requires minimum spend of {coupon['min_spend_cents']} cents")
        discount = min(coupon["discount_cents"], subtotal)
    quote = QuoteSnapshot(
        quote_id=uuid4().hex, session_id=session_id, sku_id=sku_id, quantity=quantity,
        unit_price_cents=sku.price_cents, sku_version=sku.version, coupon_code=coupon_code,
        discount_cents=discount, final_price_cents=subtotal - discount, status="PENDING",
        expires_at=(datetime.now(UTC) + timedelta(seconds=ttl_seconds)).isoformat(),
    )
    with conn:
        conn.execute(
            """INSERT INTO quote_snapshots(quote_id, session_id, sku_id, quantity, unit_price_cents,
               sku_version, coupon_code, discount_cents, final_price_cents, status, expires_at)
               VALUES (:quote_id, :session_id, :sku_id, :quantity, :unit_price_cents, :sku_version,
                       :coupon_code, :discount_cents, :final_price_cents, :status, :expires_at)""",
            quote.model_dump(),
        )
    return quote


def simulate_sku_drift(
    conn, sku_id, *, new_stock: int | None = None, new_price_cents: int | None = None
) -> SkuInfo:
    for value in (new_stock, new_price_cents):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("Expected non-negative integers")
    with conn:
        conn.execute(
            """UPDATE skus SET stock=coalesce(?, stock), price_cents=coalesce(?, price_cents),
               version=version+1, updated_at=CURRENT_TIMESTAMP WHERE sku_id=?""",
            (new_stock, new_price_cents, sku_id),
        )
        return _sku(conn, sku_id)


def find_substitutes(
    conn, parent_asin, max_price_usd: float | None, *, limit: int = 2
) -> list[ProductRecord]:
    source = get_product(conn, parent_asin)
    if not source or limit <= 0:
        return []
    category = source.categories[-1] if source.categories else ""
    words = [
        w
        for w in re.findall(r"[a-z0-9]{3,}", source.title.casefold())
        if w not in {"for", "the", "and", "with", "men", "women", "mens", "womens", "black", "white"}
    ][:8]
    query = " ".join([category, *words]).strip()
    if query:
        resp = search_products(
            conn,
            SearchFilters(query=query, max_price_usd=max_price_usd, min_price_usd=0.01),
            top_k=limit + 5,
        )
        matches = [item.product for item in resp.items if item.product.parent_asin != parent_asin]
        if matches:
            return matches[:limit]
    clauses, params = [], [parent_asin, max_price_usd, max_price_usd]
    if category:
        clauses.append("json_extract(categories_json, '$[#-1]')=?")
        params.append(category)
    for word in words:
        clauses.append("lower(title) LIKE ?")
        params.append(f"%{word}%")
    match_sql = f"AND ({' OR '.join(clauses)})" if clauses else ""
    rows = conn.execute(
        f"""SELECT * FROM products
            WHERE parent_asin<>? AND price_usd IS NOT NULL AND (? IS NULL OR price_usd<=?) {match_sql}
            ORDER BY abs(price_usd - coalesce(?, price_usd)), parent_asin LIMIT ?""",
        (*params, max_price_usd, limit),
    )
    return [row_to_product(row) for row in rows]


def _reject(code):
    return ConfirmOrderResult(ok=False, error_code=code)


def confirm_order(
    conn: sqlite3.Connection, session_id, quote_id, idempotency_key, *,
    cache=None, simulate_timeout_after_commit=False,
) -> ConfirmOrderResult:
    """SQLite owns idempotency even if the optional session cache is unavailable."""
    if not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise ValueError("Missing idempotency_key")

    def replay():
        row = conn.execute(
            "SELECT * FROM orders WHERE idempotency_key=?", (idempotency_key,)
        ).fetchone()
        if row:
            if (row["session_id"], row["quote_id"]) != (session_id, quote_id):
                return _reject("IDEMPOTENCY_CONFLICT")
            return ConfirmOrderResult(
                ok=True, idempotent_replay=True, order=OrderRecord(**dict(row))
            )

    if prior := replay():
        return prior
    conn.execute("BEGIN IMMEDIATE")
    with conn:
        if prior := replay():
            return prior
        row = conn.execute(
            "SELECT * FROM quote_snapshots WHERE quote_id=? AND session_id=?", (quote_id, session_id)
        ).fetchone()
        if not row:
            return _reject("QUOTE_NOT_FOUND")
        q = QuoteSnapshot(**dict(row))
        status_sql = "UPDATE quote_snapshots SET status=? WHERE quote_id=?"
        if q.status == "EXPIRED":
            return _reject("QUOTE_EXPIRED")
        if q.status != "PENDING":
            return _reject("QUOTE_NOT_PENDING")
        expires = datetime.fromisoformat(q.expires_at)
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
        if datetime.now(UTC) >= expires:
            conn.execute(status_sql, ("EXPIRED", quote_id))
            return _reject("QUOTE_EXPIRED")

        sku = _sku(conn, q.sku_id)
        drift = None
        if sku.stock < q.quantity:
            drift = "OUT_OF_STOCK"
        elif sku.price_cents != q.unit_price_cents:
            drift = "PRICE_CHANGED"
        elif sku.version != q.sku_version:
            drift = "VERSION_CONFLICT"
        if not drift:
            updated = conn.execute(
                """UPDATE skus SET stock=stock-?, version=version+1, updated_at=CURRENT_TIMESTAMP
                   WHERE sku_id=? AND stock>=? AND version=? AND price_cents=?""",
                (q.quantity, q.sku_id, q.quantity, q.sku_version, q.unit_price_cents),
            )
            if updated.rowcount != 1:
                drift = "VERSION_CONFLICT"
        if drift:
            conn.execute(status_sql, ("DRIFTED", quote_id))
        else:
            if q.coupon_code is not None:
                redeemed = conn.execute(
                    """UPDATE coupons SET remaining_uses=remaining_uses-1
                       WHERE coupon_code=? AND active=1 AND remaining_uses>=1""", (q.coupon_code,),
                )
                if redeemed.rowcount != 1:
                    conn.rollback()
                    return _reject("COUPON_EXHAUSTED")
            conn.execute(status_sql, ("CONFIRMED", quote_id))
            row = conn.execute(
                """INSERT INTO orders(order_id, idempotency_key, session_id, quote_id, sku_id,
                   quantity, coupon_code, subtotal_cents, discount_cents, final_price_cents)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *""",
                (uuid4().hex, idempotency_key, session_id, quote_id, q.sku_id, q.quantity,
                 q.coupon_code, q.subtotal_cents, q.discount_cents, q.final_price_cents),
            ).fetchone()
            order = OrderRecord(**dict(row))

    # Release the write lock before catalog search or simulated response loss.
    if drift:
        alternatives = find_substitutes(conn, sku.parent_asin, q.unit_price_cents / 100)
        return ConfirmOrderResult(
            ok=False, error_code=drift, substitutes=alternatives, current_sku=sku
        )
    if simulate_timeout_after_commit:
        raise SimulatedPostCommitTimeout("Order committed before response timeout")
    return ConfirmOrderResult(ok=True, order=order)
