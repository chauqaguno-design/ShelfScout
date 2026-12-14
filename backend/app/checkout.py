"""Only explicit user confirmation may cross the SQLite order boundary."""

import re
import sqlite3
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from app.db import get_product, load_session, row_to_product
from app.schemas import (
    ConfirmOrderResult,
    CouponInfo,
    OrderRecord,
    ProductRecord,
    QuoteSnapshot,
    PreferenceLedger,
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


def _variants(product: ProductRecord, category_aware: bool):
    if not category_aware:
        return [("BLK-M", "Black", "M"), ("BLK-L", "Black", "L"), ("GRY-M", "Grey", "M")]
    # The Amazon department name is shared by shirts, bags and footwear.
    categories = [c for c in product.categories if c.lower() != "clothing, shoes & jewelry"]
    text = " ".join([*categories, product.title]).lower()
    if re.search(r"shoe|boot|sneaker|sandal|loafer|heel|slipper|footwear", text):
        return [("BLK-9", "黑色", "US 9"), ("BLK-10", "黑色", "US 10"), ("GRY-9", "灰色", "US 9")]
    if re.search(r"bag|backpack|\bhat|\bcap|beanie|belt|wallet|purse|watch|jewelry|sunglass|"
                 r"glove|scarf|luggage", text):
        return [("BLK-STD", "黑色", "均码"), ("GRY-STD", "灰色", "均码"), ("KHK-STD", "卡其", "均码")]
    return [("BLK-M", "黑色", "M"), ("BLK-L", "黑色", "L"), ("GRY-M", "灰色", "M")]


def ensure_skus_for_product(conn, parent_asin, *, category_aware: bool = False) -> list[SkuInfo]:
    query = "SELECT * FROM skus WHERE parent_asin=? ORDER BY rowid"
    rows = conn.execute(query, (parent_asin,)).fetchall()
    if not rows:
        product = get_product(conn, parent_asin)
        if not product:
            raise ValueError("Product not found")
        if product.price_usd is None:
            raise ValueError("该商品缺少有效价格，暂不支持报价下单")
        variants = _variants(product, category_aware)
        with conn:
            conn.executemany(
                """INSERT INTO skus(sku_id, parent_asin, color, size, price_cents, stock)
                   VALUES (?, ?, ?, ?, ?, 5) ON CONFLICT(sku_id) DO NOTHING""",
                [(f"{parent_asin}-{tag}", parent_asin, color, size, round(product.price_usd * 100))
                 for tag, color, size in variants],
            )
        rows = conn.execute(query, (parent_asin,)).fetchall()
    return [SkuInfo(**dict(r)) for r in rows]


def list_active_coupons(conn) -> list[CouponInfo]:
    rows = conn.execute("""SELECT * FROM coupons WHERE active=1 AND remaining_uses>=1
                           ORDER BY min_spend_cents, coupon_code""")
    return [CouponInfo(**dict(row)) for row in rows]


def summarize_shortlist(conn, products):
    prices = sorted((round(p.price_usd * 100) for p in products if p.price_usd is not None),
                    reverse=True)
    subtotal = sum(prices)
    coupons = sorted(list_active_coupons(conn), key=lambda c: -c.discount_cents)
    # Simulate separate orders without reserving or redeeming any coupon.
    savings = 0
    for price in prices:
        for coupon in coupons:
            if coupon.remaining_uses and price >= coupon.min_spend_cents:
                savings += min(price, coupon.discount_cents)
                coupon.remaining_uses -= 1
                break
    reference = next((c for c in coupons if c.coupon_code == "SAVE20"), None)
    return {
        "subtotal_cents": subtotal,
        "missing_price_count": len(products) - len(prices),
        "split_discount_cents": savings,
        "split_final_cents": subtotal - savings,
        "reference_threshold_cents": reference.min_spend_cents if reference else None,
        "reference_discount_cents": reference.discount_cents if reference else None,
        "gap_cents": max(0, reference.min_spend_cents - subtotal) if reference else None,
    }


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


def expire_pending_quotes(conn, session_id: str) -> int:
    return conn.execute(
        "UPDATE quote_snapshots SET status='EXPIRED' WHERE session_id=? AND status='PENDING'",
        (session_id,),
    ).rowcount


def _gender(product: ProductRecord) -> str | None:
    text = " ".join([product.title, *product.categories]).casefold()
    markers = set(re.findall(r"\b(women|men|boy|girl)s?\b", text))
    if "unisex" in text or len(markers) != 1:
        return None
    return markers.pop()


def _keywords(title):
    ignore = {"for", "the", "and", "with", "men", "women", "boy", "girl", "unisex",
              "black", "white", "grey", "blue", "new", "size", "pack"}
    return {word for w in re.findall("[a-z]{3,}", title.casefold())
            if (word := w.removesuffix("s")) not in ignore}


def find_substitutes(
    conn, parent_asin, max_price_usd: float | None, *, limit: int = 2,
    ledger: PreferenceLedger | None = None, goal=None, exclude_asins=(), usd_to_cny=7.25,
) -> list[ProductRecord]:
    source = get_product(conn, parent_asin)
    if not source or limit <= 0:
        return []
    ledger = ledger or PreferenceLedger()
    category = source.categories[-1] if source.categories else None
    gender, words = _gender(source), _keywords(source.title)
    excluded = {parent_asin, *exclude_asins}
    clauses, params = ["p.price_usd > 0"], []
    for clause, value in [
        ("json_extract(p.categories_json, '$[#-1]') = ? COLLATE NOCASE", category),
        ("p.price_usd <= ?", max_price_usd), ("p.price_usd <= ?", ledger.max_price_usd),
        ("p.price_usd >= ?", ledger.min_price_usd), ("p.average_rating >= ?", ledger.min_rating),
    ]:
        if value is not None:
            clauses.append(clause)
            params.append(value)
    if goal == "higher_rating":
        clauses.append("p.average_rating > ?")
        params.append(source.average_rating)
    elif goal == "lower_price":
        clauses.append("p.price_usd < ?")
        params.append(source.price_usd)
    rows = conn.execute(
        f"""SELECT p.*, t.title_zh, t.summary_zh FROM products p
            LEFT JOIN title_translations t USING(parent_asin) WHERE {' AND '.join(clauses)}""",
        params,
    )
    ranked = []
    for row in rows:
        if row["parent_asin"] in excluded:
            continue
        p = row_to_product(row, usd_to_cny)
        if gender and _gender(p) not in (None, gender):
            continue
        overlap = len(words & _keywords(p.title))
        if not category and not overlap:
            continue
        text = " ".join([p.title, p.store, *p.categories, *p.features, *p.description,
                         str(p.details), row["raw_text"]]).casefold()
        if any(term.strip().casefold() in text for term in ledger.excluded_terms if term.strip()):
            continue
        required = [ledger.category, *ledger.hard_constraints.values()]
        if any(t and t.strip().casefold() not in text for t in required):
            continue
        rating = p.average_rating or 0
        if goal == "higher_rating":
            rank = (-rating, -p.rating_number, -overlap, p.price_usd)
        else:
            rank = (-overlap, p.price_usd, -rating, -p.rating_number)
        ranked.append((rank, p.parent_asin, p))
    return [p for _, _, p in sorted(ranked)[:limit]]


def swap_candidates(conn, source, ledger, goal, exclude_asins, rate):
    products = find_substitutes(
        conn, source.parent_asin, None, ledger=ledger, limit=3, goal=goal,
        exclude_asins=exclude_asins, usd_to_cny=rate,
    )
    kept = ["同类目 · " + source.categories[-1] if source.categories else "标题核心词匹配"]
    if _gender(source):
        kept.append("排除相反人群")
    if ledger.excluded_terms:
        kept.append("避开 " + "、".join(ledger.excluded_terms))
    if ledger.max_price_usd is not None:
        kept.append(f"不超过 ${ledger.max_price_usd:g}")
    if ledger.min_price_usd is not None:
        kept.append(f"至少 ${ledger.min_price_usd:g}")
    if ledger.min_rating is not None:
        kept.append(f"评分 ≥ {ledger.min_rating:g}")
    kept.extend(ledger.hard_constraints.values())

    def delta(new, old):
        return round(new - old, 2) if new is not None and old is not None else None

    return [dict(**p.model_dump(), price_delta_usd=delta(p.price_usd, source.price_usd),
                 rating_delta=delta(p.average_rating, source.average_rating),
                 preserved_constraints=kept) for p in products]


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
        alternatives = find_substitutes(
            conn, sku.parent_asin, q.unit_price_cents / 100, ledger=load_session(conn, session_id)[0]
        )
        return ConfirmOrderResult(
            ok=False, error_code=drift, substitutes=alternatives, current_sku=sku
        )
    if simulate_timeout_after_commit:
        raise SimulatedPostCommitTimeout("Order committed before response timeout")
    return ConfirmOrderResult(ok=True, order=order)
