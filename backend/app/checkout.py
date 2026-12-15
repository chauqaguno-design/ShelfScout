"""Only explicit user confirmation may cross the SQLite order boundary."""

import re
import sqlite3
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from app.constraints import has_cjk, normalize, validate_candidate
from app.db import (
    DEFAULT_USER_ID, detect_catalog_locale, ensure_session, get_product, load_state,
    record_episode, row_to_product,
)
from app.preferences import active_preferences, filters_for, item_preferences
from app.schemas import (
    SearchFilters,
    ConfirmOrderResult,
    CouponInfo,
    OrderLineItem,
    OrderRecord,
    ProductRecord,
    QuoteLineItem,
    QuoteSnapshot,
    PreferenceLedger,
    SkuInfo,
)


class SimulatedPostCommitTimeout(RuntimeError):
    """The order is durable, but the caller did not receive its receipt."""


def seed_default_coupons(conn, *, locale: str | None = None):
    loc = locale or detect_catalog_locale(conn)
    if loc == "zh":
        rows = [
            ("WELCOME15", "满100减15", 10000, 1500),
            ("SAVE40", "满300减40", 30000, 4000),
            ("SAVE80", "满600减80", 60000, 8000),
        ]
    else:
        rows = [
            ("WELCOME5", "满15减3", 1500, 300),
            ("SAVE10", "满30减5", 3000, 500),
            ("SAVE20", "满80减15", 8000, 1500),
        ]
    with conn:
        conn.executemany(
            """INSERT INTO coupons(coupon_code, title, min_spend_cents, discount_cents)
               VALUES (?, ?, ?, ?) ON CONFLICT(coupon_code) DO NOTHING""",
            rows,
        )


def _variants(product: ProductRecord, category_aware: bool):
    if product.currency == "CNY":
        text = " ".join([*product.categories, product.title])
        if re.search(r"鞋|靴|拖鞋|凉鞋", text):
            return [("BLK-41", "黑色", "41码"), ("BLK-42", "黑色", "42码"), ("WHT-41", "白色", "41码")]
        if re.search(r"服饰|外套|卫衣|上衣|衬衫|裤|裙|T恤|羽绒|夹克|毛衣", text):
            return [("BLK-M", "黑色", "M码"), ("BLK-L", "黑色", "L码"), ("WHT-L", "白色", "L码")]
        if re.search(r"3C数码|电气与电子|小家电|大家电|耳机|键盘|鼠标|按摩仪|台灯|饮水机", text):
            return [("STD-01", "标准款", "官方标配"), ("PRO-01", "升级款", "高配版"), ("WHT-01", "白色", "官方标配")]
        if re.search(r"饮食|食品|饮料|冲饮|茶|咖啡|零食|麦片|保健", text):
            return [("BOX-1", "标准装", "1盒/袋装"), ("BOX-2", "囤货装", "2盒/袋装")]
        return [("STD-A", "经典款", "标准规格"), ("STD-B", "升级款", "标准规格")]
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
        price = product.catalog_price
        if price is None:
            raise ValueError("该商品缺少有效价格，暂不支持报价下单")
        variants = _variants(product, category_aware)
        with conn:
            conn.executemany(
                """INSERT INTO skus(sku_id, parent_asin, color, size, price_cents, stock)
                   VALUES (?, ?, ?, ?, ?, 5) ON CONFLICT(sku_id) DO NOTHING""",
                [(f"{parent_asin}-{tag}", parent_asin, color, size, round(price * 100))
                 for tag, color, size in variants],
            )
        rows = conn.execute(query, (parent_asin,)).fetchall()
    return [SkuInfo(**dict(r)) for r in rows]


def list_active_coupons(conn) -> list[CouponInfo]:
    rows = conn.execute("""SELECT * FROM coupons WHERE active=1 AND remaining_uses>=1
                           ORDER BY min_spend_cents, coupon_code""")
    return [CouponInfo(**dict(row)) for row in rows]


def _best_coupon(coupons, subtotal):
    return max((c for c in coupons if subtotal >= c.min_spend_cents),
               key=lambda c: c.discount_cents, default=None)


def summarize_shortlist(conn, products):
    prices = sorted((round(p.catalog_price * 100) for p in products if p.catalog_price is not None),
                    reverse=True)
    subtotal = sum(prices)
    coupons = list_active_coupons(conn)
    best = _best_coupon(coupons, subtotal)
    discount = min(subtotal, best.discount_cents) if best else 0
    higher = next((c for c in coupons if c.min_spend_cents > subtotal
                   and c.discount_cents > discount), None)
    coupons.sort(key=lambda c: -c.discount_cents)
    # Simulate separate orders without reserving or redeeming any coupon.
    savings = 0
    for price in prices:
        for coupon in coupons:
            if coupon.remaining_uses and price >= coupon.min_spend_cents:
                savings += min(price, coupon.discount_cents)
                coupon.remaining_uses -= 1
                break
    reference = next((c for c in coupons if c.coupon_code in ("SAVE20", "SAVE80")), coupons[0] if coupons else None)
    return {
        "subtotal_cents": subtotal,
        "missing_price_count": len(products) - len(prices),
        "split_discount_cents": savings,
        "split_final_cents": subtotal - savings,
        "reference_threshold_cents": reference.min_spend_cents if reference else None,
        "reference_discount_cents": reference.discount_cents if reference else None,
        "bundle_coupon_code": best.coupon_code if best else None,
        "bundle_coupon_title": best.title if best else None,
        "bundle_discount_cents": discount,
        "bundle_final_cents": subtotal - discount,
        "next_coupon_code": higher.coupon_code if higher else None,
        "next_coupon_title": higher.title if higher else None,
        "gap_cents": higher.min_spend_cents - subtotal if higher else 0,
    }


def _sku(conn, sku_id):
    row = conn.execute("SELECT * FROM skus WHERE sku_id=?", (sku_id,)).fetchone()
    if not row:
        raise ValueError("SKU not found")
    return SkuInfo(**dict(row))


def create_quote_snapshot(
    conn, session_id, sku_id, quantity=1, coupon_code=None, ttl_seconds=180,
    *, user_id: str = DEFAULT_USER_ID,
) -> QuoteSnapshot:
    # Legacy callers can have multiple independent single-SKU quotes pending.
    return _create_quote(conn, session_id, [(sku_id, quantity)], coupon_code,
                         auto_best_coupon=False, ttl_seconds=ttl_seconds, replace_pending=False,
                         user_id=user_id)


def create_bundle_quote_snapshot(
    conn, session_id, items: list[tuple[str, int]], coupon_code: str | None = None, *,
    auto_best_coupon: bool = True, ttl_seconds: int = 180, user_id: str = DEFAULT_USER_ID,
) -> QuoteSnapshot:
    return _create_quote(conn, session_id, items, coupon_code,
                         auto_best_coupon=auto_best_coupon, ttl_seconds=ttl_seconds,
                         replace_pending=True, user_id=user_id)


def _create_quote(conn, session_id, items, coupon_code, *, auto_best_coupon, ttl_seconds,
                  replace_pending, user_id: str = DEFAULT_USER_ID):
    quantities = {}
    for sku_id, qty in items:
        if not isinstance(sku_id, str) or not sku_id.strip():
            raise ValueError("Missing SKU")
        if type(qty) is not int or qty < 1:
            raise ValueError("Quantity must be a positive integer")
        quantities[sku_id] = quantities.get(sku_id, 0) + qty
    if not 1 <= len(quantities) <= 8:
        raise ValueError("Expected 1–8 distinct SKUs")

    with conn:
        ensure_session(conn, session_id, user_id=user_id)
        if replace_pending:
            expire_pending_quotes(conn, session_id, user_id=user_id)
        lines = []
        for sku_id, qty in sorted(quantities.items()):
            sku = _sku(conn, sku_id)
            if sku.stock < qty:
                raise ValueError(f"Insufficient stock: {sku_id}")
            lines.append(QuoteLineItem(
                sku_id=sku_id, parent_asin=sku.parent_asin, color=sku.color, size=sku.size,
                quantity=qty, unit_price_cents=sku.price_cents, sku_version=sku.version,
                line_subtotal_cents=sku.price_cents * qty,
            ))
        subtotal = sum(line.line_subtotal_cents for line in lines)
        coupon = None
        if coupon_code is not None:
            row = conn.execute("SELECT * FROM coupons WHERE coupon_code=?", (coupon_code,)).fetchone()
            if not row or row["active"] != 1:
                raise ValueError("Coupon not found or inactive")
            coupon = CouponInfo(**dict(row))
            if coupon.remaining_uses < 1:
                raise ValueError("Coupon exhausted")
            if subtotal < coupon.min_spend_cents:
                raise ValueError(f"Coupon requires minimum spend of {coupon.min_spend_cents} cents")
        elif auto_best_coupon:
            coupon = _best_coupon(list_active_coupons(conn), subtotal)
        discount = min(coupon.discount_cents, subtotal) if coupon else 0
        single = lines[0] if len(lines) == 1 else None
        quote = QuoteSnapshot(
            quote_id=uuid4().hex, session_id=session_id, quantity=sum(quantities.values()),
            sku_id=single.sku_id if single else None,
            unit_price_cents=single.unit_price_cents if single else None,
            sku_version=single.sku_version if single else None,
            item_count=len(lines), items=lines, subtotal_cents=subtotal,
            coupon_code=coupon.coupon_code if coupon else None,
            discount_cents=discount, final_price_cents=subtotal - discount, status="PENDING",
            expires_at=(datetime.now(UTC) + timedelta(seconds=ttl_seconds)).isoformat(),
        )
        conn.execute(
            """INSERT INTO quote_snapshots(quote_id, session_id, sku_id, quantity, unit_price_cents,
               sku_version, coupon_code, discount_cents, final_price_cents, status, expires_at,
               subtotal_cents, item_count, user_id)
               VALUES (:quote_id, :session_id, :sku_id, :quantity, :unit_price_cents, :sku_version,
                       :coupon_code, :discount_cents, :final_price_cents, :status, :expires_at,
                       :subtotal_cents, :item_count, :user_id)""",
            {**quote.model_dump(exclude={"items"}), "user_id": user_id},
        )
        conn.executemany(
            """INSERT INTO quote_items(quote_id,line_index,sku_id,quantity,unit_price_cents,sku_version)
               VALUES (?,?,?,?,?,?)""",
            [(quote.quote_id, i, line.sku_id, line.quantity, line.unit_price_cents, line.sku_version)
             for i, line in enumerate(lines)],
        )
    return quote


def quote_from_row(conn, row) -> QuoteSnapshot:
    rows = conn.execute(
        """SELECT i.*, s.parent_asin, s.color, s.size,
                  i.quantity * i.unit_price_cents AS line_subtotal_cents
           FROM quote_items i JOIN skus s USING(sku_id) WHERE quote_id=? ORDER BY i.sku_id""",
        (row["quote_id"],),
    )
    items = [QuoteLineItem(**dict(r)) for r in rows]
    if not items and row["sku_id"] and row["item_count"] == 1:
        sku = _sku(conn, row["sku_id"])
        items = [QuoteLineItem(**dict(row), parent_asin=sku.parent_asin, color=sku.color,
                               size=sku.size, line_subtotal_cents=row["quantity"] * row["unit_price_cents"])]
    quote = QuoteSnapshot(**dict(row), items=items)
    if (not items or len(items) != quote.item_count
            or sum(i.quantity for i in items) != quote.quantity
            or sum(i.line_subtotal_cents for i in items) != quote.subtotal_cents
            or quote.subtotal_cents - quote.discount_cents != quote.final_price_cents):
        raise ValueError("Inconsistent quote items")
    return quote


def order_from_row(conn, row) -> OrderRecord:
    rows = conn.execute(
        """SELECT i.*, s.parent_asin, s.color, s.size,
                  i.quantity * i.unit_price_cents AS line_subtotal_cents
           FROM order_items i JOIN skus s USING(sku_id) WHERE order_id=? ORDER BY i.line_index""",
        (row["order_id"],),
    )
    items = [OrderLineItem(**dict(r)) for r in rows]
    if not items and row["sku_id"] and row["item_count"] == 1:
        sku = _sku(conn, row["sku_id"])
        items = [OrderLineItem(**dict(row), parent_asin=sku.parent_asin, color=sku.color,
                               size=sku.size, unit_price_cents=row["subtotal_cents"] // row["quantity"],
                               line_subtotal_cents=row["subtotal_cents"])]
    return OrderRecord(**dict(row), items=items)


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


def expire_pending_quotes(conn, session_id: str, *, user_id: str = DEFAULT_USER_ID) -> int:
    return conn.execute(
        """UPDATE quote_snapshots SET status='EXPIRED'
           WHERE session_id=? AND user_id=? AND status='PENDING'""", (session_id, user_id),
    ).rowcount


def _gender(product: ProductRecord) -> str | None:
    text = " ".join([product.title, *product.categories]).casefold()
    markers = set(re.findall(r"\b(women|men|boy|girl)s?\b", text))
    if "unisex" in text or len(markers) != 1:
        return None
    return markers.pop()


def _keywords(title):
    if has_cjk(title):
        chunks = re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9]{2,}", title.casefold())
        # Extract 2-char shingles for Chinese keyword overlap without external deps
        grams = set()
        for ch in chunks:
            if has_cjk(ch):
                for i in range(len(ch) - 1):
                    grams.add(ch[i : i + 2])
            else:
                grams.add(ch)
        return grams
    ignore = {"for", "the", "and", "with", "men", "women", "boy", "girl", "unisex",
              "black", "white", "grey", "blue", "new", "size", "pack"}
    return {word for w in re.findall("[a-z]{3,}", title.casefold())
            if (word := w.removesuffix("s")) not in ignore}


def _broader_type(source, ledger):
    if not source.categories:
        return None
    leaf = normalize(source.categories[-1]).removesuffix("s")
    locked = [ledger.category, *ledger.hard_constraints.values()]
    if any(v and normalize(v).removesuffix("s") == leaf for v in locked):
        return None
    if ledger.category:
        return ledger.category
    parent = source.categories[-2] if len(source.categories) > 1 else ""
    if parent and normalize(parent) not in {"men", "women", "clothing", "shoes", "accessories",
                                           "clothing, shoes & jewelry", "sports & outdoors"}:
        return parent
    words = _keywords(source.title)
    return next((w for w in reversed(re.findall(r"[a-z]+", source.title.lower()))
                 if w.removesuffix("s") in words), None)


def find_substitutes(
    conn, parent_asin, max_price_usd: float | None, *, limit: int = 2,
    ledger: PreferenceLedger | None = None, goal=None, exclude_asins=(), usd_to_cny=7.25,
) -> list[ProductRecord]:
    source = get_product(conn, parent_asin)
    if not source or limit <= 0:
        return []
    is_cny = source.currency == "CNY"
    price_col = "p.price_cny" if is_cny else "p.price_usd"
    source_price = source.catalog_price
    ledger = item_preferences(ledger or PreferenceLedger(), SearchFilters(query=source.title))
    category = source.categories[-1] if source.categories else None
    gender, words = _gender(source), _keywords(source.title)
    excluded = {parent_asin, *exclude_asins}
    clauses, params = [f"{price_col} > 0"], []
    for clause, value in [
        (f"{price_col} <= ?", max_price_usd), (f"{price_col} <= ?", ledger.max_price_usd),
        (f"{price_col} >= ?", ledger.min_price_usd), ("p.average_rating >= ?", ledger.min_rating),
    ]:
        if value is not None:
            clauses.append(clause)
            params.append(value)
    if goal == "higher_rating":
        if source.average_rating is None:
            return []
        clauses.append("p.average_rating > ?")
        params.append(source.average_rating)
    elif goal == "lower_price":
        if source_price is None:
            return []
        clauses.append(f"{price_col} < ?")
        params.append(source_price)

    def ranked_matches(condition, *args, broader=None):
        rows = conn.execute(
            f"""SELECT p.*, t.title_zh, t.summary_zh FROM products p
                LEFT JOIN title_translations t USING(parent_asin)
            WHERE {' AND '.join(clauses)} AND {condition}""",
            [*params, *args],
        )
        ranked = []
        filters = filters_for(ledger)
        if broader and not filters.category:
            filters.category = broader
        for row in rows:
            if row["parent_asin"] in excluded:
                continue
            p = row_to_product(row, usd_to_cny)
            if gender and _gender(p) != gender:
                continue
            overlap = len(words & _keywords(p.title))
            if not category and not overlap:
                continue
            if validate_candidate(p, filters).status != "PASS":
                continue
            rating = p.average_rating or 0
            p_price = p.catalog_price or 0.0
            if goal == "higher_rating":
                rank = (-rating, -p.rating_number, -overlap, p_price)
            else:
                rank = (-overlap, p_price, -rating, -p.rating_number)
            ranked.append((rank, p.parent_asin, p))
        return [p for _, _, p in sorted(ranked)[:limit]]

    if not category:
        return ranked_matches("1")
    matches = ranked_matches("json_extract(p.categories_json, '$[#-1]') = ? COLLATE NOCASE",
                             category)
    if matches or not (broader := _broader_type(source, ledger)):
        return matches
    term = normalize(broader).removesuffix("s")
    return ranked_matches(
        "(instr(lower(p.title), ?) OR instr(lower(p.categories_json), ?))", term, term,
        broader=broader)


def swap_candidates(conn, source, ledger, goal, exclude_asins, rate):
    ledger = item_preferences(ledger, SearchFilters(query=source.title))
    products = find_substitutes(
        conn, source.parent_asin, None, ledger=ledger, limit=3, goal=goal,
        exclude_asins=exclude_asins, usd_to_cny=rate,
    )
    sym = "¥" if source.currency == "CNY" else "$"
    kept = ["同类目 · " + source.categories[-1] if source.categories else "标题核心词匹配"]
    if products and source.categories and (
        not products[0].categories or products[0].categories[-1].casefold() != source.categories[-1].casefold()
    ):
        kept = ["同大类 · " + _broader_type(source, ledger)]
    if _gender(source):
        kept.append("排除相反人群")
    if ledger.excluded_terms:
        kept.append("避开 " + "、".join(ledger.excluded_terms))
    if ledger.max_price_usd is not None:
        kept.append(f"不超过 {sym}{ledger.max_price_usd:g}")
    if ledger.min_price_usd is not None:
        kept.append(f"至少 {sym}{ledger.min_price_usd:g}")
    if ledger.min_rating is not None:
        kept.append(f"评分 ≥ {ledger.min_rating:g}")
    kept.extend(ledger.hard_constraints.values())

    def delta(new, old):
        return round(new - old, 2) if new is not None and old is not None else None

    return [dict(**p.model_dump(), price_delta_usd=delta(p.catalog_price, source.catalog_price),
                 rating_delta=delta(p.average_rating, source.average_rating),
                 preserved_constraints=kept) for p in products]


def _reject(code):
    return ConfirmOrderResult(ok=False, error_code=code)


def confirm_order(
    conn: sqlite3.Connection, session_id, quote_id, idempotency_key, *,
    cache=None, simulate_timeout_after_commit=False, user_id: str = DEFAULT_USER_ID,
) -> ConfirmOrderResult:
    """SQLite owns idempotency even if the optional session cache is unavailable."""
    if not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise ValueError("Missing idempotency_key")

    conn.execute("BEGIN IMMEDIATE")
    with conn:
        prior = conn.execute(
            "SELECT * FROM orders WHERE idempotency_key=?", (idempotency_key,)
        ).fetchone()
        if prior:
            if (prior["user_id"], prior["session_id"], prior["quote_id"]) != (user_id, session_id, quote_id):
                return _reject("IDEMPOTENCY_CONFLICT")
            return ConfirmOrderResult(
                ok=True, idempotent_replay=True, order=order_from_row(conn, prior)
            )
        row = conn.execute(
            "SELECT * FROM quote_snapshots WHERE quote_id=? AND session_id=? AND user_id=?",
            (quote_id, session_id, user_id),
        ).fetchone()
        if not row:
            return _reject("QUOTE_NOT_FOUND")
        status_sql = """UPDATE quote_snapshots SET status=?
                        WHERE quote_id=? AND session_id=? AND user_id=? AND status='PENDING'"""
        owner = (quote_id, session_id, user_id)
        if row["status"] == "EXPIRED":
            return _reject("QUOTE_EXPIRED")
        if row["status"] != "PENDING":
            return _reject("QUOTE_NOT_PENDING")
        expires = datetime.fromisoformat(row["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
        if datetime.now(UTC) >= expires:
            conn.execute(status_sql, ("EXPIRED", *owner))
            return _reject("QUOTE_EXPIRED")

        q = quote_from_row(conn, row)
        drift = None
        for line in q.items:
            sku = _sku(conn, line.sku_id)
            if sku.stock < line.quantity:
                drift = "OUT_OF_STOCK"
            elif sku.price_cents != line.unit_price_cents:
                drift = "PRICE_CHANGED"
            elif sku.version != line.sku_version:
                drift = "VERSION_CONFLICT"
            if drift:
                break

        if not drift:
            for line in q.items:
                updated = conn.execute(
                    """UPDATE skus SET stock=stock-?, version=version+1, updated_at=CURRENT_TIMESTAMP
                       WHERE sku_id=? AND stock>=? AND version=? AND price_cents=?""",
                    (line.quantity, line.sku_id, line.quantity, line.sku_version,
                     line.unit_price_cents),
                )
                if updated.rowcount != 1:
                    conn.rollback()
                    sku = _sku(conn, line.sku_id)
                    drift = "VERSION_CONFLICT"
                    break
        if drift:
            conn.execute(status_sql, ("DRIFTED", *owner))
        else:
            if q.coupon_code is not None:
                redeemed = conn.execute(
                    """UPDATE coupons SET remaining_uses=remaining_uses-1
                       WHERE coupon_code=? AND active=1 AND remaining_uses>=1""", (q.coupon_code,),
                )
                if redeemed.rowcount != 1:
                    conn.rollback()
                    return _reject("COUPON_EXHAUSTED")
            if conn.execute(status_sql, ("CONFIRMED", *owner)).rowcount != 1:
                conn.rollback()
                return _reject("QUOTE_NOT_PENDING")
            order_id = uuid4().hex
            row = conn.execute(
                """INSERT INTO orders(order_id, idempotency_key, user_id, session_id, quote_id, sku_id,
                   quantity, coupon_code, subtotal_cents, discount_cents, final_price_cents, item_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *""",
                (order_id, idempotency_key, user_id, session_id, quote_id, q.sku_id, q.quantity,
                 q.coupon_code, q.subtotal_cents, q.discount_cents, q.final_price_cents, q.item_count),
            ).fetchone()
            inserted = conn.executemany(
                """INSERT INTO order_items(order_id,line_index,sku_id,quantity,unit_price_cents)
                   VALUES (?,?,?,?,?)""",
                [(order_id, i, item.sku_id, item.quantity, item.unit_price_cents)
                 for i, item in enumerate(q.items)],
            )
            if inserted.rowcount != q.item_count:
                raise sqlite3.IntegrityError("Incomplete order items")
            for item in q.items:
                record_episode(conn, session_id, "order_confirmed", item.parent_asin,
                               price=item.unit_price_cents / 100, user_id=user_id)
            order = order_from_row(conn, row)

    # Release the write lock before catalog search or simulated response loss.
    if drift:
        alternatives = find_substitutes(
            conn, sku.parent_asin, line.unit_price_cents / 100,
            ledger=active_preferences(conn, load_state(conn, session_id, user_id=user_id), user_id=user_id),
            exclude_asins=[item.parent_asin for item in q.items],
        )
        return ConfirmOrderResult(
            ok=False, error_code=drift, substitutes=alternatives, current_sku=sku,
            drifted_sku_id=sku.sku_id, drifted_parent_asin=sku.parent_asin,
        )
    if simulate_timeout_after_commit:
        raise SimulatedPostCommitTimeout("Order committed before response timeout")
    return ConfirmOrderResult(ok=True, order=order)
