"""StorefrontBackend protocol and default LocalSQLiteStorefront adapter.

Decouples the Agent Harness and tool handlers from direct SQLite catalog/order
queries so future merchant adapters (e.g. Elasticsearch, Shopify, or ERP APIs)
can be swapped in without modifying the orchestration loop.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Protocol

from app import checkout, db
from app.fencing import CATALOG_FENCE
from app.retrieval import search_products as _search_products
from app.schemas import (
    BundleEstimate,
    BundleItem,
    CouponInfo,
    OrderRecord,
    ProductRecord,
    QuoteSnapshot,
    SearchFilters,
    SearchResponse,
    SkuInfo,
)

MAX_CART_LINES = 8
MAX_CART_QTY_PER_ITEM = 10


def _cents(amount: float) -> int:
    return int((Decimal(str(amount)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def _resolve_db_path(conn: sqlite3.Connection) -> Path | None:
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
        for row in rows:
            name = row[1] if len(row) > 1 else ""
            filepath = row[2] if len(row) > 2 else ""
            if name == "main" and filepath and filepath != ":memory:":
                return Path(filepath)
    except Exception:
        return None
    return None


class StorefrontBackend(Protocol):
    """Merchant-facing commerce contract consumed by the shopping agent."""

    locale: str

    def search_products(
        self,
        filters: SearchFilters,
        *,
        top_k: int = 10,
        rejected: list | None = None,
    ) -> SearchResponse: ...

    def get_product(self, parent_asin: str) -> ProductRecord | None: ...

    def list_skus_and_coupons(
        self, parent_asin: str
    ) -> tuple[list[SkuInfo], list[CouponInfo]]: ...

    def estimate_bundle(
        self,
        products: list[ProductRecord],
        *,
        budget: float | None = None,
        coupon_code: str | None = None,
    ) -> dict[str, Any]: ...

    def create_order_quote(
        self,
        session_id: str,
        *,
        user_id: str,
        sku_id: str,
        quantity: int,
        coupon_code: str | None = None,
    ) -> QuoteSnapshot: ...

    def list_user_orders(self, user_id: str, *, limit: int = 5) -> list[OrderRecord]: ...

    def get_cart(self, session_id: str, *, user_id: str) -> dict[str, Any]: ...

    def add_to_cart(
        self, session_id: str, parent_asin: str, *, quantity: int = 1, user_id: str
    ) -> dict[str, Any]: ...

    def remove_from_cart(
        self, session_id: str, parent_asin: str, *, user_id: str
    ) -> dict[str, Any]: ...


class LocalSQLiteStorefront:
    """Default SQLite + local BGE-M3 storefront adapter."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        usd_to_cny: float = 7.25,
        category_skus: bool = False,
        retriever=None,
        reranker=None,
        llm_reranker=None,
        locale: str | None = None,
    ) -> None:
        self.conn = conn
        self.usd_to_cny = usd_to_cny
        self.category_skus = category_skus
        self.retriever = retriever
        self.reranker = reranker
        self.llm_reranker = llm_reranker
        self.locale = locale or db.detect_catalog_locale(conn)
        self.db_path = _resolve_db_path(conn)

    @contextmanager
    def _read_conn(self, *, isolated: bool = False):
        """Open a lightweight read-only SQLite connection for concurrent read tools."""
        if isolated and self.db_path is not None:
            raw = sqlite3.connect(
                str(self.db_path),
                timeout=15.0,
                check_same_thread=False,
                factory=db._ShelfScoutConnection,
            )
            raw.row_factory = sqlite3.Row
            raw.execute("PRAGMA busy_timeout=5000;")
            raw.execute("PRAGMA query_only=ON;")
            with closing(raw) as c:
                yield c
        else:
            yield self.conn

    def search_products(
        self,
        filters: SearchFilters,
        *,
        top_k: int = 10,
        rejected: list | None = None,
        isolated: bool = False,
        search_fn=None,
        rerank_usage_out=None,
    ) -> SearchResponse:
        fn = search_fn or _search_products
        extra: dict[str, Any] = {}
        if self.llm_reranker is not None:
            extra["llm_reranker"] = self.llm_reranker
            if rerank_usage_out is not None:
                extra["rerank_usage_out"] = rerank_usage_out
        with self._read_conn(isolated=isolated) as conn:
            return fn(
                conn,
                filters,
                top_k=top_k,
                usd_to_cny=self.usd_to_cny,
                rejected=rejected,
                retriever=self.retriever,
                reranker=self.reranker,
                **extra,
            )

    def get_product(self, parent_asin: str, *, isolated: bool = False) -> ProductRecord | None:
        with self._read_conn(isolated=isolated) as conn:
            return db.get_product(conn, parent_asin, self.usd_to_cny)

    def list_skus_and_coupons(
        self, parent_asin: str, *, isolated: bool = False
    ) -> tuple[list[SkuInfo], list[CouponInfo]]:
        with self._read_conn(isolated=isolated) as conn:
            skus = checkout.ensure_skus_for_product(
                conn, parent_asin, category_aware=self.category_skus
            )
            coupons = checkout.list_active_coupons(conn)
            return skus, coupons

    def estimate_bundle(
        self,
        products: list[ProductRecord],
        *,
        budget: float | None = None,
        coupon_code: str | None = None,
    ) -> dict[str, Any]:
        items: list[BundleItem] = []
        missing: list[str] = []
        for p in products:
            price = p.catalog_price
            if price is None:
                missing.append(p.parent_asin)
            else:
                items.append(
                    BundleItem(
                        parent_asin=p.parent_asin,
                        title=p.title,
                        price_usd=price,
                        price_cents=_cents(price),
                    )
                )
        subtotal = sum(i.price_cents for i in items)
        coupons = checkout.list_active_coupons(self.conn)
        eligible = [c for c in coupons if c.min_spend_cents <= subtotal]
        if coupon_code is not None:
            best = next((c for c in eligible if c.coupon_code == coupon_code), None)
            if not best:
                return {"error": "优惠券不可用或未达到最低消费金额"}
        else:
            best = max(eligible, key=lambda c: c.discount_cents, default=None)
        discount = min(best.discount_cents, subtotal) if best else 0
        final = subtotal - discount
        higher = next(
            (c for c in coupons if c.min_spend_cents > subtotal and c.discount_cents > discount),
            None,
        )
        return BundleEstimate(
            items=items,
            missing_price_asins=missing,
            subtotal_cents=subtotal,
            best_coupon_code=best.coupon_code if best else None,
            discount_cents=discount,
            final_price_cents=final,
            budget_usd=budget,
            within_budget=final <= _cents(budget) if budget is not None else None,
            next_coupon_code=higher.coupon_code if higher else None,
            amount_to_next_coupon_cents=higher.min_spend_cents - subtotal if higher else None,
        ).model_dump()

    def create_order_quote(
        self,
        session_id: str,
        *,
        user_id: str,
        sku_id: str,
        quantity: int,
        coupon_code: str | None = None,
    ) -> QuoteSnapshot:
        return checkout.create_quote_snapshot(
            self.conn,
            session_id,
            sku_id=sku_id,
            quantity=quantity,
            coupon_code=coupon_code,
            user_id=user_id,
        )

    def list_user_orders(
        self, user_id: str, *, limit: int = 5, isolated: bool = False
    ) -> list[OrderRecord]:
        cap = max(1, min(int(limit), 20))
        with self._read_conn(isolated=isolated) as conn:
            rows = conn.execute(
                "SELECT * FROM orders WHERE user_id=? ORDER BY rowid DESC LIMIT ?",
                (user_id, cap),
            ).fetchall()
            return [checkout.order_from_row(conn, r) for r in rows]

    def _build_cart_payload(
        self, conn: sqlite3.Connection, asins: list[str], quantities: dict[str, int]
    ) -> dict[str, Any]:
        products: list[ProductRecord] = []
        items: list[dict[str, Any]] = []
        subtotal_cents = 0
        for asin in asins:
            p = db.get_product(conn, asin, self.usd_to_cny)
            if not p:
                continue
            products.append(p)
            qty = max(1, min(int(quantities.get(asin, 1)), MAX_CART_QTY_PER_ITEM))
            unit_cents = _cents(p.catalog_price) if p.catalog_price is not None else 0
            line_cents = unit_cents * qty
            subtotal_cents += line_cents
            title, _ = CATALOG_FENCE.sanitize_text(p.title, max_chars=100)
            items.append(
                {
                    "parent_asin": p.parent_asin,
                    "title": title,
                    "price_cny": p.price_cny,
                    "quantity": qty,
                    "line_subtotal_cents": line_cents,
                }
            )
        coupons = checkout.list_active_coupons(conn)
        eligible = [c for c in coupons if c.min_spend_cents <= subtotal_cents]
        best = max(eligible, key=lambda c: c.discount_cents, default=None)
        discount = min(best.discount_cents, subtotal_cents) if best else 0
        higher = next(
            (
                c
                for c in coupons
                if c.min_spend_cents > subtotal_cents and c.discount_cents > discount
            ),
            None,
        )
        return {
            "items": items,
            "item_count": sum(i["quantity"] for i in items),
            "line_count": len(items),
            "subtotal_cents": subtotal_cents,
            "best_coupon_code": best.coupon_code if best else None,
            "best_coupon_title": best.title if best else None,
            "discount_cents": discount,
            "final_price_cents": subtotal_cents - discount,
            "next_coupon_code": higher.coupon_code if higher else None,
            "amount_to_next_coupon_cents": (
                higher.min_spend_cents - subtotal_cents if higher else None
            ),
            "shortlist_asins": [p.parent_asin for p in products],
        }

    def get_cart(
        self, session_id: str, *, user_id: str, isolated: bool = False
    ) -> dict[str, Any]:
        with self._read_conn(isolated=isolated) as conn:
            stage = db.load_stage(conn, session_id, user_id=user_id)
            asins = list(stage.get("shortlist_asins") or [])
            quantities = dict(stage.get("cart_quantities") or {})
            return self._build_cart_payload(conn, asins, quantities)

    def add_to_cart(
        self, session_id: str, parent_asin: str, *, quantity: int = 1, user_id: str
    ) -> dict[str, Any]:
        if quantity < 1:
            raise ValueError("加购数量必须至少为 1")
        stage = db.load_stage(self.conn, session_id, user_id=user_id)
        asins = list(stage.get("shortlist_asins") or [])
        quantities = dict(stage.get("cart_quantities") or {})
        if parent_asin not in asins:
            if len(asins) >= MAX_CART_LINES:
                raise ValueError(f"选购清单已满（最多 {MAX_CART_LINES} 种商品）")
            asins.append(parent_asin)
            new_qty = min(quantity, MAX_CART_QTY_PER_ITEM)
        else:
            current_qty = int(quantities.get(parent_asin, 1))
            if current_qty >= MAX_CART_QTY_PER_ITEM:
                raise ValueError(f"单品数量已达上限（最多 {MAX_CART_QTY_PER_ITEM} 件）")
            new_qty = min(current_qty + quantity, MAX_CART_QTY_PER_ITEM)
        quantities[parent_asin] = new_qty
        stage["shortlist_asins"] = asins
        stage["cart_quantities"] = quantities
        with self.conn:
            db.save_stage(self.conn, session_id, stage, user_id=user_id)
        return self._build_cart_payload(self.conn, asins, quantities)

    def remove_from_cart(
        self, session_id: str, parent_asin: str, *, user_id: str
    ) -> dict[str, Any]:
        stage = db.load_stage(self.conn, session_id, user_id=user_id)
        asins = [a for a in (stage.get("shortlist_asins") or []) if a != parent_asin]
        quantities = dict(stage.get("cart_quantities") or {})
        quantities.pop(parent_asin, None)
        stage["shortlist_asins"] = asins
        stage["cart_quantities"] = quantities
        with self.conn:
            db.save_stage(self.conn, session_id, stage, user_id=user_id)
        return self._build_cart_payload(self.conn, asins, quantities)
