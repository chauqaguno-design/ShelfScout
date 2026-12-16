"""ShelfScout HTTP API and shopping turn event stream."""

import asyncio
import json
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Callable, Literal
from weakref import WeakValueDictionary

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent import ShoppingLeadAgent
from app.dense import DenseCatalogIndex, OnnxCrossEncoder, build_embedder
from app.cache import CacheStore, InMemoryCache, RedisCache, build_cache, invalidate_sessions
from app.checkout import (
    SimulatedPostCommitTimeout, confirm_order, ensure_skus_for_product, list_active_coupons,
    expire_pending_quotes, seed_default_coupons, simulate_sku_drift, summarize_shortlist,
    create_bundle_quote_snapshot, order_from_row, quote_from_row, swap_candidates,
)
from app.config import settings
from app import db, memory
from app.db import connect_db, detect_catalog_locale, get_product, init_db, load_state
from app.preferences import active_preferences, mark_cleared
from app.llm import DeepSeekClient
from app.schemas import MemoryCategory, ProductRecord, QuoteSnapshot, SkuInfo
from app.storefront import LocalSQLiteStorefront
from app.translate import ensure_titles_zh


def _request_user_id(x_user_id: str | None = Header(None, alias="X-User-Id")) -> str:
    try:
        return db.normalize_user_id(x_user_id)
    except ValueError as exc:
        raise HTTPException(400, "非法的 X-User-Id 请求头") from exc


UserId = Annotated[str, Depends(_request_user_id)]


class ChatStreamRequest(BaseModel):
    session_id: str
    message: str


class MemoryUpsertRequest(BaseModel):
    value: str
    source: str = "manual"
    category: MemoryCategory | None = None
    exclude_terms: list[str] | None = None


class PreferencePatchRequest(BaseModel):
    remove_excluded: str | None = None
    remove_hard_key: str | None = None
    remove_soft: str | None = None
    clear_max_price: bool = False
    clear_min_price: bool = False
    clear_min_rating: bool = False
    clear_category: bool = False


class ShortlistRequest(BaseModel):
    asins: list[str] = Field(max_length=8)


class SwapRequest(BaseModel):
    parent_asin: str
    goal: Literal["higher_rating", "lower_price"]
    exclude_asins: list[str] = Field(default_factory=list)


class Replacement(SwapRequest):
    replacement_asin: str


class StagePatch(BaseModel):
    active_tab: Literal["results", "compare", "shortlist"]
    replace: Replacement | None = None


class BundleLineRequest(BaseModel):
    sku_id: str
    quantity: int = Field(strict=True, gt=0)


class BundleQuoteRequest(BaseModel):
    session_id: str
    items: list[BundleLineRequest] = Field(min_length=1)
    coupon_code: str | None = None
    auto_best_coupon: bool = True


class CheckoutConfirmRequest(BaseModel):
    session_id: str
    quote_id: str
    idempotency_key: str
    simulate_timeout_after_commit: bool = False


class DriftDrillRequest(BaseModel):
    sku_id: str
    mode: Literal["stockout", "price_up", "version_bump", "restock"]
    price_delta_cents: int = 500


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _get_sku(conn, sku_id: str) -> SkuInfo | None:
    row = conn.execute("SELECT * FROM skus WHERE sku_id=?", (sku_id,)).fetchone()
    return SkuInfo(**dict(row)) if row else None


def _coupon_title(conn, code):
    if code:
        row = conn.execute("SELECT title FROM coupons WHERE coupon_code=?", (code,)).fetchone()
        return row[0] if row else None


def _enrich_quote(conn, quote: QuoteSnapshot, usd_to_cny: float) -> dict[str, Any]:
    items = [
        {**line.model_dump(), "sku": _get_sku(conn, line.sku_id),
         "product": get_product(conn, line.parent_asin, usd_to_cny)}
        for line in quote.items
    ]
    single = items[0] if len(items) == 1 else {}
    return {
        "quote": quote.model_dump(), "sku": single.get("sku"), "product": single.get("product"),
        "items": items, "coupon_title": _coupon_title(conn, quote.coupon_code),
    }


def _enrich_order(conn, row):
    order = order_from_row(conn, row).model_dump()
    order["coupon_title"] = _coupon_title(conn, order["coupon_code"])
    for item in order["items"]:
        titles = conn.execute(
            """SELECT title, title_zh FROM products LEFT JOIN title_translations USING(parent_asin)
               WHERE parent_asin=?""", (item["parent_asin"],),
        ).fetchone()
        item.update(dict(titles))
    return order


def _products(conn, ids, rate):
    return [p for asin in ids if (p := get_product(conn, asin, rate))]


def _stage_view(conn, stage, rate):
    shortlist = _products(conn, stage["shortlist_asins"], rate)
    report = stage["compare_report"]
    if report:
        for item in report["items"]:
            product = get_product(conn, item["parent_asin"], rate)
            if product and product.title_zh:
                item["title"] = product.title_zh
    return {
        "products": _products(conn, stage["product_asins"], rate),
        "compare_report": report, "bundle_estimate": stage["bundle_estimate"],
        "shortlist": shortlist, "shortlist_summary": summarize_shortlist(conn, shortlist),
        "active_tab": stage["active_tab"],
    }


def _save_turn_stage(conn, result, *, user_id: str = db.DEFAULT_USER_ID):
    stage = db.load_stage(conn, result.session_id, user_id=user_id)
    if result.products:
        stage["product_asins"] = [p.parent_asin for p in result.products]
        stage["active_tab"] = "results"
    if result.compare_report:
        stage["compare_report"] = result.compare_report.model_dump()
        stage["active_tab"] = "compare"
    if bundle := result.bundle_estimate:
        stage["bundle_estimate"] = bundle.model_dump()
        ids = [i.parent_asin for i in bundle.items] + bundle.missing_price_asins
        stage["shortlist_asins"] = list(dict.fromkeys(stage["shortlist_asins"] + ids))[:8]
    if result.pending_quote or result.bundle_estimate or result.cart_updated:
        stage["active_tab"] = "shortlist"
    with conn:
        db.save_stage(conn, result.session_id, stage, user_id=user_id)


def create_app(
    *,
    db_path: Path | None = None,
    llm_factory: Callable[[], Any] | None = None,
    translator_factory: Callable[[], Any] | None = None,
    cache: CacheStore | None = None,
    usd_to_cny: float | None = None,
    category_skus: bool = False,
    retriever=None,
    reranker=None,
    enable_llm_rerank: bool | None = None,
) -> FastAPI:
    path = (db_path or settings.database_path).resolve()
    rate = settings.usd_to_cny_rate if usd_to_cny is None else usd_to_cny
    shared_llm = DeepSeekClient() if llm_factory is None else None
    make_llm = llm_factory or (lambda: shared_llm)
    active_translator = translator_factory
    if active_translator is None and llm_factory is None and settings.deepseek_api_key.strip():
        active_translator = lambda: shared_llm  # noqa: E731
    with closing(connect_db(path)) as conn:
        init_db(conn)
        locale = detect_catalog_locale(conn)
        seed_default_coupons(conn, locale=locale)
        if retriever is None and settings.enable_dense_retrieval:
            embedder = build_embedder(settings.embedding_model_dir, locale=locale)
            retriever = DenseCatalogIndex(settings.dense_index_dir, embedder).load(conn)
        if reranker is None and settings.enable_reranker:
            reranker = OnnxCrossEncoder(settings.reranker_model_dir)
    currency = "CNY" if locale == "zh" else "USD"
    active_llm_rerank = (
        (settings.enable_llm_rerank and locale == "zh" and llm_factory is None)
        if enable_llm_rerank is None
        else (enable_llm_rerank and locale == "zh")
    )
    embed_name = (
        retriever.embedder.metadata().get("model_name")
        if retriever and getattr(retriever, "degraded_reason", "x") is None and hasattr(retriever, "embedder")
        else None
    )
    if cache is None:
        try:
            cache = build_cache(settings.redis_url)
        except Exception:
            cache = InMemoryCache()
    cache_backend = "redis" if isinstance(cache, RedisCache) else "memory"

    api = FastAPI(title="ShelfScout", dependencies=[Depends(_request_user_id)])
    api.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173", "http://127.0.0.1:5173",
            "http://localhost:4173", "http://127.0.0.1:4173",
        ],
        allow_methods=["*"], allow_headers=["*"],
    )

    # Serialize turns and resets for one session without retaining idle session IDs.
    locks, guard = WeakValueDictionary(), Lock()

    def session_lock(session_id):
        with guard:
            return locks.setdefault(session_id, Lock())

    @contextmanager
    def session_db(session_id: str, user_id: str):
        with closing(connect_db(path)) as conn:
            owner = db.session_owner(conn, session_id)
            if owner is not None and owner != user_id:
                raise HTTPException(403, "会话不属于当前用户")
            try:
                yield conn
            except db.SessionOwnershipError as exc:  # Concurrent first write.
                raise HTTPException(403, "会话不属于当前用户") from exc

    @api.get("/api/health")
    def health():
        with closing(connect_db(path)) as conn:
            price_col = "price_cny" if locale == "zh" else "price_usd"
            sql = f"SELECT count(*), count({price_col}) FROM products"
            total, priced = conn.execute(sql).fetchone()
        return {
            "status": "ok", "total_products": total, "priced_products": priced,
            "model": settings.deepseek_model, "cache_backend": cache_backend,
            "usd_to_cny": rate, "catalog_locale": locale, "currency": currency,
            "embedding_model": embed_name, "llm_rerank_enabled": active_llm_rerank,
        }

    @api.post("/api/chat/stream")
    def chat(req: ChatStreamRequest, user_id: UserId):
        # Authorize before StreamingResponse sends the HTTP status.
        with session_db(req.session_id, user_id) as conn, conn:
            if req.message.strip() and len(req.message) <= 2000:
                db.ensure_session(conn, req.session_id, user_id=user_id)

        def run(enqueue):
            with session_lock(req.session_id), closing(connect_db(path)) as conn:
                turn_llm = make_llm()
                sf = LocalSQLiteStorefront(
                    conn,
                    usd_to_cny=rate,
                    category_skus=category_skus,
                    retriever=retriever,
                    reranker=reranker,
                    llm_reranker=(turn_llm if active_llm_rerank else None),
                    locale=locale,
                )
                agent = ShoppingLeadAgent(
                    conn,
                    turn_llm,
                    cache=cache,
                    usd_to_cny=rate,
                    category_skus=category_skus,
                    retriever=retriever,
                    reranker=reranker,
                    storefront=sf,
                    enable_llm_rerank=active_llm_rerank,
                )
                result = agent.run_turn(req.session_id, req.message, on_event=enqueue, user_id=user_id)
                quote = result.pending_quote
                card = _enrich_quote(conn, quote, rate) if quote else None
                card_product = card["product"] if card else None
                items = result.bundle_estimate.items if result.bundle_estimate else []
                products_to_show = list(result.products)
                if card_product:
                    products_to_show.append(card_product)
                extra_ids = [item.parent_asin for item in items]
                if result.bundle_estimate:
                    extra_ids.extend(result.bundle_estimate.missing_price_asins)
                if result.compare_report:
                    extra_ids.extend(i.parent_asin for i in result.compare_report.items)
                if result.cart:
                    extra_ids.extend(result.cart.get("shortlist_asins") or [])
                products_to_show.extend(_products(conn, dict.fromkeys(extra_ids), rate))
                titles = ensure_titles_zh(conn, products_to_show, active_translator)
                for item in items:
                    item.title_zh = titles.get(item.parent_asin)
                _save_turn_stage(conn, result, user_id=user_id)
                cart_view = None
                if result.cart_updated and result.cart is not None:
                    sl = _products(conn, result.cart.get("shortlist_asins") or [], rate)
                    cart_view = {
                        "cart": result.cart,
                        "shortlist": [p.model_dump() for p in sl],
                        "shortlist_summary": summarize_shortlist(conn, sl),
                    }
                return result, card, cart_view

        async def stream():
            loop = asyncio.get_running_loop()
            queue = asyncio.Queue()

            def enqueue(event):
                loop.call_soon_threadsafe(queue.put_nowait, event)

            worker = asyncio.create_task(asyncio.to_thread(run, enqueue))
            worker.add_done_callback(lambda _: queue.put_nowait(None))
            try:
                while (event := await queue.get()) is not None:
                    yield _sse(event["type"], event)
                result, card, cart_view = await worker
                # Tool progress streams live above; final reply emits atomically after server-side
                # Provenance and Price Grounding verification completes.
                for i in range(0, len(result.reply), 24):
                    yield _sse("text_delta", {"delta": result.reply[i:i + 24]})
                if result.products:
                    products = [p.model_dump() for p in result.products]
                    yield _sse("product_card", {"products": products})
                if result.compare_report:
                    yield _sse("compare_report", result.compare_report.model_dump())
                if card:
                    yield _sse("quote_card", jsonable_encoder(card))
                if cart_view:
                    yield _sse("cart_update", jsonable_encoder(cart_view))
                if result.bundle_estimate:
                    yield _sse("bundle_plan", result.bundle_estimate.model_dump())
                if result.suggestions:
                    yield _sse("suggestions", {"items": result.suggestions})
                if result.saved_memories:
                    yield _sse("memory_saved", {"items": [m.model_dump() for m in result.saved_memories]})
                yield _sse("trace", {
                    "loaded_skills": result.loaded_skills,
                    "steps": [s.model_dump() for s in result.trace],
                    "usage": result.usage.model_dump(),
                    "preferences": result.preferences.model_dump(),
                    "last_search_filters": result.last_search_filters,
                    "ask_attribute": result.ask_attribute,
                })
            except Exception as exc:
                yield _sse("error", {"message": str(exc)})
                yield _sse("done", {"session_id": req.session_id, "ok": False})
            else:
                yield _sse("done", {"session_id": req.session_id, "ok": True})
            finally:
                worker.cancel()

        return StreamingResponse(stream(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        })

    @api.post("/api/checkout/bundle-quote")
    def bundle_quote(req: BundleQuoteRequest, user_id: UserId):
        with session_lock(req.session_id), session_db(req.session_id, user_id) as conn:
            try:
                quote = create_bundle_quote_snapshot(
                    conn, req.session_id, [(i.sku_id, i.quantity) for i in req.items],
                    req.coupon_code, auto_best_coupon=req.auto_best_coupon, user_id=user_id,
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            return _enrich_quote(conn, quote, rate)

    @api.post("/api/checkout/confirm")
    def confirm(req: CheckoutConfirmRequest, user_id: UserId):
        with session_lock(req.session_id), session_db(req.session_id, user_id) as conn:
            try:
                res = confirm_order(
                    conn, req.session_id, req.quote_id, req.idempotency_key, cache=cache,
                    simulate_timeout_after_commit=req.simulate_timeout_after_commit, user_id=user_id,
                )
                return res.model_dump()
            except SimulatedPostCommitTimeout:
                return JSONResponse(status_code=504, content={
                    "ok": False, "error_code": "POST_COMMIT_TIMEOUT", "retryable": True,
                    "idempotency_key": req.idempotency_key,
                    "message": "订单已在后端提交，但返回响应超时。请使用同一幂等键重试以安全恢复订单，不会重复下单。",
                })
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

    @api.post("/api/drill/drift")
    def drift(req: DriftDrillRequest):
        with closing(connect_db(path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            before = _get_sku(conn, req.sku_id)
            if not before:
                raise HTTPException(404, "SKU not found")
            changes = {}
            if req.mode == "stockout":
                changes["new_stock"] = 0
            elif req.mode == "price_up":
                changes["new_price_cents"] = before.price_cents + req.price_delta_cents
            elif req.mode == "restock":
                prod = get_product(conn, before.parent_asin, rate)
                changes["new_stock"] = 5
                if prod and prod.catalog_price is not None:
                    changes["new_price_cents"] = round(prod.catalog_price * 100)
            try:
                after = simulate_sku_drift(conn, req.sku_id, **changes)
            except (ValueError, OverflowError) as exc:
                raise HTTPException(400, str(exc)) from exc
            return {
                "sku_id": req.sku_id, "mode": req.mode,
                "before": before.model_dump(), "after": after.model_dump(),
            }

    @api.get("/api/memories")
    def memories(user_id: UserId):
        with closing(connect_db(path)) as conn:
            return {"items": [m.model_dump() for m in db.list_user_memories(conn, user_id=user_id)]}

    @api.get("/api/memories/history")
    def history(user_id: UserId, key: str | None = None):
        with closing(connect_db(path)) as conn:
            return {"items": db.memory_history(conn, key, user_id=user_id)}

    @api.get("/api/episodic")
    def episodic(user_id: UserId):
        with closing(connect_db(path)) as conn:
            rows = conn.execute(
                "SELECT * FROM episodic_events WHERE user_id=? ORDER BY event_id DESC", (user_id,)
            )
            return {"items": [dict(row) for row in rows]}

    @api.delete("/api/episodic/{event_id}")
    def delete_episode(event_id: int, user_id: UserId):
        with closing(connect_db(path)) as conn, conn:
            conn.execute(
                "DELETE FROM episodic_events WHERE event_id=? AND user_id=?", (event_id, user_id)
            )
            return {"ok": True, "event_id": event_id}

    @api.put("/api/memories/{key}")
    def put_memory(key: str, req: MemoryUpsertRequest, user_id: UserId):
        cat: str | None = req.category
        excl: list[str] | None = req.exclude_terms
        try:
            if locale == "zh":
                key, value, cat, excl = memory.validate_open_memory(
                    key, req.value, category=req.category, exclude_terms=req.exclude_terms
                )
            else:
                key, value = memory.validate_and_normalize_memory(key, req.value, locale=locale)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        with closing(connect_db(path)) as conn:
            fact = db.upsert_user_memory(
                conn, key, value, req.source, category=cat, exclude_terms=excl, user_id=user_id
            )
            invalidate_sessions(cache, conn, user_id=user_id)
            return fact

    @api.post("/api/memories/{key}/retract")
    def retract_memory(key: str, user_id: UserId):
        with closing(connect_db(path)) as conn:
            db.retract_user_memory(conn, key, user_id=user_id)
            invalidate_sessions(cache, conn, user_id=user_id)
            return {"ok": True, "key": key}

    @api.delete("/api/memories/{key}")
    def delete_memory(
        key: str, user_id: UserId, purge: bool = True, mode: Literal["purge", "retract"] | None = None
    ):
        if mode == "retract" or (mode is None and not purge):
            return retract_memory(key, user_id)
        with closing(connect_db(path)) as conn:
            db.delete_user_memory(conn, key, user_id=user_id)
            invalidate_sessions(cache, conn, user_id=user_id)
            return {"ok": True, "key": key}

    @api.delete("/api/memories")
    def clear_memories(user_id: UserId):
        with closing(connect_db(path)) as conn:
            count = db.clear_user_memories(conn, user_id=user_id)
            invalidate_sessions(cache, conn, user_id=user_id)
            return {"ok": True, "deleted": count}

    @api.patch("/api/sessions/{session_id}/preferences")
    def patch_preferences(session_id: str, req: PreferencePatchRequest, user_id: UserId):
        with session_lock(session_id), session_db(session_id, user_id) as conn:
            state = load_state(conn, session_id, user_id=user_id)
            ledger, _ = state.active
            before = ledger.model_dump()
            if state.shopping_for == "self":
                defaults = {m.key: m.value for m in db.list_user_memories(conn, user_id=user_id)}
                if req.clear_max_price and (
                    "typical_max_budget_usd" in defaults or "typical_max_budget_cny" in defaults
                ):
                    mark_cleared(ledger, "max_price_usd", True)
                if req.remove_excluded and req.remove_excluded == defaults.get("excluded_material"):
                    mark_cleared(ledger, "excluded_material", True)
            ledger.excluded_terms = [v for v in ledger.excluded_terms if v != req.remove_excluded]
            ledger.soft_preferences = [v for v in ledger.soft_preferences if v != req.remove_soft]
            ledger.hard_constraints.pop(req.remove_hard_key, None)
            if req.clear_max_price:
                ledger.bundle_budget_usd = None
            if req.clear_category:
                ledger.bundle_parts.clear()
            for field in ("max_price_usd", "min_price_usd", "min_rating", "category"):
                if getattr(req, "clear_" + field.removesuffix("_usd")):
                    setattr(ledger, field, None)
            with conn:
                if ledger.model_dump() != before:
                    state.context.clear_selection()
                    expire_pending_quotes(conn, session_id, user_id=user_id)
                    db.clear_recommendations(
                        conn, session_id, state.shopping_for == "third_party", user_id=user_id
                    )
                db.save_state(conn, session_id, state, user_id=user_id)
            invalidate_sessions(cache, conn, session_id, user_id=user_id)
            return ledger

    @api.put("/api/sessions/{session_id}/shortlist")
    def shortlist(session_id: str, req: ShortlistRequest, user_id: UserId):
        with session_lock(session_id), session_db(session_id, user_id) as conn, conn:
            ids = list(dict.fromkeys(req.asins))
            products = _products(conn, ids, rate)
            if len(products) != len(ids):
                raise HTTPException(400, "清单中有不存在的商品")
            stage = db.load_stage(conn, session_id, user_id=user_id)
            stage["shortlist_asins"] = ids
            db.save_stage(conn, session_id, stage, user_id=user_id)
            return {"shortlist": products, "shortlist_summary": summarize_shortlist(conn, products)}

    def candidates(conn, session_id, req, user_id):
        source = get_product(conn, req.parent_asin, rate)
        if not source:
            raise HTTPException(404, "找不到原商品")
        state = load_state(conn, session_id, user_id=user_id)
        ledger = active_preferences(conn, state, user_id=user_id)
        return swap_candidates(conn, source, ledger, req.goal, req.exclude_asins, rate)

    @api.post("/api/sessions/{session_id}/swap")
    def swap(session_id: str, req: SwapRequest, user_id: UserId):
        with session_db(session_id, user_id) as conn:
            items = candidates(conn, session_id, req, user_id)
            if items and active_translator is not None:
                recs = [ProductRecord(**{k: it[k] for k in ProductRecord.model_fields}) for it in items]
                ensure_titles_zh(conn, recs, active_translator)
                for it, rec in zip(items, recs):
                    it["title_zh"], it["summary_zh"] = rec.title_zh, rec.summary_zh
            return {"candidates": items,
                    "message": "" if items else "当前条件下没有符合要求的同类替代款。"}

    @api.patch("/api/sessions/{session_id}/stage")
    def patch_stage(session_id: str, req: StagePatch, user_id: UserId):
        with session_lock(session_id), session_db(session_id, user_id) as conn, conn:
            stage = db.load_stage(conn, session_id, user_id=user_id)
            stage["active_tab"] = req.active_tab
            if change := req.replace:
                old, new = change.parent_asin, change.replacement_asin
                ids = stage["product_asins"] + stage["shortlist_asins"]
                if old not in ids or new not in {
                    p["parent_asin"] for p in candidates(conn, session_id, change, user_id)
                }:
                    raise HTTPException(409, "商品或偏好已变化，请重新选择替代款")
                for key in ("product_asins", "shortlist_asins"):
                    stage[key] = list(dict.fromkeys(new if i == old else i for i in stage[key]))
                for key in ("compare_report", "bundle_estimate"):
                    if stage[key] and any(i["parent_asin"] == old for i in stage[key]["items"]):
                        stage[key] = None
                state = load_state(conn, session_id, user_id=user_id)
                third_party = state.shopping_for == "third_party"
                if old in state.context.last_bundle_asins:
                    state.context.last_bundle_asins = []
                    state.context.last_bundle_final_cents = None
                state.context.last_recommended_asins = stage["product_asins"]
                db.save_state(conn, session_id, state, user_id=user_id)
                invalidate_sessions(cache, conn, session_id, user_id=user_id)
                recent = db.load_recent_asins(conn, session_id, third_party, user_id=user_id)
                recent["recent_search"] = stage["product_asins"]
                if not stage["compare_report"]:
                    recent.pop("recent_compare", None)
                db.save_recent_asins(conn, session_id, recent, third_party, user_id=user_id)
                conn.execute(
                    """UPDATE quote_snapshots SET status='EXPIRED'
                       WHERE session_id=? AND user_id=? AND status='PENDING'
                       AND (sku_id IN (SELECT sku_id FROM skus WHERE parent_asin=?)
                            OR quote_id IN (SELECT quote_id FROM quote_items JOIN skus USING(sku_id)
                                            WHERE parent_asin=?))""",
                    (session_id, user_id, old, old),
                )
            db.save_stage(conn, session_id, stage, user_id=user_id)
            return {"active_tab": stage["active_tab"]}

    @api.get("/api/sessions/{session_id}")
    def session(session_id: str, user_id: UserId):
        with session_db(session_id, user_id) as conn:
            conn.execute("BEGIN")
            state = load_state(conn, session_id, user_id=user_id)
            ledger, history = state.active
            row = conn.execute(
                """SELECT * FROM quote_snapshots WHERE session_id=? AND user_id=? AND status='PENDING'
                   AND julianday(expires_at)>julianday('now') ORDER BY rowid DESC LIMIT 1""",
                (session_id, user_id),
            ).fetchone()
            pending = _enrich_quote(conn, quote_from_row(conn, row), rate) if row else None
            orders = conn.execute(
                "SELECT * FROM orders WHERE session_id=? AND user_id=? ORDER BY rowid DESC",
                (session_id, user_id),
            )
            traces = []
            for item in conn.execute(
                """SELECT traces.* FROM traces JOIN sessions USING(session_id)
                   WHERE session_id=? AND user_id=? ORDER BY trace_id DESC LIMIT 5""",
                (session_id, user_id),
            ):
                trace = dict(item)
                trace["steps"] = json.loads(trace.pop("trace_json"))
                trace["usage"] = json.loads(trace.pop("usage_json"))
                traces.append(trace)
            return {
                "session_id": session_id, "user_id": user_id, "preferences": ledger,
                "last_search_filters": state.last_search_filters, "history": history,
                "shopping_for": state.shopping_for,
                "memories": [m.model_dump() for m in db.list_user_memories(conn, user_id=user_id)],
                "stage": _stage_view(conn, db.load_stage(conn, session_id, user_id=user_id), rate),
                "pending_quote": pending, "orders": [_enrich_order(conn, o) for o in orders],
                "recent_traces": traces, "active_coupons": list_active_coupons(conn),
            }

    @api.post("/api/sessions/{session_id}/reset")
    def reset(session_id: str, user_id: UserId):
        with session_lock(session_id), session_db(session_id, user_id) as conn:
            with conn:
                # Keep ownership of the retained traces and orders after reset.
                conn.execute(
                    """UPDATE sessions SET preferences_json='{}', messages_json='[]', stage_json='{}',
                       recent_asins_json='{}', third_party_recent_json='{}', scope_json='{}',
                       state_version=state_version+1, updated_at=CURRENT_TIMESTAMP
                       WHERE session_id=? AND user_id=?""", (session_id, user_id),
                )
                expire_pending_quotes(conn, session_id, user_id=user_id)
            invalidate_sessions(cache, conn, session_id, user_id=user_id)
        return {"ok": True, "session_id": session_id}

    @api.get("/api/products/{parent_asin}")
    def product_detail(parent_asin: str, translate: bool = True):
        with closing(connect_db(path)) as conn:
            product = get_product(conn, parent_asin, rate)
            if not product:
                raise HTTPException(404, "Product not found")
            if translate:
                ensure_titles_zh(conn, [product], active_translator)
            skus = [] if product.catalog_price is None else ensure_skus_for_product(
                conn, parent_asin, category_aware=category_skus
            )
            return {
                "product": product.model_dump(), "skus": [s.model_dump() for s in skus],
                "active_coupons": [c.model_dump() for c in list_active_coupons(conn)],
            }

    return api


app = create_app(category_skus=True)
