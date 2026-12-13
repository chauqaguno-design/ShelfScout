"""ShelfScout HTTP API and shopping turn event stream."""

import asyncio
import json
from contextlib import closing, suppress
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Literal
from weakref import WeakValueDictionary

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.agent import ShoppingLeadAgent
from app.cache import CacheStore, InMemoryCache, RedisCache, build_cache
from app.checkout import (
    SimulatedPostCommitTimeout, confirm_order, ensure_skus_for_product, list_active_coupons,
    seed_default_coupons, simulate_sku_drift,
)
from app.config import settings
from app import db, memory
from app.db import connect_db, get_product, init_db, load_session
from app.llm import DeepSeekClient
from app.schemas import OrderRecord, ProductRecord, QuoteSnapshot, SkuInfo
from app.translate import ensure_titles_zh


class ChatStreamRequest(BaseModel):
    session_id: str
    message: str


class MemoryUpsertRequest(BaseModel):
    value: str
    source: str = "manual"


class PreferencePatchRequest(BaseModel):
    remove_excluded: str | None = None
    remove_hard_key: str | None = None
    remove_soft: str | None = None
    clear_max_price: bool = False
    clear_min_price: bool = False
    clear_min_rating: bool = False
    clear_category: bool = False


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


def _enrich_quote(conn, quote: QuoteSnapshot, usd_to_cny: float) -> dict[str, Any]:
    sku = _get_sku(conn, quote.sku_id)
    product = get_product(conn, sku.parent_asin, usd_to_cny) if sku else None
    return {
        "quote": quote.model_dump(),
        "sku": sku.model_dump() if sku else None,
        "product": product,
    }


def create_app(
    *,
    db_path: Path | None = None,
    llm_factory: Callable[[], Any] | None = None,
    translator_factory: Callable[[], Any] | None = None,
    cache: CacheStore | None = None,
    usd_to_cny: float | None = None,
) -> FastAPI:
    path = (db_path or settings.database_path).resolve()
    rate = settings.usd_to_cny_rate if usd_to_cny is None else usd_to_cny
    make_llm = llm_factory or DeepSeekClient
    active_translator = translator_factory
    if active_translator is None and llm_factory is None and settings.deepseek_api_key.strip():
        active_translator = DeepSeekClient
    with closing(connect_db(path)) as conn:
        init_db(conn)
        seed_default_coupons(conn)
    if cache is None:
        try:
            cache = build_cache(settings.redis_url)
        except Exception:
            cache = InMemoryCache()
    cache_backend = "redis" if isinstance(cache, RedisCache) else "memory"

    api = FastAPI(title="ShelfScout")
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

    @api.get("/api/health")
    def health():
        with closing(connect_db(path)) as conn:
            sql = "SELECT count(*), count(price_usd) FROM products"
            total, priced = conn.execute(sql).fetchone()
        return {
            "status": "ok", "total_products": total, "priced_products": priced,
            "model": settings.deepseek_model, "cache_backend": cache_backend, "usd_to_cny": rate,
        }

    @api.post("/api/chat/stream")
    async def chat(req: ChatStreamRequest):
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def enqueue(event):
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def run():
            with session_lock(req.session_id), closing(connect_db(path)) as conn:
                agent = ShoppingLeadAgent(conn, make_llm(), cache=cache, usd_to_cny=rate)
                result = agent.run_turn(req.session_id, req.message, on_event=enqueue)
                quote = result.pending_quote
                card = _enrich_quote(conn, quote, rate) if quote else None
                card_product = card["product"] if card else None
                items = result.bundle_estimate.items if result.bundle_estimate else []
                products_to_show = list(result.products)
                if card_product:
                    products_to_show.append(card_product)
                products_to_show.extend(
                    ProductRecord(parent_asin=item.parent_asin, title=item.title) for item in items
                )
                titles = ensure_titles_zh(conn, products_to_show, active_translator)
                if card_product:
                    card["product"] = card_product.model_dump()
                for item in items:
                    item.title_zh = titles.get(item.parent_asin)
                return result, card

        async def stream():
            worker = asyncio.create_task(asyncio.to_thread(run))
            worker.add_done_callback(lambda _: queue.put_nowait(None))
            try:
                while (event := await queue.get()) is not None:
                    yield _sse(event["type"], event)
                result, card = await worker
                for i in range(0, len(result.reply), 24):
                    yield _sse("text_delta", {"delta": result.reply[i:i + 24]})
                if result.products:
                    products = [p.model_dump() for p in result.products]
                    yield _sse("product_card", {"products": products})
                if result.compare_report:
                    yield _sse("compare_report", result.compare_report.model_dump())
                if card:
                    yield _sse("quote_card", card)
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

    @api.post("/api/checkout/confirm")
    def confirm(req: CheckoutConfirmRequest):
        with closing(connect_db(path)) as conn:
            try:
                res = confirm_order(
                    conn, req.session_id, req.quote_id, req.idempotency_key, cache=cache,
                    simulate_timeout_after_commit=req.simulate_timeout_after_commit,
                )
                if res.substitutes:
                    ensure_titles_zh(conn, res.substitutes, active_translator)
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
                if prod and prod.price_usd is not None:
                    changes["new_price_cents"] = round(prod.price_usd * 100)
            try:
                after = simulate_sku_drift(conn, req.sku_id, **changes)
            except (ValueError, OverflowError) as exc:
                raise HTTPException(400, str(exc)) from exc
            return {
                "sku_id": req.sku_id, "mode": req.mode,
                "before": before.model_dump(), "after": after.model_dump(),
            }

    @api.get("/api/memories")
    def memories():
        with closing(connect_db(path)) as conn:
            return {"items": [m.model_dump() for m in db.list_user_memories(conn)]}

    @api.put("/api/memories/{key}")
    def put_memory(key: str, req: MemoryUpsertRequest):
        try:
            key, value = memory.validate_and_normalize_memory(key, req.value)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        with closing(connect_db(path)) as conn:
            return db.upsert_user_memory(conn, key, value, req.source)

    @api.delete("/api/memories/{key}")
    def delete_memory(key: str):
        with closing(connect_db(path)) as conn:
            db.delete_user_memory(conn, key)
            return {"ok": True, "key": key}

    @api.delete("/api/memories")
    def clear_memories():
        with closing(connect_db(path)) as conn:
            return {"ok": True, "deleted": db.clear_user_memories(conn)}

    @api.patch("/api/sessions/{session_id}/preferences")
    def patch_preferences(session_id: str, req: PreferencePatchRequest):
        with session_lock(session_id), closing(connect_db(path)) as conn:
            ledger, history = load_session(conn, session_id)
            ledger.excluded_terms = [v for v in ledger.excluded_terms if v != req.remove_excluded]
            ledger.soft_preferences = [v for v in ledger.soft_preferences if v != req.remove_soft]
            ledger.hard_constraints.pop(req.remove_hard_key, None)
            for field in ("max_price_usd", "min_price_usd", "min_rating", "category"):
                if getattr(req, "clear_" + field.removesuffix("_usd")):
                    setattr(ledger, field, None)
            with conn:
                db.save_session(conn, session_id, ledger, history)
            with suppress(Exception):
                cache.delete(f"shelfscout:session:{session_id}")
            return ledger

    @api.get("/api/sessions/{session_id}")
    def session(session_id: str):
        with closing(connect_db(path)) as conn:
            conn.execute("BEGIN")
            ledger, history = load_session(conn, session_id)
            row = conn.execute(
                """SELECT * FROM quote_snapshots WHERE session_id=? AND status='PENDING'
                   AND julianday(expires_at)>julianday('now') ORDER BY rowid DESC LIMIT 1""",
                (session_id,),
            ).fetchone()
            pending = _enrich_quote(conn, QuoteSnapshot(**dict(row)), rate) if row else None
            orders = conn.execute(
                "SELECT * FROM orders WHERE session_id=? ORDER BY rowid DESC", (session_id,)
            )
            traces = []
            for item in conn.execute(
                "SELECT * FROM traces WHERE session_id=? ORDER BY trace_id DESC LIMIT 5",
                (session_id,),
            ):
                trace = dict(item)
                trace["steps"] = json.loads(trace.pop("trace_json"))
                trace["usage"] = json.loads(trace.pop("usage_json"))
                traces.append(trace)
            return {
                "session_id": session_id, "preferences": ledger, "history": history,
                "memories": [m.model_dump() for m in db.list_user_memories(conn)],
                "pending_quote": pending, "orders": [OrderRecord(**dict(o)) for o in orders],
                "recent_traces": traces, "active_coupons": list_active_coupons(conn),
            }

    @api.post("/api/sessions/{session_id}/reset")
    def reset(session_id: str):
        with session_lock(session_id), closing(connect_db(path)) as conn:
            with conn:
                conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
                conn.execute(
                    """UPDATE quote_snapshots SET status='EXPIRED'
                       WHERE session_id=? AND status='PENDING'""", (session_id,),
                )
            with suppress(Exception):
                cache.delete(f"shelfscout:session:{session_id}")
        return {"ok": True, "session_id": session_id}

    @api.get("/api/products/{parent_asin}")
    def product_detail(parent_asin: str):
        with closing(connect_db(path)) as conn:
            product = get_product(conn, parent_asin, rate)
            if not product:
                raise HTTPException(404, "Product not found")
            ensure_titles_zh(conn, [product], active_translator)
            skus = [] if product.price_usd is None else ensure_skus_for_product(conn, parent_asin)
            return {
                "product": product.model_dump(), "skus": [s.model_dump() for s in skus],
                "active_coupons": [c.model_dump() for c in list_active_coupons(conn)],
            }

    return api


app = create_app()
