"""Three-tier context engineering: step-safe Microcompact, token-threshold Epoch summaries, and fenced dynamic state."""

from __future__ import annotations

import json
import re
from typing import Any

from app.constraints import category_words
from app.db import DEFAULT_USER_ID, get_product
from app.fencing import CATALOG_FENCE, CONTEXT_FENCE
from app.memory import clean_quote, rejection_reason, split_memory_tiers
from app.preferences import _TYPES
from app.schemas import MemoryFact, PreferenceLedger, SessionContext

_ID = re.compile(r"(?<![A-Za-z0-9_-])(?:[A-Z0-9][A-Z0-9_-]{6,20}|[a-f0-9]{15,20})(?![A-Za-z0-9_-])")
_FOLDED = "[已应急折叠旧工具结果：原长 "
EPOCH_COMPACT_TRIGGER_TURNS = 8
EPOCH_COMPACT_TOKEN_THRESHOLD = 3200
EPOCH_KEEP_RECENT_TURNS = 3
MICROCOMPACT_TOKEN_BUDGET = 6800
MICROCOMPACT_TOKEN_TARGET = 4500


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def estimate_tokens(obj: Any) -> int:
    """Fast deterministic token estimator handling mixed Chinese/ASCII payloads."""
    text = obj if isinstance(obj, str) else _json(obj)
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 1.15 + other / 3.5))


def build_turn_state_snapshot(
    ledger: PreferenceLedger,
    memories: list[MemoryFact],
    recent_asins: dict[str, list[str]],
    pending_quote_id: str | None = None,
    *,
    third_party: bool = False,
    context: SessionContext | None = None,
    episodes=(),
    locale: str = "en",
    cart: dict[str, Any] | None = None,
    last_search_filters: dict[str, Any] | None = None,
) -> str:
    state: dict[str, Any] = {
        "recent_search": recent_asins.get("recent_search", []),
        "recent_compare": recent_asins.get("recent_compare", []),
        "pending_quote_id": pending_quote_id,
    }
    if locale != "zh":
        state["preferences"] = ledger.model_dump(exclude_defaults=True)
    elif last_search_filters:
        state["last_search_filters"] = last_search_filters
    if cart and cart.get("item_count"):
        state["cart"] = {
            "item_count": cart["item_count"],
            "subtotal_cny": round(cart["subtotal_cents"] / 100, 2),
            "best_coupon_code": cart.get("best_coupon_code"),
            "amount_to_next_coupon_cny": (
                round(cart["amount_to_next_coupon_cents"] / 100, 2)
                if cart.get("amount_to_next_coupon_cents") is not None
                else None
            ),
            "asins": cart.get("shortlist_asins", []),
        }
    if context:
        state.update(
            last_recommended_asins=context.last_recommended_asins,
            last_bundle_asins=context.last_bundle_asins,
            last_bundle_final_cents=context.last_bundle_final_cents,
        )
    if third_party:
        state["memory_mode"] = "suspended_third_party"
    else:
        tier1, tier2 = split_memory_tiers(memories)
        if locale == "zh":
            grouped: dict[str, list[dict[str, Any]]] = {}
            for m in tier1:
                entry: dict[str, Any] = {"key": m.key, "value": m.value}
                if m.exclude_terms:
                    entry["exclude_terms"] = m.exclude_terms
                grouped.setdefault(m.category, []).append(entry)
            if grouped:
                state["long_term_memories"] = grouped
            if tier2:
                state["archived_memory_count"] = len(tier2)
        else:
            state["long_term_memories"] = {
                m.key: m.value for m in sorted(memories, key=lambda m: m.key)
            }
        if episodes:
            state["recent_episodes"] = episodes
    if locale == "zh":
        fenced, _ = CONTEXT_FENCE.wrap_json(state)
        return fenced
    return _json(state)


def recent_episodes(conn, message, category, *, user_id: str = DEFAULT_USER_ID):
    terms = category_words(category or "")
    terms.update(t.removesuffix("s") for t in re.findall(r"[a-z0-9_-]{3,}", message.lower()))
    aliases = {**_TYPES, "鞋": "shoe", "包": "bag", "运动鞋": "sneaker", "裤": "pant"}
    terms.update(word for label, word in aliases.items() if label in message)
    for token in re.findall(r"[\u4e00-\u9fff]{2,4}", message):
        terms.add(token)
    if not terms:
        return []
    ranked = []
    for row in conn.execute(
        """SELECT event_type,parent_asin,title,category,brand,price_usd,reason,tags_json
           FROM episodic_events WHERE user_id=? ORDER BY event_id DESC LIMIT 200""",
        (user_id,),
    ):
        event = dict(row)
        tags = event.pop("tags_json")
        joined = " ".join([event["category"], event["title"], event["brand"], tags])
        words = category_words(joined)
        if "cap" in words:
            words.add("hat")
        score = len(terms & words)
        score += sum(
            1
            for t in terms
            if len(t) >= 2 and any("\u4e00" <= c <= "\u9fff" for c in t) and t in joined
        )
        if event["parent_asin"] and event["parent_asin"] in message:
            score += 10
        if score:
            ranked.append((score, {k: v for k, v in event.items() if v not in ("", None)}))
    ranked.sort(key=lambda pair: -pair[0])
    return [item for _, item in ranked[:3]]


def prepare_turn(
    conn,
    session_id,
    message,
    ledger,
    recent,
    rate,
    third_party,
    history,
    memories,
    context=None,
    *,
    user_id: str = DEFAULT_USER_ID,
    locale: str = "en",
    cart: dict[str, Any] | None = None,
    last_search_filters: dict[str, Any] | None = None,
):
    candidates = dict.fromkeys(c for c in _ID.findall(message) if any(x.isdigit() for x in c))
    grounded, hints = {}, []
    for asin in list(candidates)[:4]:
        if product := get_product(conn, asin, rate):
            grounded[asin] = product
            title_clean, _ = CATALOG_FENCE.sanitize_text(product.title, max_chars=120)
            hint: dict[str, Any] = dict(
                parent_asin=asin, title=title_clean, price_cny=product.price_cny
            )
            if product.currency != "CNY":
                hint["price_usd"] = product.price_usd
            hints.append(hint)
    pending = conn.execute(
        """SELECT quote_id FROM quote_snapshots WHERE session_id=? AND user_id=? AND status='PENDING'
           AND julianday(expires_at)>julianday('now') ORDER BY rowid DESC LIMIT 1""",
        (session_id, user_id),
    ).fetchone()
    episodes = [] if third_party else recent_episodes(conn, message, ledger.category, user_id=user_id)
    has_cart = bool(cart and cart.get("item_count"))
    if (
        history
        or third_party
        or memories
        or recent
        or pending
        or hints
        or episodes
        or has_cart
        or last_search_filters
        or ledger != PreferenceLedger()
    ):
        snapshot = build_turn_state_snapshot(
            ledger,
            memories,
            recent,
            pending[0] if pending else None,
            third_party=third_party,
            context=context,
            episodes=episodes,
            locale=locale,
            cart=cart,
            last_search_filters=last_search_filters,
        )
        message += "\n本轮状态：" + snapshot
        if hints:
            if locale == "zh":
                fenced_hints, _ = CATALOG_FENCE.wrap_json(hints)
                message += "\n目录精确命中：" + fenced_hints
            else:
                message += "\n目录精确命中：" + _json(hints)
    return {"role": "user", "content": message}, grounded


def _enrich_item_refs(conn, asins: list[str], rate: float = 7.25) -> list[dict[str, Any]]:
    """Resolve bare product IDs into compact {asin, title, price_cny} entries for durable summaries."""
    items: list[dict[str, Any]] = []
    for asin in dict.fromkeys(asins):
        entry: dict[str, Any] = {"asin": asin}
        if conn is not None:
            try:
                p = get_product(conn, asin, rate)
                if p:
                    title, _ = CATALOG_FENCE.sanitize_text(p.title, max_chars=48)
                    entry["title"] = title
                    if p.currency == "CNY" and p.price_cny is not None:
                        entry["price_cny"] = p.price_cny
                    elif p.price_usd is not None:
                        entry["price_usd"] = p.price_usd
            except Exception:
                pass
        items.append(entry)
    return items


def _distill_checkpoint_llm(
    llm,
    previous: dict[str, Any],
    turns_excerpt: list[dict[str, str]],
    discussed_items: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Optional lightweight semantic summary pass; falls back gracefully on any failure."""
    if llm is None or not turns_excerpt:
        return None
    sys_msg = (
        "你是会话记忆整理器。将早期购物对话浓缩为简洁中文 JSON 工作记忆，保留用户核心目标与关键决策，"
        "不得编造商品或价格。仅输出 JSON：{\"active_goal\":\"<=60字\",\"decisions\":[\"<=40字\"]}"
    )
    user_payload = _json(
        {
            "previous_goal": previous.get("active_goal", ""),
            "previous_decisions": previous.get("decisions", [])[-3:],
            "turns": turns_excerpt,
            "discussed_items": discussed_items[-6:],
        }
    )
    try:
        try:
            resp = llm.chat(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_payload}],
                tools=None,
                response_format={"type": "json_object"},
                max_tokens=300,
            )
        except TypeError:
            resp = llm.chat(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_payload}],
                tools=None,
                response_format={"type": "json_object"},
            )
        parsed = json.loads((resp.content or "").strip())
        if isinstance(parsed, dict) and isinstance(parsed.get("active_goal"), str):
            decisions = parsed.get("decisions")
            clean_decisions = (
                [str(d)[:60] for d in decisions if isinstance(d, str)][:4]
                if isinstance(decisions, list)
                else []
            )
            return {
                "active_goal": parsed["active_goal"].strip()[:80],
                "decisions": clean_decisions,
            }
    except Exception:
        return None
    return None


def append_turn(
    state,
    frozen,
    result,
    *,
    conn=None,
    llm=None,
    rate: float = 7.25,
    token_threshold: int | None = None,
):
    """Persist only the final, gated selection and perform token/turn-bounded Epoch compaction."""
    threshold = EPOCH_COMPACT_TOKEN_THRESHOLD if token_threshold is None else token_threshold
    ledger, history = state.active
    ctx = state.context
    ids = [p.parent_asin for p in result.products]
    answer: dict[str, Any] = {"reply": result.reply, "product_asins": ids}
    if ids:
        ctx.last_recommended_asins = ids
    if bundle := result.bundle_estimate:
        ctx.last_bundle_asins = [item.parent_asin for item in bundle.items]
        ctx.last_bundle_final_cents = bundle.final_price_cents
        answer["bundle"] = dict(
            asins=ctx.last_bundle_asins, final_price_cents=bundle.final_price_cents
        )
    history.extend([frozen, {"role": "assistant", "content": _json(answer) if ids else result.reply}])

    # Keep legacy boundary capture for EN tests when approaching turn trigger.
    if len(history) == 2 * (EPOCH_COMPACT_TRIGGER_TURNS + 1 - EPOCH_KEEP_RECENT_TURNS):
        ctx.boundary_facts = dict(
            compacted_through_turn=state.turn,
            confirmed_preferences=ledger.model_dump(exclude_defaults=True),
        )

    keep_msgs = 2 * EPOCH_KEEP_RECENT_TURNS
    if len(history) <= keep_msgs:
        return
    over_turns = len(history) > 2 * EPOCH_COMPACT_TRIGGER_TURNS
    over_tokens = estimate_tokens(history) >= threshold
    if not (over_turns or over_tokens):
        return

    cut = len(history) - keep_msgs
    previous = ctx.checkpoint or {}
    notes = list(previous.get("rejected_notes", []))
    prev_discussed = list(previous.get("discussed_items", []))
    asins = list(previous.get("recent_asins", []))
    bundle_summary = previous.get("bundle_summary")
    snippets: list[str] = []
    turns_excerpt: list[dict[str, str]] = []
    newly_seen_asins: list[str] = []

    for user, reply in zip(history[:cut:2], history[1:cut:2]):
        text = user["content"].partition("\n本轮状态：")[0]
        reply_text = reply["content"]
        if snippet := clean_quote(text, 120):
            snippets.append(snippet)
        if reason := rejection_reason(text):
            notes.append(reason)
        if reply_text.startswith("{"):
            try:
                data = json.loads(reply_text)
            except ValueError:
                data = None
            if isinstance(data, dict):
                if data.get("product_asins"):
                    asins = list(data["product_asins"])
                    newly_seen_asins.extend(asins)
                    bundle_summary = data.get("bundle", bundle_summary)
                reply_text = str(data.get("reply", ""))
        turns_excerpt.append({"user": clean_quote(text, 120), "assistant": clean_quote(reply_text, 140)})

    # Merge enriched discussed_items (preserving product titles and prices across compactions!).
    merged_by_asin: dict[str, dict[str, Any]] = {
        item["asin"]: item for item in prev_discussed if isinstance(item, dict) and item.get("asin")
    }
    for enriched in _enrich_item_refs(conn, newly_seen_asins, rate=rate):
        merged_by_asin[enriched["asin"]] = enriched
    discussed_items = list(merged_by_asin.values())[-8:]

    summary = previous.get("summary_text", "")
    summary = " · ".join(filter(None, [summary, *snippets]))
    if len(summary) > 900:
        summary = summary[:300] + " … " + summary[-590:]

    # Fix second-compaction bug: always carry forward confirmed_preferences + latest filters.
    confirmed = (
        ctx.boundary_facts.get("confirmed_preferences")
        or ledger.model_dump(exclude_defaults=True)
        or previous.get("confirmed_preferences", {})
    )
    active_goal = snippets[-1] if snippets else previous.get("active_goal", "")
    decisions = list(previous.get("decisions", []))
    if distilled := _distill_checkpoint_llm(llm, previous, turns_excerpt, discussed_items):
        if distilled.get("active_goal"):
            active_goal = distilled["active_goal"]
        if distilled.get("decisions"):
            decisions = distilled["decisions"]

    ctx.checkpoint = dict(
        compacted_through_turn=previous.get("compacted_through_turn", 0) + cut // 2,
        active_goal=active_goal,
        summary_text=summary,
        confirmed_preferences=confirmed,
        recent_filters=dict(getattr(state, "last_search_filters", {}) or previous.get("recent_filters", {})),
        discussed_items=discussed_items,
        rejected_notes=notes[-6:],
        recent_asins=asins,
        bundle_summary=bundle_summary,
        decisions=decisions[-4:],
    )
    if ctx.boundary_facts.get("compacted_through_turn"):
        ctx.checkpoint["compacted_through_turn"] = ctx.boundary_facts["compacted_through_turn"]
    ctx.boundary_facts = {}
    del history[:cut]


def epoch_prefix(ctx):
    if not ctx.checkpoint:
        return []
    return [{"role": "user", "content": "历史摘要（仅作背景，以本轮状态为准）：" + _json(ctx.checkpoint)}]


def select_recent_turns(history: list[dict], max_turns: int = 6) -> list[dict]:
    turns, start = [], None
    for i, msg in enumerate(history):
        if msg["role"] == "user":
            start = i
        elif start is not None and msg["role"] == "assistant" and not msg.get("tool_calls"):
            turns.append(history[start : i + 1])
            start = None
    return [m for turn in turns[-max_turns:] for m in turn] if max_turns > 0 else []


def _unwrap_fenced_json(content: str) -> tuple[dict | None, str | None]:
    """Parse JSON from either plain tool JSON or `<label>...</label>` fenced payload."""
    text = (content or "").strip()
    fence_label = None
    m = re.fullmatch(r"<([a-z_]+)>\s*(.*?)\s*</\1>", text, re.S)
    if m:
        fence_label, text = m.group(1), m.group(2)
    try:
        data = json.loads(text)
    except ValueError:
        return None, fence_label
    return (data if isinstance(data, dict) else None), fence_label


def compact_tool_payload(tool, data):
    if not isinstance(data, dict) or data.get("compacted") or "error" in data:
        return None
    if tool not in ("search_catalog", "get_product_detail", "estimate_bundle", "get_my_orders"):
        return None
    rows = [data] if tool == "get_product_detail" else data.get("items") or data.get("orders")
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        return None
    out: dict[str, Any] = {"compacted": True, "tool": tool, "items": []}
    for row in rows:
        if tool == "get_my_orders":
            out["items"].append(
                {
                    "order_id": row.get("order_id"),
                    "final_price_cents": row.get("final_price_cents"),
                    "item_count": row.get("item_count"),
                }
            )
            continue
        asin = row.get("parent_asin") or row.get("asin")
        if not asin:
            return None
        item: dict[str, Any] = dict(asin=asin)
        if row.get("title"):
            item["title"] = str(row["title"])[:42]
        if row.get("price_usd") is not None:
            item["price_usd"] = row.get("price_usd")
        if row.get("price_cny") is not None:
            item["price_cny"] = row.get("price_cny")
        if tool == "estimate_bundle":
            item["price_cents"] = row.get("price_cents")
        else:
            path = row.get("categories")
            if row.get("rating", row.get("average_rating")) is not None:
                item["rating"] = row.get("rating", row.get("average_rating"))
            cat = row.get("category") or (path[-1] if isinstance(path, list) and path else None)
            if cat:
                item["category"] = cat
        out["items"].append(item)
    if tool == "get_product_detail":
        out["note"] = "已应急折叠详情长文本"
    for field in (
        "total_candidates",
        "relaxation_options",
        "subtotal_cents",
        "discount_cents",
        "final_price_cents",
        "best_coupon_code",
        "within_budget",
        "missing_price_asins",
    ):
        if field in data:
            out[field] = data[field]
    return _json(out)


def _protected_tail_start(messages: list[dict]) -> int:
    """Protect the entire latest assistant + contiguous trailing tool-result batch."""
    if len(messages) <= 2:
        return 0
    idx = len(messages)
    while idx > 0 and messages[idx - 1].get("role") == "tool":
        idx -= 1
    if idx < len(messages):
        if idx > 0 and messages[idx - 1].get("role") == "assistant":
            idx -= 1
        return idx
    return max(0, len(messages) - 2)


def compact_messages_if_needed(
    messages: list[dict],
    *,
    budget_chars: int | None = None,
    target_chars: int = 16000,
    budget_tokens: int = MICROCOMPACT_TOKEN_BUDGET,
    target_tokens: int = MICROCOMPACT_TOKEN_TARGET,
    stats: dict | None = None,
) -> tuple[list[dict], int, int]:
    """Step-safe Microcompact: fold only earlier-step tool outputs while protecting the active batch."""
    char_mode = budget_chars is not None
    if char_mode:
        size = len(_json(messages))
        if size <= budget_chars:
            return messages, 0, 0
        target = min(target_chars, budget_chars)
    else:
        size = estimate_tokens(messages)
        if size <= budget_tokens:
            return messages, 0, 0
        target = min(target_tokens, budget_tokens)

    result = messages.copy()
    protect_from = _protected_tail_start(messages)
    names: dict[str, str] = {}
    tools: dict[int, str | None] = {}
    for i, msg in enumerate(messages[:protect_from]):
        for call in msg.get("tool_calls", []):
            names[call["id"]] = call["function"]["name"]
        if msg.get("role") == "tool" and not str(msg.get("content", "")).startswith(_FOLDED):
            tools[i] = msg.get("name") or names.get(msg.get("tool_call_id"))

    folded: set[int] = set()
    saved_units = 0
    saved_chars = 0
    for mode in ("structured", "placeholder"):
        for i, name in tools.items():
            msg = result[i]
            content = str(msg.get("content", ""))
            if mode == "structured":
                data, fence_label = _unwrap_fenced_json(content)
                if data is None:
                    continue
                if not name:
                    name = data.get("tool")
                    if "final_price_cents" in data and "within_budget" in data:
                        name = "estimate_bundle"
                    elif "total_candidates" in data:
                        name = "search_catalog"
                    elif "parent_asin" in data and ("price_usd" in data or "price_cny" in data):
                        name = "get_product_detail"
                summary = compact_tool_payload(name, data)
                if summary and fence_label:
                    summary = f"<{fence_label}>\n{summary}\n</{fence_label}>"
            else:
                if i in folded and len(content) <= 600:
                    continue
                summary = f"{_FOLDED}{len(str(messages[i].get('content', '')))} 字符]"
            if not summary:
                continue
            before_u = len(_json(content)) if char_mode else estimate_tokens(content)
            after_u = len(_json(summary)) if char_mode else estimate_tokens(summary)
            gain_u = before_u - after_u
            if gain_u <= 0:
                continue
            result[i] = {**msg, "content": summary}
            saved_units += gain_u
            saved_chars += max(0, len(_json(content)) - len(_json(summary)))
            folded.add(i)
            if stats is not None:
                stats.update(
                    compaction_mode=mode,
                    folded_count=len(folded),
                    saved_chars=saved_chars,
                )
            if size - saved_units <= target:
                return result, len(folded), saved_chars
    return result, len(folded), saved_chars
