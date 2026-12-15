"""Frozen turn inputs and emergency-only compaction for the shopping lead."""

import json
import re

from app.constraints import category_words
from app.db import DEFAULT_USER_ID, get_product
from app.memory import clean_quote, rejection_reason
from app.preferences import _TYPES
from app.schemas import MemoryFact, PreferenceLedger, SessionContext
from app.tools import sanitize_catalog_lines

_ID = re.compile(r"(?<![A-Za-z0-9_-])(?:[A-Z0-9][A-Z0-9_-]{6,20}|[a-f0-9]{15,20})(?![A-Za-z0-9_-])")
_FOLDED = "[已应急折叠旧工具结果：原长 "
EPOCH_COMPACT_TRIGGER_TURNS = 8
EPOCH_KEEP_RECENT_TURNS = 3


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_turn_state_snapshot(
    ledger: PreferenceLedger, memories: list[MemoryFact], recent_asins: dict[str, list[str]],
    pending_quote_id: str | None = None, *, third_party: bool = False,
    context: SessionContext | None = None, episodes=(),
) -> str:
    state = {
        "preferences": ledger.model_dump(exclude_defaults=True),
        "recent_search": recent_asins.get("recent_search", []),
        "recent_compare": recent_asins.get("recent_compare", []),
        "pending_quote_id": pending_quote_id,
    }
    if context:
        state.update(last_recommended_asins=context.last_recommended_asins,
                     last_bundle_asins=context.last_bundle_asins,
                     last_bundle_final_cents=context.last_bundle_final_cents)
    if third_party:
        state["memory_mode"] = "suspended_third_party"
    else:
        state["long_term_memories"] = {m.key: m.value for m in sorted(memories, key=lambda m: m.key)}
        if episodes:
            state["recent_episodes"] = episodes
    return _json(state)


def recent_episodes(conn, message, category, *, user_id: str = DEFAULT_USER_ID):
    terms = category_words(category or "")
    terms.update(t.removesuffix("s") for t in re.findall(r"[a-z0-9_-]{3,}", message.lower()))
    aliases = {**_TYPES, "鞋": "shoe", "包": "bag", "运动鞋": "sneaker", "裤": "pant"}
    terms.update(word for label, word in aliases.items() if label in message)
    # Also extract Chinese 2-4 char category/product tokens for zh episodic recall.
    for token in re.findall(r"[\u4e00-\u9fff]{2,4}", message):
        terms.add(token)
    if not terms:
        return []
    ranked = []
    for row in conn.execute(
        """SELECT event_type,parent_asin,title,category,brand,price_usd,reason,tags_json
           FROM episodic_events WHERE user_id=? ORDER BY event_id DESC LIMIT 200""", (user_id,)
    ):
        event = dict(row)
        tags = event.pop("tags_json")
        joined = " ".join([event["category"], event["title"], event["brand"], tags])
        words = category_words(joined)
        if "cap" in words:
            words.add("hat")
        score = len(terms & words)
        score += sum(1 for t in terms if len(t) >= 2 and any("\u4e00" <= c <= "\u9fff" for c in t) and t in joined)
        if event["parent_asin"] and event["parent_asin"] in message:
            score += 10
        if score:
            ranked.append((score, {k: v for k, v in event.items() if v not in ("", None)}))
    ranked.sort(key=lambda pair: -pair[0])  # Stable ties retain recency.
    return [item for _, item in ranked[:3]]


def prepare_turn(conn, session_id, message, ledger, recent, rate, third_party, history, memories,
                 context=None, *, user_id: str = DEFAULT_USER_ID):
    candidates = dict.fromkeys(c for c in _ID.findall(message) if any(x.isdigit() for x in c))
    grounded, hints = {}, []
    for asin in list(candidates)[:4]:
        if product := get_product(conn, asin, rate):
            grounded[asin] = product
            titles, _ = sanitize_catalog_lines([product.title], limit=1, max_chars=120)
            hint = dict(parent_asin=asin, title="".join(titles), price_cny=product.price_cny)
            if product.currency != "CNY":
                hint["price_usd"] = product.price_usd
            hints.append(hint)
    pending = conn.execute(
        """SELECT quote_id FROM quote_snapshots WHERE session_id=? AND user_id=? AND status='PENDING'
           AND julianday(expires_at)>julianday('now') ORDER BY rowid DESC LIMIT 1""",
        (session_id, user_id),
    ).fetchone()
    episodes = [] if third_party else recent_episodes(conn, message, ledger.category, user_id=user_id)
    if (history or third_party or memories or recent or pending or hints or episodes
            or ledger != PreferenceLedger()):
        snapshot = build_turn_state_snapshot(
            ledger, memories, recent, pending[0] if pending else None, third_party=third_party,
            context=context, episodes=episodes,
        )
        message += "\n本轮状态：" + snapshot
        if hints:
            message += "\n目录精确命中：" + _json(hints)
    return {"role": "user", "content": message}, grounded


def append_turn(state, frozen, result):
    """Persist only the final, gated selection. Freeze a summary at epoch boundaries."""
    ledger, history = state.active
    ctx = state.context
    ids = [p.parent_asin for p in result.products]
    answer = {"reply": result.reply, "product_asins": ids}
    if ids:
        ctx.last_recommended_asins = ids
    if bundle := result.bundle_estimate:
        ctx.last_bundle_asins = [item.parent_asin for item in bundle.items]
        ctx.last_bundle_final_cents = bundle.final_price_cents
        answer["bundle"] = dict(asins=ctx.last_bundle_asins, final_price_cents=bundle.final_price_cents)
    history.extend([frozen, {"role": "assistant", "content": _json(answer) if ids else result.reply}])
    # The last compacted turn precedes the trigger by KEEP_RECENT turns. Capture its
    # post-tool ledger here so later preference changes cannot rewrite earlier facts.
    if len(history) == 2 * (EPOCH_COMPACT_TRIGGER_TURNS + 1 - EPOCH_KEEP_RECENT_TURNS):
        ctx.boundary_facts = dict(compacted_through_turn=state.turn,
                                  confirmed_preferences=ledger.model_dump(exclude_defaults=True))
    if len(history) <= 2 * EPOCH_COMPACT_TRIGGER_TURNS:
        return
    cut = len(history) - 2 * EPOCH_KEEP_RECENT_TURNS
    previous = ctx.checkpoint or {}
    notes = list(previous.get("rejected_notes", []))
    asins = previous.get("recent_asins", [])
    bundle_summary = previous.get("bundle_summary")
    snippets = []
    for user, reply in zip(history[:cut:2], history[1:cut:2]):
        text = user["content"].partition("\n本轮状态：")[0]
        if snippet := clean_quote(text, 120):
            snippets.append(snippet)
        if reason := rejection_reason(text):
            notes.append(reason)
        if reply["content"].startswith("{"):
            try:
                data = json.loads(reply["content"])
            except ValueError:
                continue
            if isinstance(data, dict) and data.get("product_asins"):
                asins = data["product_asins"]
                bundle_summary = data.get("bundle", bundle_summary)
    # Retain the original brief and the latest decisions without growing indefinitely.
    summary = previous.get("summary_text", "")
    summary = " · ".join(filter(None, [summary, *snippets]))
    if len(summary) > 900:
        summary = summary[:300] + " … " + summary[-590:]
    ctx.checkpoint = dict(
        compacted_through_turn=previous.get("compacted_through_turn", 0) + cut // 2,
        summary_text=summary, confirmed_preferences={},
        rejected_notes=notes[-6:], recent_asins=asins, bundle_summary=bundle_summary,
    )
    ctx.checkpoint.update(ctx.boundary_facts)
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
            turns.append(history[start:i + 1])
            start = None
    return [m for turn in turns[-max_turns:] for m in turn] if max_turns > 0 else []


def compact_tool_payload(tool, data):
    if not isinstance(data, dict) or data.get("compacted") or "error" in data:
        return None
    if tool not in ("search_catalog", "get_product_detail", "estimate_bundle"):
        return None
    rows = [data] if tool == "get_product_detail" else data.get("items")
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        return None
    out = {"compacted": True, "tool": tool, "items": []}
    for row in rows:
        asin = row.get("parent_asin") or row.get("asin")
        if not asin:
            return None
        item = dict(asin=asin, price_usd=row.get("price_usd"))
        if row.get("price_cny") is not None:
            item["price_cny"] = row.get("price_cny")
        if tool == "estimate_bundle":
            item["price_cents"] = row.get("price_cents")
        else:
            path = row.get("categories")
            item.update(rating=row.get("rating", row.get("average_rating")),
                        category=row.get("category") or (path[-1] if isinstance(path, list) and path else None))
        out["items"].append(item)
    if tool == "get_product_detail":
        out["note"] = "已应急折叠详情长文本"
    for field in ("total_candidates", "relaxation_options", "subtotal_cents", "discount_cents",
                  "final_price_cents", "best_coupon_code", "within_budget", "missing_price_asins"):
        if field in data:
            out[field] = data[field]
    return _json(out)


def compact_messages_if_needed(
    messages: list[dict], *, budget_chars: int = 24000, target_chars: int = 16000,
    stats: dict | None = None,
) -> tuple[list[dict], int, int]:
    size = len(_json(messages))
    if size <= budget_chars:
        return messages, 0, 0
    target = min(target_chars, budget_chars)
    result = messages.copy()
    names = {}
    tools = {}
    for i, msg in enumerate(messages[:-2]):
        for call in msg.get("tool_calls", []):
            names[call["id"]] = call["function"]["name"]
        if msg["role"] == "tool" and not msg["content"].startswith(_FOLDED):
            tools[i] = msg.get("name") or names.get(msg.get("tool_call_id"))
    folded, saved = set(), 0
    for mode in ("structured", "placeholder"):
        for i, name in tools.items():
            msg = result[i]
            content = msg["content"]
            if mode == "structured":
                try:
                    data = json.loads(content)
                except ValueError:
                    continue
                if not name and isinstance(data, dict):
                    name = data.get("tool")
                    if "final_price_cents" in data and "within_budget" in data:
                        name = "estimate_bundle"
                    elif "total_candidates" in data:
                        name = "search_catalog"
                    elif "parent_asin" in data and "price_usd" in data:
                        name = "get_product_detail"
                summary = compact_tool_payload(name, data)
            else:
                summary = f"{_FOLDED}{len(messages[i]['content'])} 字符]"
            if not summary or (gain := len(_json(content)) - len(_json(summary))) <= 0:
                continue
            result[i] = {**msg, "content": summary}
            saved += gain
            folded.add(i)
            if stats is not None:
                stats.update(compaction_mode=mode, folded_count=len(folded), saved_chars=saved)
            if size - saved <= target:
                return result, len(folded), saved
    return result, len(folded), saved
