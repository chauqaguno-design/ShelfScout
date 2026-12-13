"""Frozen turn inputs and emergency-only compaction for the shopping lead."""

import json
import re

from app.db import get_product, list_user_memories
from app.schemas import MemoryFact, PreferenceLedger
from app.tools import sanitize_catalog_lines

_ID = re.compile(r"(?<![A-Za-z0-9_-])[A-Z0-9][A-Z0-9_-]{6,20}(?![A-Za-z0-9_-])")
_FOLDED = "[已应急折叠旧工具结果：原长 "


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_turn_state_snapshot(
    ledger: PreferenceLedger, memories: list[MemoryFact], recent_asins: dict[str, list[str]],
    pending_quote_id: str | None = None, *, third_party: bool = False,
) -> str:
    state = {
        "preferences": ledger.model_dump(exclude_defaults=True),
        "recent_search": recent_asins.get("recent_search", []),
        "recent_compare": recent_asins.get("recent_compare", []),
        "pending_quote_id": pending_quote_id,
    }
    if third_party:
        state["memory_mode"] = "suspended_third_party"
    else:
        state["long_term_memories"] = {m.key: m.value for m in sorted(memories, key=lambda m: m.key)}
    return _json(state)


def prepare_turn(conn, session_id, message, ledger, recent, rate, third_party, history):
    candidates = dict.fromkeys(c for c in _ID.findall(message) if any(x.isdigit() for x in c))
    grounded, hints = {}, []
    for asin in list(candidates)[:4]:
        if product := get_product(conn, asin, rate):
            grounded[asin] = product
            titles, _ = sanitize_catalog_lines([product.title], limit=1, max_chars=120)
            hints.append(dict(parent_asin=asin, title="".join(titles), price_usd=product.price_usd,
                              price_cny=product.price_cny))
    pending = conn.execute(
        """SELECT quote_id FROM quote_snapshots WHERE session_id=? AND status='PENDING'
           AND julianday(expires_at)>julianday('now') ORDER BY rowid DESC LIMIT 1""", (session_id,)
    ).fetchone()
    memories = [] if third_party else list_user_memories(conn)
    if history or third_party or memories or recent or pending or hints or ledger != PreferenceLedger():
        snapshot = build_turn_state_snapshot(
            ledger, memories, recent, pending[0] if pending else None, third_party=third_party
        )
        message += "\n本轮状态：" + snapshot
        if hints:
            message += "\n目录精确命中：" + _json(hints)
    return {"role": "user", "content": message}, grounded


def select_recent_turns(history: list[dict], max_turns: int = 6) -> list[dict]:
    turns, start = [], None
    for i, msg in enumerate(history):
        if msg["role"] == "user":
            start = i
        elif start is not None and msg["role"] == "assistant" and not msg.get("tool_calls"):
            turns.append(history[start:i + 1])
            start = None
    return [m for turn in turns[-max_turns:] for m in turn] if max_turns > 0 else []


def compact_messages_if_needed(
    messages: list[dict], *, budget_chars: int = 24000,
) -> tuple[list[dict], int, int]:
    excess = len(_json(messages)) - budget_chars
    if excess <= 0:
        return messages, 0, 0
    result = messages.copy()
    folded = saved = 0
    for i, msg in enumerate(messages[:-2]):
        if msg["role"] != "tool" or msg["content"].startswith(_FOLDED):
            continue
        summary = f"{_FOLDED}{len(msg['content'])} 字符]"
        gain = len(_json(msg["content"])) - len(_json(summary))
        if gain <= 0:
            continue
        result[i] = {**msg, "content": summary}
        saved += gain
        folded += 1
        if saved >= excess:
            break
    return result, folded, saved
