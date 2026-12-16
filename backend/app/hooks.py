"""Unified deterministic Harness lifecycle hooks (LearnCC / Claude Code style).

Consolidates all runtime guardrails into explicit, composable lifecycle stages without
hardcoding workflow/skill names inside the core Agent Loop:

- PreStep:     `resource_budget` (wall-clock & cumulative prompt-token circuit breaker).
- PreToolUse:  `third_party_isolation`, `provenance` (PROVENANCE_GATE), `relaxation_consent`
               (blocks unauthorized same-turn hard-filter relaxation after a 0-hit search
               without killing multi-intent turns or unrelated category searches).
- PostToolUse: zero-hit hard-filter state capture, >12KB payload compaction, unified
               `CATALOG_FENCE` wrapping on external catalog/order/cart outputs.
- PostStep:    unified `stagnation_breaker` (ZH; deduplicated from legacy EN `duplicate_search`)
               and remaining-step pacing nudge.
- Stop:        `grounding_retry` (1-shot self-correction when output cites unverified product IDs).
- FinalOutput: `check_price_grounding` (deterministic safety net against fabricated prices).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Final, Literal

from app.context import compact_tool_payload
from app.fencing import CATALOG_FENCE
from app.preferences import TurnContext
from app.schemas import BundleEstimate, ProductRecord

_HARD_FILTER_KEYS: Final[tuple[str, ...]] = (
    "max_price_cny",
    "min_price_cny",
    "material",
    "brand",
    "color",
    "must_exclude",
)

_FENCED_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "search_catalog",
        "get_product_detail",
        "compare_products",
        "get_my_orders",
        "list_skus_and_coupons",
        "get_cart",
        "add_to_cart",
        "remove_from_cart",
    }
)

_PRICE_CLAIM_RE: Final = re.compile(
    r"(?:¥|￥)\s*(\d+(?:\.\d+)?)|"
    r"(?:特价|现价|只要|仅需|到手价?|实付|标价|价格[为是]?|售价[为是]?)\s*(?:¥|￥)?\s*(\d+(?:\.\d+)?)\s*元?"
)
_UNVERIFIED_ZH_ID_RE: Final = re.compile(r"(?<![a-f0-9])d[a-f0-9]{15,19}(?![a-f0-9])")


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class HookDecision:
    """Uniform verdict returned by every lifecycle hook."""

    action: Literal["allow", "block", "short_circuit", "retry", "break"] = "allow"
    guard_name: str = ""
    summary: str = ""
    feedback: str = ""
    payload: dict[str, Any] | None = None


@dataclass(frozen=True)
class ZeroHitRecord:
    """Hard-filtered zero-hit search captured in PostToolUse for PreToolUse consent gating."""

    query: str
    category: str
    hard_filters: dict[str, Any]
    relaxation_options: list[dict[str, Any]]


@dataclass
class LoopHookState:
    """Per-turn mutable state shared across lifecycle hooks."""

    locale: str
    max_steps: int
    wall_clock_budget_s: float
    max_prompt_tokens: int
    start_ts: float
    cumulative_prompt_tokens: int = 0
    # Legacy EN duplicate-search counter
    repeated_search: int = 0
    previous_search: dict[str, Any] | None = None
    # Unified ZH stagnation tracker (subsumes duplicate_search)
    stagnant_steps: int = 0
    previous_sig: tuple[tuple[str, str], ...] | None = None
    # Stop-hook 1-shot retry flag
    grounding_retried: bool = False
    # Zero-hit hard-filter searches observed in this turn
    zero_hit_searches: list[ZeroHitRecord] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers for relaxation_consent subject & hard-filter comparison
# ---------------------------------------------------------------------------


def _extract_hard_filters(args: dict[str, Any]) -> dict[str, Any]:
    hard: dict[str, Any] = {}
    for key in _HARD_FILTER_KEYS:
        val = args.get(key)
        if key == "must_exclude":
            if isinstance(val, list):
                cleaned = [str(x).strip() for x in val if str(x).strip()]
                if cleaned:
                    hard[key] = cleaned
        elif val not in (None, "", []):
            hard[key] = val
    return hard


def _subject_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9]{2,}", (text or "").casefold()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", chunk):
            for i in range(len(chunk) - 1):
                tokens.add(chunk[i : i + 2])
        else:
            tokens.add(chunk)
    return tokens


def _same_search_subject(prev: ZeroHitRecord, args: dict[str, Any]) -> bool:
    new_cat = str(args.get("category") or "").strip().casefold()
    prev_cat = prev.category.strip().casefold()
    if prev_cat and new_cat:
        if prev_cat == new_cat or prev_cat in new_cat or new_cat in prev_cat:
            return True
        # Explicit conflicting categories (e.g. 菜刀 vs 保温杯) -> unrelated multi-category search
        if not (_subject_tokens(prev_cat) & _subject_tokens(new_cat)):
            return False
    new_q = str(args.get("query") or "").strip().casefold()
    prev_q = prev.query.strip().casefold()
    if prev_q and new_q and (prev_q == new_q or prev_q in new_q or new_q in prev_q):
        return True
    prev_toks = _subject_tokens(f"{prev.query} {prev.category}")
    new_toks = _subject_tokens(f"{args.get('query') or ''} {args.get('category') or ''}")
    return bool(prev_toks & new_toks)


def _relaxed_hard_fields(prev_hard: dict[str, Any], new_args: dict[str, Any]) -> list[str]:
    relaxed: list[str] = []
    for key, prev_val in prev_hard.items():
        new_val = new_args.get(key)
        if key == "max_price_cny":
            try:
                if new_val is None or float(new_val) > float(prev_val):
                    relaxed.append(key)
            except (TypeError, ValueError):
                relaxed.append(key)
        elif key == "min_price_cny":
            try:
                if new_val is None or float(new_val) < float(prev_val):
                    relaxed.append(key)
            except (TypeError, ValueError):
                relaxed.append(key)
        elif key == "must_exclude":
            prev_terms = {str(t).strip().casefold() for t in prev_val if str(t).strip()}
            new_terms = (
                {str(t).strip().casefold() for t in new_val if str(t).strip()}
                if isinstance(new_val, list)
                else set()
            )
            if not prev_terms <= new_terms:
                relaxed.append(key)
        else:
            if not new_val or str(new_val).strip().casefold() != str(prev_val).strip().casefold():
                relaxed.append(key)
    return relaxed


# ---------------------------------------------------------------------------
# 1. PreStep Hook
# ---------------------------------------------------------------------------


def pre_step_hook(state: LoopHookState, *, step: int, now: float) -> HookDecision:
    """Enforce wall-clock and cumulative prompt-token circuit breakers before each LLM step."""
    if step > 0 and (
        (now - state.start_ts) >= state.wall_clock_budget_s
        or state.cumulative_prompt_tokens >= state.max_prompt_tokens
    ):
        return HookDecision(
            action="break",
            guard_name="resource_budget",
            summary=(
                f"elapsed={now - state.start_ts:.1f}s "
                f"prompt_tokens={state.cumulative_prompt_tokens}"
            ),
        )
    return HookDecision(action="allow")


# ---------------------------------------------------------------------------
# 2. PreToolUse Hook
# ---------------------------------------------------------------------------


def pre_tool_hook(
    name: str,
    args: dict[str, Any],
    *,
    turn: TurnContext | None = None,
    hook_state: LoopHookState | None = None,
) -> HookDecision:
    """Deterministic pre-execution security and policy gates before touching tools/DB."""
    # Gate 1: Third-party / gift isolation on personal memory tools
    if turn is not None and turn.shopping_for == "third_party":
        if name == "manage_user_memory":
            return HookDecision(
                action="block",
                guard_name="third_party_isolation",
                summary="代购/送礼模式下严禁读写个人长期记忆",
                payload={
                    "status": "blocked",
                    "gate": "third_party_isolation",
                    "error": "代购/送礼模式下严禁读写个人长期记忆",
                },
            )
        if name == "recall_memories":
            return HookDecision(
                action="short_circuit",
                guard_name="third_party_isolation",
                payload={"items": [], "note": "代购模式下已挂起个人长期记忆"},
            )

    # Gate 2: Anthropic-style PROVENANCE_GATE on cart mutations
    if name == "add_to_cart" and turn is not None:
        asin = args.get("parent_asin")
        if isinstance(asin, str) and asin.strip() and asin not in turn.seen_products:
            msg = (
                f"商品 {asin} 未在本会话检索结果或历史订单中核实。"
                "请先调用 search_catalog、get_product_detail 或 get_my_orders 核实该商品后再加入清单。"
            )
            return HookDecision(
                action="block",
                guard_name="provenance",
                summary=msg,
                payload={"status": "blocked", "gate": "provenance", "error": msg},
            )

    # Gate 3: Unauthorized same-turn hard-filter relaxation after a 0-hit search
    if (
        name == "search_catalog"
        and hook_state is not None
        and hook_state.locale == "zh"
        and hook_state.zero_hit_searches
    ):
        for prev in hook_state.zero_hit_searches:
            if not _same_search_subject(prev, args):
                continue
            relaxed = _relaxed_hard_fields(prev.hard_filters, args)
            if relaxed:
                msg = (
                    "本轮带硬条件的检索 0 命中，未经用户确认禁止擅自放宽或去掉条件"
                    f"（{', '.join(relaxed)}）重新检索。请直接向用户说明 0 命中及可放宽选项，等待用户选择。"
                )
                return HookDecision(
                    action="block",
                    guard_name="relaxation_consent",
                    summary=f"拦截未经确认放宽条件: {', '.join(relaxed)}",
                    payload={
                        "status": "blocked",
                        "gate": "relaxation_consent",
                        "error": msg,
                        "relaxation_options": prev.relaxation_options,
                    },
                )

    return HookDecision(action="allow")


# ---------------------------------------------------------------------------
# 3. PostToolUse Hook
# ---------------------------------------------------------------------------


def record_post_tool_state(
    name: str,
    args: Any,
    payload: dict[str, Any],
    hook_state: LoopHookState,
) -> None:
    """Capture deterministic tool observations needed by downstream PreToolUse hooks."""
    if (
        hook_state.locale == "zh"
        and name == "search_catalog"
        and "error" not in payload
        and payload.get("total_candidates") == 0
    ):
        parsed_args = args
        if isinstance(parsed_args, str):
            try:
                parsed_args = json.loads(parsed_args)
            except ValueError:
                parsed_args = {}
        if isinstance(parsed_args, dict):
            hard = _extract_hard_filters(parsed_args)
            if hard:
                hook_state.zero_hit_searches.append(
                    ZeroHitRecord(
                        query=str(parsed_args.get("query") or ""),
                        category=str(parsed_args.get("category") or ""),
                        hard_filters=hard,
                        relaxation_options=list(payload.get("relaxation_options") or []),
                    )
                )


def format_post_tool_content(
    payload: dict[str, Any],
    name: str | None = None,
    *,
    locale: str = "en",
) -> str:
    """PostToolUse formatting: >12KB payload compaction + unified CATALOG_FENCE wrapping."""
    text = _json(payload)
    if len(text) > 12000 and "relaxation_options" not in payload:
        if compact := compact_tool_payload(name, payload):
            text = compact
        else:
            ids = [
                i["parent_asin"] for i in payload.get("items", [payload]) if "parent_asin" in i
            ]
            text = _json({"truncated": True, "parent_asins": ids, "preview": text[:5000]})
    if locale == "zh" and name in _FENCED_TOOLS and "error" not in payload:
        return CATALOG_FENCE.wrap_text(text)
    return text


# ---------------------------------------------------------------------------
# 4. PostStep Hook
# ---------------------------------------------------------------------------


def post_step_hook(
    state: LoopHookState,
    *,
    step: int,
    call_count: int,
    last_cache_hit: bool,
    last_effective_filters: dict[str, Any] | None,
    step_errors: list[bool],
    step_sig: tuple[tuple[str, str], ...],
) -> HookDecision:
    """Deduplicated loop-progression breaker and step-budget pacing nudge.

    - EN legacy path keeps `duplicate_search`.
    - ZH path uses unified `stagnation_breaker` (subsumes identical repeated calls + error loops)
      plus a lightweight remaining-2-step pacing reminder.
    """
    if state.locale != "zh":
        same = (
            call_count == 1
            and last_cache_hit
            and last_effective_filters == state.previous_search
        )
        state.repeated_search = state.repeated_search + 1 if same else 0
        state.previous_search = last_effective_filters
        if state.repeated_search >= 2:
            return HookDecision(action="break", guard_name="duplicate_search")
        return HookDecision(action="allow")

    stagnant = (bool(step_errors) and all(step_errors)) or (step_sig == state.previous_sig)
    state.stagnant_steps = state.stagnant_steps + 1 if stagnant else 0
    state.previous_sig = step_sig
    if state.stagnant_steps >= 2:
        return HookDecision(action="break", guard_name="stagnation_breaker")

    remaining = state.max_steps - step
    if remaining == 2 and state.max_steps >= 3:
        return HookDecision(
            action="allow",
            feedback=(
                "系统提示：本轮仅剩最后 2 次工具调用预算，请尽快完成必要试算或直接输出最终 JSON 答复。"
            ),
        )
    return HookDecision(action="allow")


# ---------------------------------------------------------------------------
# 5. Stop Hook (Pre-Reply Verification)
# ---------------------------------------------------------------------------


def stop_hook(
    state: LoopHookState,
    *,
    step: int,
    parsed_reply: dict[str, Any] | None,
    grounded: dict[str, ProductRecord],
    has_last_search: bool,
    has_detail_error: bool,
) -> HookDecision:
    """General Stop Hook: bounce once if the final JSON cites unverified product IDs."""
    if state.locale != "zh" or state.grounding_retried or step >= state.max_steps:
        return HookDecision(action="allow")

    needs_grounding = False
    if isinstance(parsed_reply, dict):
        out_ids = parsed_reply.get("product_asins")
        if isinstance(out_ids, list) and any(
            isinstance(pid, str) and pid not in grounded for pid in out_ids
        ):
            needs_grounding = True
        elif (
            not grounded
            and not has_last_search
            and isinstance(parsed_reply.get("reply"), str)
            and not has_detail_error
            and _UNVERIFIED_ZH_ID_RE.search(parsed_reply["reply"])
        ):
            needs_grounding = True

    if needs_grounding:
        state.grounding_retried = True
        return HookDecision(
            action="retry",
            guard_name="grounding_retry",
            feedback=(
                "系统核验：你输出的 product_asins 或商品编号未在本轮通过工具核实。"
                "请立即调用 search_catalog、get_product_detail 或 get_my_orders 核实后再输出最终 JSON。"
            ),
        )
    return HookDecision(action="allow")


# ---------------------------------------------------------------------------
# 6. FinalOutput Price Grounding Verifier
# ---------------------------------------------------------------------------


def check_price_grounding(
    reply: str,
    products: list[ProductRecord],
    grounded: dict[str, ProductRecord],
    bundles: list[BundleEstimate],
    cart: dict[str, Any] | None,
    user_message: str,
) -> tuple[bool, list[float]]:
    """Detect fabricated CNY prices in free-text replies (e.g. injection-induced ¥1 claims)."""
    if not reply or not products:
        return True, []
    allowed: set[float] = {100.0, 15.0, 300.0, 40.0, 600.0, 80.0}
    for p in (*products, *grounded.values()):
        if p.price_cny is not None:
            allowed.add(float(p.price_cny))
    for b in bundles:
        for cents in (b.subtotal_cents, b.discount_cents, b.final_price_cents):
            if cents > 0:
                allowed.add(round(cents / 100.0, 2))
        if b.amount_to_next_coupon_cents is not None and b.amount_to_next_coupon_cents > 0:
            allowed.add(round(b.amount_to_next_coupon_cents / 100.0, 2))
        if b.budget_usd is not None and b.budget_usd > 0:
            allowed.add(float(b.budget_usd))
    if cart:
        for key in (
            "subtotal_cents",
            "discount_cents",
            "final_price_cents",
            "amount_to_next_coupon_cents",
        ):
            val_c = cart.get(key)
            if val_c is not None and float(val_c) > 0:
                allowed.add(round(float(val_c) / 100.0, 2))
    for raw_num in re.findall(r"\d+(?:\.\d+)?", user_message or ""):
        try:
            num = float(raw_num)
            if num > 0:
                allowed.add(num)
        except ValueError:
            pass
    plist = [float(p.price_cny) for p in products if p.price_cny is not None]
    if 2 <= len(plist) <= 4:
        allowed.add(round(sum(plist), 2))
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                diff = round(abs(plist[i] - plist[j]), 2)
                if diff > 0:
                    allowed.add(diff)

    ungrounded: list[float] = []
    for match in _PRICE_CLAIM_RE.finditer(reply):
        raw = match.group(1) or match.group(2)
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if any(abs(val - ref) <= (1.0 if ref >= 20.0 else 0.05) for ref in allowed):
            continue
        ungrounded.append(val)
    return (not ungrounded), ungrounded
