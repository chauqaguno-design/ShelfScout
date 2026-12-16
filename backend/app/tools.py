"""Static tool contracts and StorefrontBackend-backed catalog/cart/memory operations.

M10 Chinese flagship toolset (`TOOL_SCHEMAS_ZH`):
- Tears down rigid PreferenceLedger / update_preferences & Chinese quote-regex gates.
- Uses open-category instant search filters (`search_catalog`) + standing constraint exclusions.
- Adds native Cart operations (`get_cart`, `add_to_cart`, `remove_from_cart`) with Anthropic-style
  PROVENANCE_GATE + real order history lookup (`get_my_orders`) for re-ordering.
- Adds open 3-category memory (`manage_user_memory` + Tier-2 `recall_memories`) guarded by
  deterministic PII/injection MemoryWriteFilter & third-party isolation.
- Wraps all external catalog/order data through unified `CATALOG_FENCE`.
- Keeps legacy EN `TOOL_SCHEMAS` (8 tools) intact for M0-M8 compatibility.
"""

from __future__ import annotations

from typing import Any, Final, Literal

from pydantic import BaseModel, Field, field_validator

from app.constraints import canonical_term, normalize, record_rejection, validate_candidate
from app.db import (
    DEFAULT_USER_ID,
    detect_catalog_locale,
    list_user_memories,
    retract_user_memory,
    upsert_user_memory,
)
from app.fencing import CATALOG_FENCE
from app.hooks import LoopHookState, pre_tool_hook
from app.memory import (
    MemoryWriteRejected,
    match_memory_facts,
    normalize_memory_key,
    validate_open_memory,
)
from app.preferences import (
    TurnContext,
    filters_for,
    item_preferences,
    mark_cleared,
    search_conflict,
    weakened,
)
from app.retrieval import search_products
from app.schemas import (
    MemoryCategory,
    PreferenceLedger,
    ProductRecord,
    SearchFilters,
    TraceStep,
)
from app.skills import SKILL_NAMES, get_skill
from app.storefront import LocalSQLiteStorefront

MISSING = "商品详情未标注"

READ_ONLY_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "search_catalog",
        "get_product_detail",
        "get_cart",
        "get_my_orders",
        "recall_memories",
    }
)


def sanitize_catalog_lines(
    lines: list[str], *, limit: int, max_chars: int
) -> tuple[list[str], int]:
    """Delegate untrusted catalog line sanitization to the unified CATALOG_FENCE."""
    return CATALOG_FENCE.sanitize_lines(lines, limit=limit, max_chars=max_chars)


# ---------------------------------------------------------------------------
# Legacy EN Tool Contracts (M0-M8 compatibility)
# ---------------------------------------------------------------------------


class _Delta(BaseModel, extra="forbid", allow_inf_nan=False):
    set_category: str | None = None
    set_hard: dict[str, str] = {}
    add_soft: list[str] = []
    exclude_terms: list[str] = []
    revoke_terms: list[str] = []
    set_max_price_usd: float | None = None
    set_min_price_usd: float | None = None
    set_min_rating: float | None = None


class _Search(SearchFilters, extra="forbid", allow_inf_nan=False):
    top_k: int = Field(default=5, ge=1, le=10)


class _Detail(BaseModel, extra="forbid"):
    parent_asin: str


class _Compare(BaseModel, extra="forbid"):
    parent_asins: list[str] = Field(min_length=2, max_length=4)
    focus: str


class _Quote(BaseModel, extra="forbid"):
    sku_id: str
    quantity: int = Field(default=1, ge=1, strict=True)
    coupon_code: str | None = None


class _LoadSkill(BaseModel, extra="forbid"):
    name: str = Field(
        description="按需加载的磁盘技能名称",
        json_schema_extra={"enum": list(SKILL_NAMES)},
    )

    @field_validator("name")
    @classmethod
    def _validate_skill_name(cls, value: str) -> str:
        if value not in SKILL_NAMES:
            raise ValueError(f"Unknown skill: {value}")
        return value


class _Bundle(BaseModel, extra="forbid", allow_inf_nan=False):
    parent_asins: list[str] = Field(min_length=1, max_length=5)
    budget_usd: float | None = Field(default=None, ge=0)
    coupon_code: str | None = None


_CONTRACTS = {
    "update_preferences": (
        _Delta,
        "保存用户明确偏好。改说‘不限/随便’时用 revoke_terms 取消旧词；"
        "凡说‘不要 X / 排除 X / 不要 X 了’必须把 X 放入 exclude_terms（若旧偏好含 X 则同时放入 revoke_terms）。",
    ),
    "search_catalog": (_Search, "合并当前偏好检索英文目录，零命中时返回单项放宽的实际数量。"),
    "get_product_detail": (_Detail, "按目录 ASIN 查询规格和价格。"),
    "compare_products": (_Compare, "根据用户关注点比较 2 到 4 件不同商品。"),
    "list_skus_and_coupons": (_Detail, "查看商品规格、库存、价格和可用券，金额单位为美分。"),
    "create_order_quote": (
        _Quote,
        "为单件商品生成待用户点击确认的限时报价，最多用一张券（仅限单品；多品类组合请用 estimate_bundle，切勿对组合中的单件调用此工具）。",
    ),
    "load_skill": (_LoadSkill, "仅按技能索引加载本轮需要的操作步骤。"),
    "estimate_bundle": (_Bundle, "按不同商品各一件试算总价与满减（美分），缺价项不计入。"),
}


# ---------------------------------------------------------------------------
# M10 Chinese Open-Category Tool Contracts (zero update_preferences, zero quote regex)
# ---------------------------------------------------------------------------


class _SearchZh(BaseModel, extra="forbid", allow_inf_nan=False):
    query: str = ""
    min_price_cny: float | None = Field(
        default=None,
        ge=0,
        description="价格下限（人民币元）。仅当用户明确提出最低价要求时填写；未提时留空（null）。",
    )
    max_price_cny: float | None = Field(
        default=None,
        ge=0,
        description="价格上限（人民币元）。仅当用户明确提出预算上限时填写；用户未提预算时必须留空（null），严禁自行臆造上限。",
    )
    must_include: list[str] = Field(default_factory=list)
    must_exclude: list[str] = Field(
        default_factory=list,
        description="必须排除的材质/成分简短核心词根（如 ['真皮'] 或 ['蔗糖','香精']，避免过长修饰词导致漏排）",
    )
    category: str | None = None
    brand: str | None = None
    material: str | None = None
    color: str | None = None
    bypass_long_term_exclusions: bool = False
    top_k: int = Field(default=5, ge=1, le=10)


class _BundleZh(BaseModel, extra="forbid", allow_inf_nan=False):
    parent_asins: list[str] = Field(min_length=1, max_length=5)
    budget_cny: float | None = Field(default=None, ge=0)
    coupon_code: str | None = None


class _MemoryOpZh(BaseModel, extra="forbid"):
    action: Literal["set", "retract"]
    key: str = Field(
        min_length=2,
        max_length=64,
        description="开放语义键（snake_case，如 shoe_sizing / avoid_leather / skin_type / current_project）",
    )
    value: str | None = Field(
        default=None,
        max_length=200,
        description="脱离当前对话也能独立读懂的自然语言事实（action=set 时必填）",
    )
    category: MemoryCategory | None = Field(
        default=None,
        description=(
            "constraint（仅跨品类材质/成分/过敏红线，严禁把鞋码/衣码/版型归为 constraint）"
            " | preference（尺码/风格/品牌等软偏好）"
            " | context（家庭背景/肤质/正在筹备的企划 current_project）"
        ),
    )
    exclude_terms: list[str] = Field(
        default_factory=list,
        description=(
            "仅当 category=constraint 且属于跨品类材质/成分排除红线时填简短词根"
            "（如 ['真皮'] 或 ['蔗糖','香精']）；鞋码/衣码/版型切勿填此字段"
        ),
    )


class _RecallMem(BaseModel, extra="forbid"):
    query: str = Field(default="", max_length=120)


class _EmptyArgs(BaseModel, extra="forbid"):
    pass


class _CartAdd(BaseModel, extra="forbid"):
    parent_asin: str
    quantity: int = Field(default=1, ge=1, le=10, strict=True)


class _CartRemove(BaseModel, extra="forbid"):
    parent_asin: str


class _OrdersQuery(BaseModel, extra="forbid"):
    limit: int = Field(default=5, ge=1, le=10)


_CONTRACTS_ZH = {
    "search_catalog": (
        _SearchZh,
        "直接检索中文淘宝全品类商品库（BGE-M3 + 分词两级 RRF，金额单位为人民币元）。"
        "预算、品类、材质均为可选参数，用户未提预算直接开搜；自购时默认自动合并长期 constraint 排除词，"
        "零命中时自动返回单项放宽精确计数。",
    ),
    "get_product_detail": (_Detail, "按商品 ID 查询中文详情、规格属性与人民币价格。"),
    "compare_products": (_Compare, "调用无工具隔离对比子代理，按关注点横向比较 2 到 4 件商品。"),
    "estimate_bundle": (
        _BundleZh,
        "按整数分精确试算多件商品组合小计、最优满减券与券后到手价（budget_cny 为元）。",
    ),
    "get_cart": (_EmptyArgs, "查看当前会话购物车/选购清单明细、小计、最优满减券及凑单差额。"),
    "add_to_cart": (
        _CartAdd,
        "将本会话已核实（查过目录或历史订单出现过）的商品加入右侧购物车/选购清单；未查证 ID 会被来源门禁拦截。",
    ),
    "remove_from_cart": (_CartRemove, "从当前购物车/选购清单移除指定商品。"),
    "get_my_orders": (
        _OrdersQuery,
        "查询当前用户的真实历史模拟订单及商品明细，便于回答已买记录或直接复购加购物车。",
    ),
    "list_skus_and_coupons": (
        _Detail,
        "查看商品规格、实时库存、价格和可用人民币满减券（金额单位为分，100分=¥1）。",
    ),
    "create_order_quote": (
        _Quote,
        "为单件商品生成 180 秒限时报价单，必须由用户点击确认才下单（多品组合请用 estimate_bundle / 购物车）。",
    ),
    "load_skill": (_LoadSkill, "按技能索引按需加载本轮需要的复杂任务步骤（如多品类凑单或深度研究）。"),
    "manage_user_memory": (
        _MemoryOpZh,
        "保存或撤回跨会话长期记忆（仅限自购态）。采用开放语义 key/value + 3 分类（constraint/preference/context）；"
        "严禁保存单次临时预算、手机号/卡号/证件号或代购对象偏好。",
    ),
    "recall_memories": (
        _RecallMem,
        "按关键词检索用户归档的 Tier-2 长期记忆（当历史偏好或背景未完全出现在本轮动态画像中时按需调用）。",
    ),
}


class _FrozenDict(dict):
    def __deepcopy__(self, memo):
        return self

    def _immutable(self, *args, **kwargs):
        raise TypeError("Static tool schema")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable


def _freeze(value):
    if isinstance(value, dict):
        return _FrozenDict({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


TOOL_SCHEMAS: Final = tuple(
    _freeze(
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": model.model_json_schema(),
            },
        }
    )
    for name, (model, description) in _CONTRACTS.items()
)

TOOL_SCHEMAS_ZH: Final = tuple(
    _freeze(
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": model.model_json_schema(),
            },
        }
    )
    for name, (model, description) in _CONTRACTS_ZH.items()
)


def _zh_display_keys(data: dict) -> dict:
    renamed = {}
    for k, v in data.items():
        nk = {
            "max_price_usd": "max_price_cny",
            "min_price_usd": "min_price_cny",
            "bundle_budget_usd": "bundle_budget_cny",
        }.get(k, k)
        renamed[nk] = v
    return renamed


# ---------------------------------------------------------------------------
# Legacy EN Ledger Helpers (kept strictly for EN locale tests)
# ---------------------------------------------------------------------------


def _update(ledger: PreferenceLedger, delta: _Delta) -> None:
    revoked = {term.strip().casefold() for term in delta.revoke_terms}
    if ledger.category and ledger.category.strip().casefold() in revoked:
        ledger.category = None
    ledger.hard_constraints = {
        k: v
        for k, v in ledger.hard_constraints.items()
        if k.casefold() not in revoked and v.strip().casefold() not in revoked
    }
    ledger.hard_constraints.update(delta.set_hard)
    kept = [v for v in ledger.soft_preferences if v.strip().casefold() not in revoked]
    ledger.soft_preferences = list(dict.fromkeys(kept + delta.add_soft))
    kept = [v for v in ledger.excluded_terms if v.strip().casefold() not in revoked]
    ledger.excluded_terms = list(dict.fromkeys(kept + delta.exclude_terms))
    ledger.revoked_history.extend(t for t in delta.revoke_terms if t not in ledger.revoked_history)
    for field in ("category", "max_price_usd", "min_price_usd", "min_rating"):
        if field in revoked or f"set_{field}" in delta.model_fields_set:
            value = getattr(delta, f"set_{field}")
            setattr(ledger, field, value)
            if field != "category":
                mark_cleared(ledger, field, value is None)


def _blocked(field, options: list[str] | None = None):
    payload: dict[str, Any] = {
        "error": f"变更 {field} 会放宽硬条件，请先征得用户同意",
        "code": "CONSENT_REQUIRED",
        "field": field,
    }
    if options:
        payload["clarification_options"] = options[:3]
    return payload, []


def _held(gate: str, message: str) -> tuple[dict[str, Any], list[ProductRecord]]:
    return {"status": "blocked", "gate": gate, "error": message}, []


def _apply_delta_en(ledger: PreferenceLedger, request: _Delta, turn: TurnContext, standalone: bool):
    proposed = ledger.model_copy(deep=True)
    if ledger.bundle_parts:
        request.set_category = None
        if request.set_max_price_usd == ledger.bundle_budget_usd:
            request = _Delta.model_validate(
                request.model_dump(exclude_unset=True, exclude={"set_max_price_usd"})
            )
    _update(proposed, request)
    before, defaults, _ = turn.resolve(ledger)
    after = turn.resolve(proposed)[0]
    if standalone and request.revoke_terms:
        revoked = {canonical_term(t) for t in request.revoke_terms}
        before.excluded_terms = [
            t for t in before.excluded_terms if canonical_term(t) not in revoked
        ]
        if before.category and normalize(before.category) in revoked:
            before.category = None
    if conflict := weakened(before, after):
        return _blocked(conflict)
    material = defaults.get("excluded_material")
    if (
        material
        and canonical_term(material) in map(canonical_term, request.revoke_terms)
        and canonical_term(material) not in map(canonical_term, request.exclude_terms)
    ):
        if not standalone:
            return _blocked("excluded_material")
        mark_cleared(proposed, "excluded_material", True)
    if set(map(canonical_term, after.hard_constraints.values())) & set(
        map(canonical_term, after.excluded_terms)
    ):
        return _blocked("excluded_terms")
    bkey = turn.budget_key
    if bkey in defaults and defaults[bkey] == proposed.max_price_usd:
        proposed.max_price_usd = None
    if material and material not in ledger.excluded_terms and material in proposed.excluded_terms:
        proposed.excluded_terms.remove(material)
    for key in PreferenceLedger.model_fields:
        setattr(ledger, key, getattr(proposed, key))
    return ledger.model_dump(exclude_none=True), []


# ---------------------------------------------------------------------------
# Search Handlers (M10 ZH open-category vs EN legacy)
# ---------------------------------------------------------------------------


def _search_zh(
    storefront: LocalSQLiteStorefront,
    request: _SearchZh,
    turn: TurnContext,
    event: TraceStep,
    *,
    isolated: bool = False,
) -> tuple[dict[str, Any], list[ProductRecord]]:
    applied: dict[str, Any] = {}
    overridden: list[str] = []
    merged_exclude = list(dict.fromkeys(t.strip() for t in request.must_exclude if t.strip()))
    if turn.shopping_for == "self":
        for term in turn.constraint_exclusions():
            explicitly_wanted = any(
                canonical_term(v) == canonical_term(term)
                for v in (request.material or "", *request.must_include)
                if v
            )
            if request.bypass_long_term_exclusions or explicitly_wanted:
                overridden.append(term)
            else:
                if term not in merged_exclude:
                    merged_exclude.append(term)
                applied[f"constraint:{term}"] = term

    filters = SearchFilters(
        query=request.query,
        min_price_usd=request.min_price_cny,
        max_price_usd=request.max_price_cny,
        must_include=list(dict.fromkeys(request.must_include)),
        must_exclude=merged_exclude,
        category=request.category,
        brand=request.brand,
        material=request.material,
        color=request.color,
    )
    eff_dump = _zh_display_keys(filters.model_dump(exclude_defaults=True))
    event.effective_filters = eff_dump
    turn.last_search_filters = eff_dump

    cache_key = (filters.model_dump_json(), request.top_k)
    if cache_key in turn.searches:
        event.cache_hit = True
        result, event.rejected = turn.searches[cache_key]
    else:
        if isinstance(storefront, LocalSQLiteStorefront):
            rerank_usages: list[Any] = []
            result = storefront.search_products(
                filters,
                top_k=request.top_k,
                rejected=event.rejected,
                isolated=isolated,
                search_fn=search_products,
                rerank_usage_out=rerank_usages,
            )
            if rerank_usages:
                event.usage = rerank_usages[0]
        else:
            result = storefront.search_products(
                filters, top_k=request.top_k, rejected=event.rejected
            )
        turn.searches[cache_key] = result, event.rejected

    event.eligible_count = result.eligible_count
    event.total_candidates = result.total_candidates
    event.retrieval_mode = result.retrieval_mode
    event.degraded_reason = result.degraded_reason
    event.stage_ms = {} if event.cache_hit else result.stage_ms

    products = [item.product for item in result.items]
    payload: dict[str, Any] = result.model_dump(include={"total_candidates", "suggested_attribute"})
    sanitized = 0
    items = []
    for p in products:
        clean_title, t_hits = CATALOG_FENCE.sanitize_text(p.title, max_chars=160)
        clean_store, s_hits = CATALOG_FENCE.sanitize_text(p.store, max_chars=80)
        top_features, f_hits = CATALOG_FENCE.sanitize_lines(p.features, limit=4, max_chars=240)
        brand_raw = str(p.details.get("品牌") or "")
        clean_brand, b_hits = CATALOG_FENCE.sanitize_text(brand_raw, max_chars=60)
        sanitized += t_hits + s_hits + f_hits + b_hits
        items.append(
            dict(
                parent_asin=p.parent_asin,
                title=clean_title,
                price_cny=p.price_cny,
                category=" > ".join(p.categories[-2:]) if p.categories else None,
                brand=clean_brand or None,
                store=clean_store,
                specs=top_features,
            )
        )
    payload.update(
        items=items,
        applied_memory_defaults=applied,
        overridden_memory_keys=overridden,
        shopping_for=turn.shopping_for,
    )
    if sanitized:
        payload["sanitized_untrusted_lines"] = sanitized
    if result.total_candidates == 0:
        payload["relaxation_options"] = [
            o.model_dump(exclude={"sample_asins"}) for o in result.relaxation_options
        ]
    return payload, products


def _search_en(
    storefront: LocalSQLiteStorefront,
    ledger: PreferenceLedger,
    request: _Search,
    turn: TurnContext,
    event: TraceStep,
    *,
    isolated: bool = False,
) -> tuple[dict[str, Any], list[ProductRecord]]:
    effective, applied, overridden = turn.resolve(ledger)
    effective = item_preferences(effective, request)
    if conflict := search_conflict(effective, request):
        return _blocked(conflict)
    filters = filters_for(effective, request)
    event.effective_filters = filters.model_dump(exclude_defaults=True)
    key = (filters.model_dump_json(), request.top_k)
    if key in turn.searches:
        event.cache_hit = True
        result, event.rejected = turn.searches[key]
    else:
        if isinstance(storefront, LocalSQLiteStorefront):
            rerank_usages: list[Any] = []
            result = storefront.search_products(
                filters,
                top_k=request.top_k,
                rejected=event.rejected,
                isolated=isolated,
                search_fn=search_products,
                rerank_usage_out=rerank_usages,
            )
            if rerank_usages:
                event.usage = rerank_usages[0]
        else:
            result = storefront.search_products(
                filters, top_k=request.top_k, rejected=event.rejected
            )
        turn.searches[key] = result, event.rejected
    event.eligible_count = result.eligible_count
    event.total_candidates = result.total_candidates
    event.retrieval_mode = result.retrieval_mode
    event.degraded_reason = result.degraded_reason
    event.stage_ms = {} if event.cache_hit else result.stage_ms
    products = [item.product for item in result.items]
    payload = result.model_dump(include={"total_candidates", "suggested_attribute"})
    sanitized = 0
    items = []
    for p in products:
        clean_title, th = CATALOG_FENCE.sanitize_text(p.title, max_chars=180)
        top_features, dropped = CATALOG_FENCE.sanitize_lines(p.features, limit=2, max_chars=240)
        sanitized += th + dropped
        items.append(
            dict(
                parent_asin=p.parent_asin,
                title=clean_title,
                price_usd=p.price_usd,
                price_cny=p.price_cny,
                rating=p.average_rating,
                category=p.categories[-1] if p.categories else None,
                store=p.store,
                top_2_features=top_features,
            )
        )
    payload.update(
        items=items,
        applied_memory_defaults=applied,
        overridden_memory_keys=overridden,
        shopping_for=turn.shopping_for,
    )
    if sanitized:
        payload["sanitized_untrusted_lines"] = sanitized
    if result.total_candidates == 0:
        payload["relaxation_options"] = [
            o.model_dump(exclude={"sample_asins"}) for o in result.relaxation_options
        ]
    return payload, products


# ---------------------------------------------------------------------------
# Unified Tool Dispatcher
# ---------------------------------------------------------------------------


def execute_tool(
    conn,
    name: str,
    args: dict,
    ledger: PreferenceLedger,
    *,
    compare,
    loaded_skills: set[str] | None = None,
    session_id: str | None = None,
    usd_to_cny: float = 7.25,
    category_skus: bool = False,
    turn: TurnContext | None = None,
    user_id: str = DEFAULT_USER_ID,
    event: TraceStep | None = None,
    retriever=None,
    reranker=None,
    storefront: LocalSQLiteStorefront | None = None,
    isolated_read: bool = False,
    hook_state: LoopHookState | None = None,
) -> tuple[dict[str, Any], list[ProductRecord]]:
    # Identity is bound strictly by server context, never accepted from LLM arguments.
    if turn is not None:
        user_id = turn.user_id
    locale = turn.locale if turn is not None else (
        storefront.locale if storefront is not None else detect_catalog_locale(conn)
    )
    sf = storefront or LocalSQLiteStorefront(
        conn,
        usd_to_cny=usd_to_cny,
        category_skus=category_skus,
        retriever=retriever,
        reranker=reranker,
        locale=locale,
    )

    # ----- Unified PreToolUse Hooks (third-party isolation, provenance, relaxation consent) -----
    if isinstance(args, dict):
        pre = pre_tool_hook(name, args, turn=turn, hook_state=hook_state)
        if pre.action in ("block", "short_circuit") and pre.payload is not None:
            return pre.payload, []

    # ----- M10 Open 3-Category Memory Tools -----
    if name == "manage_user_memory":
        req_mem = _MemoryOpZh.model_validate(args)
        if req_mem.action == "retract":
            norm_key = normalize_memory_key(req_mem.key)
            changed = retract_user_memory(
                conn,
                norm_key,
                source="explicit",
                source_session_id=session_id,
                user_id=user_id,
            )
            if turn is not None:
                turn.memories.pop(norm_key, None)
                turn.memory_facts = [m for m in turn.memory_facts if m.key != norm_key]
            return {"ok": True, "action": "retract", "key": norm_key, "changed": bool(changed)}, []
        if req_mem.value is None or not str(req_mem.value).strip():
            return {"error": "action=set 时必须提供 value", "code": "INVALID_VALUE"}, []
        try:
            key, val, cat, excl = validate_open_memory(
                req_mem.key,
                str(req_mem.value),
                category=req_mem.category,
                exclude_terms=req_mem.exclude_terms,
            )
        except MemoryWriteRejected as exc:
            return _held("memory_write_filter", str(exc))
        except ValueError as exc:
            return {"error": str(exc), "code": "INVALID_MEMORY"}, []
        fact = upsert_user_memory(
            conn,
            key,
            val,
            source="explicit",
            category=cat,
            exclude_terms=excl,
            source_session_id=session_id,
            user_id=user_id,
        )
        if turn is not None and fact is not None:
            turn.memories[key] = val
            turn.memory_facts = [m for m in turn.memory_facts if m.key != key] + [fact]
        return {"ok": True, "action": "set", "fact": fact.model_dump() if fact else None}, []

    if name == "recall_memories":
        req_rec = _RecallMem.model_validate(args)
        with sf._read_conn(isolated=isolated_read) as rconn:
            all_facts = list_user_memories(rconn, user_id=user_id)
        hits = match_memory_facts(all_facts, req_rec.query)
        return {
            "items": [
                {
                    "key": m.key,
                    "value": m.value,
                    "category": m.category,
                    "exclude_terms": m.exclude_terms,
                }
                for m in hits[:10]
            ]
        }, []

    # ----- M10 Native Cart Tools (with Anthropic PROVENANCE_GATE) -----
    if name == "get_cart":
        _EmptyArgs.model_validate(args)
        if not session_id:
            return {"error": "Missing session_id"}, []
        return sf.get_cart(session_id, user_id=user_id, isolated=isolated_read), []

    if name == "add_to_cart":
        req_add = _CartAdd.model_validate(args)
        if not session_id:
            return {"error": "Missing session_id"}, []
        product = sf.get_product(req_add.parent_asin)
        if product is None:
            return {"error": f"ASIN not found: {req_add.parent_asin}"}, []
        try:
            cart = sf.add_to_cart(
                session_id, req_add.parent_asin, quantity=req_add.quantity, user_id=user_id
            )
        except ValueError as exc:
            return _held("cart_cap", str(exc))
        return {"ok": True, "added_asin": req_add.parent_asin, "cart": cart}, [product]

    if name == "remove_from_cart":
        req_rm = _CartRemove.model_validate(args)
        if not session_id:
            return {"error": "Missing session_id"}, []
        cart = sf.remove_from_cart(session_id, req_rm.parent_asin, user_id=user_id)
        return {"ok": True, "removed_asin": req_rm.parent_asin, "cart": cart}, []

    # ----- M10 Real Order History & Re-Order Lookup -----
    if name == "get_my_orders":
        req_ord = _OrdersQuery.model_validate(args)
        orders = sf.list_user_orders(user_id, limit=req_ord.limit, isolated=isolated_read)
        found_products: list[ProductRecord] = []
        serialized = []
        for order in orders:
            lines = []
            for item in order.items:
                p = sf.get_product(item.parent_asin, isolated=isolated_read)
                title = p.title if p else item.parent_asin
                clean_title, _ = CATALOG_FENCE.sanitize_text(title, max_chars=100)
                if p:
                    found_products.append(p)
                if turn is not None and item.parent_asin:
                    turn.seen_products.add(item.parent_asin)
                lines.append(
                    {
                        "parent_asin": item.parent_asin,
                        "title": clean_title,
                        "sku_id": item.sku_id,
                        "quantity": item.quantity,
                        "unit_price_cny": round(item.unit_price_cents / 100, 2),
                    }
                )
            serialized.append(
                {
                    "order_id": order.order_id,
                    "created_at": order.created_at,
                    "status": order.status,
                    "coupon_code": order.coupon_code,
                    "final_price_cny": round(order.final_price_cents / 100, 2),
                    "items": lines,
                }
            )
        return {"orders": serialized, "total": len(serialized)}, found_products

    # ----- Shared / Locale-Specific Contracts -----
    active_contracts = _CONTRACTS_ZH if locale == "zh" else _CONTRACTS
    if name not in active_contracts:
        return {"error": f"Unknown tool: {name}"}, []

    request = active_contracts[name][0].model_validate(args)

    if isinstance(request, _LoadSkill):
        skill = get_skill(request.name)
        if skill is None:
            return {"error": "未找到技能"}, []
        if loaded_skills is not None:
            if skill.name in loaded_skills:
                return {"name": skill.name, "already_loaded": True}, []
            loaded_skills.add(skill.name)
        return {"name": skill.name, "body": skill.render(locale)}, []

    standalone = turn is None and session_id is None
    if turn is None and isinstance(request, (_Delta, _Search, _SearchZh)):
        facts = list_user_memories(conn, user_id=user_id)
        turn = TurnContext(
            memories={m.key: m.value for m in facts},
            memory_facts=facts,
            locale=locale,
            user_id=user_id,
        )

    if isinstance(request, _Delta):
        return _apply_delta_en(ledger, request, turn, standalone)

    if isinstance(request, _SearchZh):
        return _search_zh(
            sf,
            request,
            turn,
            event or TraceStep(step=0, kind="tool_call", name=name),
            isolated=isolated_read,
        )

    if isinstance(request, _Search):
        return _search_en(
            sf,
            ledger,
            request,
            turn,
            event or TraceStep(step=0, kind="tool_call", name=name),
            isolated=isolated_read,
        )

    if name == "list_skus_and_coupons":
        try:
            skus, coupons = sf.list_skus_and_coupons(request.parent_asin, isolated=isolated_read)
        except ValueError as exc:
            return {"error": str(exc)}, []
        return {
            "skus": [s.model_dump() for s in skus],
            "coupons": [c.model_dump() for c in coupons],
        }, []

    if isinstance(request, _Quote):
        if not session_id:
            return {"error": "Missing session_id"}, []
        if locale != "zh" and turn is not None:
            row = conn.execute(
                "SELECT parent_asin FROM skus WHERE sku_id=?", (request.sku_id,)
            ).fetchone()
            if row:
                product = sf.get_product(row[0])
                verdict = validate_candidate(product, filters_for(turn.resolve(ledger)[0]))
                if verdict.status != "PASS":
                    if event:
                        record_rejection(event.rejected, row[0], verdict)
                    return _blocked("quote")
        quote = sf.create_order_quote(
            session_id,
            user_id=user_id,
            sku_id=request.sku_id,
            quantity=request.quantity,
            coupon_code=request.coupon_code,
        )
        return quote.model_dump(), []

    ids = [request.parent_asin] if isinstance(request, _Detail) else request.parent_asins
    if isinstance(request, _Compare) and len(set(ids)) != len(ids):
        return {"error": "compare_products requires distinct ASINs"}, []
    products: list[ProductRecord] = []
    for asin in dict.fromkeys(ids):
        product = sf.get_product(asin, isolated=isolated_read)
        if product is None:
            return {"error": f"ASIN not found: {asin}"}, []
        products.append(product)

    if isinstance(request, (_Bundle, _BundleZh)):
        budget = request.budget_cny if isinstance(request, _BundleZh) else request.budget_usd
        if locale != "zh" and ledger.bundle_budget_usd is not None:
            if budget is not None and budget > ledger.bundle_budget_usd:
                return _blocked("bundle_budget_usd")
            if budget is None:
                budget = ledger.bundle_budget_usd
        estimate = sf.estimate_bundle(products, budget=budget, coupon_code=request.coupon_code)
        return estimate, [] if "error" in estimate else products

    if isinstance(request, _Compare):
        if locale != "zh" and turn is not None:
            filters = filters_for(turn.resolve(ledger)[0])
            for product in products:
                verdict = validate_candidate(product, filters)
                if verdict.status != "PASS":
                    if event:
                        record_rejection(event.rejected, product.parent_asin, verdict)
                    return _blocked("compare")
        return compare(products, request.focus).model_dump(), products

    # get_product_detail — sanitize EVERY external text field through CATALOG_FENCE.
    data = products[0].model_dump(exclude={"title_zh", "summary_zh"})
    if products[0].currency == "CNY":
        data.pop("price_usd", None)
        data.pop("average_rating", None)
        data.pop("rating_number", None)
    sanitized = 0
    title_cap = 240 if products[0].currency == "CNY" else 12000
    data["title"], th = CATALOG_FENCE.sanitize_text(str(data.get("title", "")), max_chars=title_cap)
    data["store"], sh = CATALOG_FENCE.sanitize_text(str(data.get("store", "")), max_chars=80)
    sanitized += th + sh
    for key in ("features", "description"):
        data[key], dropped = CATALOG_FENCE.sanitize_lines(data[key], limit=5, max_chars=400)
        sanitized += dropped
    if data["details"]:
        clean_det, dh = CATALOG_FENCE.sanitize_value(data["details"], max_str=240)
        sanitized += dh
        data["details"] = {
            k: MISSING if v in ("", None, [], {}) else v for k, v in clean_det.items()
        }
    out = {k: MISSING if v in (None, "", [], {}) else v for k, v in data.items()}
    if sanitized:
        out["sanitized_untrusted_lines"] = sanitized
    return out, products
