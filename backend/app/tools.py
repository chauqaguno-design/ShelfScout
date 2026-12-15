"""Static tool contracts and their catalog operations."""

from decimal import ROUND_HALF_UP, Decimal
from typing import Final, Literal

from pydantic import BaseModel, Field

from app.checkout import create_quote_snapshot, ensure_skus_for_product, list_active_coupons
from app.constraints import canonical_term, normalize, validate_candidate, record_rejection
from app.db import (
    DEFAULT_USER_ID, detect_catalog_locale, get_product, list_user_memories,
    retract_user_memory, upsert_user_memory,
)
from app.preferences import (
    TurnContext,
    filters_for,
    item_preferences,
    mark_cleared,
    search_conflict,
    verify_relaxation_quote,
    weakened,
)
from app.memory import (
    _UNTRUSTED_INJECTION_RE,
    strip_invisible,
    validate_and_normalize_memory,
    verify_memory_quote,
)
from app.retrieval import search_products
from app.schemas import BundleEstimate, BundleItem, PreferenceLedger, ProductRecord, SearchFilters, TraceStep
from app.skills import get_skill

MISSING = "商品详情未标注"


def sanitize_catalog_lines(lines: list[str], *, limit: int, max_chars: int) -> tuple[list[str], int]:
    """Strip suspected prompt-injection instruction lines from untrusted catalog text."""
    clean: list[str] = []
    removed = 0
    for line in lines:
        line = strip_invisible(line)
        if _UNTRUSTED_INJECTION_RE.search(line):
            removed += 1
            continue
        if len(clean) < limit:
            clean.append(line[:max_chars])
    return clean, removed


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
    name: Literal["planning-goals", "purchase-research"]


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
    "create_order_quote": (_Quote, "为单件商品生成待用户点击确认的限时报价，最多用一张券（仅限单品；多品类组合请用 estimate_bundle，切勿对组合中的单件调用此工具）。"),
    "load_skill": (_LoadSkill, "仅按技能索引加载本轮需要的操作步骤。"),
    "estimate_bundle": (_Bundle, "按不同商品各一件试算总价与满减（美分），缺价项不计入。"),
}


class _DeltaZh(BaseModel, extra="forbid", allow_inf_nan=False):
    set_category: str | None = None
    clear_category: bool = False
    set_hard: dict[str, str] = {}
    add_soft: list[str] = []
    exclude_terms: list[str] = []
    revoke_terms: list[str] = []
    set_max_price_cny: float | None = None
    set_min_price_cny: float | None = None
    set_bundle_budget_cny: float | None = None
    user_authorization_quote: str | None = None


class _MemoryOpZh(BaseModel, extra="forbid"):
    action: Literal["set", "retract"]
    key: Literal[
        "usual_size",
        "usual_shoe_size",
        "preferred_color",
        "excluded_material",
        "typical_max_budget_cny",
        "preferred_brand",
    ]
    value: str | None = None
    source_quote: str


class _SearchZh(BaseModel, extra="forbid", allow_inf_nan=False):
    query: str = ""
    must_include: list[str] = Field(default_factory=list)
    must_exclude: list[str] = Field(default_factory=list)
    category: str | None = None
    brand: str | None = None
    material: str | None = None
    color: str | None = None
    min_price_cny: float | None = None
    max_price_cny: float | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class _BundleZh(BaseModel, extra="forbid", allow_inf_nan=False):
    parent_asins: list[str] = Field(min_length=1, max_length=5)
    budget_cny: float | None = Field(default=None, ge=0)
    coupon_code: str | None = None


_CONTRACTS_ZH = {
    "update_preferences": (
        _DeltaZh,
        "更新当前会话偏好（金额单位为人民币元 CNY）。若要放宽预算、切换品类或撤销排除/旧条件，必须提供 user_authorization_quote（逐字摘录本轮用户原话，严禁编造）。"
        "多品类凑单请用 set_bundle_budget_cny 写总预算、并用 clear_category=true 清空单一品类。",
    ),
    "manage_user_memory": (
        _MemoryOpZh,
        "写入或撤回用户跨会话长期记忆（仅限用户明确要求记住/以后/平时/忘掉长期偏好且非代购场景）。必须提供本轮用户原话的逐字子串 source_quote。",
    ),
    "search_catalog": (_SearchZh, "合并当前偏好检索中文淘宝商品库（BGE-M3+分词混合检索，金额单位为人民币元），零命中时返回单项放宽的实际数量。"),
    "get_product_detail": (_Detail, "按商品 ID 查询中文详情、规格属性（property_kvs）和人民币价格。"),
    "compare_products": (_Compare, "根据用户关注点比较 2 到 4 件不同商品。"),
    "list_skus_and_coupons": (_Detail, "查看商品规格、库存、价格和可用人民币满减券，金额单位为分（100分=1元）。"),
    "create_order_quote": (_Quote, "为单件商品生成待用户点击确认的限时报价，最多用一张券（仅限单品；多品类组合请用 estimate_bundle，切勿对组合中的单件调用此工具）。"),
    "load_skill": (_LoadSkill, "仅按技能索引加载本轮需要的操作步骤。"),
    "estimate_bundle": (_BundleZh, "按不同商品各一件试算人民币总价与满减（金额单位为分，budget_cny 为元）。"),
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
    """Rename internal *_usd keys to *_cny for Chinese tool/trace payloads."""
    renamed = {}
    for k, v in data.items():
        nk = {"max_price_usd": "max_price_cny", "min_price_usd": "min_price_cny",
              "bundle_budget_usd": "bundle_budget_cny"}.get(k, k)
        if nk == "cleared_fields" and isinstance(v, list):
            v = [{"max_price_usd": "max_price_cny", "min_price_usd": "min_price_cny"}.get(x, x) for x in v]
        renamed[nk] = v
    return renamed


def _normalize_zh_args(name: str, args: dict) -> tuple[dict, dict]:
    """Map CNY tool arguments into internal fields and extract M9.5 authorization metadata."""
    if not isinstance(args, dict):
        return args, {}
    out = dict(args)
    meta: dict = {}
    if name == "update_preferences":
        if "user_authorization_quote" in out:
            meta["auth_quote"] = out.pop("user_authorization_quote")
        if "clear_category" in out:
            meta["clear_category"] = bool(out.pop("clear_category"))
        if "set_bundle_budget_cny" in out:
            meta["bundle_budget"] = out.pop("set_bundle_budget_cny")
        if "set_max_price_cny" in out:
            out["set_max_price_usd"] = out.pop("set_max_price_cny")
        if "set_min_price_cny" in out:
            out["set_min_price_usd"] = out.pop("set_min_price_cny")
        if isinstance(out.get("revoke_terms"), list):
            out["revoke_terms"] = [
                {"max_price_cny": "max_price_usd", "min_price_cny": "min_price_usd",
                 "bundle_budget_cny": "bundle_budget_usd"}.get(str(t).strip(), t)
                for t in out["revoke_terms"]
            ]
    elif name == "search_catalog":
        if "max_price_cny" in out:
            out["max_price_usd"] = out.pop("max_price_cny")
        if "min_price_cny" in out:
            out["min_price_usd"] = out.pop("min_price_cny")
    elif name == "estimate_bundle":
        if "budget_cny" in out:
            out["budget_usd"] = out.pop("budget_cny")
    return out, meta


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
    payload = {
        "error": f"变更 {field} 会放宽硬条件，请先征得用户同意",
        "code": "CONSENT_REQUIRED",
        "field": field,
    }
    if options:
        payload["clarification_options"] = options[:3]
    return payload, []


def _clarification_options(
    field: str, before: PreferenceLedger, after: PreferenceLedger, defaults: dict, *, locale: str
) -> list[str]:
    """Generate 2-3 clickable, self-authorizing Chinese clarification options."""
    if locale != "zh":
        return []
    opts: list[str] = []
    default_b = defaults.get("typical_max_budget_cny")
    if field in ("max_price_usd", "bundle_budget_usd"):
        if default_b is not None:
            opts.append(f"预算恢复到 {float(default_b):g} 元")
        after_b = getattr(after, field, None)
        before_b = getattr(before, field, None)
        if after_b is not None and (default_b is None or float(after_b) != float(default_b)):
            opts.append(f"预算放宽到 {float(after_b):g} 元")
        if before_b is not None:
            opts.append(f"继续按 {float(before_b):g} 元以内")
        opts.append("预算不限")
    elif field == "category":
        if after.category:
            if default_b is not None and before.max_price_usd is not None and before.max_price_usd < float(default_b):
                opts.append(f"改挑{after.category}，预算 {float(default_b):g} 元")
            opts.append(f"改挑{after.category}")
        if before.category:
            opts.append(f"继续看{before.category}")
    elif field in ("excluded_terms", "excluded_material"):
        removed = list(set(before.excluded_terms) - set(after.excluded_terms))
        term = removed[0] if removed else defaults.get("excluded_material", "")
        if term:
            opts.extend([f"本次取消排除{term}", f"忘掉长期避开{term}偏好", f"继续保留排除{term}"])
    else:
        label = {"material": "材质", "color": "颜色", "brand": "品牌", "min_rating": "评分"}.get(field, field)
        opts.extend([f"去掉{label}限制", f"保留当前{label}要求"])
    return [o for o in dict.fromkeys(opts) if 1 <= len(o) <= 24][:3]


def _apply_delta(ledger, request, turn, standalone, zh_meta: dict | None = None):
    zh_meta = zh_meta or {}
    proposed = ledger.model_copy(deep=True)
    if ledger.bundle_parts:
        # Per-item categories belong on searches, never on the entire outfit.
        request.set_category = None
        if request.set_max_price_usd == ledger.bundle_budget_usd:
            request = _Delta.model_validate(request.model_dump(
                exclude_unset=True, exclude={"set_max_price_usd"}))
    if zh_meta.get("clear_category"):
        proposed.category = None
        proposed.bundle_parts = []
    if (bb := zh_meta.get("bundle_budget")) is not None:
        proposed.bundle_budget_usd = float(bb)
        proposed.category = None
        if request.set_max_price_usd == proposed.bundle_budget_usd:
            request = _Delta.model_validate(request.model_dump(
                exclude_unset=True, exclude={"set_max_price_usd"}))
    # When switching to a brand-new single-item category in zh mode, clear stale bundle mode
    # and drop stale item-scoped hard constraints (e.g. "纯棉" from a previous hat search).
    old_cat = ledger.category
    if turn.locale == "zh" and request.set_category and zh_meta.get("bundle_budget") is None:
        proposed.bundle_budget_usd = None
        proposed.bundle_parts = []
    if (
        turn.locale == "zh"
        and request.set_category
        and old_cat
        and normalize(request.set_category) != normalize(old_cat)
    ):
        for stale_key in ("material", "color", "feature", "brand"):
            if stale_key not in request.set_hard and (old_val := proposed.hard_constraints.pop(stale_key, None)):
                if old_val not in proposed.revoked_history:
                    proposed.revoked_history.append(old_val)
    _update(proposed, request)
    # In zh mode, clearing an exclusion or relaxing budget via quote overrides default.
    auth_quote = zh_meta.get("auth_quote")
    before, defaults, _ = turn.resolve(ledger)
    if turn.locale == "zh":
        bkey = turn.budget_key
        if bkey in defaults and proposed.max_price_usd is not None and proposed.max_price_usd > float(defaults[bkey]):
            if verify_relaxation_quote(auth_quote, turn.user_message, conflict="max_price_usd", new_budget=proposed.max_price_usd):
                mark_cleared(proposed, "max_price_usd", False)
        if bkey in defaults and "set_max_price_usd" in request.model_fields_set and request.set_max_price_usd is None:
            if verify_relaxation_quote(auth_quote, turn.user_message, conflict="max_price_usd", new_budget=None):
                mark_cleared(proposed, "max_price_usd", True)
        mat_default = defaults.get("excluded_material")
        if mat_default and (
            canonical_term(mat_default) in map(canonical_term, request.revoke_terms)
            or canonical_term(mat_default) in map(canonical_term, request.set_hard.values())
        ):
            if verify_relaxation_quote(auth_quote, turn.user_message, conflict="excluded_material"):
                mark_cleared(proposed, "excluded_material", True)
    after = turn.resolve(proposed)[0]
    # Direct ledger edits have no model turn. Apply explicit revocations only to
    # the comparison copy, so a rejected delta never leaves a partial edit.
    if standalone and request.revoke_terms:
        revoked = {canonical_term(t) for t in request.revoke_terms}
        before.excluded_terms = [t for t in before.excluded_terms if canonical_term(t) not in revoked]
        if before.category and normalize(before.category) in revoked:
            before.category = None
    if conflict := weakened(before, after):
        new_b = getattr(after, conflict, None) if conflict in ("max_price_usd", "bundle_budget_usd") else None
        if not (
            turn.locale == "zh"
            and verify_relaxation_quote(auth_quote, turn.user_message, conflict=conflict, new_budget=new_b)
        ):
            mem_ctx = turn.memories if turn.shopping_for == "self" else {}
            opts = _clarification_options(conflict, before, after, mem_ctx, locale=turn.locale)
            return _blocked(conflict, opts)
    material = defaults.get("excluded_material")
    if (material and canonical_term(material) in map(canonical_term, request.revoke_terms)
            and canonical_term(material) not in map(canonical_term, request.exclude_terms)):
        mat_ok = turn.locale == "zh" and verify_relaxation_quote(auth_quote, turn.user_message, conflict="excluded_material")
        if not standalone and not mat_ok:
            mem_ctx = turn.memories if turn.shopping_for == "self" else {}
            opts = _clarification_options("excluded_material", before, after, mem_ctx, locale=turn.locale)
            return _blocked("excluded_material", opts)
        mark_cleared(proposed, "excluded_material", True)
    if set(map(canonical_term, after.hard_constraints.values())) & set(
        map(canonical_term, after.excluded_terms)
    ):
        return _blocked("excluded_terms")
    # Echoing a default must not turn it into an independent session preference.
    bkey = turn.budget_key
    if bkey in defaults and defaults[bkey] == proposed.max_price_usd:
        proposed.max_price_usd = None
    if material and material not in ledger.excluded_terms and material in proposed.excluded_terms:
        proposed.excluded_terms.remove(material)
    for key in PreferenceLedger.model_fields:
        setattr(ledger, key, getattr(proposed, key))
    out = ledger.model_dump(exclude_none=True)
    return (_zh_display_keys(out) if turn.locale == "zh" else out), []


def _search(conn, ledger, request, rate, turn, event, retriever, reranker):
    effective, applied, overridden = turn.resolve(ledger)
    effective = item_preferences(effective, request)
    if conflict := search_conflict(effective, request):
        return _blocked(conflict)
    filters = filters_for(effective, request)
    eff_dump = filters.model_dump(exclude_defaults=True)
    event.effective_filters = _zh_display_keys(eff_dump) if turn.locale == "zh" else eff_dump
    key = (filters.model_dump_json(), request.top_k)
    if key in turn.searches:
        event.cache_hit = True
        result, event.rejected = turn.searches[key]
    else:
        result = search_products(conn, filters, top_k=request.top_k, usd_to_cny=rate,
                                 rejected=event.rejected, retriever=retriever, reranker=reranker)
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
        top_features, dropped = sanitize_catalog_lines(p.features, limit=4 if p.currency == "CNY" else 2, max_chars=240)
        sanitized += dropped
        if p.currency == "CNY":
            items.append(
                dict(
                    parent_asin=p.parent_asin,
                    title=p.title,
                    price_cny=p.price_cny,
                    category=" > ".join(p.categories[-2:]) if p.categories else None,
                    brand=p.details.get("品牌") or None,
                    store=p.store,
                    specs=top_features,
                )
            )
        else:
            items.append(
                dict(
                    parent_asin=p.parent_asin,
                    title=p.title,
                    price_usd=p.price_usd,
                    price_cny=p.price_cny,
                    rating=p.average_rating,
                    category=p.categories[-1] if p.categories else None,
                    store=p.store,
                    top_2_features=top_features,
                )
            )
    payload.update(items=items, applied_memory_defaults=applied,
                   overridden_memory_keys=overridden, shopping_for=turn.shopping_for)
    if sanitized:
        payload["sanitized_untrusted_lines"] = sanitized
    if result.total_candidates == 0:
        payload["relaxation_options"] = [
            o.model_dump(exclude={"sample_asins"}) for o in result.relaxation_options
        ]
    return payload, products


def _cents(usd: float) -> int:
    return int((Decimal(str(usd)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def _estimate(conn, request: _Bundle, products: list[ProductRecord]) -> dict:
    items, missing = [], []
    for p in products:
        price = p.catalog_price
        if price is None:
            missing.append(p.parent_asin)
        else:
            items.append(BundleItem(parent_asin=p.parent_asin, title=p.title,
                                    price_usd=price, price_cents=_cents(price)))
    subtotal = sum(i.price_cents for i in items)
    coupons = list_active_coupons(conn)
    eligible = [c for c in coupons if c.min_spend_cents <= subtotal]
    if request.coupon_code is not None:
        best = next((c for c in eligible if c.coupon_code == request.coupon_code), None)
        if not best:
            return {"error": "优惠券不可用或未达到最低消费金额"}
    else:
        best = max(eligible, key=lambda c: c.discount_cents, default=None)
    discount = min(best.discount_cents, subtotal) if best else 0
    final = subtotal - discount
    # Active coupons are ordered by ascending threshold and then code.
    higher = next((c for c in coupons if c.min_spend_cents > subtotal
                   and c.discount_cents > discount), None)
    budget = request.budget_usd
    return BundleEstimate(
        items=items, missing_price_asins=missing, subtotal_cents=subtotal,
        best_coupon_code=best.coupon_code if best else None, discount_cents=discount,
        final_price_cents=final, budget_usd=budget,
        within_budget=final <= _cents(budget) if budget is not None else None,
        next_coupon_code=higher.coupon_code if higher else None,
        amount_to_next_coupon_cents=higher.min_spend_cents - subtotal if higher else None,
    ).model_dump()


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
) -> tuple[dict, list[ProductRecord]]:
    # Identity is bound by the server, never taken from the model's arguments.
    if turn is not None:
        user_id = turn.user_id
    if name == "manage_user_memory":
        req_mem = _MemoryOpZh.model_validate(args)
        if turn is None:
            return {"error": "Missing turn context for memory update", "code": "MEMORY_POLICY_BLOCKED"}, []
        if turn.shopping_for == "third_party":
            return {"error": "代购/送礼模式下严禁读写个人长期记忆", "code": "THIRD_PARTY_ISOLATION"}, []
        if err := verify_memory_quote(req_mem.source_quote, turn.user_message, action=req_mem.action):
            return {"error": err, "code": "MEMORY_POLICY_BLOCKED"}, []
        origin = dict(source="explicit", source_quote=req_mem.source_quote,
                      source_session_id=session_id, user_id=user_id)
        if req_mem.action == "retract":
            changed = retract_user_memory(conn, req_mem.key, **origin)
            turn.memories.pop(req_mem.key, None)
            return {"ok": True, "action": "retract", "key": req_mem.key, "changed": bool(changed)}, []
        if req_mem.value is None or not str(req_mem.value).strip():
            return {"error": "action=set 时必须提供 value", "code": "INVALID_VALUE"}, []
        key, val = validate_and_normalize_memory(req_mem.key, str(req_mem.value), locale="zh")
        fact = upsert_user_memory(conn, key, val, **origin)
        turn.memories[key] = val
        return {"ok": True, "action": "set", "fact": fact.model_dump()}, []

    if name not in _CONTRACTS:
        return {"error": f"Unknown tool: {name}"}, []
    locale = turn.locale if turn is not None else detect_catalog_locale(conn)
    norm_args, zh_meta = _normalize_zh_args(name, args) if locale == "zh" else (args, {})
    request = _CONTRACTS[name][0].model_validate(norm_args)
    if isinstance(request, _LoadSkill):
        skill = get_skill(request.name)
        if skill is None:
            return {"error": "未找到技能"}, []
        if loaded_skills is not None:
            if skill.name in loaded_skills:
                return {"name": skill.name, "already_loaded": True}, []
            loaded_skills.add(skill.name)
        body = skill.body
        if locale == "zh" and skill.name == "planning-goals":
            body = (
                "1. 把场景拆成 2–4 个不同品类（中文品类词）。多品类组合向 update_preferences 写入总预算（set_bundle_budget_cny）、通用排除词（exclude_terms）并设 clear_category=true；严禁把单一或拼接品类写进 set_category。可在单步内并行调用多个 search_catalog（建议 top_k=8 以覆盖不同价位方便凑单）分别检索各子品类并遵守排除项。\n"
                "2. 选出 2–4 件真实有标价的商品，立即调用 estimate_bundle(parent_asins, budget_cny)，换款后重新试算。禁止心算总价或满减门槛，组合试算阶段无需调用 list_skus_and_coupons，更切勿调用单品 create_order_quote。\n"
                "3. 逐件说明用途及真实人民币价格（¥）。按试算结果列出小计、最优可用满减券（满100减15 / 满300减40 / 满600减80）、券后价和是否超预算。\n"
                "4. 引导用户在右侧「选购清单」选定规格和数量后点击「生成合并报价」，必须由用户本人确认下单，严禁代下单或声称已下单。"
            )
        return {"name": skill.name, "body": body}, []
    standalone = turn is None and session_id is None
    if isinstance(request, (_Delta, _Search)) and turn is None:
        turn = TurnContext(
            memories={m.key: m.value for m in list_user_memories(conn, user_id=user_id)},
            locale=locale, user_id=user_id,
        )
    if isinstance(request, _Delta):
        return _apply_delta(ledger, request, turn, standalone, zh_meta=zh_meta)
    if isinstance(request, _Search):
        return _search(conn, ledger, request, usd_to_cny, turn,
                       event or TraceStep(step=0, kind="tool_call", name=name), retriever, reranker)
    if name == "list_skus_and_coupons":
        try:
            skus = ensure_skus_for_product(conn, request.parent_asin, category_aware=category_skus)
        except ValueError as exc:
            return {"error": str(exc)}, []
        return {
            "skus": [s.model_dump() for s in skus],
            "coupons": [c.model_dump() for c in list_active_coupons(conn)],
        }, []
    if isinstance(request, _Quote):
        if not session_id:
            return {"error": "Missing session_id"}, []
        if locale == "zh" and ledger.bundle_budget_usd is not None:
            return {
                "error": "当前为多品类组合试算模式，create_order_quote 仅支持单件商品报价；请使用 estimate_bundle 试算整套总价与满减，并引导用户在右侧选购清单生成合并报价。",
                "code": "USE_ESTIMATE_BUNDLE",
            }, []
        if turn is not None:
            row = conn.execute("SELECT parent_asin FROM skus WHERE sku_id=?", (request.sku_id,)).fetchone()
            if row:
                product = get_product(conn, row[0], usd_to_cny)
                verdict = validate_candidate(product, filters_for(turn.resolve(ledger)[0]))
                if verdict.status != "PASS":
                    if event:
                        record_rejection(event.rejected, row[0], verdict)
                    return _blocked("quote")
        quote = create_quote_snapshot(conn, session_id, user_id=user_id, **request.model_dump())
        return quote.model_dump(), []

    ids = [request.parent_asin] if isinstance(request, _Detail) else request.parent_asins
    if isinstance(request, _Compare) and len(set(ids)) != len(ids):
        return {"error": "compare_products requires distinct ASINs"}, []
    products = []
    for asin in dict.fromkeys(ids):
        product = get_product(conn, asin, usd_to_cny)
        if product is None:
            return {"error": f"ASIN not found: {asin}"}, []
        products.append(product)
    if isinstance(request, _Bundle):
        if ledger.bundle_budget_usd is not None:
            if request.budget_usd is not None and request.budget_usd > ledger.bundle_budget_usd:
                return _blocked("bundle_budget_usd")
            if request.budget_usd is None:
                request.budget_usd = ledger.bundle_budget_usd
        estimate = _estimate(conn, request, products)
        return estimate, [] if "error" in estimate else products
    if isinstance(request, _Compare):
        if turn is not None:
            filters = filters_for(turn.resolve(ledger)[0])
            for product in products:
                verdict = validate_candidate(product, filters)
                if verdict.status != "PASS":
                    if event:
                        record_rejection(event.rejected, product.parent_asin, verdict)
                    return _blocked("compare")
        return compare(products, request.focus).model_dump(), products
    data = products[0].model_dump(exclude={"title_zh", "summary_zh"})
    if products[0].currency == "CNY":
        data.pop("price_usd", None)
        data.pop("average_rating", None)
        data.pop("rating_number", None)
    sanitized = 0
    for key in ("features", "description"):
        data[key], dropped = sanitize_catalog_lines(data[key], limit=5, max_chars=400)
        sanitized += dropped
    if data["details"]:
        data["details"] = {
            k: MISSING if v in ("", None, [], {}) else v for k, v in data["details"].items()
        }
    out = {k: MISSING if v in (None, "", [], {}) else v for k, v in data.items()}
    if sanitized:
        out["sanitized_untrusted_lines"] = sanitized
    return out, products
