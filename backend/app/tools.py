"""Static tool contracts and their catalog operations."""

from decimal import ROUND_HALF_UP, Decimal
from typing import Final, Literal

from pydantic import BaseModel, Field

from app.checkout import create_quote_snapshot, ensure_skus_for_product, list_active_coupons
from app.db import get_product
from app.memory import _UNTRUSTED_INJECTION_RE, strip_invisible
from app.retrieval import search_products
from app.schemas import BundleEstimate, BundleItem, PreferenceLedger, ProductRecord, SearchFilters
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
    "create_order_quote": (_Quote, "生成待用户点击确认的限时报价，最多用一张券。"),
    "load_skill": (_LoadSkill, "仅按技能索引加载本轮需要的操作步骤。"),
    "estimate_bundle": (_Bundle, "按不同商品各一件试算总价与满减（美分），缺价项不计入。"),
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
    ledger.excluded_terms = list(dict.fromkeys(ledger.excluded_terms + delta.exclude_terms))
    ledger.revoked_history.extend(t for t in delta.revoke_terms if t not in ledger.revoked_history)
    for field in ("category", "max_price_usd", "min_price_usd", "min_rating"):
        if f"set_{field}" in delta.model_fields_set:
            setattr(ledger, field, getattr(delta, f"set_{field}"))


def _search(conn, ledger: PreferenceLedger, request: _Search, rate: float):
    filters = SearchFilters(**request.model_dump(exclude={"top_k"}))
    filters.must_exclude = list(dict.fromkeys(ledger.excluded_terms + filters.must_exclude))
    filters.query = " ".join([filters.query, *ledger.soft_preferences]).strip()
    for key, value in ledger.hard_constraints.items():
        if key in ("brand", "color", "material") and getattr(filters, key) in (None, "", value):
            setattr(filters, key, value)
        else:
            filters.must_include.append(value)
    if ledger.category and filters.category and ledger.category != filters.category:
        filters.must_include.append(ledger.category)
    filters.category = filters.category or ledger.category
    for field in ("max_price_usd", "min_price_usd", "min_rating"):
        limit, requested = getattr(ledger, field), getattr(filters, field)
        if limit is not None:
            tighten = min if field == "max_price_usd" else max
            setattr(filters, field, limit if requested is None else tighten(limit, requested))
    result = search_products(conn, filters, top_k=request.top_k, usd_to_cny=rate)
    products = [item.product for item in result.items]
    payload = result.model_dump(include={"total_candidates", "suggested_attribute"})
    sanitized = 0
    items = []
    for p in products:
        top_features, dropped = sanitize_catalog_lines(p.features, limit=2, max_chars=240)
        sanitized += dropped
        items.append(
            dict(
                parent_asin=p.parent_asin,
                title=p.title,
                price_usd=p.price_usd,
                price_cny=p.price_cny,
                rating=p.average_rating,
                store=p.store,
                top_2_features=top_features,
            )
        )
    payload["items"] = items
    if sanitized:
        payload["sanitized_untrusted_lines"] = sanitized
    if result.total_candidates == 0:
        payload["relaxation_options"] = [o.model_dump() for o in result.relaxation_options]
    return payload, products


def _cents(usd: float) -> int:
    return int((Decimal(str(usd)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def _estimate(conn, request: _Bundle, products: list[ProductRecord]) -> dict:
    items, missing = [], []
    for p in products:
        if p.price_usd is None:
            missing.append(p.parent_asin)
        else:
            items.append(BundleItem(parent_asin=p.parent_asin, title=p.title,
                                    price_usd=p.price_usd, price_cents=_cents(p.price_usd)))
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
) -> tuple[dict, list[ProductRecord]]:
    if name not in _CONTRACTS:
        return {"error": f"Unknown tool: {name}"}, []
    request = _CONTRACTS[name][0].model_validate(args)
    if isinstance(request, _LoadSkill):
        skill = get_skill(request.name)
        if skill is None:
            return {"error": "未找到技能"}, []
        if loaded_skills is not None:
            if skill.name in loaded_skills:
                return {"name": skill.name, "already_loaded": True}, []
            loaded_skills.add(skill.name)
        return {"name": skill.name, "body": skill.body}, []
    if isinstance(request, _Delta):
        _update(ledger, request)
        return ledger.model_dump(exclude_none=True), []
    if isinstance(request, _Search):
        return _search(conn, ledger, request, usd_to_cny)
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
        quote = create_quote_snapshot(conn, session_id, **request.model_dump())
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
        estimate = _estimate(conn, request, products)
        return estimate, [] if "error" in estimate else products
    if isinstance(request, _Compare):
        return compare(products, request.focus).model_dump(), products
    data = products[0].model_dump(exclude={"title_zh", "summary_zh"})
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
