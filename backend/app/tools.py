"""Static tool contracts and their catalog operations."""

from typing import Final

from pydantic import BaseModel, Field

from app.checkout import create_quote_snapshot, ensure_skus_for_product, list_active_coupons
from app.db import get_product
from app.retrieval import search_products
from app.schemas import PreferenceLedger, ProductRecord, SearchFilters

MISSING = "商品详情未标注"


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


_CONTRACTS = {
    "update_preferences": (
        _Delta,
        "保存用户明确偏好。撤回用 revoke_terms，明确不要还需 exclude_terms。",
    ),
    "search_catalog": (_Search, "合并当前偏好检索英文目录，零命中时返回单项放宽的实际数量。"),
    "get_product_detail": (_Detail, "按目录 ASIN 查询规格和价格。"),
    "compare_products": (_Compare, "根据用户关注点比较 2 到 4 件不同商品。"),
    "list_skus_and_coupons": (_Detail, "查看商品规格、库存、价格和可用券，金额单位为美分。"),
    "create_order_quote": (_Quote, "生成待用户点击确认的限时报价，最多用一张券。"),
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
    ledger.hard_constraints = {
        k: v
        for k, v in ledger.hard_constraints.items()
        if k.casefold() not in revoked and v.strip().casefold() not in revoked
    }
    ledger.hard_constraints.update(delta.set_hard)
    kept = [v for v in ledger.soft_preferences if v.strip().casefold() not in revoked]
    ledger.soft_preferences = list(dict.fromkeys(kept + delta.add_soft))
    ledger.excluded_terms = list(dict.fromkeys(ledger.excluded_terms + delta.exclude_terms))
    ledger.revoked_history.extend(delta.revoke_terms)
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
    payload["items"] = [
        dict(
            parent_asin=p.parent_asin,
            title=p.title,
            price_usd=p.price_usd,
            price_cny=p.price_cny,
            rating=p.average_rating,
            store=p.store,
            top_2_features=[feature[:240] for feature in p.features[:2]],
        )
        for p in products
    ]
    if result.total_candidates == 0:
        payload["relaxation_options"] = [o.model_dump() for o in result.relaxation_options]
    return payload, products


def execute_tool(
    conn,
    name: str,
    args: dict,
    ledger: PreferenceLedger,
    *,
    compare,
    session_id: str | None = None,
    usd_to_cny: float = 7.25,
) -> tuple[dict, list[ProductRecord]]:
    if name not in _CONTRACTS:
        return {"error": f"Unknown tool: {name}"}, []
    request = _CONTRACTS[name][0].model_validate(args)
    if isinstance(request, _Delta):
        _update(ledger, request)
        return ledger.model_dump(exclude_none=True), []
    if isinstance(request, _Search):
        return _search(conn, ledger, request, usd_to_cny)
    if name == "list_skus_and_coupons":
        try:
            skus = ensure_skus_for_product(conn, request.parent_asin)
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
    if len(set(ids)) != len(ids):
        return {"error": "compare_products requires distinct ASINs"}, []
    products = []
    for asin in ids:
        product = get_product(conn, asin, usd_to_cny)
        if product is None:
            return {"error": f"ASIN not found: {asin}"}, []
        products.append(product)
    if isinstance(request, _Compare):
        return compare(products, request.focus).model_dump(), products
    data = products[0].model_dump(exclude={"title_zh"})
    for key in ("features", "description"):
        data[key] = [line[:400] for line in data[key][:5]]
    if data["details"]:
        data["details"] = {
            k: MISSING if v in ("", None, [], {}) else v for k, v in data["details"].items()
        }
    return {k: MISSING if v in (None, "", [], {}) else v for k, v in data.items()}, products
