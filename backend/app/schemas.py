from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator


class ProductRecord(BaseModel):
    parent_asin: str
    title: str
    title_zh: str | None = None
    summary_zh: str | None = None
    currency: Literal["USD", "CNY"] = "USD"
    price_usd: float | None = None
    price_cny: float | None = None
    image_url: str = ""
    store: str = ""
    categories: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    description: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    average_rating: float | None = None
    rating_number: int = 0

    @property
    def catalog_price(self) -> float | None:
        return self.price_cny if self.currency == "CNY" else self.price_usd


class CatalogCoverageStats(BaseModel):
    total_products: int
    with_price: int
    with_rating: int
    with_store: int
    with_features: int
    with_description: int
    with_details: int
    price_min_usd: float | None = None
    price_max_usd: float | None = None
    price_median_usd: float | None = None


class SearchFilters(BaseModel):
    query: str = ""
    must_include: list[str] = Field(default_factory=list)
    must_exclude: list[str] = Field(default_factory=list)
    category: str | None = None
    brand: str | None = None
    material: str | None = None
    color: str | None = None
    min_price_usd: float | None = None
    max_price_usd: float | None = None
    min_rating: float | None = None


class ScoredProduct(BaseModel):
    product: ProductRecord
    score: float
    matched_via: str
    fts_and_rank: int | None = None
    fts_or_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


class RelaxationOption(BaseModel):
    relaxed_field: str
    description: str
    match_count: int
    sample_asins: list[str]


class AttributeSpread(BaseModel):
    attribute: str
    unique_values: int
    coverage: float
    top_values: list[str]
    score: float


class RetrievalMetrics(BaseModel):
    eligible_count: int = 0
    total_candidates: int = 0
    retrieval_mode: str = "fts_only"
    degraded_reason: str | None = None
    stage_ms: dict[str, float] = Field(default_factory=dict)


class SearchResponse(RetrievalMetrics):
    items: list[ScoredProduct]
    relaxation_options: list[RelaxationOption] = Field(default_factory=list)
    suggested_attribute: str | None = None
    attribute_spreads: list[AttributeSpread] = Field(default_factory=list)


class PreferenceLedger(BaseModel):
    category: str | None = None
    hard_constraints: dict[str, str] = Field(default_factory=dict)
    soft_preferences: list[str] = Field(default_factory=list)
    excluded_terms: list[str] = Field(default_factory=list)
    max_price_usd: float | None = None
    min_price_usd: float | None = None
    min_rating: float | None = None
    cleared_fields: list[str] = Field(default_factory=list)
    bundle_parts: list[SearchFilters] = Field(default_factory=list)
    bundle_budget_usd: float | None = None
    revoked_history: list[str] = Field(default_factory=list)


class SessionContext(BaseModel):
    checkpoint: dict | None = None
    boundary_facts: dict = Field(default_factory=dict)
    last_recommended_asins: list[str] = Field(default_factory=list)
    last_bundle_asins: list[str] = Field(default_factory=list)
    last_bundle_final_cents: int | None = None

    def clear_selection(self):
        self.last_recommended_asins = []
        self.last_bundle_asins = []
        self.last_bundle_final_cents = None


class SessionState(SessionContext):
    turn: int = 0
    third_party_context: SessionContext = Field(default_factory=SessionContext)
    ledger: PreferenceLedger = Field(default_factory=PreferenceLedger)
    messages: list[dict] = Field(default_factory=list)
    shopping_for: Literal["self", "third_party"] = "self"
    third_party_ledger: PreferenceLedger = Field(default_factory=PreferenceLedger)
    third_party_messages: list[dict] = Field(default_factory=list)
    last_search_filters: dict[str, Any] = Field(default_factory=dict)
    seen_products: list[str] = Field(default_factory=list)

    @property
    def context(self) -> SessionContext:
        return self.third_party_context if self.shopping_for == "third_party" else self

    @property
    def active(self):
        if self.shopping_for == "third_party":
            return self.third_party_ledger, self.third_party_messages
        return self.ledger, self.messages


class CompareItem(BaseModel):
    parent_asin: str
    title: str
    price_display: str
    rating_display: str
    pros: list[str]
    cons: list[str]
    attributes: dict[str, str]


class CompareReport(BaseModel):
    summary: str
    items: list[CompareItem]
    recommendation: str
    missing_fields_note: str = ""


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0


class TraceStep(RetrievalMetrics):
    step: int
    kind: Literal["precheck", "llm_turn", "tool_call", "subagent_compare", "guard"]
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    error: str | None = None
    effective_filters: dict[str, Any] | None = None
    rejected: list[dict] = Field(default_factory=list)
    cache_hit: bool = False
    duration_ms: int = 0
    usage: LLMUsage | None = None


class SkuInfo(BaseModel):
    sku_id: str
    parent_asin: str
    color: str
    size: str
    price_cents: int
    stock: int
    version: int


class CouponInfo(BaseModel):
    coupon_code: str
    title: str
    min_spend_cents: int
    discount_cents: int
    active: bool
    remaining_uses: int


class OrderLineItem(BaseModel):
    sku_id: str
    parent_asin: str = ""
    color: str = ""
    size: str = ""
    quantity: int
    unit_price_cents: int
    line_subtotal_cents: int


class QuoteLineItem(OrderLineItem):
    sku_version: int


class QuoteSnapshot(BaseModel):
    quote_id: str
    session_id: str
    sku_id: str | None = None
    quantity: int
    unit_price_cents: int | None = None
    sku_version: int | None = None
    item_count: int = 1
    items: list[QuoteLineItem] = Field(default_factory=list)
    subtotal_cents: int | None = None
    coupon_code: str | None
    discount_cents: int
    final_price_cents: int
    status: Literal["PENDING", "EXPIRED", "DRIFTED", "CONFIRMED"]
    expires_at: str

    @model_validator(mode="after")
    def fill_subtotal(self):
        if self.unit_price_cents is not None:
            self.subtotal_cents = self.unit_price_cents * self.quantity
        elif self.subtotal_cents is None:
            self.subtotal_cents = sum(item.line_subtotal_cents for item in self.items)
        return self


class OrderRecord(BaseModel):
    order_id: str
    idempotency_key: str
    session_id: str
    quote_id: str
    sku_id: str | None = None
    item_count: int = 1
    items: list[OrderLineItem] = Field(default_factory=list)
    quantity: int
    coupon_code: str | None
    subtotal_cents: int
    discount_cents: int
    final_price_cents: int
    status: str
    created_at: str


MemoryCategory = Literal["constraint", "preference", "context"]


class MemoryFact(BaseModel):
    key: str
    value: str
    category: MemoryCategory = "preference"
    exclude_terms: list[str] = Field(default_factory=list)
    source: str = "explicit"
    updated_at: str = ""
    revision_id: int | None = None


class BundleItem(BaseModel):
    parent_asin: str
    title: str
    title_zh: str | None = None
    price_usd: float
    price_cents: int


class BundleEstimate(BaseModel):
    items: list[BundleItem]
    missing_price_asins: list[str] = Field(default_factory=list)
    subtotal_cents: int
    best_coupon_code: str | None = None
    discount_cents: int = 0
    final_price_cents: int
    budget_usd: float | None = None
    within_budget: bool | None = None
    next_coupon_code: str | None = None
    amount_to_next_coupon_cents: int | None = None


class ConfirmOrderResult(BaseModel):
    ok: bool
    order: OrderRecord | None = None
    idempotent_replay: bool = False
    error_code: str | None = None
    substitutes: list[ProductRecord] = Field(default_factory=list)
    current_sku: SkuInfo | None = None
    drifted_sku_id: str | None = None
    drifted_parent_asin: str | None = None


class AgentTurnResult(BaseModel):
    session_id: str
    reply: str
    ask_attribute: str | None = None
    products: list[ProductRecord] = Field(default_factory=list)
    compare_report: CompareReport | None = None
    pending_quote: QuoteSnapshot | None = None
    suggestions: list[str] = Field(default_factory=list)
    loaded_skills: list[str] = Field(default_factory=list)
    bundle_estimate: BundleEstimate | None = None
    saved_memories: list[MemoryFact] = Field(default_factory=list)
    cart_updated: bool = False
    cart: dict[str, Any] | None = None
    last_search_filters: dict[str, Any] = Field(default_factory=dict)
    preferences: PreferenceLedger
    trace: list[TraceStep] = Field(default_factory=list)
    usage: LLMUsage
