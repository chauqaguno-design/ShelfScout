from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class ProductRecord(BaseModel):
    parent_asin: str
    title: str
    title_zh: str | None = None
    price_usd: float | None = None
    price_cny: float | None = None
    store: str = ""
    categories: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    description: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    average_rating: float | None = None
    rating_number: int = 0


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


class SearchResponse(BaseModel):
    total_candidates: int
    items: list[ScoredProduct]
    relaxation_options: list[RelaxationOption] = Field(default_factory=list)
    suggested_attribute: str | None = None
    attribute_spreads: list[AttributeSpread] = Field(default_factory=list)
