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
