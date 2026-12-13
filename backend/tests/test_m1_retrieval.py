import json
from contextlib import closing

import pytest

from app.db import connect_db, import_catalog_jsonl
from app.retrieval import (
    analyze_candidate_spread,
    relax_constraints,
    rrf_fuse,
    search_products,
)
from app.schemas import SearchFilters


@pytest.fixture
def db(tmp_path):
    rows = [
        ("A", "Red", "Leather", 19, "Waterproof", 4.8),
        ("B", "Blue", "Cotton", 42, "Waterproof", 4.1),
        ("C", "Green", "Cotton", None, "Waterproof", 4.9),
        ("D", "White", "Cotton", 17, "Lightweight", 4.5),
        ("E", "Black", "Cotton", 85, "Waterproof", 3.9),
    ]
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(
        "\n".join(
            json.dumps(
                {
                    "parent_asin": asin,
                    "title": "Trail Boots",
                    "categories": ["Shoes"],
                    "store": "Acme",
                    "price": price,
                    "features": [feature],
                    "average_rating": rating,
                    "details": {"Color": color, "Material": material, "Brand": "Summit"},
                }
            )
            for asin, color, material, price, feature, rating in rows
        ),
        encoding="utf-8",
    )
    with closing(connect_db(tmp_path / "catalog.db")) as conn:
        import_catalog_jsonl(conn, catalog)
        yield conn


def asins(response):
    return {item.product.parent_asin for item in response.items}


def test_fts_quotes_and_operators(db):
    result = search_products(db, SearchFilters(query='C++ / 15" waterproof!'))
    assert asins(result) == set("ABCE")
    for query in ('"15-inch / C++"', '" ( ) * + : /', 'OR NOT ^boots:* "'):
        search_products(db, SearchFilters(query=query))
    result = search_products(db, SearchFilters(query="blue boots"), top_k=1)
    assert result.total_candidates == 5
    assert asins(result) == {"B"} and result.items[0].matched_via == "fts_strict"


def test_exclusions_also_apply_to_dense_candidates(db):
    filters = SearchFilters(query="boots", must_exclude=["LEATHER", "white"])
    assert asins(search_products(db, filters)) == set("BCE")
    filters.query = "blue"
    result = search_products(db, filters, dense_ranks=["A", "D", "E", "B", "unknown"])
    assert asins(result) == {"B", "E"}
    assert result.items[0].product.parent_asin == "B"
    assert result.items[0].matched_via == "rrf_hybrid"


def test_budget_and_metadata(db):
    filters = SearchFilters(max_price_usd=30)
    assert asins(search_products(db, filters)) == {"A", "D"}
    filters.min_price_usd = 19
    result = search_products(db, filters, usd_to_cny=7)
    assert asins(result) == {"A"}
    assert result.items[0].product.price_cny == 133
    for brand in ("aCme", "TRAIL", "summit"):
        filters = SearchFilters(brand=brand, category="shoe", color="BLUE", min_rating=4.1)
        assert asins(search_products(db, filters)) == {"B"}
    filters = SearchFilters(min_price_usd=42, min_rating=4)
    assert asins(search_products(db, filters)) == {"B"}


def test_contradiction_and_real_relaxations(db):
    filters = SearchFilters(
        must_include=["boots", "waterproof"], material="cotton", max_price_usd=30
    )
    result = search_products(db, filters)
    assert not result.items and result.total_candidates == 0
    options = result.relaxation_options
    assert [o.match_count for o in options] == [3, 1, 1, 1]
    assert {(o.relaxed_field, frozenset(o.sample_asins)) for o in options} == {
        ("max_price_usd", frozenset("BCE")),
        ("max_price_usd", frozenset("B")),
        ("material", frozenset("A")),
        ("must_include", frozenset("D")),
    }
    first = relax_constraints(db, filters, sample_k=1)[0]
    assert first.match_count == 3 and len(first.sample_asins) == 1
    assert filters.must_include == ["boots", "waterproof"]


def test_spread_rewards_diversity_and_skips_asked(db):
    result = search_products(db, SearchFilters(query="boots"))
    assert result.suggested_attribute == "color"
    color = result.attribute_spreads[0]
    assert color.unique_values == 5 and color.coverage == 1
    products = [item.product for item in result.items]
    spreads = analyze_candidate_spread(products, asked_attributes={"color"})
    assert all(s.attribute != "color" for s in spreads)
    assert color.score > spreads[0].score > spreads[-1].score == 0
    assert next(s for s in spreads if s.attribute == "budget").coverage == 4 / 5
    assert analyze_candidate_spread([]) == []


def test_rrf_agreement():
    ranked = rrf_fuse([["A", "B", "B"], ["C", "B"]])
    assert [asin for asin, _ in ranked] == ["B", "A", "C"]
    assert ranked[0][1] == pytest.approx(2 / 62)
