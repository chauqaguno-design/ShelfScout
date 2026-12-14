"""Deterministic catalog retrieval and clarification signals."""

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator

from app.constraints import normalize, record_rejection, validate_candidate
from app.db import row_to_product
from app.schemas import (
    AttributeSpread,
    ProductRecord,
    RelaxationOption,
    ScoredProduct,
    SearchFilters,
    SearchResponse,
)

_BM25 = "bm25(products_fts, 0.0, 6.0, 4.0, 2.5, 2.5, 1.5, 1.0)"


def _tokens(query: str) -> list[str]:
    # Only quoted word tokens reach MATCH, never user operators or punctuation.
    words = dict.fromkeys(re.findall(r"[^\W_]+", query.casefold()))
    return [f'"{word}"' for word in words]


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """One vote per ASIN per list. Equal scores retain first-seen order."""
    scores = {}
    for ranking in ranked_lists:
        for rank, asin in enumerate(dict.fromkeys(ranking), 1):
            scores[asin] = scores.get(asin, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


def _conditions(filters: SearchFilters) -> tuple[str, list]:
    clauses, params = [], []
    if filters.min_price_usd is not None or filters.max_price_usd is not None:
        clauses.append("price_usd IS NOT NULL")
    for comparison, value in (
        ("price_usd >= ?", filters.min_price_usd),
        ("price_usd <= ?", filters.max_price_usd),
        ("average_rating >= ?", filters.min_rating),
    ):
        if value is not None:
            clauses.append(comparison)
            params.append(value)
    if filters.brand:
        columns = ("p.store", "p.title", "p.details_json")
        clauses.append("(" + " OR ".join(f"instr(casefold({c}), ?)" for c in columns) + ")")
        params.extend([filters.brand.casefold()] * len(columns))
    # A cheap positive prefilter only. Negations, word boundaries and categories
    # require the same evidence check for ordinary results and relaxation counts.
    for term in (filters.material, filters.color, *filters.must_include):
        if term and term.strip():
            word = normalize(term).split()[-1]
            if word != "grey":
                clauses.append("(p.raw_text = '' OR instr(casefold(p.raw_text), ?) > 0)")
                params.append(word)
    return " AND ".join(clauses), params


def _rank(
    conn: sqlite3.Connection, filters: SearchFilters, dense: list[str] | None = None
) -> tuple[list[tuple[str, float]], set[str]]:
    where, params = _conditions(filters)
    if where:
        conn.create_function("casefold", 1, str.casefold, deterministic=True)
    tokens = _tokens(filters.query)
    strict, broad, semantic = [], [], []

    def lexical(joiner: str) -> list[str]:
        sql = "SELECT products_fts.parent_asin FROM products_fts"
        if where:
            sql += " JOIN products p USING(parent_asin)"
        sql += " WHERE products_fts MATCH ?"
        if where:
            sql += " AND " + where
        sql += f" ORDER BY {_BM25}, products_fts.rowid"
        return [r[0] for r in conn.execute(sql, [joiner.join(tokens), *params])]

    if len(tokens) > 1:
        strict = lexical(" AND ")
    if tokens:
        broad = lexical(" OR ")
    elif not dense:
        # With no ranking signal, use stable catalog order.
        sql = "SELECT parent_asin FROM products p WHERE " + (where or "1")
        broad = [r[0] for r in conn.execute(sql + " ORDER BY parent_asin", params)]
    if dense:
        sql = "SELECT parent_asin FROM json_each(?) d JOIN products p ON p.parent_asin = d.value"
        sql += " WHERE " + (where or "1") + " ORDER BY d.key"
        semantic = [r[0] for r in conn.execute(sql, [json.dumps(dense), *params])]
    # Fuse before truncation so both candidate counts and reciprocal ranks are exact.
    return rrf_fuse([strict, broad, semantic]), set(strict)


def _eligible(conn, filters, ranked, rejected):
    if not any((filters.query, filters.category, filters.color, filters.material,
                filters.brand, filters.must_include, filters.must_exclude)):
        return ranked  # Numeric limits and missing values are handled by SQL.
    accepted = set()
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    for row in cursor.execute(
        "SELECT * FROM products WHERE parent_asin IN (SELECT value FROM json_each(?))",
        (json.dumps([asin for asin, _ in ranked]),),
    ):
        product = row_to_product(row)
        verdict = validate_candidate(product, filters)
        if verdict.status == "PASS":
            accepted.add(product.parent_asin)
        elif rejected is not None:
            record_rejection(rejected, product.parent_asin, verdict)
    return [pair for pair in ranked if pair[0] in accepted]


def search_products(
    conn: sqlite3.Connection,
    filters: SearchFilters,
    *,
    top_k: int = 10,
    usd_to_cny: float = 7.25,
    dense_ranks: list[str] | None = None,
    rejected: list | None = None,
) -> SearchResponse:
    ranked, strict = _rank(conn, filters, dense_ranks)
    ranked = _eligible(conn, filters, ranked, rejected)
    top = ranked[: max(0, top_k)]
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    rows = cursor.execute(
        """SELECT p.*, t.title_zh FROM products p
           LEFT JOIN title_translations t USING(parent_asin)
           WHERE p.parent_asin IN (SELECT value FROM json_each(?))""",
        (json.dumps([asin for asin, _ in top]),),
    )
    products = {row["parent_asin"]: row_to_product(row, usd_to_cny) for row in rows}
    has_query = bool(_tokens(filters.query))
    items = []
    for asin, score in top:
        via = "fts_strict" if asin in strict else "fts_or"
        if dense_ranks:
            via = "rrf_hybrid"
        elif not has_query:
            via = "filters"
        items.append(ScoredProduct(product=products[asin], score=score, matched_via=via))

    spreads = analyze_candidate_spread([item.product for item in items])
    return SearchResponse(
        total_candidates=len(ranked),
        items=items,
        relaxation_options=[] if ranked else relax_constraints(conn, filters),
        suggested_attribute=spreads[0].attribute if spreads and spreads[0].score else None,
        attribute_spreads=spreads,
    )


def _alternatives(filters: SearchFilters) -> Iterator[tuple[str, str, object]]:
    for field, value in filters.model_dump(exclude_none=True).items():
        if isinstance(value, list):
            for term in dict.fromkeys(value):
                if term.strip():
                    yield field, f"Drop {field}: {term}", [x for x in value if x != term]
        elif isinstance(value, str):
            if value.strip():
                yield field, f"Drop {field}: {value}", ""
        else:
            if field == "max_price_usd" and value > 0:
                higher = value * 1.5
                yield field, f"Raise maximum price to USD {higher:.2f}", higher
            yield field, f"Drop {field}", None


def relax_constraints(
    conn: sqlite3.Connection, filters: SearchFilters, *, sample_k: int = 3
) -> list[RelaxationOption]:
    """Test independent alternatives without applying any to the original results."""
    options = []
    for field, description, value in _alternatives(filters):
        relaxed = filters.model_copy(update={field: value})
        ranked, _ = _rank(conn, relaxed)
        ranked = _eligible(conn, relaxed, ranked, None)
        if ranked:
            options.append(
                RelaxationOption(
                    relaxed_field=field,
                    description=description,
                    match_count=len(ranked),
                    sample_asins=[asin for asin, _ in ranked[: max(0, sample_k)]],
                )
            )
    return sorted(options, key=lambda option: -option.match_count)


_MATERIAL = re.compile(
    r"\b(cotton|polyester|nylon|leather|wool|silk|rayon|spandex|denim|steel|silver|gold)\b", re.I
)
_COLOR = re.compile(
    r"\b(black|white|blue|red|pink|green|brown|gr[ae]y|purple|yellow|orange|beige|navy)\b", re.I
)


def _attributes(product: ProductRecord) -> dict:
    details = {key.casefold(): value for key, value in product.details.items()}
    text = " ".join([product.title, *product.features])

    def extract(pattern: re.Pattern) -> str | None:
        match = pattern.search(text)
        return match.group() if match else None

    price = product.price_usd
    budget = None
    if price is not None:
        budget = "under $25" if price < 25 else "$25–49.99" if price < 50 else "$50+"
    return {
        "material": details.get("material") or details.get("fabric type") or extract(_MATERIAL),
        "color": details.get("color") or extract(_COLOR),
        "brand": details.get("brand") or details.get("brand name") or product.store,
        "budget": budget,
        "category": product.categories[-1] if product.categories else None,
        "feature": (
            details.get("special feature")
            or details.get("feature")
            or next(iter(product.features), None)
        ),
        "size": details.get("size"),
        "style": details.get("style"),
    }


def analyze_candidate_spread(
    products: list[ProductRecord], *, asked_attributes: set[str] | None = None
) -> list[AttributeSpread]:
    """Score by coverage times Gini impurity of the known values."""
    counts: dict[str, Counter] = {}
    asked = asked_attributes or set()
    for product in products:
        for name, value in _attributes(product).items():
            if value and str(value).strip() and name not in asked:
                counts.setdefault(name, Counter())[str(value).strip().casefold()] += 1

    spreads = []
    for name, histogram in counts.items():
        known = histogram.total()
        coverage = known / len(products)
        diversity = 1 - sum((count / known) ** 2 for count in histogram.values())
        spreads.append(
            AttributeSpread(
                attribute=name,
                unique_values=len(histogram),
                coverage=coverage,
                top_values=[value for value, _ in histogram.most_common(3)],
                score=coverage * diversity,
            )
        )
    return sorted(spreads, key=lambda spread: -spread.score)
