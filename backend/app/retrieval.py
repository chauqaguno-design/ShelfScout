"""Deterministic catalog retrieval and clarification signals."""

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator
from time import perf_counter
from typing import Literal

import numpy as np
from app.constraints import (
    Verdict,
    category_words,
    checks_accessories,
    is_accessory,
    normalize,
    record_rejection,
    validate_candidate,
)
from app.dense import DenseCatalogIndex, OnnxCrossEncoder, product_doc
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
    for word in sorted(category_words(filters.category or "")):
        if word.isascii() and word.isalpha() and "grey" not in word and "hiking" not in word:
            alternatives = {"hat": ["hat", "cap"], "bag": ["bag", "backpack"]}.get(word, [word])
            clauses.append(
                "("
                + " OR ".join(
                    "(instr(lower(p.title), ?) OR instr(lower(p.categories_json), ?))"
                    for _ in alternatives
                )
                + ")"
            )
            for term in alternatives:
                params.extend([term, term])
    # A cheap positive prefilter only. Negations, word boundaries and categories
    # require the same evidence check for ordinary results and relaxation counts.
    for term in (filters.material, filters.color, *filters.must_include):
        if term and normalize(term):
            word = normalize(term).split()[-1]
            if word != "grey":
                clauses.append("(p.raw_text = '' OR instr(casefold(p.raw_text), ?) > 0)")
                params.append(word)
    return " AND ".join(clauses), params


def _eligible(conn, filters, rejected):
    """None denotes the entire catalog. An empty set always means no results."""
    where, params = _conditions(filters)
    evidence = any(
        (
            filters.category,
            filters.color,
            filters.material,
            filters.brand,
            filters.must_include,
            filters.must_exclude,
        )
    )
    accessory_only = not evidence and checks_accessories(filters.query)
    if not where and not evidence and not accessory_only:
        return None, conn.execute("SELECT count(*) FROM products").fetchone()[0]
    conn.create_function("casefold", 1, str.casefold, deterministic=True)
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    columns = "*" if evidence else "parent_asin"
    if accessory_only:
        columns = "parent_asin,title,categories_json"
    rows = cursor.execute(f"SELECT {columns} FROM products p WHERE " + (where or "1"), params)
    # Keep the small rejection trace focused on the current query.
    terms = re.findall(r"\w+", normalize(filters.query))
    accepted = set()
    for row in rows:
        if accessory_only:
            if is_accessory(row["title"], json.loads(row["categories_json"])):
                if rejected is not None and any(t in normalize(row["title"]) for t in terms):
                    record_rejection(rejected, row[0], Verdict("FAIL", ["category"]))
                continue
        elif evidence:
            verdict = validate_candidate(row_to_product(row), filters)
            if verdict.status != "PASS":
                if rejected is not None and (
                    not terms or any(word in normalize(row["title"]) for word in terms)
                ):
                    record_rejection(rejected, row[0], verdict)
                continue
        accepted.add(row[0])
    return accepted, len(accepted)


def _lexical(conn, tokens, eligible, *, or_only=False, limit=100):
    def ranked(joiner):
        sql = "SELECT parent_asin FROM products_fts WHERE products_fts MATCH ?"
        params = [joiner.join(tokens)]
        if eligible is not None:
            sql += " AND parent_asin IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(list(eligible)))
        sql += f" ORDER BY {_BM25}, products_fts.rowid LIMIT ?"
        return [r[0] for r in conn.execute(sql, [*params, -1 if limit is None else limit])]

    if not tokens:
        if eligible is not None:
            return [], sorted(eligible)[:limit]
        return [], [
            r[0]
            for r in conn.execute(
                "SELECT parent_asin FROM products ORDER BY parent_asin LIMIT ?",
                (-1 if limit is None else limit,),
            )
        ]
    return (ranked(" AND ") if len(tokens) > 1 and not or_only else []), ranked(" OR ")


def fuse(strict, broad, dense, fusion_mode="two_stage"):
    lexical = rrf_fuse([strict, broad])
    if not dense:
        return lexical
    if fusion_mode == "three_way_flat":
        return rrf_fuse([strict, broad, dense])
    if fusion_mode != "two_stage":
        raise ValueError("unknown fusion mode")
    return rrf_fuse([[a for a, _ in lexical], dense])


def _products(conn, ids, rate):
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    rows = cursor.execute(
        """SELECT p.*, t.title_zh FROM products p
           LEFT JOIN title_translations t USING(parent_asin)
           WHERE p.parent_asin IN (SELECT value FROM json_each(?))""",
        (json.dumps(ids),),
    )
    return {row["parent_asin"]: row_to_product(row, rate) for row in rows}


def search_products(
    conn: sqlite3.Connection,
    filters: SearchFilters,
    *,
    top_k: int = 10,
    usd_to_cny: float = 7.25,
    dense_ranks: list[str] | None = None,
    rejected: list | None = None,
    retriever: DenseCatalogIndex | None = None,
    reranker: OnnxCrossEncoder | None = None,
    fusion_mode: str = "two_stage",
    channels: Literal["hybrid", "bm25", "lexical", "dense"] = "hybrid",
) -> SearchResponse:
    times = dict.fromkeys(("filter_ms", "fts_ms", "embed_ms", "dense_ms", "rerank_ms"), 0.0)
    start = perf_counter()
    eligible, count = _eligible(conn, filters, rejected)
    times["filter_ms"] = (perf_counter() - start) * 1000
    tokens = _tokens(filters.query)
    strict, broad, semantic = [], [], []
    mode = "fts_only"
    reason = None
    if count and tokens and channels in ("hybrid", "dense"):
        if dense_ranks is not None:
            if eligible is None:
                eligible = set(_products(conn, dense_ranks, usd_to_cny))
            semantic = [a for a in dict.fromkeys(dense_ranks) if a in eligible][:100]
        elif retriever is None:
            reason = "dense_disabled_or_unconfigured"
        elif retriever.degraded_reason:
            reason = retriever.degraded_reason
        else:
            stage = "embed_ms"
            start = perf_counter()
            try:
                vector = retriever.embedder.encode([filters.query])[0]
                if not np.isfinite(vector).all():
                    raise ValueError("non-finite query vector")
                times[stage] = (perf_counter() - start) * 1000
                start = perf_counter()
                stage = "dense_ms"
                ids = retriever.search(vector, eligible)
                semantic = [a for a in ids if eligible is None or a in eligible][:100]
                if not semantic:
                    reason = "empty_dense_result"
            except Exception as exc:
                reason = f"{stage}: {type(exc).__name__}: {exc}"
            times[stage] = (perf_counter() - start) * 1000
    if count and (channels != "dense" or not semantic):
        start = perf_counter()
        strict, broad = _lexical(conn, tokens, eligible, or_only=channels == "bm25")
        times["fts_ms"] = (perf_counter() - start) * 1000
    ranked = fuse(strict, broad, semantic, fusion_mode)
    if semantic:
        mode = "dense_only" if channels == "dense" else "hybrid_rrf"
    rerank = reranker is not None and mode == "hybrid_rrf"
    top_k = max(0, top_k)
    pool = ranked[: max(top_k, 20 if rerank else 0)]
    products = _products(conn, [a for a, _ in pool], usd_to_cny)
    pool = [
        (a, s)
        for a, s in pool
        if a in products and validate_candidate(products[a], filters).status == "PASS"
    ]
    scores = {}
    if rerank and pool:
        start = perf_counter()
        head = pool[:20]
        docs = [
            product_doc(p.title, p.categories, p.store, p.features, p.details)
            for p in (products[a] for a, _ in head)
        ]
        try:
            logits = np.asarray(reranker.score(filters.query, docs), dtype=float)
            if logits.shape != (len(head),) or not np.isfinite(logits).all():
                raise ValueError("invalid reranker output")
            scores = {a: float(v) for (a, _), v in zip(head, logits)}
            pool[:20] = sorted(head, key=lambda pair: -scores[pair[0]])
            mode = "hybrid_rerank"
        except Exception as exc:
            reason = f"rerank: {type(exc).__name__}: {exc}"
        times["rerank_ms"] = (perf_counter() - start) * 1000

    ranks = [{a: i for i, a in enumerate(ids, 1)} for ids in (strict, broad, semantic)]
    items = []
    for asin, score in pool[:top_k]:
        via = "fts_strict" if asin in ranks[0] else "fts_or"
        if asin in ranks[2]:
            via = "dense" if channels == "dense" else "rrf_hybrid"
        elif not tokens:
            via = "filters"
        items.append(
            ScoredProduct(
                product=products[asin],
                score=score,
                matched_via=via,
                fts_and_rank=ranks[0].get(asin),
                fts_or_rank=ranks[1].get(asin),
                dense_rank=ranks[2].get(asin),
                rerank_score=scores.get(asin),
            )
        )

    spreads = analyze_candidate_spread([item.product for item in items])
    options = []
    if not ranked:
        start = perf_counter()
        options = relax_constraints(conn, filters)
        times["relax_ms"] = (perf_counter() - start) * 1000
    return SearchResponse(
        total_candidates=len(ranked),
        eligible_count=count,
        retrieval_mode=mode,
        degraded_reason=reason,
        stage_ms=times,
        items=items,
        relaxation_options=options,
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
        eligible, count = _eligible(conn, relaxed, None)
        if not count:
            continue
        ranked = rrf_fuse(_lexical(conn, _tokens(relaxed.query), eligible, limit=None))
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
