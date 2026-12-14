"""Evidence required for a catalog item to be a strict recommendation."""

import re
from typing import Literal, NamedTuple

from app.schemas import ProductRecord, SearchFilters


class Verdict(NamedTuple):
    status: Literal["PASS", "FAIL", "UNKNOWN"]
    reasons: list[str]


_FAKE_LEATHER = re.compile(
    r"\b(?:(?:synthetic|faux|imitation|artificial|pu|vegan|fake|non)[ -]+(?:genuine )?"
    r"leather|leatherette|leather[ -]free)\b"
)
_ACCESSORY = re.compile(
    r"\b(?:brooch(?:es)?|(?:lapel |hat )?pins?|brush(?:es)?|(?:shoe|boot) care|"
    r"laces?|insoles?|polish|cleaner|repair kit|charms?|keychains?|patches?|"
    r"jotters?|notebooks?|diar(?:y|ies)|journals?)\b"
)
# Only use the type words in a free-text query as a sanity check, never its adjectives.
_TYPES = re.compile(r"\b(?:hats?|caps?|boots?|shoes?|jackets?|backpacks?|bags?|belts?)\b")


def normalize(text: str) -> str:
    return " ".join(text.casefold().replace("-", " ").split()).replace("gray", "grey")


def canonical_term(text: str) -> str:
    term = normalize(text)
    return "leather" if term in {"genuine leather", "real leather"} else term


def category_words(text: str) -> set[str]:
    value = normalize(text).replace("trekking", "hiking")
    return {w.removesuffix("s") for w in re.findall(r"\w+", value)}


def _contains(text: str, term: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text))


def _evidence(text: str, term: str) -> str:
    term = canonical_term(term)
    if not term:
        return "UNKNOWN"
    if term in {"men", "women", "boy", "girl"} and _contains(text, term + "s"):
        return "PASS"
    if term == "leather" and _FAKE_LEATHER.search(text):
        return "FAIL"
    if re.search(r"\b(?:no|not|without|non) (?:genuine |real )?" + re.escape(term) + r"\b", text):
        return "FAIL"
    return "PASS" if _contains(text, term) else "UNKNOWN"


def checks_accessories(request: str) -> bool:
    request = normalize(request)
    return bool(_TYPES.search(request) and not _ACCESSORY.search(request))


def is_accessory(title: str, categories: list[str]) -> bool:
    head = re.split(r"[,;|]|\b(?:for|with|fits)\b", normalize(title), 1)[0]
    return bool(_ACCESSORY.search(normalize(" ".join(categories))) or _ACCESSORY.search(head))


def _category(product: ProductRecord, filters: SearchFilters) -> str:
    required = normalize(filters.category or "")
    request = required or normalize(" ".join([filters.query, *filters.must_include]))
    if not request:
        return "PASS"
    if checks_accessories(request) and is_accessory(product.title, product.categories):
        return "FAIL"
    if not required:
        return "PASS"
    head = re.split(r"[,;|]|\b(?:for|with|fits)\b", normalize(product.title), 1)[0]
    path = normalize(" ".join(product.categories))
    wanted = category_words(required)
    actual = category_words(head + " " + path)
    leaf = normalize(product.categories[-1]) if product.categories else ""
    if "jacket" in wanted and "vest" not in request and (
        "vest" in category_words(leaf) or ("vest" in category_words(head) and "jacket" not in leaf)
    ):
        return "FAIL"
    if "hat" in wanted and "cap" in actual:
        actual.add("hat")
    if "bag" in wanted and "backpack" in actual:
        actual.add("bag")
    return "PASS" if wanted <= actual else "UNKNOWN"


def validate_candidate(product: ProductRecord, filters: SearchFilters) -> Verdict:
    failed, unknown = [], []
    for field, value, limit in (
        ("max_price_usd", product.price_usd, filters.max_price_usd),
        ("min_price_usd", product.price_usd, filters.min_price_usd),
        ("min_rating", product.average_rating, filters.min_rating),
    ):
        if limit is None:
            continue
        if value is None:
            unknown.append("missing:price_usd" if "price" in field else "missing:average_rating")
        elif value > limit if field == "max_price_usd" else value < limit:
            failed.append(field)

    text = normalize(
        " ".join(
            [
                product.title,
                *product.categories,
                *product.features,
                *map(str, product.details.values()),
            ]
        )
    )
    category = _category(product, filters)
    if category != "PASS":
        (failed if category == "FAIL" else unknown).append("category")
    if filters.brand and normalize(filters.brand) not in normalize(product.store + " " + text):
        unknown.append("brand")
    for term in [filters.color, filters.material, *filters.must_include]:
        if term and (status := _evidence(text, term)) != "PASS":
            (failed if status == "FAIL" else unknown).append("required:" + term)
    for term in filters.must_exclude:
        # Exclusions are conservative, including blends and synthetic variants.
        if term.strip() and _contains(text, canonical_term(term)):
            failed.append("excluded:" + term)
    status = "FAIL" if failed else "UNKNOWN" if unknown else "PASS"
    return Verdict(status, list(dict.fromkeys(failed + unknown)))


def record_rejection(log: list, asin: str, verdict: Verdict):
    if len(log) < 5:
        log.append(dict(asin=asin, status=verdict.status, reasons=verdict.reasons[:4]))
