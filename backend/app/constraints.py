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
_FAKE_LEATHER_ZH = re.compile(r"(?:人造革|仿皮|仿牛皮|pu皮|超纤皮|素皮|合成革|非真皮|不含真皮)")
# Universal Chinese negative-polarity safety patterns (e.g. "0添加蔗糖", "不含人工香精", "0添加蔗糖、香精", "香精：无").
_ZH_NEG_PREFIX = (
    r"(?:不含|不添加|未添加|无添加|0添加|零添加|不含有|拒绝添加|无|零|0|非|没有)"
    r"[\s·%％0-9]{0,3}(?:人工|合成|食用|任何|添加|额外)?"
)
_ZH_NEG_CHAIN = re.compile(
    r"(?:不含|不添加|未添加|无添加|0添加|零添加|不含有|无|零|0)"
    r"[\s·]{0,2}(?:添加)?(?:[\u4e00-\u9fff]{1,6}[、，,/·\s]+){1,4}"
)
# Minimal morphological equivalents (NOT an enumerated category dictionary).
_ZH_MORPH: dict[str, tuple[str, ...]] = {
    "真皮": ("真皮", "头层牛皮", "牛皮", "羊皮", "小牛皮"),
    "纯棉": ("纯棉", "全棉", "100%棉", "精梳棉", "新疆棉", "有机棉"),
    "不锈钢": ("不锈钢", "304", "316", "400系列", "4铬"),
    "羽绒": ("羽绒", "白鸭绒", "鹅绒", "灰鸭绒"),
    "记忆棉": ("记忆棉", "记忆绵", "慢回弹"),
    "无糖": ("无糖", "0糖", "零糖", "无蔗糖", "0蔗糖", "不含蔗糖", "0添加蔗糖"),
    "无蔗糖": ("无蔗糖", "0蔗糖", "不含蔗糖", "0添加蔗糖", "无糖"),
    "无线": ("无线", "蓝牙", "bluetooth"),
    "降噪": ("降噪", "anc"),
    "热敷": ("热敷", "恒温", "发热", "加热", "温热"),
}
# Primary body-material structured keys in eMCR (excludes secondary parts like 手柄材质/鞋底材质).
_PRIMARY_MAT_KEYS = frozenset({
    "材质", "刀身材质", "主体材质", "锅体材质", "锅身材质", "杯身材质", "内胆材质",
    "面料", "面料俗称", "质地", "材质成分", "帮面材质", "鞋面材质",
    "填充物", "填充物类型", "枕头面料",
})
_GENERIC_MAT_VALS = frozenset({
    "其他", "其它", "其他材质", "混合", "复合", "复合材质", "见详情", "见描述", "未知",
})
_ACCESSORY = re.compile(
    r"\b(?:brooch(?:es)?|(?:lapel |hat )?pins?|brush(?:es)?|(?:shoe|boot) care|"
    r"laces?|insoles?|polish|cleaner|repair kit|charms?|keychains?|patches?|"
    r"jotters?|notebooks?|diar(?:y|ies)|journals?)\b"
)
# Only use the type words in a free-text query as a sanity check, never its adjectives.
_TYPES = re.compile(r"\b(?:hats?|caps?|boots?|shoes?|jackets?|backpacks?|bags?|belts?)\b")


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def normalize(text: str) -> str:
    return " ".join(text.casefold().replace("-", " ").split()).replace("gray", "grey")


def canonical_term(text: str) -> str:
    term = normalize(text)
    return "leather" if term in {"genuine leather", "real leather"} else term


def category_words(text: str) -> set[str]:
    value = normalize(text).replace("trekking", "hiking")
    return {w.removesuffix("s") for w in re.findall(r"\w+", value)}


def _contains(text: str, term: str) -> bool:
    if has_cjk(term):
        return term in text
    return bool(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text))


def _strip_zh_negated(text: str, term: str) -> str:
    # Strip direct negated mentions ("无蔗糖", "0添加人工香精"), key-value ("香精: 无"),
    # and comma-chained safety claims ("0添加蔗糖、香精、防腐剂").
    cleaned = re.sub(_ZH_NEG_PREFIX + re.escape(term), " ", text)
    cleaned = re.sub(re.escape(term) + r"\s*[:：]\s*(?:无|0|零|不含)", " ", cleaned)
    cleaned = re.sub(
        r"(?:不含|不添加|未添加|无添加|0添加|零添加|不含有|无|零|0)"
        r"(?:[\u4e00-\u9fff0-9a-z]{0,8}[、，,/·\s]+){1,4}(?:人工|合成|食用|任何)?" + re.escape(term),
        " ",
        cleaned,
    )
    return cleaned


def _contains_positive_zh(text: str, term: str) -> bool:
    return term in _strip_zh_negated(text, term)


def _zh_compound_material_head(term: str) -> str | None:
    """Extract base material head for >=4-char Chinese compound materials (e.g. 耐热玻璃 -> 玻璃),
    while keeping <=3-char strict terms like 纯真丝 / 记忆棉 / 纯棉 intact."""
    if not has_cjk(term) or len(term) < 4:
        return None
    try:
        import jieba

        seg = [t.strip() for t in jieba.cut(term) if t.strip()]
    except Exception:
        return None
    if len(seg) >= 2 and len(seg[-1]) >= 2 and has_cjk(seg[-1]):
        return seg[-1]
    return None


def _structured_material_verdict(details: dict, term: str) -> str | None:
    """Structured primary material spec overrides SEO title spam (e.g. 刀身材质: 铁 vetoes 不锈钢)."""
    if not details or not has_cjk(term):
        return None
    primary_vals = []
    for k, v in details.items():
        if k in _PRIMARY_MAT_KEYS and v not in (None, "", [], {}):
            s = str(v).strip()
            if s and normalize(s) not in _GENERIC_MAT_VALS:
                primary_vals.append(s)
    if not primary_vals:
        return None
    primary_text = normalize(" ".join(primary_vals))
    if _evidence(primary_text, term) == "PASS":
        return "PASS"
    head = _zh_compound_material_head(term)
    if head and _evidence(primary_text, head) == "PASS":
        return "PASS"
    return "FAIL"


def _evidence(text: str, term: str) -> str:
    term = canonical_term(term)
    if not term:
        return "UNKNOWN"
    if has_cjk(term):
        if term == "真皮" and _FAKE_LEATHER_ZH.search(text) and not _contains_positive_zh(text, "头层牛皮"):
            return "FAIL"
        variants = _ZH_MORPH.get(term, (term,))
        if any(_contains_positive_zh(text, v) for v in variants):
            return "PASS"
        if any(re.search(_ZH_NEG_PREFIX + re.escape(v), text) for v in variants):
            if not term.startswith(("无", "零", "0", "不含", "非")):
                return "FAIL"
        return "UNKNOWN"
    if term in {"men", "women", "boy", "girl"} and _contains(text, term + "s"):
        return "PASS"
    if term == "leather" and _FAKE_LEATHER.search(text):
        return "FAIL"
    if re.search(r"\b(?:no|not|without|non) (?:genuine |real )?" + re.escape(term) + r"\b", text):
        return "FAIL"
    return "PASS" if _contains(text, term) else "UNKNOWN"


def _excluded_hit(text: str, term: str) -> bool:
    clean_term = canonical_term(term)
    if not clean_term:
        return False
    if has_cjk(clean_term):
        # Universal negative-polarity check: exempt "0添加X / 不含X / 无X" safety claims.
        variants = (clean_term,)
        if clean_term == "真皮":
            variants = ("真皮", "头层牛皮", "牛皮", "羊皮")
        elif clean_term == "塑料":
            variants = ("塑料", "塑胶", "abs塑料", "pp塑料", "pvc")
        return any(_contains_positive_zh(text, v) for v in variants)
    return _contains(text, clean_term)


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
    if has_cjk(required):
        # Open-vocabulary Chinese category check: no hardcoded category dictionary.
        # Accept if the full phrase or any segmented 2+ char head noun matches title or taxonomy,
        # letting BGE-M3 + FTS5 handle semantic category ranking.
        haystack = normalize(product.title + " " + " ".join(product.categories))
        parts = [p for p in re.findall(r"[^\s/、，,>+]+", required) if p]
        if all(p in haystack for p in parts):
            return "PASS"
        # Open compound nouns like "露营帐篷" or "护眼台灯": check segmented head terms.
        try:
            import jieba

            seg = [t for t in jieba.cut(required) if len(t.strip()) >= 2]
        except Exception:
            seg = parts
        if seg and seg[-1] in haystack:
            return "PASS"
        # Single-char head noun (e.g. "锅", "帽", "杯", "鞋", "包")
        if len(required) == 1 and required in haystack:
            return "PASS"
        return "UNKNOWN"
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
    is_cny = product.currency == "CNY"
    price = product.catalog_price
    missing_price_reason = "missing:price_cny" if is_cny else "missing:price_usd"
    for field, value, limit in (
        ("max_price_usd", price, filters.max_price_usd),
        ("min_price_usd", price, filters.min_price_usd),
        ("min_rating", product.average_rating, filters.min_rating),
    ):
        if limit is None:
            continue
        if value is None:
            unknown.append(missing_price_reason if "price" in field else "missing:average_rating")
        elif value > limit if field == "max_price_usd" else value < limit:
            failed.append(field)

    parts = [
        product.title,
        *product.categories,
        *product.features,
        *map(str, product.details.values()),
    ]
    if is_cny:
        parts.extend(product.description)
    text = normalize(" ".join(parts))
    category = _category(product, filters)
    if category != "PASS":
        (failed if category == "FAIL" else unknown).append("category")
    if filters.brand and normalize(filters.brand) not in normalize(product.store + " " + text):
        unknown.append("brand")
    if filters.material:
        mat_term = filters.material
        spec_verdict = _structured_material_verdict(product.details, mat_term) if is_cny else None
        if spec_verdict == "FAIL":
            failed.append("required:" + mat_term)
        elif spec_verdict != "PASS":
            status = _evidence(text, mat_term)
            if status != "PASS" and is_cny:
                head = _zh_compound_material_head(mat_term)
                if head and _evidence(text, head) == "PASS":
                    status = "PASS"
            if status != "PASS":
                (failed if status == "FAIL" else unknown).append("required:" + mat_term)
    for term in [filters.color, *filters.must_include]:
        if term and (status := _evidence(text, term)) != "PASS":
            (failed if status == "FAIL" else unknown).append("required:" + term)
    for term in filters.must_exclude:
        # Exclusions are conservative, including blends and synthetic variants,
        # while exempting Chinese negative-polarity safety claims (e.g. "0蔗糖", "不含香精").
        if term.strip() and _excluded_hit(text, term):
            failed.append("excluded:" + term)
    status = "FAIL" if failed else "UNKNOWN" if unknown else "PASS"
    return Verdict(status, list(dict.fromkeys(failed + unknown)))


def record_rejection(log: list, asin: str, verdict: Verdict):
    if len(log) < 5:
        log.append(dict(asin=asin, status=verdict.status, reasons=verdict.reasons[:4]))
