"""Resolve explicit session choices before applying read-only personal defaults."""

import re
from dataclasses import dataclass, field

from app.constraints import canonical_term, category_words, normalize
from app.db import list_user_memories
from app.memory import _COLORS, _MATERIALS, explicit_exclusions, strip_invisible
from app.schemas import PreferenceLedger, SearchFilters

LIMITS = ("max_price_usd", "min_price_usd", "min_rating")
_BUDGET = "typical_max_budget_usd"
_MATERIAL = "excluded_material"
_SKU_ONLY_KEYS = {"size", "shoe_size", "usual_size", "usual_shoe_size"}


@dataclass
class TurnConstraints:
    shopping_for: str = "self"
    memories: dict[str, str] = field(default_factory=dict)
    searches: dict = field(default_factory=dict)

    def resolve(self, ledger):
        result = ledger.model_copy(deep=True)
        applied, overridden = {}, []
        if self.shopping_for == "self":
            if value := self.memories.get(_BUDGET):
                if (
                    result.max_price_usd is not None
                    or result.bundle_budget_usd is not None
                    or "max_price_usd" in result.cleared_fields
                ):
                    overridden.append(_BUDGET)
                else:
                    result.max_price_usd = float(value)
                    applied[_BUDGET] = result.max_price_usd
            if value := self.memories.get(_MATERIAL):
                if _MATERIAL in result.cleared_fields or any(
                    canonical_term(v) == canonical_term(value)
                    for v in result.hard_constraints.values()
                ):
                    overridden.append(_MATERIAL)
                else:
                    if value not in result.excluded_terms:
                        result.excluded_terms.append(value)
                    applied[_MATERIAL] = value
        return result, applied, overridden


def active_preferences(conn, state):
    if state.shopping_for == "third_party":
        return state.third_party_ledger
    defaults = {m.key: m.value for m in list_user_memories(conn)}
    return TurnConstraints(memories=defaults).resolve(state.ledger)[0]


def mark_cleared(ledger, key, cleared):
    if cleared and key not in ledger.cleared_fields:
        ledger.cleared_fields.append(key)
    elif not cleared and key in ledger.cleared_fields:
        ledger.cleared_fields.remove(key)


def _looser(key, old, new):
    return old is not None and (new is None or (new > old if key == "max_price_usd" else new < old))


def weakened(before, after):
    for key in LIMITS:
        old, new = getattr(before, key), getattr(after, key)
        if _looser(key, old, new):
            return key
    for key, value in before.hard_constraints.items():
        if canonical_term(after.hard_constraints.get(key, "")) != canonical_term(value):
            return key
    if set(map(normalize, before.excluded_terms)) - set(map(normalize, after.excluded_terms)):
        return "excluded_terms"
    if before.category and not category_words(before.category) <= category_words(
        after.category or ""
    ):
        return "category"


def item_preferences(ledger, request):
    """Scope a bundle's per-item requirements to the corresponding catalog search."""
    words = category_words(request.category or request.query)
    for part in ledger.bundle_parts:
        part_words = category_words(part.category or "")
        head = part.category.split()[-1] if part.category else ""
        if (
            (part_words and part_words <= words)
            or (head and head in words)
            or (head == "hat" and "cap" in words)
            or (head == "backpack" and "bag" in words)
        ):
            item = ledger.model_copy(deep=True)
            item.category = part.category
            for key in ("material", "color"):
                if value := getattr(part, key):
                    item.hard_constraints[key] = value
            for term in part.must_include:
                item.hard_constraints[term] = term
            return item
    return ledger


def filters_for(ledger, requested=None):
    filters = SearchFilters.model_validate(requested.model_dump() if requested else {})
    filters.query = " ".join([filters.query, *ledger.soft_preferences]).strip()
    filters.must_exclude = list(dict.fromkeys(ledger.excluded_terms + filters.must_exclude))
    for key, value in ledger.hard_constraints.items():
        if key.casefold() in _SKU_ONLY_KEYS:
            continue
        if key in ("brand", "color", "material"):
            setattr(filters, key, value)
        else:
            filters.must_include.append(value)
    filters.must_include = list(dict.fromkeys(filters.must_include))
    filters.category = filters.category or ledger.category
    for key in LIMITS:
        if getattr(filters, key) is None:
            setattr(filters, key, getattr(ledger, key))
    if filters.max_price_usd is None and ledger.bundle_budget_usd is not None:
        filters.max_price_usd = ledger.bundle_budget_usd
    return filters


def search_conflict(ledger, request):
    for key in LIMITS:
        old, new = getattr(ledger, key), getattr(request, key)
        if key in request.model_fields_set and _looser(key, old, new):
            return key
    if ledger.category and "category" in request.model_fields_set:
        if not category_words(ledger.category) <= category_words(request.category or ""):
            return "category"
    for key in ("color", "material", "brand"):
        value = ledger.hard_constraints.get(key)
        if value and key in request.model_fields_set:
            if canonical_term(getattr(request, key) or "") != canonical_term(value):
                return key
    if (
        "must_include" in request.model_fields_set
        and not request.must_include
        and any(
            key not in ("material", "color", "brand") and key.casefold() not in _SKU_ONLY_KEYS
            for key in ledger.hard_constraints
        )
    ):
        return "must_include"
    if (
        "must_exclude" in request.model_fields_set
        and not request.must_exclude
        and ledger.excluded_terms
    ):
        return "must_exclude"
    required = [request.material, request.color, *request.must_include]
    if set(map(canonical_term, ledger.excluded_terms)) & {canonical_term(v) for v in required if v}:
        return "excluded_terms"
    if set(map(canonical_term, ledger.hard_constraints.values())) & set(
        map(canonical_term, request.must_exclude)
    ):
        return "must_exclude"


_TYPES = {
    "徒步靴": "hiking boot",
    "登山靴": "hiking boot",
    "双肩包": "backpack",
    "背包": "backpack",
    "夹克": "jacket",
    "皮带": "belt",
    "围巾": "scarf",
    "靴": "boot",
    "帽": "hat",
}
_FREE = r"(?:不限|随便|不限制|放开|无所谓|不要求|没要求|取消限制)"
_PRICE = re.compile(
    r"(?:预算|上限|最多|不超过|别超过|总共|合计|一共)"
    r"(?:可以)?(?:上限|最多|不超过|改为|改成|调整到|放宽到|放到|提高到|加到|降到|改到|涨到|为|是|到|在)?"
    r"\$?(\d+(?:\.\d+)?)(?![\d.]|元|人民币)|"
    r"\$?(\d+(?:\.\d+)?)(?:美元|美金|刀)(?:以内|以下|封顶)|"
    r"(?:提高到|放宽到|加到|降到)\$?(\d+(?:\.\d+)?)(?:美元|美金|刀)"
)
_RATING = re.compile(
    r"(?:评分|至少)(?:可以)?(?:不低于|最低|至少|大于等于|降到|放宽到|改为|改成|提高到|≥)?([0-5](?:\.\d+)?)"
    r"(?![\d.]|美元|美金|刀|元)"
)


def _attributes(text):
    result = {}
    for key, terms in (("color", _COLORS), ("material", _MATERIALS)):
        matches = {v for k, v in terms.items() if k in text and not k.isascii()}
        matches.update(terms[t] for t in re.findall(r"[a-z]+", text) if t in terms)
        if len(matches) == 1:
            result[key] = matches.pop()
    if "防水" in text or "waterproof" in text:
        result["feature"] = "waterproof"
    return result


def sync_user(ledger: PreferenceLedger, message: str, defaults: dict, *, memory_only=False):
    """Only user text may release existing limits. Model deltas are checked afterwards."""
    if memory_only and not re.search("挑|找|买|看看|这次|本次", message):
        return
    text = re.sub(r"\s+", "", strip_invisible(message).lower())
    # A hypothetical relaxation is not a change of consent.
    text = re.split(r"如果|假如|要是|能不能|可不可以|不要放宽|别放宽", text)[0]
    if re.search("可以吗|行不行|先别改|先不改|不要改|不要取消", text):
        return
    negative = explicit_exclusions(text, scoped=True)
    types = list(re.finditer("|".join(_TYPES), text))
    bundle = bool(re.search(r"整套|一套|组合|搭配|再搭|总共|总预算|合起来|一共|件套", text))
    if bundle and len(types) > 1:
        ledger.bundle_parts = []
        start = 0
        for match in types:
            chunk = text[start : match.start()]
            if "或" in chunk and ledger.bundle_parts:
                start = match.end()
                continue
            attrs = {k: v for k, v in _attributes(chunk).items() if v not in negative}
            include = [attrs.pop("feature")] if "feature" in attrs else []
            ledger.bundle_parts.append(
                SearchFilters(category=_TYPES[match.group()], must_include=include, **attrs)
            )
            start = match.end()
        ledger.category = None
    elif len(types) == 1 and not bundle and not re.search("比较|对比|报价", text):
        ledger.bundle_parts = []
        ledger.bundle_budget_usd = None
        category = _TYPES[types[0].group()]
        if category not in category_words(ledger.category or ""):
            ledger.category = category

    if re.search(rf"(?:预算|价格){_FREE}|(?:不限|取消|放开|不限制)(?:预算|限价)", text):
        ledger.max_price_usd = ledger.min_price_usd = ledger.bundle_budget_usd = None
        mark_cleared(ledger, "max_price_usd", True)
    elif price := _PRICE.search(text):
        amount = float(price[1] or price[2] or price[3])
        if bundle:
            ledger.bundle_budget_usd = amount
        else:
            ledger.max_price_usd = amount
            mark_cleared(ledger, "max_price_usd", False)
    if re.search(rf"评分{_FREE}|(?:不限|取消)评分", text):
        ledger.min_rating = None
    elif rating := _RATING.search(text) or re.search(r"([0-5](?:\.\d+)?)(?:分|星)以上", text):
        ledger.min_rating = float(rating[1])

    def revoke(term):
        ledger.excluded_terms = [t for t in ledger.excluded_terms if normalize(t) != term]
        ledger.soft_preferences = [t for t in ledger.soft_preferences if normalize(t) != term]
        ledger.hard_constraints = {
            k: v for k, v in ledger.hard_constraints.items() if k != term and normalize(v) != term
        }
        if term not in ledger.revoked_history:
            ledger.revoked_history.append(term)

    for key, label in (("color", "颜色"), ("material", "材质"), ("feature", "防水")):
        if re.search(rf"{label}{_FREE}|(?:不限|取消|不要求){label}", text):
            if old := ledger.hard_constraints.get(key):
                revoke(normalize(old))
            revoke(key)
    for term in negative:
        revoke(term)
        ledger.excluded_terms.append(term)
        if term == defaults.get(_MATERIAL):
            mark_cleared(ledger, _MATERIAL, False)
    for key, term in _attributes(text).items():
        if term in negative or re.search(r"不是不要|不要.*[?？]|不喜欢|不要求防水|防水随便", text):
            continue
        allow = any(
            re.search(re.escape(k) + r"(?:也可以|也行|可以了|不用排除)", text)
            for k, v in (_COLORS | _MATERIALS).items()
            if v == term
        )
        if not allow and (
            ledger.bundle_parts
            or not types
            and not re.search(r"改要|要用|必须|一定要|只要|改成|换成|改为|想要|想买|防水", text)
        ):
            continue
        if term in map(normalize, ledger.excluded_terms) or term == defaults.get(_MATERIAL):
            revoke(term)
            if term == defaults.get(_MATERIAL):
                mark_cleared(ledger, _MATERIAL, True)
        if not allow:
            ledger.hard_constraints[key] = term
