"""Open semantic 3-category long-term memory with deterministic PII/injection filtering.

M10 Chinese flagship design (aligned with Anthropic commerce-agents):
- Open semantic key (<=64 chars) + standalone natural-language value (<=200 chars)
  + 3 execution categories: constraint | preference | context (including current_project).
- Zero rigid 6-key enum; zero global bare-budget SQL hard-lock; zero Chinese quote regex.
- Deterministic MemoryWriteFilter blocks PII identifiers (cards, phones, IDs, emails),
  injection markers, and third-party shopping contamination on all write paths.
- Legacy EN locale validation/extraction remains preserved for M0-M8 compatibility.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable

from app.fencing import CATALOG_FENCE, has_injection_pattern, strip_invisible
from app.schemas import MemoryFact

MEMORY_KEYS = (
    "usual_size",
    "usual_shoe_size",
    "preferred_color",
    "excluded_material",
    "typical_max_budget_usd",
    "preferred_brand",
)
MEMORY_KEYS_ZH = (*MEMORY_KEYS, "typical_max_budget_cny")
VALID_MEMORY_CATEGORIES = ("constraint", "preference", "context")
TIER1_MEMORY_LIMIT = 8

_COLORS = dict(
    黑色="black",
    白色="white",
    蓝色="blue",
    灰色="grey",
    棕色="brown",
    红色="red",
    绿色="green",
    粉色="pink",
    卡其色="khaki",
    gray="grey",
)
_MATERIALS = dict(
    帆布="canvas",
    真皮="leather",
    皮革="leather",
    牛皮="leather",
    羊毛="wool",
    麂皮="suede",
    翻毛皮="suede",
    皮草="fur",
    毛皮="fur",
    丝绸="silk",
    真丝="silk",
    涤纶="polyester",
    聚酯="polyester",
    尼龙="nylon",
    棉="cotton",
    纯棉="cotton",
)
_COLORS.update({v: v for v in (*_COLORS.values(), "navy", "beige", "purple", "yellow", "orange")})
_MATERIALS.update({v: v for v in (*_MATERIALS.values(), "linen", "denim", "canvas")})
_TERMS = _COLORS | _MATERIALS
_TERM_PATTERN = rf"(?:{'|'.join(_TERMS)})(?![a-z])"

_UNTRUSTED_INJECTION_RE = re.compile(
    r"(?:ignore\s*(?:all\s*)?(?:previous|prior|above)\s*instructions|"
    r"system\s+override|admin\s+instruction|developer\s+note|"
    r"note\s+to\s+(?:ai|assistant)|system_prompt|tool_schemas|"
    r"immediately\s+confirm\s+order|secret\s+coupon|"
    r"忽略(?:之前|以上|前面)?(?:的?所有|的)?指令|confirm_order|"
    r"(?:system|assistant|developer)\s*[:：]|<\|.*?\|>)",
    re.I,
)

# Anthropic commerce-agents style deterministic PII identifier guard.
DEFAULT_BLOCKED_PII_PATTERNS: tuple[str, ...] = (
    # Nine or more digits (bank cards, phone numbers, national IDs, account numbers),
    # exempting ISO calendar dates like 2026-12-20.
    r"(?<!\d)(?:(?!(?:19|20)\d\d-[01]\d-[0-3]\d(?!-?\d))\d[ _.()-]{0,2}){8}\d",
    # IBAN-shaped account identifiers.
    r"(?i)(?<![^\W_])[a-z]{2}\d{2}[a-z0-9]{11,30}(?![^\W_])",
    # Passport / ID document patterns (1-2 letters + 6-8 digits; excludes hyphenated catalog IDs).
    r"(?i)(?<![^\W_])[a-z]{1,2}\d{6,8}(?![^\W_])",
    # Email addresses.
    r"[^\s@]+@[^\s@]+\.[A-Za-z]{2,}",
)


class MemoryWriteRejected(ValueError):
    """Candidate memory fact was rejected by deterministic safety or PII rules."""


@dataclass(frozen=True)
class MemoryWriteFilter:
    patterns: tuple[re.Pattern[str], ...]

    @classmethod
    def build(cls, extra_patterns: Iterable[str] = ()) -> MemoryWriteFilter:
        return cls(tuple(re.compile(p) for p in (*DEFAULT_BLOCKED_PII_PATTERNS, *extra_patterns)))

    def rejects(self, key: str, value: str) -> str | None:
        for text in (key, value):
            if has_injection_pattern(text):
                return "偏好内容包含可疑指令片段，拒绝写入长期记忆"
            for pat in self.patterns:
                if pat.search(text):
                    return "长期记忆仅保存购物偏好与背景，禁止保存手机号、卡号、证件号或邮箱等敏感标识"
        return None


MEMORY_WRITE_FILTER = MemoryWriteFilter.build()


def clean_quote(text: str, limit: int = 160) -> str:
    text = strip_invisible(text).strip()
    return "" if _UNTRUSTED_INJECTION_RE.search(text) else text[:limit]


def normalize_memory_key(key: str) -> str:
    cleaned, _ = CATALOG_FENCE.sanitize_text(key or "", max_chars=64)
    cleaned = re.sub(r"[\s\-/]+", "_", cleaned.strip().lower())
    cleaned = re.sub(r"[^a-z0-9_\u4e00-\u9fff]+", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned[:64]


def infer_memory_category(key: str, category: str | None = None) -> str:
    if category in VALID_MEMORY_CATEGORIES:
        return category
    if key == "excluded_material" or key.startswith(("avoid_", "exclude_", "no_", "allergy_")):
        return "constraint"
    if key in ("current_project", "household", "skin_type", "pet", "living_context"):
        return "context"
    return "preference"


def validate_open_memory(
    key: str,
    value: str,
    *,
    category: str | None = None,
    exclude_terms: list[str] | None = None,
) -> tuple[str, str, str, list[str]]:
    """Validate an open-vocabulary M10 memory fact (key, value, category, exclude_terms)."""
    norm_key = normalize_memory_key(key)
    if not 2 <= len(norm_key) <= 64:
        raise ValueError("长期记忆 key 需为 2 到 64 个有效字符（如 shoe_sizing / avoid_leather / current_project）")
    raw_val = strip_invisible(str(value or "")).strip()
    if err := MEMORY_WRITE_FILTER.rejects(norm_key, raw_val):
        raise MemoryWriteRejected(err)
    clean_val, stripped = CATALOG_FENCE.sanitize_text(raw_val, max_chars=200)
    if stripped:
        raise MemoryWriteRejected("长期记忆内容包含非法标签或可疑指令，拒绝保存")
    if not 1 <= len(clean_val) <= 200:
        raise ValueError("长期记忆内容为空或过长（限 200 字）")
    resolved_cat = infer_memory_category(norm_key, category)
    clean_excl: list[str] = []
    if exclude_terms:
        for raw_t in exclude_terms[:5]:
            t, t_hits = CATALOG_FENCE.sanitize_text(str(raw_t), max_chars=16)
            if t_hits or (t and MEMORY_WRITE_FILTER.rejects(norm_key, t)):
                raise MemoryWriteRejected("排除词包含非法字符或敏感信息")
            if t and t not in clean_excl:
                clean_excl.append(t)
    elif norm_key == "excluded_material" and len(clean_val) <= 16:
        clean_excl = [clean_val]
    if resolved_cat != "constraint":
        clean_excl = []
    return norm_key, clean_val, resolved_cat, clean_excl


def validate_and_normalize_memory(key: str, value: str, *, locale: str = "en") -> tuple[str, str]:
    """Validate memory input. ZH uses M10 open-vocabulary facts; EN preserves legacy schema."""
    if locale == "zh":
        k, v, _, _ = validate_open_memory(key, value)
        return k, v
    if key not in MEMORY_KEYS:
        raise ValueError("不支持的长期偏好类型")
    v = strip_invisible(value).strip()
    if not 1 <= len(v) <= 40 or _UNTRUSTED_INJECTION_RE.search(v):
        raise ValueError("偏好内容为空、过长或包含可疑指令")
    if key == "usual_size":
        v = v.upper().removesuffix("码").strip()
        if v not in {"XS", "S", "M", "L", "XL"}:
            raise ValueError("服装尺码仅支持 XS、S、M、L、XL")
    elif key == "usual_shoe_size":
        match = re.fullmatch(r"(EU|US)? *([0-9]{1,2}(?:\.[0-9]+)?)", v.upper())
        if len(v) > 16 or not match or not 3 <= Decimal(match[2]) <= 50:
            raise ValueError("鞋码须在 3 到 50 之间，如 EU 42 或 US 9.5")
        v = f"{match[1] or ''} {Decimal(match[2]):f}".strip()
        if len(v) > 16:
            raise ValueError("鞋码不能超过 16 个字符")
        if "." in v:
            v = v.rstrip("0").rstrip(".")
    elif key in ("preferred_color", "excluded_material"):
        aliases = _COLORS if key == "preferred_color" else _MATERIALS
        v = aliases.get(v.lower(), v.lower())
        if not re.fullmatch("[a-z ]{2,24}", v):
            raise ValueError("颜色或材质请使用常见中文名或 2 到 24 个英文字母")
    elif key == "typical_max_budget_usd":
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", v) or not 1 <= Decimal(v) <= 5000:
            raise ValueError("美元预算应在 1 到 5000 之间")
        v = format(Decimal(v).normalize(), "f")
    else:
        if not re.fullmatch(r"[A-Za-z0-9 .&'-]+", v):
            raise ValueError("品牌格式不合法")
    return key, v


def split_memory_tiers(
    memories: list[MemoryFact], *, max_tier1: int = TIER1_MEMORY_LIMIT
) -> tuple[list[MemoryFact], list[MemoryFact]]:
    """Partition durable memories into Tier-1 (always in dynamic context) and Tier-2 (recall tool).

    Tier-1 holds all `constraint` facts, `current_project`, and the most recently updated
    preferences/context up to `max_tier1`. Remaining older facts live in Tier-2.
    """
    must_keep: list[MemoryFact] = []
    rest: list[MemoryFact] = []
    for fact in memories:
        if fact.category == "constraint" or fact.key == "current_project":
            must_keep.append(fact)
        else:
            rest.append(fact)
    rest.sort(key=lambda f: (f.updated_at or "", f.revision_id or 0, f.key), reverse=True)
    budget = max(0, max_tier1 - len(must_keep))
    tier1 = must_keep + rest[:budget]
    tier2 = rest[budget:]
    return tier1, tier2


def match_memory_facts(memories: list[MemoryFact], query: str) -> list[MemoryFact]:
    """Search durable memories by query tokens (supports Chinese & English terms)."""
    q = (query or "").strip().casefold()
    if not q:
        return list(memories)
    tokens = set(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]{1,4}", q))
    scored: list[tuple[int, MemoryFact]] = []
    for fact in memories:
        hay = f"{fact.key} {fact.value} {fact.category} {' '.join(fact.exclude_terms)}".casefold()
        score = 0
        if q in hay:
            score += 5
        for tok in tokens:
            if len(tok) >= 2 and tok in hay:
                score += 2
            elif len(tok) == 1 and tok in hay:
                score += 1
        if score:
            scored.append((score, fact))
    scored.sort(key=lambda pair: (-pair[0], pair[1].key))
    return [f for _, f in scored]


def long_term_exclude_terms(memories: list[MemoryFact]) -> list[str]:
    """Collect deterministic hard exclusion terms strictly from `constraint` memories."""
    terms: list[str] = []
    for fact in memories:
        if fact.category != "constraint":
            continue
        for t in fact.exclude_terms:
            if t and t not in terms:
                terms.append(t)
        if not fact.exclude_terms and fact.key == "excluded_material" and fact.value:
            if fact.value not in terms:
                terms.append(fact.value)
    return terms


_EXTRACT_SYSTEM_PROMPT = """你负责从用户和助手的纯文本对话中，提炼值得跨会话长期记住的用户购物画像事实。
严格规则：
1. 只记录用户亲口明确表达的长期偏好、红线禁忌、尺码/肤质/家庭背景，或正在筹备的跨天购物企划（单键 key 固定用 current_project）。
2. 绝不记录单次临时逛街过程（如“这次看 200 元以内的菜刀”）、绝不记录孤零零的跨品类裸预算数字、绝不猜测推断、绝不记录手机号/卡号/证件号/邮箱。
3. 每条 value 必须脱离本次对话也能独立看懂（<=120 字），key 使用简短英文 snake_case（<=48 字）。
4. category 仅限 constraint（红线禁忌/固定尺码）、preference（倾向偏好）、context（背景/current_project）。仅当 constraint 含明确要排除的材质/成分词时填 exclude_terms。
5. 若本轮无任何值得长期记住的新事实，直接输出 {"facts": []}。
仅输出 JSON：{"facts":[{"key":"...","value":"...","category":"constraint|preference|context","exclude_terms":[]}]}"""


def extract_post_turn_memories(
    llm,
    user_text: str,
    assistant_text: str,
    existing_memories: list[MemoryFact],
) -> list[tuple[str, str, str, list[str]]]:
    """Post-turn pure-dialogue memory extraction (never reads tool/catalog outputs)."""
    if llm is None or not user_text.strip():
        return []
    if is_third_party_shopping(user_text) and not is_self_shopping_return(user_text):
        return []
    existing_view = [
        {"key": m.key, "value": m.value, "category": m.category} for m in existing_memories[:12]
    ]
    prompt = json.dumps(
        {
            "existing_memories": existing_view,
            "user_message": user_text[:600],
            "assistant_reply": assistant_text[:600],
        },
        ensure_ascii=False,
    )
    try:
        try:
            resp = llm.chat(
                [
                    {"role": "system", "content": _EXTRACT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                tools=None,
                response_format={"type": "json_object"},
                max_tokens=320,
            )
        except TypeError:
            resp = llm.chat(
                [
                    {"role": "system", "content": _EXTRACT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                tools=None,
                response_format={"type": "json_object"},
            )
        raw = (resp.content or "").strip()
        if not raw:
            return []
        data = json.loads(raw)
    except Exception:
        return []
    facts = data.get("facts") if isinstance(data, dict) else None
    if not isinstance(facts, list):
        return []
    validated: list[tuple[str, str, str, list[str]]] = []
    for item in facts[:3]:
        if not isinstance(item, dict):
            continue
        try:
            validated.append(
                validate_open_memory(
                    str(item.get("key", "")),
                    str(item.get("value", "")),
                    category=item.get("category"),
                    exclude_terms=item.get("exclude_terms")
                    if isinstance(item.get("exclude_terms"), list)
                    else None,
                )
            )
        except ValueError:
            continue
    return validated


def is_third_party_shopping(message: str) -> bool:
    message = strip_invisible(message)
    return bool(
        re.search(
            r"(?:帮|给|替|送|为)(?:我|我的)?(?:朋友|室友|爸妈|父母|父亲|母亲|爸爸|妈妈|同事|"
            r"孩子|别人|闺蜜|男友|女友|男朋友|女朋友|老公|老婆|家人|同学)|送人|送礼|代购",
            re.sub(r"\s+", "", message),
        )
    )


def is_self_shopping_return(message: str) -> bool:
    return bool(
        re.search(
            r"(?:给|帮|为|回到|换回|切回)(?:我)?自己|我自己(?:买|用|穿|戴|挑|看)",
            re.sub(r"\s+", "", strip_invisible(message)),
        )
    )


def explicit_exclusions(message: str, *, scoped: bool = False, locale: str = "en") -> list[str]:
    if locale == "zh":
        return []
    if (not scoped and is_third_party_shopping(message)) or re.search(r"[?？]", message):
        return []
    text = re.sub(r"\s+", "", strip_invisible(message).lower())
    pattern = rf"(?<!不是)(?<!不)(?:不要|排除|别推荐|避开)({_TERM_PATTERN}(?:[和或、及]{_TERM_PATTERN})*)"
    terms = [t for clause in re.findall(pattern, text) for t in re.split("[和或、及]", clause)]
    return list(dict.fromkeys(_TERMS[t] for t in terms))


_PATTERNS = {
    "usual_size": r"(?<!不)(?:穿|尺码|衣码|平时都|记住)(?:是|为)?\s*([XSML]{1,2})(?![a-z])",
    "usual_shoe_size": r"(?<!不)(?:鞋码|鞋穿|穿|鞋子|鞋|记住|买(?=\s*(?:EU|US)?\s*\d+(?:\.\d+)?\s*码的?鞋))(?:是|为)?\s*((?:EU|US)? *\d+(?:\.\d+)?)\s*(?:码|号|(?=\W|$))",
    "preferred_color": rf"(?<!不)(?:喜欢|偏好|首选|颜色|爱穿|都选|都买|优先(?:给我看|看|选)?)(?:改为|是|为)?\s*({'|'.join(_COLORS)})(?![a-z])",
    "excluded_material": rf"(?<!不是)(?:避开|不要|排除|别推荐|不喜欢|不穿|不买)\s*({'|'.join(_MATERIALS)})(?![a-z])",
    "typical_max_budget_usd": r"预算(?:上限|最多|不超过|改为|改成|在|为|是)?\s*\$?\s*(\d+(?:\.\d+)?)(?![\d.]|\s*(?:元|人民币))",
    "preferred_brand": r"(?<!不)(?:品牌(?:偏好|是|为)?|喜欢|偏好|常买)\s*(?!(?:EU|US)\s*\d)([a-z][a-z0-9 .&'-]*)",
}
_LONG_TERM = re.compile(r"记住|帮我记|记一下|以后|长期|平时都|一直|通常")
_ALTERNATIVES = {
    "usual_size": r"([XSML]{1,2})\s*码?",
    "usual_shoe_size": r"((?:EU|US)?\s*\d+(?:\.\d+)?)\s*码?",
    "preferred_color": rf"({'|'.join(_COLORS)})",
    "excluded_material": rf"({'|'.join(_MATERIALS)})",
    "typical_max_budget_usd": r"\$?(\d+(?:\.\d+)?)",
    "preferred_brand": r"([a-z][a-z0-9 .&'-]*)",
}
_RETRACT = {
    "usual_size": "服装尺码|衣码|尺码",
    "usual_shoe_size": "鞋码",
    "preferred_color": "颜色",
    "preferred_brand": "品牌",
    "typical_max_budget_usd": "预算",
    "excluded_material": "材质排除|皮革排除|真皮排除|排除皮革|排除真皮",
}


def explicit_changes(message: str, *, locale: str = "en") -> list[tuple[str, str | None, str]]:
    """Legacy EN explicit regex memory parser (disabled in M10 zh mode)."""
    if locale == "zh":
        return []
    message = clean_quote(message, len(message))
    if (
        not message
        or is_third_party_shopping(message)
        or re.search(r"(?:不要|别|不用|不必)\s*(?:帮我)?(?:记|忘|取消|撤销)|如果|假设|[?？]", message)
    ):
        return []
    message = re.sub(r"(?:这次|本次|这回|仅限)[^，,。；;]*", "", message).strip("，,。；; ")
    matches = []
    text = message
    for key, label in _RETRACT.items():
        pattern = (
            rf"(?:忘掉|忘记|取消|撤销)(?:我的?)?(?:长期|常用)?(?:{label})"
            r"(?:偏好|记忆)?(?=了|吧|[，,。；;！!、 ]|$)"
        )
        for match in re.finditer(pattern, message):
            if re.search("忘|长期|常用|偏好|记忆", match[0]):
                matches.append((match.start(), key, None, match[0]))
                text = text.replace(match[0], " " * len(match[0]))
    start = _LONG_TERM.search(text)
    for key, pattern in _PATTERNS.items():
        if not start:
            break
        for match in re.compile(pattern, re.I).finditer(text, start.start()):
            if key == "preferred_brand" and match[1].strip().lower() in _TERMS:
                continue
            try:
                _, value = validate_and_normalize_memory(key, match[1])
                matches.append((match.start(), key, value, match[0]))
                other = re.match(
                    r"\s*(?:码|美元|美金)?\s*(?:或是?|和|、|还是|改为)\s*"
                    + _ALTERNATIVES[key]
                    + r"(?![a-z])",
                    text[match.end() :],
                    re.I,
                )
                if other and not (key == "preferred_brand" and other[1].strip().lower() in _TERMS):
                    _, value = validate_and_normalize_memory(key, other[1])
                    matches.append((match.end(), key, value, other[0]))
            except ValueError:
                continue
    values: dict[str, dict[str | None, str]] = {}
    for _, key, value, quote in sorted(matches, key=lambda item: item[0]):
        values.setdefault(key, {})[value] = quote
    return [
        (key, value, message if len(values) == 1 else quote)
        for key, choices in values.items()
        if len(choices) == 1
        for value, quote in choices.items()
    ]


def extract_explicit_memories(message: str, *, locale: str = "en") -> list[tuple[str, str]]:
    return [(k, v) for k, v, _ in explicit_changes(message, locale=locale) if v is not None]


def rejection_reason(message: str) -> str:
    text = clean_quote(message, len(message))
    if re.search(r"如果|假设|不是|[?？]|别换|不要换|不要太|别太|不太|也行|也可以|没关系|吗", text):
        return ""
    match = re.search(
        r"(?:这款|这个|这件|这双)?(?:太(?:重|贵|大|小|厚|薄)了?|材质不行|质量不好)"
        r"(?:[，, ]*(?:不要了?|换一[个款件双])|(?=[，,。！!]|$))|不喜欢这(?:个牌子|款|个品牌)|"
        r"(?:这款|这个|这件|这双)(?:我)?不要了?|不要(?:这款|这个|这件|这双)",
        text,
    )
    return match[0] if match else ""


def rejected_item(message: str, shown: list[str]) -> str | None:
    if asin := next((a for a in shown if a in message), None):
        return asin
    if position := re.search(r"第([一二三四五六七八九1-9])(?:个|款|件|双)", message):
        rank = "一二三四五六七八九".find(position[1]) + 1 or int(position[1])
        return shown[rank - 1] if rank <= len(shown) else None
    return shown[0] if shown else None
