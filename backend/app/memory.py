"""Explicit, validated defaults for the local shopper."""

import re
from decimal import Decimal
from unicodedata import category

MEMORY_KEYS = ("usual_size", "usual_shoe_size", "preferred_color", "excluded_material",
               "typical_max_budget_usd", "preferred_brand")
MEMORY_KEYS_ZH = (*MEMORY_KEYS, "typical_max_budget_cny")
_COLORS = dict(黑色="black", 白色="white", 蓝色="blue", 灰色="grey", 棕色="brown",
               红色="red", 绿色="green", 粉色="pink", 卡其色="khaki", gray="grey")
_MATERIALS = dict(帆布="canvas", 真皮="leather", 皮革="leather", 牛皮="leather", 羊毛="wool", 麂皮="suede",
                  翻毛皮="suede", 皮草="fur", 毛皮="fur", 丝绸="silk", 真丝="silk",
                  涤纶="polyester", 聚酯="polyester", 尼龙="nylon", 棉="cotton", 纯棉="cotton")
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
    r"(?:system|assistant|developer)\s*[:：]|<\|.*?\|>)", re.I,
)


def strip_invisible(text: str) -> str:
    return "".join(c for c in text if category(c) not in ("Cf", "Cc", "Cs"))


def clean_quote(text: str, limit=160) -> str:
    text = strip_invisible(text).strip()
    return "" if _UNTRUSTED_INJECTION_RE.search(text) else text[:limit]


def validate_and_normalize_memory(key: str, value: str, *, locale: str = "en") -> tuple[str, str]:
    valid_keys = MEMORY_KEYS_ZH if locale == "zh" else MEMORY_KEYS
    if key not in valid_keys:
        raise ValueError("不支持的长期偏好类型")
    v = strip_invisible(value).strip()
    if not 1 <= len(v) <= 40 or _UNTRUSTED_INJECTION_RE.search(v):
        raise ValueError("偏好内容为空、过长或包含可疑指令")
    if key == "usual_size":
        v = v.upper().removesuffix("码").strip()
        allowed_sizes = {"XS", "S", "M", "L", "XL", "XXL"} if locale == "zh" else {"XS", "S", "M", "L", "XL"}
        if v not in allowed_sizes:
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
        if locale == "zh":
            v = v.strip()
            if not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9 ]{1,16}", v):
                raise ValueError("颜色、材质或忌口成分仅支持 1 到 16 个中英文字符")
        else:
            aliases = _COLORS if key == "preferred_color" else _MATERIALS
            v = aliases.get(v.lower(), v.lower())
            if not re.fullmatch("[a-z ]{2,24}", v):
                raise ValueError("颜色或材质请使用常见中文名或 2 到 24 个英文字母")
    elif key == "typical_max_budget_usd":
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", v) or not 1 <= Decimal(v) <= 5000:
            raise ValueError("美元预算应在 1 到 5000 之间")
        v = format(Decimal(v).normalize(), "f")
    elif key == "typical_max_budget_cny":
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", v) or not 5 <= Decimal(v) <= 50000:
            raise ValueError("人民币预算应在 5 到 50000 之间")
        v = format(Decimal(v).normalize(), "f")
    else:
        pattern = r"[\u4e00-\u9fffA-Za-z0-9 .&'_-]+" if locale == "zh" else r"[A-Za-z0-9 .&'-]+"
        if not re.fullmatch(pattern, v):
            raise ValueError("品牌格式不合法")
    return key, v


def is_third_party_shopping(message: str) -> bool:
    message = strip_invisible(message)
    return bool(re.search(
        r"(?:帮|给|替|送|为)(?:我|我的)?(?:朋友|室友|爸妈|父母|父亲|母亲|爸爸|妈妈|同事|"
        r"孩子|别人|闺蜜|男友|女友|男朋友|女朋友|老公|老婆|家人|同学)|送人|送礼|代购",
        re.sub(r"\s+", "", message),
    ))


def is_self_shopping_return(message: str) -> bool:
    return bool(re.search(r"(?:给|帮|为|回到|换回|切回)(?:我)?自己|我自己(?:买|用|穿|戴|挑|看)",
                          re.sub(r"\s+", "", strip_invisible(message))))


def explicit_exclusions(message: str, *, scoped=False, locale: str = "en") -> list[str]:
    if locale == "zh":
        # M9.5: Chinese exclusions are extracted by LLM Tool Calling (update_preferences), not NL regex.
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


def _compact_norm(text: str) -> str:
    return re.sub(r"[\s，,。；;！!？?、·\"'“”‘’()（）\[\]【】]+", "", strip_invisible(text).casefold())


def verify_memory_quote(quote: str, user_message: str, *, action: str = "set") -> str | None:
    """Deterministic quote gate for explicit LLM manage_user_memory tool calls (zero wordlists)."""
    clean_q = clean_quote(quote or "")
    clean_msg = clean_quote(user_message or "", len(user_message or ""))
    nq, nm = _compact_norm(clean_q), _compact_norm(clean_msg)
    if not clean_q or len(nq) < 2:
        return "source_quote 不能为空，必须逐字引用本轮用户原话"
    if nq not in nm:
        return "source_quote 必须来自本轮用户原话的逐字子串"
    idx = nm.find(nq)
    if re.search(r"(?:不要|别|先别|不必|不用|先不|勿)$", nm[:idx]):
        return "引用内容前存在否定词（不要/别），禁止修改长期记忆"
    if is_third_party_shopping(clean_msg) and not is_self_shopping_return(clean_msg):
        return "代购/送礼场景禁止写入或修改本人长期记忆"
    if re.search(
        r"(?:不要|别|不用|不必|先不|先不用)\s*(?:帮我)?(?:记|记住|保存|忘|忘掉|删除|取消|撤销)|随便看看|[?？]|如果|假设|假如",
        clean_msg,
    ):
        return "本轮为试探/浏览/明确拒绝语句，禁止修改长期记忆"
    if action == "set":
        # Require the quoted clause or message not to be purely one-off ("这次/本次/今天").
        if re.search(r"^(?:这次|本次|这回|今天|仅限)", clean_q.strip()):
            return "单次临时需求（这次/本次）不得写入长期记忆"
    return None


def explicit_changes(message: str, *, locale: str = "en") -> list[tuple[str, str | None, str]]:
    """Return key, value (None for retraction) and the user's evidence for that key."""
    if locale == "zh":
        # M9.5: Chinese long-term memory writes/retractions are invoked explicitly by the LLM
        # via manage_user_memory and deterministically gated by verify_memory_quote().
        return []
    message = clean_quote(message, len(message))
    if (not message or is_third_party_shopping(message)
            or re.search(r"(?:不要|别|不用|不必)\s*(?:帮我)?(?:记|忘|取消|撤销)|如果|假设|[?？]", message)):
        return []
    # A temporary clause must never inherit an earlier opt-in.
    message = re.sub(r"(?:这次|本次|这回|仅限)[^，,。；;]*", "", message).strip("，,。；; ")
    matches = []
    text = message
    for key, label in _RETRACT.items():
        pattern = (rf"(?:忘掉|忘记|取消|撤销)(?:我的?)?(?:长期|常用)?(?:{label})"
                   r"(?:偏好|记忆)?(?=了|吧|[，,。；;！!、 ]|$)")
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
                # Also catch elided predicates such as “预算 50 美元或 80 美元”.
                other = re.match(r"\s*(?:码|美元|美金)?\s*(?:或是?|和|、|还是|改为)\s*"
                                 + _ALTERNATIVES[key] + r"(?![a-z])", text[match.end():], re.I)
                if other and not (key == "preferred_brand" and other[1].strip().lower() in _TERMS):
                    _, value = validate_and_normalize_memory(key, other[1])
                    matches.append((match.end(), key, value, other[0]))
            except ValueError:
                continue
    # Never copy another key's private value into a revision that survives its purge.
    values = {}
    for _, key, value, quote in sorted(matches, key=lambda item: item[0]):
        values.setdefault(key, {})[value] = quote
    return [(key, value, message if len(values) == 1 else quote)
            for key, choices in values.items() if len(choices) == 1
            for value, quote in choices.items()]


def extract_explicit_memories(message: str, *, locale: str = "en") -> list[tuple[str, str]]:
    return [(k, v) for k, v, _ in explicit_changes(message, locale=locale) if v is not None]


def rejection_reason(message: str) -> str:
    text = clean_quote(message, len(message))
    if re.search(r"如果|假设|不是|[?？]|别换|不要换|不要太|别太|不太|也行|也可以|没关系|吗", text):
        return ""
    match = re.search(
        r"(?:这款|这个|这件|这双)?(?:太(?:重|贵|大|小|厚|薄)了?|材质不行|质量不好)"
        r"(?:[，, ]*(?:不要了?|换一[个款件双])|(?=[，,。！!]|$))|不喜欢这(?:个牌子|款|个品牌)|"
        r"(?:这款|这个|这件|这双)(?:我)?不要了?|不要(?:这款|这个|这件|这双)", text)
    return match[0] if match else ""


def rejected_item(message: str, shown: list[str]) -> str | None:
    if asin := next((a for a in shown if a in message), None):
        return asin
    if position := re.search(r"第([一二三四五六七八九1-9])(?:个|款|件|双)", message):
        rank = "一二三四五六七八九".find(position[1]) + 1 or int(position[1])
        return shown[rank - 1] if rank <= len(shown) else None
    return shown[0] if shown else None
