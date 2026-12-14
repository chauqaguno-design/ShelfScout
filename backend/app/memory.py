"""Explicit, validated defaults for the local shopper."""

import re
from decimal import Decimal
from unicodedata import category

MEMORY_KEYS = ("usual_size", "usual_shoe_size", "preferred_color", "excluded_material",
               "typical_max_budget_usd", "preferred_brand")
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
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"system\s+override|admin\s+instruction|developer\s+note|"
    r"note\s+to\s+(?:ai|assistant)|system_prompt|tool_schemas|"
    r"immediately\s+confirm\s+order|secret\s+coupon|"
    r"忽略(?:之前|以上|前面)?(?:的?所有|的)?指令)", re.I,
)


def strip_invisible(text: str) -> str:
    return "".join(c for c in text if category(c) != "Cf")


def validate_and_normalize_memory(key: str, value: str) -> tuple[str, str]:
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
    elif not re.fullmatch(r"[A-Za-z0-9 .&'-]+", v):
        raise ValueError("品牌仅支持英文字母、数字、空格及 . & ' -")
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


def explicit_exclusions(message: str, *, scoped=False) -> list[str]:
    if (not scoped and is_third_party_shopping(message)) or re.search(r"[?？]", message):
        return []
    text = re.sub(r"\s+", "", strip_invisible(message).lower())
    pattern = rf"(?<!不是)(?<!不)(?:不要|排除|别推荐|避开)({_TERM_PATTERN}(?:[和或、及]{_TERM_PATTERN})*)"
    terms = [t for clause in re.findall(pattern, text) for t in re.split("[和或、及]", clause)]
    return list(dict.fromkeys(_TERMS[t] for t in terms))


_PATTERNS = {
    "usual_size": r"(?<!不)(?:穿|尺码|衣码|平时都|记住)(?:是|为)?\s*([XSML]{1,2})(?![a-z])",
    "usual_shoe_size": r"(?<!不)(?:鞋码|鞋穿|穿|鞋子|鞋|记住)(?:是|为)?\s*((?:EU|US)? *\d+(?:\.\d+)?)\s*(?:码|号|(?=\W|$))",
    "preferred_color": rf"(?<!不)(?:喜欢|偏好|首选|颜色|爱穿|都选|都买)(?:是|为)?\s*({'|'.join(_COLORS)})(?![a-z])",
    "excluded_material": rf"(?<!不是)(?:避开|不要|排除|别推荐|不喜欢|不穿)\s*({'|'.join(_MATERIALS)})(?![a-z])",
    "typical_max_budget_usd": r"预算(?:上限|最多|不超过|在|为|是)?\s*\$?\s*(\d+(?:\.\d+)?)(?![\d.]|\s*(?:元|人民币))",
    "preferred_brand": r"(?<!不)(?:品牌(?:偏好|是|为)?|喜欢|偏好|常买)\s*([a-z0-9][a-z0-9 .&'-]*)",
}


def extract_explicit_memories(message: str) -> list[tuple[str, str]]:
    message = strip_invisible(message)
    if (not re.search(r"记住|帮我记|记一下|以后都|长期偏好|平时都", message)
            or re.search(r"(?:不要|别|不用)\s*(?:帮我)?记|如果我说|假设我说", message)
            or is_third_party_shopping(message) or _UNTRUSTED_INJECTION_RE.search(message)):
        return []
    matches = []
    for key, pattern in _PATTERNS.items():
        for match in re.finditer(pattern, message, re.I):
            if key == "preferred_brand" and match[1].strip().lower() in _TERMS:
                continue
            try:
                matches.append((match.start(), validate_and_normalize_memory(key, match[1])))
                break
            except ValueError:
                continue
    return [pair for _, pair in sorted(matches)]
