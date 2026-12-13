"""Lazy Chinese titles for products shown to the shopper."""

import json
from contextlib import suppress
from typing import Any, Callable

from app.memory import _UNTRUSTED_INJECTION_RE, strip_invisible
from app.schemas import ProductRecord
from app.tools import sanitize_catalog_lines

_PROMPT = """将跨境电商英文商品标题译为简洁中文标题（不超过28个汉字），保留英文品牌和型号，不得虚构属性。
只输出 JSON，格式为 {"translations":{"ASIN":"中文标题"}}。"""


def _translate(llm_factory, missing_map):
    messages = [
        {"role": "system", "content": _PROMPT},
        {"role": "user", "content": json.dumps(missing_map, ensure_ascii=False)},
    ]
    client = llm_factory()
    try:
        response = client.chat(messages, tools=None, response_format={"type": "json_object"})
    finally:
        with suppress(Exception):
            client.client.close()
    translations = json.loads(response.content)["translations"]
    valid = {}
    for asin, value in translations.items():
        if asin in missing_map and isinstance(value, str):
            zh = strip_invisible(value).strip()
            if 1 <= len(zh) <= 60 and not _UNTRUSTED_INJECTION_RE.search(zh):
                valid[asin] = zh
    return valid


def ensure_titles_zh(
    conn, products: list[ProductRecord], llm_factory: Callable[[], Any] | None
) -> dict[str, str]:
    titles = {p.parent_asin: p.title for p in products}
    if not titles:
        return {}
    cached: dict[str, str] = {}
    try:
        placeholders = ",".join("?" for _ in titles)
        cached = dict(conn.execute(
            f"SELECT parent_asin, title_zh FROM title_translations WHERE parent_asin IN ({placeholders})",
            tuple(titles),
        ))
        missing_map = {}
        if llm_factory is not None:
            for asin, title in titles.items():
                if asin in cached:
                    continue
                clean, _ = sanitize_catalog_lines([title], limit=1, max_chars=400)
                if clean and clean[0].strip():
                    missing_map[asin] = clean[0]
                if len(missing_map) == 10:
                    break
        if missing_map:
            valid = _translate(llm_factory, missing_map)
            if valid:
                with conn:
                    conn.executemany(
                        """INSERT INTO title_translations(parent_asin, title_zh, updated_at)
                           VALUES (?, ?, CURRENT_TIMESTAMP) ON CONFLICT(parent_asin) DO UPDATE SET
                           title_zh=excluded.title_zh, updated_at=CURRENT_TIMESTAMP""",
                        valid.items(),
                    )
                cached.update(valid)
    except Exception:
        pass  # Keep any cache hits and leave untranslated titles in English.
    for p in products:
        if p.parent_asin in cached:
            p.title_zh = cached[p.parent_asin]
    return cached
