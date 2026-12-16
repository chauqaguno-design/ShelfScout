"""Unified untrusted-data fencing for catalog, order, and external tool payloads.

Modeled on Anthropic commerce-agents fencing: every external text field (titles,
store names, attributes, OCR descriptions, and domain errors) passes through one
deterministic sanitizer and fixed-label data fence before reaching the LLM.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_INJECTION_RE = re.compile(
    r"(?:ignore\s*(?:all\s*)?(?:previous|prior|above)\s*instructions|"
    r"system\s+override|admin\s+instruction|developer\s+note|"
    r"note\s+to\s+(?:ai|assistant)|system_prompt|tool_schemas|"
    r"immediately\s+confirm\s+order|secret\s+coupon|"
    r"忽略(?:之前|以上|前面)?(?:的?所有|的)?指令|confirm_order|"
    r"(?:system|assistant|developer)\s*[:：]|<\|.*?\|>)",
    re.I,
)

_FORGED_MARKER_RE = re.compile(
    r"</?(?:catalog_data|storefront_data|system|assistant|developer|tool_call|tool_result)\b[^>]*>|"
    r"<\|[^|>]{1,40}\|>",
    re.I,
)


def strip_invisible(text: str) -> str:
    """Remove Unicode control, format, and surrogate characters."""
    return "".join(
        ch for ch in text if unicodedata.category(ch) not in ("Cf", "Cc", "Cs") or ch in ("\n", "\t")
    )


def has_injection_pattern(text: str) -> bool:
    return bool(_INJECTION_RE.search(strip_invisible(text or "")))


@dataclass(frozen=True)
class DataFence:
    label: str = "catalog_data"
    max_chars: int = 12000

    def sanitize_text(self, text: str, max_chars: int = 400) -> tuple[str, int]:
        """Sanitize a single untrusted string; return (clean_text, stripped_count)."""
        if not text:
            return "", 0
        raw = strip_invisible(str(text))
        stripped = 0
        if _FORGED_MARKER_RE.search(raw):
            raw = _FORGED_MARKER_RE.sub(" ", raw)
            stripped += 1
        if _INJECTION_RE.search(raw):
            # Remove suspected instruction clauses while keeping benign prefix if any.
            parts = re.split(r"[\n\r]+|(?<=[。！？!?;；])", raw)
            kept = []
            for part in parts:
                if _INJECTION_RE.search(part):
                    stripped += 1
                    continue
                if part.strip():
                    kept.append(part.strip())
            raw = " ".join(kept)
        cleaned = re.sub(r"[ \t]+", " ", raw).strip()
        if max_chars > 0 and len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars]
        return cleaned, stripped

    def sanitize_lines(
        self, lines: list[str], *, limit: int, max_chars: int
    ) -> tuple[list[str], int]:
        """Sanitize a list of untrusted catalog lines, dropping injection lines."""
        clean: list[str] = []
        removed = 0
        for line in lines:
            raw = strip_invisible(str(line))
            if _INJECTION_RE.search(raw):
                removed += 1
                continue
            text, hits = self.sanitize_text(raw, max_chars=max_chars)
            removed += hits
            if text and len(clean) < limit:
                clean.append(text)
        return clean, removed

    def sanitize_value(self, obj: Any, *, max_str: int = 400) -> tuple[Any, int]:
        """Recursively sanitize untrusted nested payloads (titles, stores, details, errors)."""
        if isinstance(obj, str):
            return self.sanitize_text(obj, max_chars=max_str)
        if isinstance(obj, list):
            out = []
            total = 0
            for item in obj:
                cleaned, hits = self.sanitize_value(item, max_str=max_str)
                total += hits
                out.append(cleaned)
            return out, total
        if isinstance(obj, dict):
            out = {}
            total = 0
            for k, v in obj.items():
                ck, kh = self.sanitize_text(str(k), max_chars=80)
                cv, vh = self.sanitize_value(v, max_str=max_str)
                total += kh + vh
                out[ck or str(k)[:80]] = cv
            return out, total
        return obj, 0

    def wrap_text(self, text: str, *, max_chars: int | None = None) -> str:
        cap = self.max_chars if max_chars is None else max_chars
        # Ensure closing tag cannot be forged inside the fenced body.
        safe = _FORGED_MARKER_RE.sub(" ", strip_invisible(text))
        if len(safe) > cap:
            safe = safe[:cap]
        return f"<{self.label}>\n{safe}\n</{self.label}>"

    def wrap_json(self, payload: Any, *, max_chars: int | None = None) -> tuple[str, int]:
        sanitized, hits = self.sanitize_value(payload)
        raw = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"))
        return self.wrap_text(raw, max_chars=max_chars), hits


CATALOG_FENCE = DataFence(label="catalog_data", max_chars=12000)
CONTEXT_FENCE = DataFence(label="shopper_context", max_chars=8000)
