"""Import cleaned Chinese Taobao products from alibabagroup/eMCR into data/shelfscout_zh.db."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db import connect_db, init_db, tokenize_zh  # noqa: E402

EXCLUDE_TOP_CATEGORIES = {
    "服务",
    "虚拟充值",
    "情趣用品",
    "公益义卖",
    "其他品类",
    "动物及动物用品",
    "成人用品",
    "",
}

# Verified alphabetical boundaries for alibabagroup/eMCR data/images/part_0..3.
_IMAGE_PARTS = (
    ("d3c56742cc68814ac.jpg", "part_0"),
    ("d82620bb0a0541aec.jpg", "part_1"),
    ("dc8c7df3f51579364.jpg", "part_2"),
)
_IMAGE_BASE = "https://hf-mirror.com/datasets/alibabagroup/eMCR/resolve/main/data/images"
_ZH_COUPONS = [
    ("WELCOME15", "满100减15", 10000, 1500),
    ("SAVE40", "满300减40", 30000, 4000),
    ("SAVE80", "满600减80", 60000, 8000),
]


def image_url_for(filename: str) -> str:
    name = (filename or "").strip()
    if not name:
        return ""
    part = "part_3"
    for boundary, candidate in _IMAGE_PARTS:
        if name < boundary:
            part = candidate
            break
    return f"{_IMAGE_BASE}/{part}/{name}"


def _parse_details(raw_props: str, brand: str, commodity: str) -> dict[str, str]:
    details: dict[str, str] = {}
    if raw_props:
        try:
            parsed = json.loads(raw_props)
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    key = str(k).strip()
                    val = str(v).replace("||", " / ").strip()
                    if key and val and val not in ("无", "其他", "other", "Other", "None"):
                        details[key] = val[:120]
        except Exception:
            pass
    if brand and brand not in ("无品牌", "其他", "other", "Other", "无") and "品牌" not in details:
        details["品牌"] = brand
    if commodity and "品类" not in details:
        details["品类"] = commodity
    return details


def _parse_ocr_lines(raw_ocr: str) -> list[str]:
    text = (raw_ocr or "").strip()
    if len(text) < 6:
        return []
    parts = [p.strip("。；; \t\r\n") for p in re.split(r"[;；\n]+", text)]
    seen: list[str] = []
    for p in parts:
        if len(p) >= 6 and p not in seen:
            seen.append(p[:240])
        if len(seen) >= 6:
            break
    return seen


def _clean_categories(treecate: str, cate_full: str, commodity: str) -> list[str]:
    cats = [c.strip() for c in (treecate or "").split("-") if c.strip()]
    if not cats and cate_full:
        cats = [c.strip() for c in cate_full.split(">>") if c.strip()]
    if commodity and (not cats or cats[-1] != commodity):
        cats.append(commodity.strip())
    return list(dict.fromkeys(cats))


def import_emcr(
    source_path: Path,
    db_path: Path,
    *,
    min_price: float = 5.0,
    max_price: float = 50000.0,
    rebuild: bool = True,
) -> dict[str, int]:
    start = perf_counter()
    conn = connect_db(db_path)
    init_db(conn)
    if rebuild:
        conn.execute("DELETE FROM products_fts;")
        conn.execute("DELETE FROM products;")
        conn.execute("DELETE FROM coupons;")
        conn.commit()

    seen: set[str] = set()
    kept = 0
    skipped = 0
    prod_batch: list[tuple] = []
    fts_batch: list[tuple] = []

    with source_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = str(row.get("content_id") or "").strip()
            if not cid or cid in seen:
                continue
            seen.add(cid)

            title = str(row.get("title") or "").strip()
            shop = str(row.get("shop_name") or "").strip()
            treecate = str(row.get("treecate_full_path") or "").strip()
            top = treecate.split("-")[0].strip() if treecate else ""
            raw_price = row.get("reserve_price")
            try:
                price = float(raw_price) if raw_price is not None and raw_price != "" else None
            except (TypeError, ValueError):
                price = None

            if (
                price is None
                or not (min_price <= price <= max_price)
                or len(title) < 4
                or top in EXCLUDE_TOP_CATEGORIES
                or shop.startswith("d[s")
            ):
                skipped += 1
                continue

            brand = str(row.get("std_brand_name") or "").strip()
            commodity = str(row.get("commodity_name") or "").strip()
            categories = _clean_categories(treecate, str(row.get("cate_full_name") or ""), commodity)
            details = _parse_details(str(row.get("property_kvs") or ""), brand, commodity)
            features = [f"{k}: {v}" for k, v in list(details.items())[:8]]
            description = _parse_ocr_lines(str(row.get("detail_ocr") or ""))
            img_url = image_url_for(str(row.get("doc_image") or ""))

            cat_txt = " ".join(categories)
            feat_txt = " ".join(features)
            det_txt = " ".join(f"{k} {v}" for k, v in details.items())
            desc_txt = " ".join(description)
            raw_text = " ".join(x for x in (title, cat_txt, shop, feat_txt, det_txt, desc_txt) if x)

            prod_batch.append(
                (
                    cid,
                    title,
                    None,
                    round(price, 2),
                    "CNY",
                    img_url,
                    shop,
                    json.dumps(categories, ensure_ascii=False),
                    json.dumps(features, ensure_ascii=False),
                    json.dumps(description, ensure_ascii=False),
                    json.dumps(details, ensure_ascii=False),
                    None,
                    0,
                    raw_text,
                )
            )
            fts_batch.append(
                (
                    cid,
                    tokenize_zh(title),
                    tokenize_zh(cat_txt),
                    tokenize_zh(feat_txt),
                    tokenize_zh(det_txt),
                    tokenize_zh(shop),
                    tokenize_zh(desc_txt),
                )
            )
            kept += 1

            if len(prod_batch) >= 1500:
                _flush(conn, prod_batch, fts_batch)
                print(f"Imported {kept} clean products ({perf_counter() - start:.1f}s)...", flush=True)

    if prod_batch:
        _flush(conn, prod_batch, fts_batch)

    with conn:
        conn.executemany(
            """INSERT INTO coupons(coupon_code, title, min_spend_cents, discount_cents)
               VALUES (?, ?, ?, ?) ON CONFLICT(coupon_code) DO NOTHING""",
            _ZH_COUPONS,
        )
    conn.commit()
    conn.close()
    print(f"Done: kept={kept}, skipped={skipped}, total_unique={len(seen)}, elapsed={perf_counter() - start:.1f}s")
    return {"kept": kept, "skipped": skipped, "total_unique": len(seen)}


def _flush(conn, prod_batch: list[tuple], fts_batch: list[tuple]) -> None:
    conn.executemany(
        """INSERT OR REPLACE INTO products (
            parent_asin, title, price_usd, price_cny, currency, image_url, store,
            categories_json, features_json, description_json, details_json,
            average_rating, rating_number, raw_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        prod_batch,
    )
    conn.executemany("INSERT INTO products_fts VALUES (?, ?, ?, ?, ?, ?, ?)", fts_batch)
    prod_batch.clear()
    fts_batch.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "shelfscout_zh.db")
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--max-price", type=float, default=50000.0)
    args = parser.parse_args()
    import_emcr(args.source, args.db, min_price=args.min_price, max_price=args.max_price)


if __name__ == "__main__":
    main()
