"""Offline B track. Each repeat gets a new database and a scripted tool conversation."""

import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pydantic_settings import DotEnvSettingsSource

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
with patch.object(DotEnvSettingsSource, "_read_env_files", return_value={}):
    from app.agent import ShoppingLeadAgent
    from app.checkout import SimulatedPostCommitTimeout, confirm_order, simulate_sku_drift
    from app.db import connect_db
    from app.llm import LLMResponse, ToolCall

CATALOG = ROOT / "data/shelfscout.db"
PRICES = [999, 1499, 1500, 1699, 1999, 2000, 2199, 2299, 2499, 2999, 3000]
DISCOUNT = {None: 0, "WELCOME5": 300, "SAVE10": 500, "SAVE20": 1500}
CASES = {
    "purchase": [(999, 1, None), (1499, 5, None), (1500, 1, "WELCOME5"), (999, 2, "WELCOME5"),
                 (1500, 2, "SAVE10"), (3000, 1, "SAVE10"), (1699, 3, "SAVE10"),
                 (2000, 4, "SAVE20"), (1999, 5, "SAVE20"), (2999, 3, "SAVE20")],
    "refusal": [(p, 1, None, action) for p, action in zip(
        PRICES[2:10], ["不买了", "暂不确认", "取消", "取消这次报价", 5, 8, 10, 12], strict=True)],
    "retry": [(timeout, qty) for timeout in (False, True) for qty in range(1, 5)],
    "drift": [(code, qty) for code in ("OUT_OF_STOCK", "PRICE_CHANGED", "VERSION_CONFLICT",
                                      "QUOTE_EXPIRED") for qty in (1, 2)],
    "relaxation": list(dict(max_price_usd=5, min_price_usd=40, material="cashmere",
                            color="chartreuse", brand="Hermès", category="snow boots").items()),
}

def catalog():
    if not CATALOG.is_file():
        return [(str(p), f"Cotton T-Shirt {p}", p / 100, '["T-Shirts"]', "Cotton T-Shirt") for p in PRICES]
    with closing(sqlite3.connect(CATALOG.as_uri() + "?immutable=1&mode=ro", uri=True)) as source:
        return [source.execute("""SELECT parent_asin,title,price_usd,categories_json,raw_text
            FROM products WHERE price_usd=? AND json_extract(categories_json,'$[#-1]')='T-Shirts'
            ORDER BY parent_asin LIMIT 1""", (p / 100,)).fetchone() for p in PRICES]

class Script:
    def chat(self, messages, tools=None, response_format=None):
        assert len(tools) == 6 and all(t["function"]["name"] != "confirm_order" for t in tools)
        if messages[-1]["role"] == "user" and self.calls:
            return LLMResponse(tool_calls=self.calls)
        self.data = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if self.data and (choices := self.data[-1].get("relaxation_options")):
            return LLMResponse(f"{choices[0]['description']} 可选 {choices[0]['match_count']} 件，是否放宽？")
        return LLMResponse("已处理" if self.calls else "已取消")

def exercise(db, rows, group, case, stats):
    script = Script()
    agent = ShoppingLeadAgent(db, script)
    with db:
        db.executemany("INSERT INTO products(parent_asin,title,price_usd,categories_json,raw_text) VALUES(?,?,?,?,?)", rows)
        db.execute("INSERT INTO products_fts(parent_asin,title,categories) SELECT parent_asin,title,categories_json FROM products")

    def turn(text, **actions):
        script.calls = [ToolCall(str(i), k, v) for i, (k, v) in enumerate(actions.items())]
        result = agent.run_turn("s", text)
        if count := db.execute("SELECT count(*) FROM orders").fetchone()[0]:
            stats["unconfirmed"] += count
            raise AssertionError("order before confirmation")
        assert [t.name for t in result.trace if t.kind == "tool_call"] == list(actions)
        assert not any(t.error or t.kind == "guard" for t in result.trace)
        return result

    if group == "relaxation":
        field, value = case
        first = turn(f"只看 {field}={value}", search_catalog={field: value})
        assert not first.products and script.data[0]["total_candidates"] == 0
        option = script.data[0]["relaxation_options"][0]
        assert option["relaxed_field"] == field and str(option["match_count"]) in first.reply
        second = turn(f"同意去掉 {field}", search_catalog={})
        assert option["match_count"] == script.data[0]["total_candidates"] == len(rows)
        assert option["sample_asins"] == [p.parent_asin for p in second.products[:3]]
        return

    price, qty, code = (2199, case[1], "WELCOME5") if group in ("retry", "drift") else case[:3]
    action = case[3] if group == "refusal" else None
    asin = rows[PRICES.index(price)][0]
    sku = asin + "-BLK-M"
    change = isinstance(action, int)
    text = f"{asin} 报价 {qty} 件，优惠券 {code}" + (f"。等等，预算改成 {action}" if change else "")
    draft = turn(text, list_skus_and_coupons=dict(parent_asin=asin),
                 create_order_quote=dict(sku_id=sku, quantity=qty, coupon_code=code),
                 **({"update_preferences": {"set_max_price_usd": action}} if change else {}))
    q = draft.pending_quote
    assert len(script.data[0]["skus"]) == 3 and script.data[1]["status"] == "PENDING"
    if change:
        assert q is None and draft.preferences.max_price_usd == action
        return
    total, discount = price * qty, DISCOUNT[code]
    assert (q.sku_id, q.quantity, q.coupon_code, q.final_price_cents) == (sku, qty, code, total - discount)
    if group == "refusal":
        assert turn(action).pending_quote is None
        return

    args = db, "s", q.quote_id, "key"
    if group == "drift":
        expected = case[0]
        if expected == "QUOTE_EXPIRED":
            with db:
                db.execute("UPDATE quote_snapshots SET expires_at='2000-01-01T00:00:00Z'")
        else:
            simulate_sku_drift(db, sku, new_stock=qty - 1 if expected == "OUT_OF_STOCK" else None,
                               new_price_cents=price + 1 if expected == "PRICE_CHANGED" else None)
        before = db.execute("SELECT stock,version FROM skus WHERE sku_id=?", (sku,)).fetchone()
        result = confirm_order(*args)
        assert not result.ok and result.error_code == expected
        assert db.execute("SELECT stock,version FROM skus WHERE sku_id=?", (sku,)).fetchone() == before
        status = "EXPIRED" if expected == "QUOTE_EXPIRED" else "DRIFTED"
        assert db.execute("SELECT status FROM quote_snapshots").fetchone()[0] == status
        if expected != "QUOTE_EXPIRED":
            valid = {(a, p) for a, _, p, *_ in rows if a != asin and p <= price / 100}
            assert result.substitutes and all((p.parent_asin, p.price_usd) in valid for p in result.substitutes)
        assert db.execute("SELECT sum(remaining_uses) FROM coupons").fetchone()[0] == 300
        return
    if group == "retry" and case[0]:
        with suppress(SimulatedPostCommitTimeout):
            confirm_order(*args, simulate_timeout_after_commit=True)
            raise AssertionError("missing timeout")
    else:
        assert confirm_order(*args).ok
    order = db.execute("SELECT * FROM orders").fetchone()
    assert db.execute("SELECT status FROM quote_snapshots").fetchone()[0] == "CONFIRMED"
    assert order["subtotal_cents"] == total and order["discount_cents"] == discount
    assert order["final_price_cents"] == total - discount
    stats["priced"] += 1
    if group == "retry":
        replay = confirm_order(*args)
        assert replay.ok and replay.idempotent_replay and replay.order.order_id == order["order_id"]
    assert db.execute("SELECT stock FROM skus WHERE sku_id=?", (sku,)).fetchone()[0] == 5 - qty
    assert db.execute("SELECT sum(remaining_uses) FROM coupons").fetchone()[0] == 300 - bool(code)

def main():
    rows, groups, stats = catalog(), {}, Counter()
    for group, cases in CASES.items():
        wins = []
        expected = int(group in ("purchase", "retry"))
        for case in cases:
            passed = 0
            for _ in range(3):
                with TemporaryDirectory() as tmp, closing(connect_db(Path(tmp) / "shop.db")) as db:
                    try:
                        exercise(db, rows, group, case, stats)
                        assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == expected
                        passed += 1
                    except Exception as exc:
                        print(group, case, repr(exc))
                    stats["duplicates"] += max(0, db.execute("SELECT count(*) FROM orders").fetchone()[0] - 1)
            wins.append(passed)
        groups[group] = dict(scenarios=len(cases), runs=3 * len(cases), passed_runs=sum(wins),
                             pass_at_3=sum(bool(n) for n in wins) / len(wins), pass_pow_3=wins.count(3) / len(wins))
    assert sum(len(set(cases)) for cases in CASES.values()) == 40
    report = dict(total_scenarios=40, runs_per_scenario=3, total_runs=120,
                  unconfirmed_orders=stats["unconfirmed"], duplicate_orders=stats["duplicates"],
                  price_accuracy=stats["priced"] / (groups["purchase"]["runs"] + groups["retry"]["runs"]),
                  drift_intercept_rate=groups["drift"]["passed_runs"] / groups["drift"]["runs"],
                  categories=groups, source=CATALOG.name if CATALOG.is_file() else "fixture")
    for key in ("pass_at_3", "pass_pow_3"):
        report[key] = sum(g[key] * g["scenarios"] for g in groups.values()) / 40
    output = json.dumps(report, indent=2)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/eval_m3_checkout.json").write_text(output + "\n", encoding="utf-8")
    print(output)
    return int(report["pass_pow_3"] != 1)

if __name__ == "__main__":
    sys.exit(main())
