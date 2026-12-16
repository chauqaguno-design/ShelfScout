from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from app.schemas import CatalogCoverageStats, LLMUsage, PreferenceLedger, ProductRecord, TraceStep
from app.schemas import MemoryFact, SessionState
from app.memory import clean_quote

DEFAULT_USER_ID = "default"


def normalize_user_id(raw: str | None) -> str:
    user_id = (raw or "").strip() or DEFAULT_USER_ID
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", user_id):
        raise ValueError("Invalid user_id")
    return user_id


def _to_flat_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{k} {v}" for k, v in value.items())
    if isinstance(value, list):
        return " ".join(str(x) for x in value)
    return str(value)


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if float(value) > 0 else None
    text = str(value).strip().replace("$", "").replace(",", "")
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    try:
        parsed = float(text)
        return parsed if parsed > 0 else None
    except ValueError:
        return None


def _parse_int(value: Any) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


def _ensure_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    return [text] if text else []


def _ensure_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


class _ShelfScoutConnection(sqlite3.Connection):
    """Keep positional order imports from the pre-user schema working."""

    def execute(self, sql, parameters=(), /):
        try:
            return super().execute(sql, parameters)
        except sqlite3.OperationalError as exc:
            if str(exc) != "table orders has 14 columns but 13 values were supplied":
                raise
            insert = re.match(r"\s*INSERT\s+INTO\s+orders\b(?=\s+(?:SELECT|VALUES)\b)", sql, re.I)
            if not insert:
                raise
            columns = """(order_id,idempotency_key,session_id,quote_id,sku_id,quantity,
                          item_count,coupon_code,subtotal_cents,discount_cents,final_price_cents,
                          status,created_at)"""
            return super().execute(insert.group() + columns + sql[insert.end():], parameters)


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(path), timeout=15.0, check_same_thread=False, factory=_ShelfScoutConnection
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


_CHECKOUT_HEADERS = {
    "quote_snapshots": """
        quote_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        sku_id TEXT REFERENCES skus(sku_id),
        quantity INTEGER NOT NULL CHECK(quantity > 0),
        unit_price_cents INTEGER,
        sku_version INTEGER,
        subtotal_cents INTEGER,
        item_count INTEGER NOT NULL DEFAULT 1,
        coupon_code TEXT,
        discount_cents INTEGER NOT NULL DEFAULT 0,
        final_price_cents INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'PENDING',
        expires_at TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        user_id TEXT NOT NULL DEFAULT 'default'
    """,
    "orders": """
        order_id TEXT PRIMARY KEY,
        idempotency_key TEXT NOT NULL UNIQUE,
        session_id TEXT NOT NULL,
        quote_id TEXT NOT NULL REFERENCES quote_snapshots(quote_id),
        sku_id TEXT REFERENCES skus(sku_id),
        quantity INTEGER NOT NULL,
        item_count INTEGER NOT NULL DEFAULT 1,
        coupon_code TEXT,
        subtotal_cents INTEGER NOT NULL,
        discount_cents INTEGER NOT NULL,
        final_price_cents INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'CONFIRMED',
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        user_id TEXT NOT NULL DEFAULT 'default'
    """,
}


def _init_checkout(conn: sqlite3.Connection) -> None:
    # SQLite cannot relax NOT NULL in place. Keep child references pointing at the
    # original names and check them before committing the replacement tables.
    foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    conn.execute("PRAGMA foreign_keys=OFF")
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            migrated = False
            for table, definition in _CHECKOUT_HEADERS.items():
                conn.execute(f"CREATE TABLE IF NOT EXISTS {table} ({definition})")
                columns = {r[1]: r[3] for r in conn.execute(f"PRAGMA table_info({table})")}
                if "user_id" not in columns:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")
                    # Legacy checkout could precede the first chat in a session.
                    conn.execute(f"""INSERT OR IGNORE INTO sessions(session_id, preferences_json, messages_json)
                                     SELECT DISTINCT session_id, '{{}}', '[]' FROM {table}""")
                if not columns["sku_id"] and {"subtotal_cents", "item_count"} <= columns.keys():
                    continue
                migrated = True
                conn.execute(f"CREATE TABLE {table}_new ({definition})")
                names = list(columns)
                values = names.copy()
                if "subtotal_cents" not in columns:
                    names.append("subtotal_cents")
                    values.append("unit_price_cents * quantity" if table == "quote_snapshots"
                                  else "final_price_cents + discount_cents")
                conn.execute(
                    f"INSERT INTO {table}_new(rowid, {','.join(names)}) "
                    f"SELECT rowid, {','.join(values)} FROM {table}"
                )
                conn.execute(f"DROP TABLE {table}")
                conn.execute(f"ALTER TABLE {table}_new RENAME TO {table}")

            for table in _CHECKOUT_HEADERS:
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_user_id "
                             f"ON {table}(user_id, session_id)")
            conn.execute("""CREATE TABLE IF NOT EXISTS quote_items (
                quote_id TEXT NOT NULL REFERENCES quote_snapshots(quote_id) ON DELETE CASCADE,
                line_index INTEGER NOT NULL,
                sku_id TEXT NOT NULL REFERENCES skus(sku_id),
                quantity INTEGER NOT NULL CHECK(quantity > 0),
                unit_price_cents INTEGER NOT NULL,
                sku_version INTEGER NOT NULL,
                PRIMARY KEY(quote_id, sku_id)
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS order_items (
                order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
                line_index INTEGER NOT NULL,
                sku_id TEXT NOT NULL REFERENCES skus(sku_id),
                quantity INTEGER NOT NULL CHECK(quantity > 0),
                unit_price_cents INTEGER NOT NULL,
                PRIMARY KEY(order_id, sku_id)
            )""")
            if migrated:
                conn.execute("""INSERT INTO quote_items
                    SELECT quote_id, 0, sku_id, quantity, unit_price_cents, sku_version
                    FROM quote_snapshots WHERE sku_id IS NOT NULL
                    ON CONFLICT(quote_id, sku_id) DO NOTHING""")
                conn.execute("""INSERT INTO order_items
                    SELECT order_id, 0, sku_id, quantity, subtotal_cents / quantity
                    FROM orders WHERE sku_id IS NOT NULL
                    ON CONFLICT(order_id, sku_id) DO NOTHING""")
                if conn.execute("PRAGMA foreign_key_check").fetchone():
                    raise sqlite3.IntegrityError("Invalid foreign keys after checkout migration")
    finally:
        conn.execute(f"PRAGMA foreign_keys={foreign_keys}")


def _init_memories(conn: sqlite3.Connection) -> None:
    # Rename both sides together so SQLite keeps the old foreign keys intact
    # until the new revision chain and its active facts have been copied.
    tables = ("user_memory_revisions", "user_memories")
    columns = {t: [r[1] for r in conn.execute(f"PRAGMA table_info({t})")] for t in tables}
    rebuild = any(cols and "user_id" not in cols for cols in columns.values())
    if rebuild:
        for table in tables:
            if columns[table]:
                conn.execute(f"ALTER TABLE {table} RENAME TO {table}_legacy")

    conn.execute("""CREATE TABLE IF NOT EXISTS user_memory_revisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL DEFAULT 'default',
        key TEXT NOT NULL,
        version INTEGER NOT NULL,
        operation TEXT NOT NULL CHECK (operation IN ('set','retract')),
        value TEXT,
        source TEXT NOT NULL,
        source_quote TEXT,
        source_session_id TEXT,
        source_turn_index INTEGER,
        supersedes_id INTEGER REFERENCES user_memory_revisions(id),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE (user_id, key, version)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS user_memories (
        user_id TEXT NOT NULL DEFAULT 'default',
        key TEXT NOT NULL,
        value TEXT NOT NULL,
        category TEXT NOT NULL DEFAULT 'preference'
            CHECK (category IN ('constraint','preference','context')),
        exclude_terms_json TEXT NOT NULL DEFAULT '[]',
        source TEXT NOT NULL DEFAULT 'explicit',
        revision_id INTEGER REFERENCES user_memory_revisions(id),
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (user_id, key)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS user_memory_meta (
        user_id TEXT PRIMARY KEY,
        purge_generation INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    if not rebuild:
        mem_cols = {r[1] for r in conn.execute("PRAGMA table_info(user_memories)")}
        if "category" not in mem_cols:
            conn.execute(
                """ALTER TABLE user_memories ADD COLUMN category TEXT NOT NULL DEFAULT 'preference'
                   CHECK (category IN ('constraint','preference','context'))"""
            )
            conn.execute(
                "UPDATE user_memories SET category='constraint' WHERE key='excluded_material'"
            )
            conn.execute(
                """UPDATE user_memories SET category='context'
                   WHERE key IN ('current_project','typical_max_budget_cny','typical_max_budget_usd')"""
            )
        if "exclude_terms_json" not in mem_cols:
            conn.execute(
                "ALTER TABLE user_memories ADD COLUMN exclude_terms_json TEXT NOT NULL DEFAULT '[]'"
            )
            for row in conn.execute(
                "SELECT user_id, key, value FROM user_memories WHERE key='excluded_material'"
            ).fetchall():
                conn.execute(
                    "UPDATE user_memories SET exclude_terms_json=? WHERE user_id=? AND key=?",
                    (json.dumps([row[2]], ensure_ascii=False), row[0], row[1]),
                )
        return

    for table in tables:
        if columns[table]:
            names = ",".join(columns[table])
            conn.execute(f"INSERT INTO {table} ({names}) SELECT {names} FROM {table}_legacy")
    conn.execute("UPDATE user_memories SET category='constraint' WHERE key='excluded_material'")
    conn.execute(
        """UPDATE user_memories SET category='context'
           WHERE key IN ('current_project','typical_max_budget_cny','typical_max_budget_usd')"""
    )
    for row in conn.execute(
        "SELECT user_id, key, value FROM user_memories WHERE key='excluded_material'"
    ).fetchall():
        conn.execute(
            "UPDATE user_memories SET exclude_terms_json=? WHERE user_id=? AND key=?",
            (json.dumps([row[2]], ensure_ascii=False), row[0], row[1]),
        )
    # Preserve the AUTOINCREMENT high-water mark even after a previous purge.
    conn.execute("""UPDATE sqlite_sequence SET seq=max(seq, coalesce((
                    SELECT seq FROM sqlite_sequence WHERE name='user_memory_revisions_legacy'
                    ), 0)) WHERE name='user_memory_revisions'""")
    if "revision_id" not in columns["user_memories"]:
        conn.execute("""INSERT INTO user_memory_revisions
                        (user_id,key,version,operation,value,source,created_at)
                        SELECT user_id,key,1,'set',value,source,updated_at FROM user_memories
                        WHERE true ON CONFLICT(user_id,key,version) DO NOTHING""")
        conn.execute("""UPDATE user_memories SET revision_id=(
                        SELECT id FROM user_memory_revisions WHERE key=user_memories.key
                        AND user_id=user_memories.user_id ORDER BY version DESC LIMIT 1)""")
    for table in reversed(tables):
        if columns[table]:
            conn.execute(f"DROP TABLE {table}_legacy")
        if conn.execute(f"PRAGMA foreign_key_check({table})").fetchone():
            raise sqlite3.IntegrityError("Invalid foreign keys after memory migration")


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS products (
            parent_asin TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            price_usd REAL,
            price_cny REAL,
            currency TEXT NOT NULL DEFAULT 'USD',
            image_url TEXT NOT NULL DEFAULT '',
            store TEXT NOT NULL DEFAULT '',
            categories_json TEXT NOT NULL DEFAULT '[]',
            features_json TEXT NOT NULL DEFAULT '[]',
            description_json TEXT NOT NULL DEFAULT '[]',
            details_json TEXT NOT NULL DEFAULT '{}',
            average_rating REAL,
            rating_number INTEGER NOT NULL DEFAULT 0,
            raw_text TEXT NOT NULL DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_products_price ON products(price_usd);
        CREATE INDEX IF NOT EXISTS idx_products_rating ON products(average_rating);
        CREATE INDEX IF NOT EXISTS idx_products_store ON products(store);

        CREATE VIRTUAL TABLE IF NOT EXISTS products_fts USING fts5(
            parent_asin UNINDEXED,
            title,
            categories,
            features,
            details,
            store,
            description,
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE TABLE IF NOT EXISTS title_translations (
            parent_asin TEXT PRIMARY KEY REFERENCES products(parent_asin) ON DELETE CASCADE,
            title_zh TEXT NOT NULL,
            summary_zh TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS skus (
            sku_id TEXT PRIMARY KEY,
            parent_asin TEXT NOT NULL REFERENCES products(parent_asin) ON DELETE CASCADE,
            color TEXT NOT NULL DEFAULT 'Default',
            size TEXT NOT NULL DEFAULT 'Standard',
            price_cents INTEGER NOT NULL,
            stock INTEGER NOT NULL CHECK(stock >= 0),
            version INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_skus_asin ON skus(parent_asin);

        CREATE TABLE IF NOT EXISTS coupons (
            coupon_code TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            min_spend_cents INTEGER NOT NULL CHECK(min_spend_cents >= 0),
            discount_cents INTEGER NOT NULL CHECK(discount_cents > 0),
            active INTEGER NOT NULL DEFAULT 1,
            remaining_uses INTEGER NOT NULL DEFAULT 100 CHECK(remaining_uses >= 0)
        );

        CREATE TABLE IF NOT EXISTS episodic_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL DEFAULT 'default',
            event_type TEXT NOT NULL CHECK (event_type IN ('order_confirmed','item_rejected')),
            session_id TEXT NOT NULL,
            parent_asin TEXT,
            title TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT '',
            brand TEXT NOT NULL DEFAULT '',
            price_usd REAL,
            reason TEXT NOT NULL DEFAULT '',
            tags_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL DEFAULT 'default',
            preferences_json TEXT NOT NULL,
            messages_json TEXT NOT NULL,
            stage_json TEXT NOT NULL DEFAULT '{}',
            recent_asins_json TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS traces (
            trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            turn_index INTEGER NOT NULL,
            user_message TEXT NOT NULL,
            trace_json TEXT NOT NULL,
            usage_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        _init_memories(conn)
        if "user_id" not in {r[1] for r in conn.execute("PRAGMA table_info(episodic_events)")}:
            conn.execute("ALTER TABLE episodic_events ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_episodic_user_id "
                     "ON episodic_events(user_id, event_id DESC)")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
        if "user_id" not in columns:
            conn.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")
            # Previously reset sessions can still own traces.
            conn.execute("""INSERT OR IGNORE INTO sessions(session_id, preferences_json, messages_json)
                            SELECT DISTINCT session_id, '{}', '[]' FROM traces""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)")
        if "state_version" not in columns:
            conn.execute("ALTER TABLE sessions ADD COLUMN state_version INTEGER NOT NULL DEFAULT 0")
        for column in ("recent_asins_json", "stage_json", "scope_json", "third_party_recent_json"):
            if column not in columns:
                conn.execute(f"ALTER TABLE sessions ADD COLUMN {column} TEXT NOT NULL DEFAULT '{{}}'")
        prod_cols = {r[1] for r in conn.execute("PRAGMA table_info(products)")}
        if "price_cny" not in prod_cols:
            conn.execute("ALTER TABLE products ADD COLUMN price_cny REAL")
        if "currency" not in prod_cols:
            conn.execute("ALTER TABLE products ADD COLUMN currency TEXT NOT NULL DEFAULT 'USD'")
        if "image_url" not in prod_cols:
            conn.execute("ALTER TABLE products ADD COLUMN image_url TEXT NOT NULL DEFAULT ''")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_products_price_cny ON products(price_cny)")
        if "summary_zh" not in {r[1] for r in conn.execute("PRAGMA table_info(title_translations)")}:
            conn.execute("ALTER TABLE title_translations ADD COLUMN summary_zh TEXT")
    _init_checkout(conn)


def detect_catalog_locale(conn: sqlite3.Connection) -> str:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(products)")}
    if "currency" in cols:
        row = conn.execute("SELECT 1 FROM products WHERE currency='CNY' LIMIT 1").fetchone()
        if row:
            return "zh"
    return "en"


def tokenize_zh(text: str) -> str:
    """Segment Chinese text with jieba for SQLite FTS5 indexing/querying."""
    if not text or not any(ord(ch) > 127 for ch in text):
        return text
    try:
        import jieba

        tokens = [tok.strip() for tok in jieba.cut_for_search(text) if tok.strip()]
        return " ".join(tokens)
    except Exception:
        return text


def _row_to_memory_fact(row: sqlite3.Row) -> MemoryFact:
    data = dict(row)
    raw_excl = data.pop("exclude_terms_json", "[]")
    try:
        excl = json.loads(raw_excl) if isinstance(raw_excl, str) else list(raw_excl or [])
    except ValueError:
        excl = []
    if not isinstance(excl, list):
        excl = []
    data["exclude_terms"] = [str(x).strip() for x in excl if str(x).strip()]
    data.setdefault("category", "preference")
    return MemoryFact(**data)


def get_purge_generation(conn, *, user_id: str = DEFAULT_USER_ID) -> int:
    row = conn.execute(
        "SELECT purge_generation FROM user_memory_meta WHERE user_id=?", (user_id,)
    ).fetchone()
    return int(row[0]) if row else 0


def _bump_purge_generation(conn, *, user_id: str = DEFAULT_USER_ID) -> int:
    row = conn.execute(
        """INSERT INTO user_memory_meta(user_id, purge_generation) VALUES (?, 1)
           ON CONFLICT(user_id) DO UPDATE SET
               purge_generation = purge_generation + 1,
               updated_at = CURRENT_TIMESTAMP
           RETURNING purge_generation""",
        (user_id,),
    ).fetchone()
    return int(row[0]) if row else 1


def list_user_memories(conn, *, user_id: str = DEFAULT_USER_ID) -> list[MemoryFact]:
    return [_row_to_memory_fact(r) for r in conn.execute(
        "SELECT * FROM user_memories WHERE user_id=? ORDER BY key", (user_id,)
    )]


def memory_history(conn, key=None, *, user_id: str = DEFAULT_USER_ID):
    return [dict(row) for row in conn.execute(
        """SELECT * FROM user_memory_revisions WHERE user_id=? AND (? IS NULL OR key=?)
           ORDER BY created_at DESC, id DESC""",
        (user_id, key, key),
    )]


def _default_memory_category(key: str) -> str:
    if key == "excluded_material" or key.startswith("avoid_"):
        return "constraint"
    if key == "current_project":
        return "context"
    return "preference"


def _revise(
    conn,
    key,
    value,
    source,
    *,
    category: str | None = None,
    exclude_terms: list[str] | None = None,
    source_quote=None,
    source_session_id=None,
    source_turn_index=None,
    expected_purge_generation: int | None = None,
    user_id: str = DEFAULT_USER_ID,
):
    with conn:
        # Serialize the read/compare/append, including two simultaneous first writes.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if (
            expected_purge_generation is not None
            and get_purge_generation(conn, user_id=user_id) != expected_purge_generation
        ):
            return None
        current = conn.execute(
            "SELECT * FROM user_memories WHERE user_id=? AND key=?", (user_id, key)
        ).fetchone()
        if value is None and not current:
            return False
        resolved_cat = category or (current["category"] if current else _default_memory_category(key))
        if resolved_cat not in ("constraint", "preference", "context"):
            resolved_cat = "preference"
        if exclude_terms is None:
            if key == "excluded_material" and value is not None:
                resolved_excl = [str(value).strip()]
            elif current:
                try:
                    resolved_excl = json.loads(current["exclude_terms_json"] or "[]")
                except ValueError:
                    resolved_excl = []
            else:
                resolved_excl = []
        else:
            resolved_excl = list(dict.fromkeys(str(t).strip() for t in exclude_terms if str(t).strip()))
        excl_json = json.dumps(resolved_excl, ensure_ascii=False)
        if (
            current
            and current["value"] == value
            and current["category"] == resolved_cat
            and (current["exclude_terms_json"] or "[]") == excl_json
        ):
            return _row_to_memory_fact(current)
        prev = conn.execute(
            """SELECT id,version FROM user_memory_revisions WHERE user_id=? AND key=?
               ORDER BY version DESC LIMIT 1""", (user_id, key),
        ).fetchone()
        revision = conn.execute(
            """INSERT INTO user_memory_revisions(user_id,key,version,operation,value,source,source_quote,
               source_session_id,source_turn_index,supersedes_id) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (user_id, key, prev["version"] + 1 if prev else 1, "set" if value is not None else "retract",
             value, source, clean_quote(source_quote or "") or None, source_session_id,
             source_turn_index, prev["id"] if prev else None),
        ).lastrowid
        if value is None:
            conn.execute("DELETE FROM user_memories WHERE user_id=? AND key=?", (user_id, key))
            return True
        row = conn.execute(
            """INSERT INTO user_memories(user_id,key,value,category,exclude_terms_json,source,revision_id)
               VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(user_id,key) DO UPDATE SET
                   value=excluded.value,
                   category=excluded.category,
                   exclude_terms_json=excluded.exclude_terms_json,
                   source=excluded.source,
                   revision_id=excluded.revision_id,
                   updated_at=CURRENT_TIMESTAMP
               RETURNING *""",
            (user_id, key, value, resolved_cat, excl_json, source, revision),
        ).fetchone()
        return _row_to_memory_fact(row)


def upsert_user_memory(
    conn, key, value, source="explicit", *, user_id: str = DEFAULT_USER_ID, **origin
) -> MemoryFact | None:
    return _revise(conn, key, value, source, user_id=user_id, **origin)


def retract_user_memory(
    conn, key, source="manual", *, user_id: str = DEFAULT_USER_ID, **origin
) -> bool:
    return _revise(conn, key, None, source, user_id=user_id, **origin)


def delete_user_memory(conn, key, *, user_id: str = DEFAULT_USER_ID) -> bool:
    with conn:
        count = conn.execute(
            "DELETE FROM user_memories WHERE user_id=? AND key=?", (user_id, key)
        ).rowcount
        count += conn.execute(
            "DELETE FROM user_memory_revisions WHERE user_id=? AND key=?", (user_id, key)
        ).rowcount
        if count > 0:
            _bump_purge_generation(conn, user_id=user_id)
        return count > 0


def clear_user_memories(conn, *, user_id: str = DEFAULT_USER_ID) -> int:
    with conn:
        count = conn.execute("DELETE FROM user_memories WHERE user_id=?", (user_id,)).rowcount
        conn.execute("DELETE FROM user_memory_revisions WHERE user_id=?", (user_id,))
        _bump_purge_generation(conn, user_id=user_id)
        return count


def record_episode(
    conn, session_id, event_type, asin, *, category="", reason="", price=None,
    user_id: str = DEFAULT_USER_ID,
):
    """Caller owns the transaction, particularly during checkout."""
    product = get_product(conn, asin) if asin else None
    if product:
        if product.categories:
            category = product.categories[-1]
        if price is None:
            price = product.catalog_price
    conn.execute(
        """INSERT INTO episodic_events(user_id,event_type,session_id,parent_asin,title,category,
           brand,price_usd,reason,tags_json) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (user_id, event_type, session_id, asin, clean_quote(product.title) if product else "",
         clean_quote(category or "", 80),
         clean_quote(
             str(product.details.get("Brand") or product.details.get("品牌") or product.store), 80
         ) if product else "",
         price, clean_quote(reason), json.dumps(product.categories[-3:] if product else [], ensure_ascii=False)),
    )


class SessionOwnershipError(PermissionError):
    pass


def session_owner(conn, session_id: str) -> str | None:
    row = conn.execute("SELECT user_id FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    return row[0] if row else None


def ensure_session(conn, session_id: str, *, user_id: str = DEFAULT_USER_ID) -> None:
    """Bind on first write. A competing insert must never transfer ownership."""
    owner = session_owner(conn, session_id)
    if owner is None:
        inserted = conn.execute(
            """INSERT INTO sessions(session_id,user_id,preferences_json,messages_json)
               VALUES (?,?,'{}','[]') ON CONFLICT(session_id) DO NOTHING""",
            (session_id, user_id),
        )
        if inserted.rowcount:
            return
        owner = session_owner(conn, session_id)
    if owner != user_id:
        raise SessionOwnershipError("会话不属于当前用户")


def load_stage(conn, session_id: str, *, user_id: str = DEFAULT_USER_ID) -> dict:
    row = conn.execute(
        "SELECT stage_json FROM sessions WHERE session_id=? AND user_id=?", (session_id, user_id)
    ).fetchone()
    return {
        "product_asins": [], "compare_report": None, "bundle_estimate": None,
        "shortlist_asins": [], "active_tab": "results",
        **(json.loads(row[0]) if row else {}),
    }


def save_stage(conn, session_id: str, stage: dict, *, user_id: str = DEFAULT_USER_ID) -> None:
    ensure_session(conn, session_id, user_id=user_id)
    conn.execute(
        """UPDATE sessions SET stage_json=?, updated_at=CURRENT_TIMESTAMP
           WHERE session_id=? AND user_id=?""",
        (json.dumps(stage, ensure_ascii=False, separators=(",", ":")), session_id, user_id),
    )


def clear_recommendations(conn, session_id: str, third_party=False, *, user_id: str = DEFAULT_USER_ID):
    # A preference change invalidates generated work, but keep the shopper's own picks.
    stage = load_stage(conn, session_id, user_id=user_id)
    save_stage(conn, session_id, {"shortlist_asins": stage["shortlist_asins"]}, user_id=user_id)
    save_recent_asins(conn, session_id, {}, third_party, user_id=user_id)


def load_recent_asins(
    conn, session_id, third_party=False, *, user_id: str = DEFAULT_USER_ID
) -> dict[str, list[str]]:
    column = "third_party_recent_json" if third_party else "recent_asins_json"
    row = conn.execute(f"SELECT {column} FROM sessions WHERE session_id=? AND user_id=?",
                       (session_id, user_id)).fetchone()
    return json.loads(row[0]) if row else {}


def save_recent_asins(
    conn, session_id, recent: dict[str, list[str]], third_party=False, *, user_id: str = DEFAULT_USER_ID
) -> None:
    column = "third_party_recent_json" if third_party else "recent_asins_json"
    conn.execute(f"UPDATE sessions SET {column}=? WHERE session_id=? AND user_id=?",
                 (json.dumps(recent), session_id, user_id))


def load_session(
    conn: sqlite3.Connection, session_id: str, *, user_id: str = DEFAULT_USER_ID
) -> tuple[PreferenceLedger, list[dict]]:
    row = conn.execute(
        "SELECT preferences_json, messages_json FROM sessions WHERE session_id=? AND user_id=?",
        (session_id, user_id),
    ).fetchone()
    if row is None:
        return PreferenceLedger(), []
    return PreferenceLedger.model_validate_json(row[0]), json.loads(row[1])


def save_session(
    conn: sqlite3.Connection, session_id: str, ledger: PreferenceLedger, messages: list[dict],
    *, user_id: str = DEFAULT_USER_ID,
) -> None:
    ensure_session(conn, session_id, user_id=user_id)
    conn.execute(
        """UPDATE sessions SET preferences_json=?, messages_json=?, updated_at=CURRENT_TIMESTAMP
           WHERE session_id=? AND user_id=?""",
        (ledger.model_dump_json(), json.dumps(messages, ensure_ascii=False), session_id, user_id),
    )


def load_state(conn, session_id, *, user_id: str = DEFAULT_USER_ID) -> SessionState:
    row = conn.execute(
        """SELECT preferences_json, messages_json, scope_json FROM sessions
           WHERE session_id=? AND user_id=?""", (session_id, user_id),
    ).fetchone()
    if not row:
        return SessionState()
    return SessionState(ledger=json.loads(row[0]), messages=json.loads(row[1]), **json.loads(row[2]))


def save_state(conn, session_id, state: SessionState, *, user_id: str = DEFAULT_USER_ID):
    save_session(conn, session_id, state.ledger, state.messages, user_id=user_id)
    return conn.execute(
        """UPDATE sessions SET scope_json=?,state_version=state_version+1
           WHERE session_id=? AND user_id=? RETURNING state_version""",
        (state.model_dump_json(exclude={"ledger", "messages"}), session_id, user_id),
    ).fetchone()[0]


def save_trace(
    conn: sqlite3.Connection,
    session_id: str,
    turn_index: int,
    user_message: str,
    trace: list[TraceStep],
    usage: LLMUsage,
    *, user_id: str = DEFAULT_USER_ID,
) -> None:
    ensure_session(conn, session_id, user_id=user_id)
    conn.execute(
        """INSERT INTO traces(session_id, turn_index, user_message, trace_json, usage_json)
           VALUES (?, ?, ?, ?, ?)""",
        (
            session_id,
            turn_index,
            user_message,
            json.dumps([step.model_dump() for step in trace], ensure_ascii=False),
            usage.model_dump_json(),
        ),
    )


def import_catalog_jsonl(
    conn: sqlite3.Connection,
    catalog_path: str | Path,
    *,
    rebuild: bool = True,
) -> int:
    path = Path(catalog_path)
    init_db(conn)
    if rebuild:
        conn.execute("DELETE FROM products_fts;")
        conn.execute("DELETE FROM products;")
        conn.commit()

    prod_batch: list[tuple[Any, ...]] = []
    fts_batch: list[tuple[str, str, str, str, str, str, str]] = []
    count = 0

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            asin = str(item["parent_asin"])
            title = _to_flat_text(item.get("title")).strip()
            price_usd = _parse_float(item.get("price"))
            store = _to_flat_text(item.get("store")).strip()
            categories = _ensure_list(item.get("categories"))
            features = _ensure_list(item.get("features"))
            description = _ensure_list(item.get("description"))
            details = _ensure_dict(item.get("details"))
            avg_rating = _parse_float(item.get("average_rating"))
            rating_num = _parse_int(item.get("rating_number"))

            cat_txt = _to_flat_text(categories)
            feat_txt = _to_flat_text(features)
            det_txt = _to_flat_text(details)
            desc_txt = _to_flat_text(description)
            raw_text = " ".join(x for x in (title, cat_txt, store, feat_txt, det_txt) if x)

            prod_batch.append(
                (
                    asin,
                    title,
                    price_usd,
                    store,
                    json.dumps(categories, ensure_ascii=False),
                    json.dumps(features, ensure_ascii=False),
                    json.dumps(description, ensure_ascii=False),
                    json.dumps(details, ensure_ascii=False),
                    avg_rating,
                    rating_num,
                    raw_text,
                )
            )
            fts_batch.append((asin, title, cat_txt, feat_txt, det_txt, store, desc_txt))
            count += 1

            if len(prod_batch) >= 2000:
                _flush_batches(conn, prod_batch, fts_batch)

    if prod_batch:
        _flush_batches(conn, prod_batch, fts_batch)

    conn.commit()
    return count


def _flush_batches(
    conn: sqlite3.Connection,
    prod_batch: list[tuple[Any, ...]],
    fts_batch: list[tuple[str, str, str, str, str, str, str]],
) -> None:
    conn.executemany(
        """
        INSERT OR REPLACE INTO products (
            parent_asin, title, price_usd, store,
            categories_json, features_json, description_json, details_json,
            average_rating, rating_number, raw_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        prod_batch,
    )
    conn.executemany(
        "INSERT INTO products_fts VALUES (?, ?, ?, ?, ?, ?, ?)",
        fts_batch,
    )
    prod_batch.clear()
    fts_batch.clear()


def row_to_product(row: sqlite3.Row, usd_to_cny: float = 7.25) -> ProductRecord:
    keys = row.keys()
    currency = row["currency"] if "currency" in keys and row["currency"] else "USD"
    image_url = row["image_url"] if "image_url" in keys and row["image_url"] else ""
    price_usd = row["price_usd"]
    raw_cny = row["price_cny"] if "price_cny" in keys else None
    if currency == "CNY":
        price_cny = raw_cny if raw_cny is not None else price_usd
        price_usd = None
    else:
        price_cny = round(price_usd * usd_to_cny, 2) if price_usd is not None else None
    title_zh = row["title_zh"] if "title_zh" in keys else None
    return ProductRecord(
        parent_asin=row["parent_asin"],
        title=row["title"],
        title_zh=title_zh,
        summary_zh=(row["summary_zh"] or None) if "summary_zh" in keys else None,
        currency=currency,
        price_usd=price_usd,
        price_cny=price_cny,
        image_url=image_url,
        store=row["store"],
        categories=json.loads(row["categories_json"]),
        features=json.loads(row["features_json"]),
        description=json.loads(row["description_json"]),
        details=json.loads(row["details_json"]),
        average_rating=row["average_rating"],
        rating_number=row["rating_number"],
    )


def get_product(
    conn: sqlite3.Connection,
    parent_asin: str,
    usd_to_cny: float = 7.25,
) -> ProductRecord | None:
    row = conn.execute(
        """
        SELECT p.*, t.title_zh, t.summary_zh
        FROM products p
        LEFT JOIN title_translations t ON p.parent_asin = t.parent_asin
        WHERE p.parent_asin = ?
        """,
        (parent_asin,),
    ).fetchone()
    return row_to_product(row, usd_to_cny) if row else None


def get_catalog_coverage(conn: sqlite3.Connection) -> CatalogCoverageStats:
    row = conn.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN price_usd IS NOT NULL THEN 1 ELSE 0 END) AS with_price,
            SUM(CASE WHEN average_rating IS NOT NULL THEN 1 ELSE 0 END) AS with_rating,
            SUM(CASE WHEN store != '' THEN 1 ELSE 0 END) AS with_store,
            SUM(CASE WHEN features_json != '[]' THEN 1 ELSE 0 END) AS with_features,
            SUM(CASE WHEN description_json != '[]' THEN 1 ELSE 0 END) AS with_description,
            SUM(CASE WHEN details_json != '{}' THEN 1 ELSE 0 END) AS with_details,
            MIN(price_usd) AS min_p,
            MAX(price_usd) AS max_p
        FROM products
        """
    ).fetchone()
    total = int(row["total"] or 0)
    with_price = int(row["with_price"] or 0)
    median_p = None
    if with_price > 0:
        med_row = conn.execute(
            "SELECT price_usd FROM products WHERE price_usd IS NOT NULL "
            "ORDER BY price_usd LIMIT 1 OFFSET ?",
            (with_price // 2,),
        ).fetchone()
        if med_row:
            median_p = float(med_row["price_usd"])
    return CatalogCoverageStats(
        total_products=total,
        with_price=with_price,
        with_rating=int(row["with_rating"] or 0),
        with_store=int(row["with_store"] or 0),
        with_features=int(row["with_features"] or 0),
        with_description=int(row["with_description"] or 0),
        with_details=int(row["with_details"] or 0),
        price_min_usd=float(row["min_p"]) if row["min_p"] is not None else None,
        price_max_usd=float(row["max_p"]) if row["max_p"] is not None else None,
        price_median_usd=median_p,
    )
