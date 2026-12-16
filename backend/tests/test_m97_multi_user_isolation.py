"""M9.7 isolation boundaries, using temporary SQLite databases and scripted chat only."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from test_m2_agent import FakeLLMClient, call

from app import checkout, context, db
from app.agent import ShoppingLeadAgent
from app.cache import InMemoryCache, invalidate_sessions, session_key
from app.config import settings
from app.preferences import active_preferences
from app.schemas import SessionState
from app.tools import TOOL_SCHEMAS, TOOL_SCHEMAS_ZH

A, B = "shopper_A", "demo_b"
KEY = "typical_max_budget_cny"
MEMORY = f"/api/memories/{KEY}"
SESSION = "/api/sessions/first"
BUNDLE = "/api/checkout/bundle-quote"
CONFIRM = "/api/checkout/confirm"
ITEMS = [{"sku_id": "bag-m", "quantity": 1}]
OK = '{"reply":"好的","product_asins":[]}'


def headers(uid):
    return {"X-User-Id": uid}


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect_db(tmp_path / "shop.db")) as c:
        db.init_db(c)
        with c:
            c.execute("""INSERT INTO products(parent_asin,title,price_cny,currency,categories_json)
                         VALUES ('PACK001','通勤双肩包',80,'CNY','["双肩包"]')""")
            c.execute("""INSERT INTO skus(sku_id,parent_asin,price_cents,stock)
                         VALUES ('bag-m','PACK001',8000,5)""")
        yield c


@pytest.fixture
def cache():
    return InMemoryCache()


@pytest.fixture
def api(conn, tmp_path, cache, monkeypatch):
    monkeypatch.setattr(settings, "database_path", tmp_path / "shop.db")
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "enable_dense_retrieval", False)
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    from app.main import create_app

    with TestClient(create_app(llm_factory=lambda: FakeLLMClient(OK), cache=cache)) as client:
        yield client


def test_memory_crud_and_revision_chains(conn, api):
    for uid, value in [(A, "150"), (B, "260"), (A, "180"), (B, "280")]:
        assert api.put(MEMORY, headers=headers(uid), json={"value": value}).is_success
    assert api.post(MEMORY + "/retract", headers=headers(A)).is_success
    assert not db.list_user_memories(conn, user_id=A)
    a = db.memory_history(conn, KEY, user_id=A)
    b = db.memory_history(conn, KEY, user_id=B)
    assert [r["version"] for r in a] == [3, 2, 1]
    assert [r["value"] for r in a] == [None, "180", "150"]
    assert [r["version"] for r in b] == [2, 1]
    assert [r["value"] for r in b] == ["280", "260"]
    for chain in (a, b):
        assert [r["supersedes_id"] for r in chain] == [r["id"] for r in chain[1:]] + [None]
    assert api.delete(MEMORY, headers=headers(A)).is_success
    assert not db.memory_history(conn, user_id=A)
    db.upsert_user_memory(conn, KEY, "320", user_id=A)
    # M10: global bare budget memory is never auto-locked into SQL on zh storefront.
    assert active_preferences(conn, SessionState(), user_id=A).max_price_usd is None
    assert api.delete("/api/memories", headers=headers(A)).json()["deleted"] == 1
    assert not db.memory_history(conn, user_id=A)
    assert api.get("/api/memories/history", headers=headers(B)).json()["items"] == b
    assert api.get("/api/memories", headers=headers(B)).json()["items"][0]["value"] == "280"
    assert active_preferences(conn, SessionState(), user_id=B).max_price_usd is None
    assert not db.list_user_memories(conn) and not db.memory_history(conn)


def test_rejected_and_purchased_products_are_private(conn, api):
    llm = FakeLLMClient('{"reply":"这款","product_asins":["PACK001"]}', OK)
    agent = ShoppingLeadAgent(conn, llm)
    agent.run_turn("first", "看看 PACK001", user_id=A)
    agent.run_turn("first", "这款太贵不要", user_id=A)
    quote = api.post(BUNDLE, headers=headers(A), json={"session_id": "first", "items": ITEMS})
    body = dict(session_id="first", quote_id=quote.json()["quote"]["quote_id"], idempotency_key="k")
    assert api.post(CONFIRM, headers=headers(A), json=body).json()["ok"]
    events = api.get("/api/episodic", headers=headers(A)).json()["items"]
    assert [r["event_type"] for r in events] == ["order_confirmed", "item_rejected"]
    assert len(context.recent_episodes(conn, "双肩包", None, user_id=A)) == 2
    assert not context.recent_episodes(conn, "双肩包", None, user_id=B)
    assert not api.get("/api/episodic", headers=headers(B)).json()["items"]
    for event in events:
        api.delete(f"/api/episodic/{event['event_id']}", headers=headers(B))
    assert api.get("/api/episodic", headers=headers(A)).json()["items"] == events
    api.delete(f"/api/episodic/{events[0]['event_id']}", headers=headers(A))
    assert api.get("/api/episodic", headers=headers(A)).json()["items"] == events[1:]


def test_cache_invalidation_reaches_only_the_owners_sessions(api, conn, cache):
    assert session_key("s") == "shelfscout:u:default:session:s"
    assert session_key("s", B) == "shelfscout:u:demo_b:session:s"
    for uid, sid in [(A, "a1"), (A, "a2"), (B, "b1")]:
        result = api.post("/api/chat/stream", headers=headers(uid),
                          json={"session_id": sid, "message": "你好"})
        assert '"ok": true' in result.text
        assert cache.get(session_key(sid, uid))
    before = cache.get(session_key("b1", B))
    invalidate_sessions(cache, conn, "a1", user_id=A)
    assert cache.get(session_key("a1", A)) is None
    assert cache.get(session_key("a2", A))
    cache.set(session_key("a1", A), "warm", 60)
    assert api.put(MEMORY, headers=headers(A), json={"value": "300"}).is_success
    assert all(cache.get(session_key(sid, A)) is None for sid in ("a1", "a2"))
    assert cache.get(session_key("b1", B)) == before
    assert not cache.get(session_key("b1"))


def test_header_defaults_and_private_tool_contracts(api):
    assert "user_id" not in json.dumps([TOOL_SCHEMAS, TOOL_SCHEMAS_ZH])
    assert db.normalize_user_id(None) == db.normalize_user_id("  ") == "default"
    assert db.normalize_user_id(" a-0_X ") == "a-0_X"
    assert db.normalize_user_id("a" * 64) == "a" * 64
    assert api.get(SESSION).json()["user_id"] == "default"
    assert api.get(SESSION, headers=headers("  ")).json()["user_id"] == "default"


@pytest.mark.parametrize("invalid", ["a:b", "../admin", "x" * 65, "two users"])
def test_invalid_header_rejected(api, invalid):
    with pytest.raises(ValueError, match="^Invalid user_id$"):
        db.normalize_user_id(invalid)
    result = api.get(SESSION, headers=headers(invalid))
    assert result.status_code == 400 and result.json()["detail"] == "非法的 X-User-Id 请求头"


def test_every_session_route_checks_the_owner_before_work(conn, api):
    assert api.get(SESSION, headers=headers(B)).json()["user_id"] == B
    assert db.session_owner(conn, "first") is None  # A read does not claim a new ID.
    assert api.put(SESSION + "/shortlist", headers=headers(A), json={"asins": ["PACK001"]}).is_success
    assert db.session_owner(conn, "first") == A
    original = api.get(SESSION, headers=headers(A)).json()
    for method, path, body in [
        ("GET", SESSION, None),
        ("PATCH", SESSION + "/preferences", {"clear_max_price": True}),
        ("PATCH", SESSION + "/stage", {"active_tab": "compare"}),
        ("PUT", SESSION + "/shortlist", {"asins": []}),
        ("POST", SESSION + "/swap", {"parent_asin": "PACK001", "goal": "lower_price"}),
        ("POST", SESSION + "/reset", None),
        ("POST", "/api/chat/stream", {"session_id": "first", "message": "继续"}),
        ("POST", BUNDLE, {"session_id": "first", "items": ITEMS}),
        ("POST", CONFIRM, {"session_id": "first", "quote_id": "q", "idempotency_key": "k"}),
    ]:
        result = api.request(method, path, headers=headers(B), json=body)
        assert result.status_code == 403, path
        assert result.json()["detail"] == "会话不属于当前用户"
    assert api.get(SESSION, headers=headers(A)).json() == original
    with pytest.raises(db.SessionOwnershipError):
        db.save_state(conn, "first", SessionState(), user_id=B)
    with pytest.raises(db.SessionOwnershipError):
        ShoppingLeadAgent(conn, FakeLLMClient()).run_turn("first", "继续", user_id=B)


def test_quote_first_ownership_replay_and_reset(conn, api):
    result = api.post(BUNDLE, headers=headers(A), json={"session_id": "first", "items": ITEMS})
    qid = result.json()["quote"]["quote_id"]
    assert db.session_owner(conn, "first") == A
    assert api.get(SESSION, headers=headers(B)).status_code == 403
    assert checkout.confirm_order(conn, "first", qid, "k", user_id=B).error_code == "QUOTE_NOT_FOUND"
    order = checkout.confirm_order(conn, "first", qid, "k", user_id=A).order
    assert checkout.confirm_order(conn, "first", qid, "k", user_id=A).idempotent_replay
    replay = checkout.confirm_order(conn, "first", qid, "k", user_id=B)
    assert replay.error_code == "IDEMPOTENCY_CONFLICT" and not replay.order
    assert api.post(SESSION + "/reset", headers=headers(A)).is_success
    assert api.get(SESSION, headers=headers(B)).status_code == 403
    assert api.get(SESSION, headers=headers(A)).json()["orders"][0]["order_id"] == order.order_id
    assert not api.get("/api/sessions/second", headers=headers(B)).json()["orders"]
    assert conn.execute("SELECT stock FROM skus").fetchone()[0] == 4


def test_concurrent_first_writers_do_not_transfer_ownership(conn, tmp_path):
    barrier = Barrier(2)

    def write(uid):
        with closing(db.connect_db(tmp_path / "shop.db")) as c, c:
            barrier.wait(timeout=10)
            try:
                db.save_stage(c, "same", {"shortlist_asins": [uid]}, user_id=uid)
            except db.SessionOwnershipError:
                return None
            return uid

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [uid for uid in pool.map(write, (A, B)) if uid]
    assert winners == [db.session_owner(conn, "same")]
    assert db.load_stage(conn, "same", user_id=winners[0])["shortlist_asins"] == winners


def test_migrate_legacy_database_preserves_ids_and_history(tmp_path):
    with closing(db.connect_db(tmp_path / "legacy.db")) as c:
        c.executescript("""
            CREATE TABLE user_memory_revisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, version INTEGER NOT NULL,
                operation TEXT NOT NULL, value TEXT, source TEXT NOT NULL, source_quote TEXT,
                source_session_id TEXT, source_turn_index INTEGER,
                supersedes_id INTEGER REFERENCES user_memory_revisions(id),
                created_at TEXT NOT NULL, UNIQUE(key, version)
            );
            CREATE TABLE user_memories (
                key TEXT PRIMARY KEY, value TEXT NOT NULL, source TEXT NOT NULL,
                updated_at TEXT NOT NULL, revision_id INTEGER REFERENCES user_memory_revisions(id)
            );
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY, preferences_json TEXT, messages_json TEXT, updated_at TEXT
            );
            INSERT INTO sessions VALUES ('old', '{}', '[]', 'yesterday');
            INSERT INTO user_memory_revisions VALUES
                (7,'usual_size',1,'set','M','manual',NULL,NULL,NULL,NULL,'then'),
                (15,'usual_size',2,'set','L','explicit','改为 L','old',3,7,'now'),
                (22,'preferred_color',1,'set','red','manual',NULL,NULL,NULL,NULL,'then'),
                (30,'preferred_color',2,'retract',NULL,'manual',NULL,NULL,NULL,22,'now');
            INSERT INTO user_memories VALUES ('usual_size','L','explicit','now',15);
        """)
        original = [dict(r) for r in c.execute("SELECT * FROM user_memory_revisions ORDER BY id")]
        db.init_db(c)
        db.init_db(c)
        migrated = [dict(r) for r in c.execute("SELECT * FROM user_memory_revisions ORDER BY id")]
        assert migrated == [dict(r, user_id="default") for r in original]
        fact, = db.list_user_memories(c)
        assert (fact.value, fact.revision_id, fact.updated_at) == ("L", 15, "now")
        assert db.session_owner(c, "old") == "default"
        assert c.execute("SELECT updated_at FROM sessions").fetchone()[0] == "yesterday"
        db.upsert_user_memory(c, "usual_size", "S", user_id=B)
        first, = db.memory_history(c, user_id=B)
        assert first["version"] == 1 and first["supersedes_id"] is None and first["id"] > 30
        db.upsert_user_memory(c, "usual_size", "XL")
        revisions = db.memory_history(c, "usual_size")
        assert {r["version"]: r["supersedes_id"] for r in revisions} == {1: None, 2: 7, 3: 15}
        assert not c.execute("PRAGMA foreign_key_check").fetchall()
        assert [r[2] for r in c.execute("PRAGMA foreign_key_list(user_memories)")] == [
            "user_memory_revisions"
        ]


def test_failed_rebuild_keeps_legacy_tables(conn):
    conn.executescript("""
        DROP TABLE user_memories;
        DROP TABLE user_memory_revisions;
        CREATE TABLE user_memory_revisions (id INTEGER PRIMARY KEY, key TEXT, version INTEGER,
            operation TEXT, source TEXT, UNIQUE(key,version));
        CREATE TABLE user_memories (key TEXT PRIMARY KEY, value TEXT, source TEXT, updated_at TEXT,
            revision_id INTEGER REFERENCES user_memory_revisions(id));
        INSERT INTO user_memory_revisions VALUES (4,'usual_size',1,'set','manual');
        INSERT INTO user_memories VALUES ('usual_size','M','manual','old',4);
        CREATE TABLE user_memories_legacy (dummy);
    """)
    with pytest.raises(sqlite3.OperationalError):
        db.init_db(conn)
    assert tuple(conn.execute("SELECT * FROM user_memories").fetchone()) == (
        "usual_size", "M", "manual", "old", 4
    )
    assert conn.execute("SELECT id FROM user_memory_revisions").fetchone()[0] == 4
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_agent_memory_and_episodic_snapshot_are_private(conn, cache):
    message = "记住我日用小件预算一般在 387 元以内"
    remember = call(
        "manage_user_memory",
        action="set",
        key="daily_budget_note",
        value="日用小件预算一般在 387 元以内",
        category="context",
    )
    llm = FakeLLMClient([remember], OK, OK, OK)
    agent = ShoppingLeadAgent(conn, llm, cache=cache)
    result = agent.run_turn("save", message, user_id=A)
    assert result.saved_memories[0].value == "日用小件预算一般在 387 元以内"
    assert db.memory_history(conn, user_id=A)[0]["source_session_id"] == "save"
    assert not db.list_user_memories(conn) and not db.list_user_memories(conn, user_id=B)
    with conn:
        db.record_episode(conn, "save", "item_rejected", "PACK001", reason="太重", user_id=A)
    db.upsert_user_memory(conn, "usual_size", "S", category="preference", user_id=B)
    agent.run_turn("owner", "双肩包", user_id=A)
    agent.run_turn("other", "双肩包", user_id=B)

    def _extract_snapshot(messages):
        raw = messages[-1]["content"].split("<shopper_context>\n", 1)[1].split("\n</shopper_context>", 1)[0]
        return json.loads(raw)

    personal, other = [_extract_snapshot(messages) for messages, _, _ in llm.calls[-2:]]
    assert personal["long_term_memories"] == {
        "context": [{"key": "daily_budget_note", "value": "日用小件预算一般在 387 元以内"}]
    }
    assert personal["recent_episodes"][0]["reason"] == "太重"
    assert other["long_term_memories"] == {"preference": [{"key": "usual_size", "value": "S"}]}
    assert "recent_episodes" not in other
    assert "387" not in str(llm.calls[-1]) and "PACK001" not in str(llm.calls[-1])
    assert "user_id" not in str(llm.calls) and A not in str(llm.calls) and B not in str(llm.calls)


def test_model_cannot_override_the_bound_user(conn):
    message = "记住我日用小件预算 387 元以内"
    forged = call(
        "manage_user_memory",
        action="set",
        key="daily_budget_note",
        value="387元以内",
        category="context",
        user_id=B,
    )
    llm = FakeLLMClient([forged], OK)
    result = ShoppingLeadAgent(conn, llm).run_turn("first", message, user_id=A)
    assert any(t.name == "manage_user_memory" and t.error for t in result.trace)
    assert not conn.execute("SELECT 1 FROM user_memories").fetchone()
