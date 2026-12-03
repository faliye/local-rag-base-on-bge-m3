"""where 的键只许 [A-Za-z_][A-Za-z0-9_]*；不合的拒（REST 400），合法的照常过滤。"""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from service_stubs import install_stubs, mcp_server, seed, server
from src.store import InvalidRequest

BAD_KEYS = [
    "lang') OR 1=1 --",
    "lang'",
    'lang"',
    "lang)",
    "lang -- x",
    "lang--",
    "a.b",
    "1lang",
    "",
    "lang ",
    "言語",
]


@pytest.fixture()
def seeded(monkeypatch, tmp_path):
    store, emb = install_stubs(monkeypatch, tmp_path)
    seed(store, "proj", {
        "ja.md": {"lang": "ja", "top": "docs"},
        "en.md": {"lang": "en", "top": "docs"},
        "zh.md": {"lang": "zh", "top": "src"},
    })
    seed(store, "secret", {"s.md": {"lang": "ja"}})
    return store, emb


def _doc_ids_of(store, rowids) -> list[str]:
    if not rowids:
        return []
    q = ",".join("?" * len(rowids))
    rows = store.db.execute(
        f"SELECT doc_id FROM chunks WHERE rowid_ IN ({q})", tuple(rowids)
    ).fetchall()
    return sorted(r["doc_id"] for r in rows)


@pytest.mark.parametrize("key", BAD_KEYS)
def test_store_rejects_bad_where_key(seeded, key):
    store, _ = seeded
    with pytest.raises(InvalidRequest):
        store.candidate_ids("proj", where={key: "ja"})


@pytest.mark.parametrize("key", BAD_KEYS)
def test_rest_search_rejects_bad_where_key_before_encoding(seeded, key):
    _, emb = seeded
    calls_after_seeding = emb.encode_calls
    r = TestClient(server.app).post(
        "/search", json={"collection": "proj", "query": "q", "where": {key: "ja"}}
    )
    assert r.status_code == 400, r.text
    assert emb.encode_calls == calls_after_seeding, "键不合规的检索不该去占模型"


def test_mcp_search_rejects_bad_where_key(seeded):
    with pytest.raises(Exception, match="不合规"):
        asyncio.run(mcp_server.mcp.call_tool(
            "search", {"collection": "proj", "query": "q", "where": {"lang') OR 1=1 --": "x"}}
        ))


def test_valid_keys_filter_as_before(seeded):
    store, _ = seeded
    assert _doc_ids_of(store, store.candidate_ids("proj", where={"lang": "ja"})) == ["ja.md"]
    assert _doc_ids_of(store, store.candidate_ids("proj", where={"lang": ["ja", "en"]})) == [
        "en.md", "ja.md"
    ]
    assert _doc_ids_of(
        store, store.candidate_ids("proj", where={"top": "docs", "lang": "en"})
    ) == ["en.md"]
    assert _doc_ids_of(store, store.candidate_ids("proj", where={"_none": "x"})) == []


def test_rest_search_with_valid_where_filters(seeded):
    r = TestClient(server.app).post(
        "/search", json={"collection": "proj", "query": "text", "where": {"lang": ["zh"]}}
    )
    assert r.status_code == 200, r.text
    assert [h["doc_id"] for h in r.json()["hits"]] == ["zh.md"]
