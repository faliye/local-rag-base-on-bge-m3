"""删除与 prune 不许「什么都没给 = 全删」：空请求一律拒，删整份要显式 all=true。"""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from service_stubs import install_stubs, live_doc_ids, mcp_server, seed, server
from src.store import InvalidRequest

DOCS = {"a.md": {}, "b.md": {}, "src/c.py": {}}


@pytest.fixture()
def seeded(monkeypatch, tmp_path):
    store, _ = install_stubs(monkeypatch, tmp_path)
    seed(store, "proj", DOCS)
    seed(store, "other", {"keep.md": {}})
    return store


# ---------- store 层 ----------

@pytest.mark.parametrize(
    "kwargs",
    [{}, {"doc_ids": []}, {"doc_id_prefix": ""}, {"doc_ids": [], "doc_id_prefix": ""},
     {"doc_ids": None, "doc_id_prefix": None}],
    ids=["nothing", "empty-list", "empty-prefix", "both-empty", "both-none"],
)
def test_store_delete_rejects_empty_scope(seeded, kwargs):
    with pytest.raises(InvalidRequest, match="all=true"):
        seeded.delete("proj", **kwargs)
    assert live_doc_ids(seeded, "proj") == sorted(DOCS)


def test_store_delete_all_needs_explicit_flag(seeded):
    seeded.delete("proj", delete_all=True)
    assert live_doc_ids(seeded, "proj") == []
    assert live_doc_ids(seeded, "other") == ["keep.md"], "删整份波及了别的 collection"


def test_store_delete_all_with_list_is_ambiguous(seeded):
    with pytest.raises(InvalidRequest):
        seeded.delete("proj", doc_ids=["a.md"], delete_all=True)
    assert live_doc_ids(seeded, "proj") == sorted(DOCS)


def test_store_delete_by_list_and_prefix_unchanged(seeded):
    seeded.delete("proj", doc_ids=["a.md"])
    assert live_doc_ids(seeded, "proj") == ["b.md", "src/c.py"]
    seeded.delete("proj", doc_id_prefix="src/")
    assert live_doc_ids(seeded, "proj") == ["b.md"]


@pytest.mark.parametrize("suffixes", [None, [], [".md"]], ids=["no-suffixes", "empty-suffixes", "md"])
def test_store_prune_rejects_empty_keep(seeded, suffixes):
    with pytest.raises(InvalidRequest, match="all=true"):
        seeded.prune("proj", [], suffixes)
    assert live_doc_ids(seeded, "proj") == sorted(DOCS)


def test_store_prune_with_keep_unchanged(seeded):
    out = seeded.prune("proj", ["a.md", "src/c.py"])
    assert out["stale"] == ["b.md"]
    assert live_doc_ids(seeded, "proj") == ["a.md", "src/c.py"]


# ---------- REST ----------

@pytest.mark.parametrize(
    "query", ["", "?doc_ids=", "?doc_id_prefix=", "?doc_ids=&doc_id_prefix=", "?all=false"],
    ids=["nothing", "empty-list", "empty-prefix", "both-empty", "all-false"],
)
def test_rest_delete_rejects_empty_scope(seeded, query):
    r = TestClient(server.app).delete(f"/collections/proj{query}")
    assert r.status_code == 400, r.text
    assert "all=true" in r.json()["detail"]
    assert live_doc_ids(seeded, "proj") == sorted(DOCS)


def test_rest_delete_all_true_deletes_collection(seeded):
    r = TestClient(server.app).delete("/collections/proj?all=true")
    assert r.status_code == 200, r.text
    assert r.json()["deleted_chunks"] == len(DOCS)
    assert live_doc_ids(seeded, "proj") == []
    assert live_doc_ids(seeded, "other") == ["keep.md"]


def test_rest_delete_by_list_unchanged(seeded):
    r = TestClient(server.app).delete("/collections/proj?doc_ids=a.md,b.md")
    assert r.status_code == 200, r.text
    assert live_doc_ids(seeded, "proj") == ["src/c.py"]


def test_rest_prune_rejects_empty_keep(seeded):
    r = TestClient(server.app).post("/prune", json={"collection": "proj", "doc_ids": []})
    assert r.status_code == 400, r.text
    assert "all=true" in r.json()["detail"]
    assert live_doc_ids(seeded, "proj") == sorted(DOCS)


# ---------- MCP ----------

def _mcp(name: str, args: dict):
    return asyncio.run(mcp_server.mcp.call_tool(name, args))


@pytest.mark.parametrize(
    "args", [{}, {"doc_ids": []}, {"doc_id_prefix": ""}, {"all": False}],
    ids=["nothing", "empty-list", "empty-prefix", "all-false"],
)
def test_mcp_delete_rejects_empty_scope(seeded, args):
    with pytest.raises(Exception, match="all=true"):
        _mcp("delete_documents", {"collection": "proj", **args})
    assert live_doc_ids(seeded, "proj") == sorted(DOCS)


def test_mcp_delete_all_true_deletes_collection(seeded):
    _mcp("delete_documents", {"collection": "proj", "all": True})
    assert live_doc_ids(seeded, "proj") == []
    assert live_doc_ids(seeded, "other") == ["keep.md"]


def test_mcp_delete_by_list_unchanged(seeded):
    _mcp("delete_documents", {"collection": "proj", "doc_ids": ["b.md"]})
    assert live_doc_ids(seeded, "proj") == ["a.md", "src/c.py"]
