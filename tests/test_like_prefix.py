"""doc_id 前缀里的 `%`、`_` 按字面匹配：删除与检索过滤都不许多命中。"""
from __future__ import annotations

import pytest

from service_stubs import install_stubs, live_doc_ids, seed

DOCS = ["src/my_mod.py", "src/myXmod.py", "src/100%.md", "src/100x.md", "src/a\\b.md", "src/aXb.md"]


@pytest.fixture()
def store(monkeypatch, tmp_path):
    store, _ = install_stubs(monkeypatch, tmp_path)
    seed(store, "proj", {d: {} for d in DOCS})
    return store


def doc_ids_of(store, rowids) -> list[str]:
    return sorted(
        r["doc_id"]
        for r in store.db.execute(
            f"SELECT doc_id FROM chunks WHERE rowid_ IN ({','.join('?' * len(rowids))})",
            list(rowids),
        )
    )


@pytest.mark.parametrize(
    "prefix,hit",
    [("src/my_", "src/my_mod.py"), ("src/100%", "src/100%.md"), ("src/a\\", "src/a\\b.md")],
    ids=["underscore", "percent", "backslash"],
)
def test_prefix_delete_is_literal(store, prefix, hit):
    n = store.delete("proj", doc_id_prefix=prefix)
    assert n == 1, f"前缀 {prefix!r} 删了 {n} 块"
    assert live_doc_ids(store, "proj") == sorted(set(DOCS) - {hit})


@pytest.mark.parametrize(
    "prefix,hit",
    [("src/my_", "src/my_mod.py"), ("src/100%", "src/100%.md"), ("src/a\\", "src/a\\b.md")],
    ids=["underscore", "percent", "backslash"],
)
def test_prefix_filter_is_literal(store, prefix, hit):
    assert doc_ids_of(store, store.candidate_ids("proj", doc_id_prefix=prefix)) == [hit]
