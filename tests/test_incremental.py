"""增量同步的端到端测试：新增 / 修改 / 删除 / 重命名，索引都要跟仓库保持一致。

需要服务在跑：python tests/test_incremental.py [--url http://127.0.0.1:11555]

用临时目录 + 临时 collection，跑完自动清理，不碰真实数据。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEXER = ROOT / "scripts" / "index_project.py"
COLLECTION = "_test_incremental"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FILES = {
    "svc/user_service.py": '''\
"""用户服务。"""


class UserService:
    def find_by_email(self, email: str):
        """按邮箱查用户。"""
        return self.repo.get(email)

    def ban(self, user_id: int, reason: str):
        """封禁用户并记录原因。"""
        return self.repo.ban(user_id, reason)
''',
    "svc/order_service.py": '''\
class OrderService:
    def create_order(self, items):
        """创建订单，校验库存。"""
        return self.repo.save(items)
''',
    "scripts/deploy.sh": """\
#!/usr/bin/env bash
# 部署脚本

build_image() {
  docker build -t app:latest .
}

push_image() {
  docker push app:latest
}
""",
    "docs/guide.md": """\
# 使用指南

## 安装

执行 pip install 即可。

## 配置

配置文件放在 config.yaml。
""",
}

EXTS = [".py", ".sh", ".md"]


def api(url: str, path: str, payload=None, method="POST"):
    if payload is None:
        req = urllib.request.Request(f"{url}{path}", method=method)
    else:
        req = urllib.request.Request(
            f"{url}{path}", data=json.dumps(payload).encode(), method=method
        )
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def run_index(url: str, root: Path) -> dict:
    """跑一次同步，返回统计。"""
    out = subprocess.run(
        [
            sys.executable, str(INDEXER),
            "--url", url, "--collection", COLLECTION,
            "--root", str(root), "--ext", *EXTS,
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if out.returncode != 0:
        raise RuntimeError(f"索引失败:\n{out.stdout}\n{out.stderr}")
    stats = {}
    for line in out.stdout.splitlines():
        if line.startswith("完成:"):
            for part, key in (("新编码", "upserted"), ("跳过", "skipped"), ("删除", "pruned")):
                if part in line:
                    seg = line.split(part)[1].split("，")[0].strip()
                    stats[key] = int("".join(c for c in seg if c.isdigit()) or 0)
    stats["raw"] = out.stdout
    return stats


def docs_in_index(url: str) -> set[str]:
    cols = api(url, "/collections", method="GET")
    return {c["collection"]: c for c in cols}


def search_docs(url: str, query: str) -> list[str]:
    r = api(url, "/search", {"collection": COLLECTION, "query": query, "top_k": 20})
    return [h["doc_id"] for h in r["hits"]]


def check(cond: bool, msg: str) -> bool:
    print(f"  {'ok  ' if cond else 'FAIL'}  {msg}")
    return cond


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11555")
    args = ap.parse_args()
    url = args.url

    tmp = Path(tempfile.mkdtemp(prefix="bge_inc_"))
    passed = failed = 0

    def record(ok: bool) -> None:
        nonlocal passed, failed
        passed += ok
        failed += not ok

    try:
        api(url, f"/collections/{COLLECTION}", method="DELETE")  # 清干净

        for rel, content in FILES.items():
            p = tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        print("\n[1] 首次索引")
        s = run_index(url, tmp)
        record(check(s["upserted"] > 0, f"编码了 {s['upserted']} 块"))
        record(check(s["skipped"] == 0, "首次没有跳过"))
        found = search_docs(url, "封禁用户")
        record(check(any("user_service" in d for d in found), "能搜到 python 服务"))
        found = search_docs(url, "docker 构建镜像")
        record(check(any("deploy.sh" in d for d in found), "能搜到 shell 脚本"))

        print("\n[2] 不改任何东西，重跑（应全部跳过）")
        s = run_index(url, tmp)
        record(check(s["upserted"] == 0, "没有重复编码"))
        record(check(s["skipped"] > 0, f"跳过 {s['skipped']} 块"))
        record(check(s.get("pruned", 0) == 0, "没有误删"))

        print("\n[3] 修改一个文件")
        (tmp / "svc/order_service.py").write_text(
            FILES["svc/order_service.py"].replace(
                "创建订单，校验库存。", "创建订单，校验库存并冻结优惠券。"
            ),
            encoding="utf-8",
        )
        s = run_index(url, tmp)
        record(check(s["upserted"] > 0, f"改动的文件重新编码了 {s['upserted']} 块"))
        record(check(s["skipped"] > 0, "未改动的文件仍然跳过"))
        record(check(s.get("pruned", 0) == 0, "修改不触发删除"))

        print("\n[4] 新增一个文件")
        (tmp / "svc/pay_service.py").write_text(
            'class PayService:\n    def refund(self, order_id):\n        """按订单号退款。"""\n        return True\n',
            encoding="utf-8",
        )
        s = run_index(url, tmp)
        record(check(s["upserted"] > 0, "新文件被编码"))
        record(check(any("pay_service" in d for d in search_docs(url, "退款")), "新文件能搜到"))

        print("\n[5] 删除一个文件（最容易漏的一种）")
        (tmp / "svc/order_service.py").unlink()
        s = run_index(url, tmp)
        record(check(s.get("pruned", 0) > 0, f"删除了 {s.get('pruned')} 块"))
        record(
            check(
                not any("order_service" in d for d in search_docs(url, "创建订单 校验库存")),
                "被删的文件不再出现在检索结果里",
            )
        )
        record(
            check(
                any("pay_service" in d for d in search_docs(url, "退款")),
                "其他文件没被误删",
            )
        )

        print("\n[6] 重命名（= 删除 + 新增）")
        (tmp / "svc/user_service.py").rename(tmp / "svc/account_service.py")
        s = run_index(url, tmp)
        docs = search_docs(url, "按邮箱查用户")
        record(check(any("account_service" in d for d in docs), "新路径能搜到"))
        record(check(not any("user_service" in d for d in docs), "旧路径已清除"))

        print("\n[7] 报告的块数必须等于库里实际存的块数")
        # 曾经的真实缺陷：token 二次切分让块数变多，但尾块清理用的是切分前的计数，
        # 把刚写进去的新块又删了（对账差 205 块才发现）。
        s = run_index(url, tmp)
        stats = api(url, "/stats", method="GET")
        actual = next(
            (c["chunks"] for c in stats["collections"] if c["collection"] == COLLECTION), 0
        )
        reported = 0
        for line in s["raw"].splitlines():
            if line.startswith("完成:"):
                reported = int("".join(ch for ch in line.split("块")[0] if ch.isdigit()))
        record(
            check(
                reported == actual,
                f"报告 {reported} 块 = 库内 {actual} 块（不一致说明有块被误删）",
            )
        )

        print("\n[8] 范围隔离：只同步 .md 时不能动 .py")
        out = subprocess.run(
            [sys.executable, str(INDEXER), "--url", url, "--collection", COLLECTION,
             "--root", str(tmp), "--ext", ".md"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        record(
            check(
                any("account_service" in d for d in search_docs(url, "按邮箱查用户")),
                "只同步 .md 没有误删 .py（suffixes 限定生效）",
            )
        )

    finally:
        try:
            api(url, f"/collections/{COLLECTION}", method="DELETE")
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{passed}/{passed + failed} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
