#!/usr/bin/env python3
"""把一个项目的文档/代码灌进 BGE-M3 向量库。只用标准库，可直接拷到任意主机运行。

    python3 index_project.py --url http://127.0.0.1:11555 \
        --collection my-project --root ~/code/my-project/docs \
        --ext .md

doc_id 取相对 --root 的路径，稳定且可读，重跑即覆盖。
metadata 自动带上 ext / top（顶层目录），检索时可用 where 过滤。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# 输出固定走 UTF-8：否则写进管道时会用控制台编码（Windows 上是 GBK），
# 调用方按 UTF-8 解码就是乱码，靠解析输出取统计的地方会静默拿到空结果。
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

SKIP_DIRS = {
    ".git", "node_modules", ".next", "target", "dist", "build",
    "__pycache__", ".idea", ".dev-logs", "logs", "site-packages",
    "vendor", "coverage", ".pytest_cache", ".mypy_cache", ".turbo",
}
# 虚拟环境命名五花八门（.venv_xxx / venv-test / env310 …），按前缀匹配
SKIP_PREFIXES = ("venv", ".venv", "env", ".env")

MAX_FILE_BYTES = 512 * 1024  # 超过这个多半是生成物或压缩后的产物，不是人写的代码


def skip_dir(name: str) -> bool:
    return name in SKIP_DIRS or name.startswith(SKIP_PREFIXES)


def post(url: str, payload: dict, api_key: str = "", timeout: int = 900) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("X-API-Key", api_key)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_with_retry(url: str, payload: dict, api_key: str = "", tries: int = 3) -> dict:
    """网络抖动或服务重启不该让跑了半小时的索引前功尽弃。

    重试是安全的：upsert 按 doc_id 覆盖，content_hash 未变的块直接跳过，
    同一批重发两次的结果和发一次完全一样。
    """
    for attempt in range(1, tries + 1):
        try:
            return post(url, payload, api_key)
        except urllib.error.HTTPError:
            raise  # 4xx/5xx 是真错误，重试没意义
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt == tries:
                raise
            wait = 5 * attempt
            print(f"    ! {type(e).__name__}: {e}，{wait}s 后重试（{attempt}/{tries - 1}）")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def sync_token(url: str, api_key: str = "") -> dict:
    """向服务端要同步令牌。收尾 prune 用它判断
    "哪些文档是本次扫描开始之后、被别的会话写入的"。

    优先用 `rev`（单调修订号，每次写入 +1）：它只由服务端的写入次数决定，
    与任何机器的时钟无关。时间戳做不到这一点 —— 既跨两台机器的时钟，
    又依赖时钟单调递增，而 NTP 校正会让墙上时钟往回跳。
    （同 etcd/Kubernetes 的 resourceVersion 思路。）

    取不到就退回本机时钟并明确告警 —— 降级可以，但不能悄悄降级。
    """
    req = urllib.request.Request(url.rstrip("/") + "/sync/token")
    if api_key:
        req.add_header("X-API-Key", api_key)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            tok = json.loads(r.read())
    except Exception as e:
        fallback = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        print(f"  ! 取同步令牌失败（{type(e).__name__}: {e}），退回本机时钟 {fallback}。")
        print("    并发保护将依赖两台机器的时钟一致，本机时钟偏快时可能误删并发新增的文件。")
        return {"updated_before": fallback}
    if tok.get("rev") is not None:
        return {"since_rev": int(tok["rev"])}
    # 老服务端：只有时间戳
    print("  ! 服务端未提供修订号（版本较旧），回退到时间戳保护。")
    return {"updated_before": tok["token"]}


def batches(docs: list[dict], max_files: int, max_chars: int):
    """按字符预算分批，不是按文件数。

    按文件数分批会有 7 倍以上的耗时方差 —— 实测同样 20 个文件，
    有的批 160 块 30 秒，有的批 1143 块 270 秒，后者直接把客户端超时撑爆。
    单批耗时由字符总量决定，那就按字符总量来切。
    """
    cur: list[dict] = []
    size = 0
    for d in docs:
        n = len(d["text"])
        if cur and (len(cur) >= max_files or size + n > max_chars):
            yield cur
            cur, size = [], 0
        cur.append(d)
        size += n
    if cur:
        yield cur


def git_tracked(root: Path) -> set[str] | None:
    """git 仓库直接用 git ls-files —— 自动尊重 .gitignore，比手工黑名单可靠得多。"""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "--others",
             "--exclude-standard"],
            capture_output=True, text=True, timeout=60, check=True,
        )
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return None
    return {line.strip() for line in out.stdout.splitlines() if line.strip()}


# 凭据特征：命中就跳过整个文件，不进索引。
# 向量库默认监听 0.0.0.0 且没有 API key，索引 = 让局域网内任何人可检索。
# 配置文件里 `${DB_PASSWORD:字面量}` 这种
# "环境变量 + 字面量兜底"的写法会把口令原样带进来，而它看起来只是个普通配置。
# 无歧义特征：对任何文件都成立
_SECRET_ANY = [
    re.compile(r"BEGIN (RSA |EC |OPENSSH |PGP )?PRIVATE KEY"),
    re.compile(r'"type"\s*:\s*"service_account"'),
    re.compile(r'"private_key"\s*:\s*"'),
    # ${ENV:字面量} —— 字面量就是兜底口令，这个写法只出现在配置里，不会误伤代码
    re.compile(
        r"(?i)(pass(word|wd)|secret|token|api[_-]?key)\s*[:=]\s*\$\{[A-Z0-9_]+:"
        r"(?!\s*[}\"'])[^}\s]{6,}\}"
    ),
]
# `key: 字面量` 这条**只能用于配置文件**。
# 在 JS/TS 里 `password: values.password,` 只是个对象属性，
# 套上这条会把注册页、登录表单这类正常源码整个挡在索引外
# （会误伤注册页这类正常文件）。
_SECRET_CONFIG_ONLY = [
    re.compile(
        r"(?im)^\s*([\w.\-]*\.)?(pass(word|wd)|secret|private[_-]?key)\s*[:=]\s*"
        r"(?!\$\{|\s*$|['\"]{2})[^\s#]{8,}\s*$"
    ),
]
_CONFIG_EXTS = (
    ".yml", ".yaml", ".properties", ".env", ".conf", ".ini", ".cfg", ".toml"
)
# 这些明显是占位符，不算凭据，否则会把正常配置文件全拦掉
_SECRET_ALLOW = re.compile(
    r"(?i)(changeme|change[_-]?this|your[_-]?|example|placeholder|xxx+|\*{3,}|"
    r"fake|dummy|test[_-]?secret|<[^>]+>)"
)


def looks_like_secret(text: str, path: str = "") -> str | None:
    """返回命中的凭据片段，没命中返回 None。

    path 决定用哪几条规则：配置文件才套 `key: 字面量`，源码只查无歧义特征。
    不传 path 时按配置文件处理（最严），调用方应当传。
    """
    pats = list(_SECRET_ANY)
    if not path or path.lower().endswith(_CONFIG_EXTS):
        pats += _SECRET_CONFIG_ONLY
    for pat in pats:
        for m in pat.finditer(text):
            frag = m.group(0)
            if _SECRET_ALLOW.search(frag):
                continue  # 占位符，放行
            return " ".join(frag.split())[:60]
    return None


def mask_secret(fragment: str) -> str:
    """打印用：只留键名，不把凭据本身写到终端或日志里。"""
    key = re.split(r"[:=]", fragment, maxsplit=1)[0]
    return key[:40] + " …"


def detect_kind(rel_path: str, text: str) -> str:
    """判断这个文件是什么种类的代码。

    实体类短小、字段名全是领域名词，很容易在"怎么实现/怎么鉴权"这类问题上
    抢走第一位（实测 hit@1 因此掉了三题）。打上 kind 后可以按种类过滤，
    问"怎么实现"时排除 entity/dto，命中率立刻回来。
    """
    head = text[:2000]
    p = rel_path.lower()

    if "@entity" in head.lower():
        return "entity"
    if "@restcontroller" in head.lower() or "@controller" in head.lower():
        return "controller"
    if "@service" in head.lower():
        return "service"
    if "@repository" in head.lower() or "extends JpaRepository" in head:
        return "repository"
    if "@component" in head.lower() or "Filter" in rel_path:
        return "filter"
    if "@configuration" in head.lower():
        return "config"

    # 配置与 SQL：按用途分类，检索时可以只搜迁移脚本或只搜配置
    if p.endswith(".sql"):
        return "migration" if "/migration/" in p or "/db/" in p else "sql"
    if p.endswith((".yml", ".yaml", ".properties")):
        return "config"
    if p.endswith(".xml"):
        return "build" if p.endswith("pom.xml") else "xml"

    if "/dto/" in p or p.endswith(("request.java", "response.java")):
        return "dto"
    if "/model/" in p or "/entity/" in p:
        return "entity"
    if "/service/" in p:
        return "service"
    if "/repository/" in p:
        return "repository"
    if "/web/" in p or "/controller/" in p:
        return "controller"
    if "/pages/" in p or "/app/" in p:
        return "page"
    if "/components/" in p:
        return "component"
    if "/utils/" in p or "/util/" in p or "/hooks/" in p:
        return "util"
    if "/api/" in p:
        return "api"
    return "other"


def collect(root: Path, exts: list[str], max_chars: int, use_git: bool = True) -> list[dict]:
    tracked = git_tracked(root) if use_git else None
    if tracked is not None:
        print(f"（用 git ls-files 过滤，仓库内 {len(tracked)} 个文件）")

    docs = []
    skipped_secrets: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        if any(skip_dir(part) for part in path.parts):
            continue
        if tracked is not None and path.relative_to(root).as_posix() not in tracked:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if not text.strip():
            continue
        rel = path.relative_to(root).as_posix()
        hit = looks_like_secret(text, rel)
        if hit:
            skipped_secrets.append((rel, mask_secret(hit)))
            continue
        docs.append(
            {
                "doc_id": rel,
                "text": text[:max_chars],
                "metadata": {
                    "ext": path.suffix.lower(),
                    "top": rel.split("/")[0] if "/" in rel else ".",
                    "kind": detect_kind(rel, text),
                    "bytes": path.stat().st_size,
                },
            }
        )
    if skipped_secrets:
        print(f"\n⚠ 跳过 {len(skipped_secrets)} 个疑似含凭据的文件（不进索引）：")
        for rel, hit in skipped_secrets[:10]:
            print(f"    {rel}")
            print(f"        命中: {hit}")
        print("  向量库监听局域网且默认无鉴权，索引这些文件等于把口令公开。")
        print("  确属误报请把字面量改成占位符（changeme / <your-password>）再同步。\n")
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="BGE 服务地址，如 http://127.0.0.1:11555")
    ap.add_argument("--collection", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--ext", nargs="+", default=[".md"])
    ap.add_argument("--batch", type=int, default=20, help="每次 POST 最多几个文件")
    ap.add_argument(
        "--batch-chars",
        type=int,
        default=200_000,
        help="每次 POST 最多多少字符（真正决定单次耗时的是它，不是文件数）",
    )
    ap.add_argument("--max-chars", type=int, default=100000)
    ap.add_argument("--api-key", default=os.getenv("BGE_API_KEY", ""))
    ap.add_argument(
        "--no-prune",
        action="store_true",
        help="不删除索引里已不存在的文件（默认会删，保证索引与仓库一致）",
    )
    args = ap.parse_args()

    root = Path(os.path.expanduser(args.root)).resolve()
    exts = [e if e.startswith(".") else "." + e for e in args.ext]
    # 必须在扫描**之前**取：收尾 prune 时用它保护"扫描开始后别的会话新索引的文件"，
    # 否则同一个项目开多个会话时，我会把别人刚建的文件当过期文件删掉。
    # 令牌由服务端签发 —— 用本机时钟的话，这个保护就跨了两台机器的时钟（见 sync_token）。
    sync_guard = sync_token(args.url, args.api_key)
    docs = collect(root, exts, args.max_chars)
    if not docs:
        sys.exit(f"{root} 下没有匹配 {exts} 的文件")

    total_bytes = sum(d["metadata"]["bytes"] for d in docs)
    print(f"root       : {root}")
    print(f"collection : {args.collection}")
    print(f"文件       : {len(docs)} 个 / {total_bytes/1024:.0f} KB\n")

    t0 = time.perf_counter()
    agg = {"chunks": 0, "upserted": 0, "skipped": 0}
    done = 0
    for batch in batches(docs, args.batch, args.batch_chars):
        done += len(batch)
        try:
            r = post_with_retry(
                f"{args.url}/index",
                {"collection": args.collection, "documents": batch},
                args.api_key,
            )
        except urllib.error.HTTPError as e:
            sys.exit(f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}")
        for k in agg:
            agg[k] += r.get(k, 0)
        print(
            f"  [{done:>4}/{len(docs)}] "
            f"chunks={r['chunks']:<4} upserted={r['upserted']:<4} "
            f"skipped={r['skipped']:<4} {r['elapsed_ms']:.0f}ms"
        )

    # 删除：索引里有、仓库里已经没有的文件。限定在本次扫描的扩展名范围内，
    # 免得把同一个 collection 里其他类型的文档误删。
    pruned = {}
    if not args.no_prune:
        pruned = post(
            f"{args.url}/prune",
            {
                "collection": args.collection,
                "doc_ids": [d["doc_id"] for d in docs],
                "suffixes": exts,
                **sync_guard,
            },
            args.api_key,
        )
        if pruned.get("pruned_docs"):
            print(f"\n已删除 {pruned['pruned_docs']} 个仓库中不存在的文件：")
            for s in pruned.get("stale", [])[:10]:
                print(f"    - {s}")

    dt = time.perf_counter() - t0
    print(
        f"\n完成: {agg['chunks']} 块，新编码 {agg['upserted']}，跳过 {agg['skipped']}，"
        f"删除 {pruned.get('pruned_chunks', 0)}，耗时 {dt:.1f}s"
    )


if __name__ == "__main__":
    main()
