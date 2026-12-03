"""SQL / YAML / properties 切块测试。

这三类没有 AST，但都有明确的结构边界。按字符盲切会把一条语句、一个配置段
拦腰截断，命中的块看不出自己属于哪条语句、哪个配置项 —— 坐标还在，
但人和 agent 都判断不了"是不是这个"。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.chunking import chunk_file  # noqa: E402

PASS = FAIL = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok    {msg}")
    else:
        FAIL += 1
        print(f"  FAIL  {msg}")


SQL = """\
-- V2: books 增加 status 列。
-- 幂等性：ADD COLUMN 用 IF NOT EXISTS，重跑不会报错。
ALTER TABLE books
    ADD COLUMN IF NOT EXISTS status INTEGER;

-- 回填：已有借阅记录的书记为 1
UPDATE books b
SET status = 1
WHERE b.status IS NULL;

-- 递归补齐分类树
WITH RECURSIVE tree AS (
    SELECT code, parent_code FROM categories WHERE code IS NOT NULL
)
UPDATE books b
SET category = t.code
FROM tree t
WHERE b.category IS NULL;

CREATE INDEX IF NOT EXISTS idx_books_status
    ON books (status);
"""


def test_sql() -> None:
    print("\n[SQL]")
    cs = chunk_file(SQL, "db/migration/V2__books.sql")
    heads = [c.heading for c in cs]
    joined = "\n".join(c.text for c in cs)

    # 小文件被 _pack_to_target 合并成一块是**正确**行为：
    # 每条语句单独成块会让碎片互相排挤（会明显拉低命中率）。
    # 所以这里断言"标题不丢"，而不是"块数"。
    check(
        any("ALTER TABLE books" in h for h in heads),
        f"ALTER 语句的标题带上了表名：{heads}",
    )
    check(
        any("CREATE INDEX" in h for h in heads),
        f"CREATE INDEX 被识别为语句并进了标题：{heads}",
    )
    # CTE 在迁移脚本里很常见，标成 WITH RECURSIVE 等于没标
    check(
        not any(h == "WITH RECURSIVE" for h in heads),
        f"CTE 块的标题落到了真正的 DML 上而不是 WITH：{heads}",
    )
    # 注释必须跟着它下面那条语句走，否则读到的说明是上一条的
    for c in cs:
        if "ADD COLUMN IF NOT EXISTS" in c.text:
            check("幂等性" in c.text, "ALTER 的前导注释跟随了它自己，没被划给上一条")
    check(SQL.count("ALTER TABLE") == joined.count("ALTER TABLE"), "没有语句在切分中丢失")

    # 行号必须落在真实位置
    lines = SQL.splitlines()
    ok = all(
        c.text.splitlines()[0].strip() == lines[c.line_start - 1].strip()
        for c in cs
        if c.text.strip()
    )
    check(ok, "每块的起始行号与原文对得上")


YAML = """\
# 示例服务配置
spring:
  application:
    name: demo
  jpa:
    hibernate:
      ddl-auto: validate
server:
  port: 8080
  compression:
    enabled: true
library:
  cache:
    ttl-seconds: 60
"""


def test_sql_large_file_actually_splits() -> None:
    """大文件必须真的切开 —— 合并只该发生在小碎片上。"""
    print("\n[SQL 大文件]")
    stmts = []
    for i in range(12):
        stmts.append(
            f"-- 第 {i} 步：给 table_{i} 加列并回填，说明写长一些以便超过合并阈值。\n"
            f"ALTER TABLE table_{i}\n"
            f"    ADD COLUMN IF NOT EXISTS col_{i} TEXT;\n"
            f"UPDATE table_{i} SET col_{i} = 'x' WHERE col_{i} IS NULL "
            f"AND id IN (SELECT id FROM other_{i} WHERE flag = true);\n"
        )
    big = "\n".join(stmts)
    cs = chunk_file(big, "db/migration/V99__big.sql")
    check(len(cs) >= 4, f"大文件切成了 {len(cs)} 块")
    check(
        all(len(c.text) <= 2200 for c in cs),
        f"没有超大块（最大 {max(len(c.text) for c in cs)} 字符）",
    )
    check(
        sum(c.text.count("ALTER TABLE") for c in cs) == 12,
        "12 条 ALTER 全部保留，没有在切分中丢失",
    )
    starts = [c.line_start for c in cs]
    check(starts == sorted(starts), "块按行号递增，没有乱序")
    lines = big.splitlines()
    ok = all(
        c.text.splitlines()[0].strip() == lines[c.line_start - 1].strip() for c in cs
    )
    check(ok, "大文件切分后行号仍然精确")


def test_yaml() -> None:
    print("\n[YAML]")
    cs = chunk_file(YAML, "src/main/resources/application.yml")
    heads = " ".join(c.heading for c in cs)
    joined = "\n".join(c.text for c in cs)

    check(len(cs) >= 1, f"产出了块（{len(cs)}）")
    check("spring" in heads, f"顶层键进了标题：{[c.heading for c in cs]}")
    check("ddl-auto: validate" in joined, "关键配置项没有在切分中丢失")
    check("compression:" in joined, "server 段的配置完整保留")
    lines = YAML.splitlines()
    ok = all(
        c.text.splitlines()[0].strip() == lines[c.line_start - 1].strip()
        for c in cs
        if c.text.strip()
    )
    check(ok, "每块的起始行号与原文对得上")


PROPS = """\
# 数据源
spring.datasource.url=jdbc:postgresql://localhost/db
spring.datasource.username=app
spring.jpa.hibernate.ddl-auto=validate
logging.level.root=INFO
logging.level.com.example=DEBUG
"""


def test_properties() -> None:
    print("\n[properties]")
    cs = chunk_file(PROPS, "src/main/resources/application.properties")
    joined = "\n".join(c.text for c in cs)
    check(len(cs) >= 1, f"产出了块（{len(cs)}）")
    check("ddl-auto=validate" in joined, "配置项没有丢失")
    check(
        any("spring" in c.heading or "logging" in c.heading for c in cs),
        f"标题取到了键前缀：{[c.heading for c in cs]}",
    )


def test_no_crash_on_edge_cases() -> None:
    print("\n[边界]")
    for name, text, path in (
        ("空 SQL", "", "a.sql"),
        ("只有注释的 SQL", "-- nothing here\n", "a.sql"),
        ("没有分号的 SQL", "SELECT 1", "a.sql"),
        ("空 YAML", "", "a.yml"),
        ("只有注释的 YAML", "# just a comment\n", "a.yml"),
        ("列表开头的 YAML", "- a\n- b\n", "a.yml"),
        ("空 properties", "", "a.properties"),
        ("XML 走通用路径", "<a><b>1</b></a>", "pom.xml"),
    ):
        try:
            cs = chunk_file(text, path)
            check(isinstance(cs, list), f"{name}：没有崩，产出 {len(cs)} 块")
        except Exception as e:  # noqa: BLE001
            check(False, f"{name}：崩了 {type(e).__name__}: {e}")


def main() -> int:
    test_sql()
    test_sql_large_file_actually_splits()
    test_yaml()
    test_properties()
    test_no_crash_on_edge_cases()
    print(f"\n{PASS}/{PASS + FAIL} 通过")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
