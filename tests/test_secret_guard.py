"""凭据拦截测试。

`${DB_PASSWORD:字面量}` 这种"环境变量 + 字面量兜底"的写法看起来只是普通配置，
索引进向量库后，任何能访问服务的人一个 /search 就能搜出口令。

两个方向都要测：
  漏放（真凭据没拦住）= 泄密
  误拦（占位符被当成凭据）= 正常配置文件搜不到，而且没人会怀疑是被拦了

本文件里的所有"口令"都是为测试编造的。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from index_project import looks_like_secret  # noqa: E402

# —— 必须拦住的 ——
MUST_BLOCK = [
    ("Spring 环境变量兜底口令",
     "spring:\n  datasource:\n    password: ${SPRING_DATASOURCE_PASSWORD:Zq9vTr4mKp2xLw7n}\n"),
    ("Redis 兜底口令",
     "  redis:\n    password: ${SPRING_DATA_REDIS_PASSWORD:Zq9vTr4mKp2xLw7n}\n"),
    ("裸写的口令",
     "spring:\n  datasource:\n    password: Zq9vTr4mKp2xLw7n\n"),
    ("properties 裸口令",
     "spring.datasource.password=Zq9vTr4mKp2xLw7n\n"),
    ("GCS 服务账号",
     '{\n  "type": "service_account",\n  "project_id": "my-project"\n}\n'),
    ("PEM 私钥",
     "-----BEGIN RSA PRIVATE KEY-----\nMIIEow...\n-----END RSA PRIVATE KEY-----\n"),
    ("json private_key 字段",
     '{"private_key": "-----BEGIN PRIVATE KEY-----\\nMIIE..."}\n'),
]

# —— 必须放行的（否则正常配置文件会被静默排除在索引外）——
MUST_PASS = [
    ("纯环境变量引用",
     "spring:\n  datasource:\n    password: ${SPRING_DATASOURCE_PASSWORD}\n"),
    ("占位符 changeThis",
     "jwt:\n  secret: ${JWT_SECRET:changeThisBeforeDeploying}\n"),
    ("明显的假值",
     "jwt:\n  secret: ZmFrZV9mYWtlX2Zha2VfZmFrZQ==  # fake\n"),
    ("尖括号占位",
     "password: <your-password-here>\n"),
    ("空值",
     "password:\n"),
    ("普通业务代码里提到 password 变量",
     "const onSubmit = (values) => login(values.username, values.password);\n"),
    ("普通 SQL 迁移",
     "ALTER TABLE users ADD COLUMN password_hash TEXT;\n"),
    ("讲密码策略的文档",
     "# 密码规则\n\n用户口令必须至少 8 位，存储时用 bcrypt。\n"),
]


@pytest.mark.parametrize("name,text", MUST_BLOCK, ids=[n for n, _ in MUST_BLOCK])
def test_blocks_real_credentials(name: str, text: str) -> None:
    hit = looks_like_secret(text)
    assert hit, f"{name}：真凭据没被拦住，会被灌进可检索的向量库"


@pytest.mark.parametrize("name,text", MUST_PASS, ids=[n for n, _ in MUST_PASS])
def test_does_not_block_placeholders(name: str, text: str) -> None:
    hit = looks_like_secret(text)
    assert not hit, (
        f"{name}：正常内容被误判成凭据（命中 {hit!r}），"
        f"该文件会被静默排除在索引外，而且没人会想到是被拦了"
    )


# —— 源码里的 `password:` 是对象属性，不是凭据 ——
# 否则正常的注册页会被整个挡在索引外，而且只有翻同步日志才看得到。
SOURCE_FALSE_POSITIVES = [
    ("React 表单字段", "register/page.tsx",
     "const payload = {\n  username: values.username,\n  password: values.password,\n};\n"),
    ("TS 接口定义", "types/auth.ts",
     "export interface LoginRequest {\n  username: string;\n  password: string;\n}\n"),
    ("Java DTO 字段", "web/dto/LoginRequest.java",
     "public class LoginRequest {\n    private String password;\n}\n"),
    ("Python 关键字参数", "client/auth.py",
     "resp = session.post(url, data={\n    'password': credentials.password,\n})\n"),
]


@pytest.mark.parametrize(
    "name,path,text", SOURCE_FALSE_POSITIVES, ids=[n for n, _, _ in SOURCE_FALSE_POSITIVES]
)
def test_source_code_password_fields_are_not_blocked(name: str, path: str, text: str) -> None:
    """`key: 字面量` 这条规则只能用于配置文件。

    在 JS/TS/Java/Python 里 `password: xxx` 是对象属性或字段声明，
    套上配置文件的规则会把登录/注册这类正常源码整个排除在索引外。
    """
    hit = looks_like_secret(text, path)
    assert not hit, f"{name}（{path}）被误判成凭据：命中 {hit!r}"


def test_config_rule_still_applies_to_config_files() -> None:
    """收窄规则不能把配置文件的防护也一起收掉。"""
    assert looks_like_secret(
        "spring:\n  datasource:\n    password: Zq9vTr4mKp2xLw7n\n",
        "application.yml",
    ), "配置文件里的裸口令没拦住"
    assert looks_like_secret(
        "spring.datasource.password=Zq9vTr4mKp2xLw7n\n",
        "application.properties",
    ), "properties 里的裸口令没拦住"


def test_unambiguous_secrets_are_blocked_in_any_file_type() -> None:
    """私钥/服务账号这类无歧义特征，出现在任何文件里都要拦。"""
    for path in ("gcs-key.json", "src/main/java/Foo.java", "scripts/deploy.sh", "a.ts"):
        assert looks_like_secret(
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEow...\n", path
        ), f"{path} 里的 PEM 私钥没拦住"
        assert looks_like_secret(
            '{"type": "service_account", "project_id": "x"}', path
        ), f"{path} 里的服务账号凭据没拦住"


def test_ambiguous_values_are_blocked_not_passed() -> None:
    """拿不准的值一律拦住 —— 代价是不对称的。

    误拦：一个配置文件没进索引，而且客户端会**明确打印**跳过了哪些文件，看得见、可纠正。
    漏放：口令进了一个局域网可检索的库，没人会发现。
    所以像 `blue-harbor-42` 这种"看着像占位符但也可能是真值"的，按凭据处理。
    """
    assert looks_like_secret("password: ${DB_PASS:blue-harbor-42}\n"), (
        "拿不准的值被放行了；这类判断应当偏向拦截"
    )


def test_mixed_real_and_placeholder_values() -> None:
    """同一份配置里既有真口令也有占位符，必须拦。"""
    sample = """\
database:
  url: ${DB_URL:jdbc:postgresql://localhost:5432/appdb}
  password: ${DB_PASSWORD:Zq9vTr4mKp2xLw7n}
auth:
  secret: ${AUTH_SECRET:changeThisBeforeDeploying}
"""
    hit = looks_like_secret(sample)
    assert hit and "Zq9v" in hit, f"没拦住事故现场那份配置，命中的是 {hit!r}"
