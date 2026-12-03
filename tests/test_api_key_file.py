"""API_KEY 的来路：环境变量优先，没设读私有文件，文件不在为空。"""
import importlib

import src.config as config


def _reload(monkeypatch, tmp_path, env=None, file_text=None):
    key_file = tmp_path / "api-key"
    if file_text is not None:
        key_file.write_text(file_text, encoding="utf-8")
    monkeypatch.setenv("BGE_API_KEY_FILE", str(key_file))
    if env is None:
        monkeypatch.delenv("BGE_API_KEY", raising=False)
    else:
        monkeypatch.setenv("BGE_API_KEY", env)
    return importlib.reload(config)


def test_env_wins_over_file(monkeypatch, tmp_path):
    assert _reload(monkeypatch, tmp_path, env="from-env", file_text="from-file\n").API_KEY == "from-env"


def test_file_used_when_env_missing_and_stripped(monkeypatch, tmp_path):
    assert _reload(monkeypatch, tmp_path, file_text="  from-file\r\n").API_KEY == "from-file"


def test_missing_file_means_no_key(monkeypatch, tmp_path):
    assert _reload(monkeypatch, tmp_path).API_KEY == ""


def teardown_module(_):
    importlib.reload(config)
