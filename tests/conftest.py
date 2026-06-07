"""pytest 公共夹具。

关键：必须在导入任何 app 模块之前设置环境变量，
使引擎指向独立测试数据库，并强制使用离线 Mock（无需任何 API Key）。
"""
from __future__ import annotations

import os
import pathlib

# ---- 在导入 app 之前配置环境 ----
_TEST_DB = pathlib.Path(__file__).parent / "test_rag_app.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB.as_posix()}"
os.environ["OPENAI_API_KEY"] = ""
os.environ["LLM_PROVIDER"] = "mock"
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["ASR_PROVIDER"] = "mock"
os.environ["TTS_PROVIDER"] = "mock"
os.environ["OCR_PROVIDER"] = "mock"
os.environ["REQUIRE_AUTH"] = "true"
os.environ["DEMO_TOKEN"] = "demo-user-token"

def _safe_unlink() -> None:
    """删除测试库；Windows 下连接池可能短暂占用文件，忽略此类错误。"""
    try:
        if _TEST_DB.exists():
            _TEST_DB.unlink()
    except PermissionError:
        pass


# 每次测试会话开始前清理旧库，保证干净状态
_safe_unlink()

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db.base import engine  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    # with 语句触发 lifespan：建表、写种子、装配运行时
    with TestClient(app) as c:
        yield c
    # 释放连接池，避免 Windows 文件占用导致无法删除
    engine.dispose()
    _safe_unlink()


@pytest.fixture()
def auth_headers():
    return {"Authorization": "Bearer demo-user-token"}
