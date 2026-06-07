"""演示：同一份文档内容入库两次，观察去重逻辑的效果。

第一次：真正解析/分块/向量化入库，deduplicated=False
第二次：MD5 命中已存在的 active 记录，直接返回，deduplicated=True
"""
from __future__ import annotations

import os
import pathlib

_TEST_DB = pathlib.Path(__file__).parent / "demo_dedup.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB.as_posix()}"
os.environ["OPENAI_API_KEY"] = ""
os.environ["LLM_PROVIDER"] = "mock"
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["ASR_PROVIDER"] = "mock"
os.environ["TTS_PROVIDER"] = "mock"
os.environ["OCR_PROVIDER"] = "mock"
os.environ["REQUIRE_AUTH"] = "true"
os.environ["DEMO_TOKEN"] = "demo-user-token"

if _TEST_DB.exists():
    _TEST_DB.unlink()

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

HEADERS = {"Authorization": "Bearer demo-user-token"}
CONTENT = "这是一份用于演示去重效果的示例文档。\n它的内容在两次上传中完全相同。\n".encode("utf-8")

with TestClient(app) as client:
    for i in (1, 2):
        files = {"file": (f"dedup_demo.txt", CONTENT, "text/plain")}
        resp = client.post("/rag/ingest", headers=HEADERS, files=files)
        body = resp.json()
        print(f"第 {i} 次入库 -> doc_id={body['doc_id']}  version={body['version']}  "
              f"chunks={body['chunks']}  deduplicated={body['deduplicated']}")

if _TEST_DB.exists():
    _TEST_DB.unlink()
