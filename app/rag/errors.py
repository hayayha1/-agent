"""RAG 子系统标准错误码。

继承项目统一异常 AppError，由 main.py 全局处理器转为标准 JSON。
错误码遵循规格：RAG_xxx / VDB_ERR / LLM_TIMEOUT 等，便于前端与运维定位。
"""
from __future__ import annotations

from app.utils.errors import AppError


class RagError(AppError):
    """RAG 通用错误。"""

    code = "RAG_001"
    status_code = 500


class VectorDBError(RagError):
    """向量库连接/查询异常。"""

    code = "VDB_ERR"
    status_code = 502


class EmbeddingError(RagError):
    """向量化失败。"""

    code = "RAG_EMBED_ERR"
    status_code = 502


class RerankError(RagError):
    """重排模型异常。"""

    code = "RAG_RERANK_ERR"
    status_code = 502


class LLMTimeoutError(RagError):
    """LLM 调用超时。"""

    code = "LLM_TIMEOUT"
    status_code = 504


class IngestionError(RagError):
    """文档入库/解析失败。"""

    code = "RAG_INGEST_ERR"
    status_code = 400


class RateLimitError(RagError):
    """租户级限流触发。"""

    code = "RAG_RATE_LIMIT"
    status_code = 429


# 拒答不是异常，而是正常业务结果（RagAnswer.refused=True）。此常量供 trace/日志标注。
REFUSED_CODE = "RAG_REFUSED"
