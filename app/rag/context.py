"""RagContext：把数据库、配置、向量库、Embedding、LLM、缓存与租户身份
统一注入到各 Service / Pipeline，避免层层透传一堆参数（依赖注入思想）。

与 agent/tools/base.py 的 ToolContext 同理，是 RAG 子系统的资源上下文。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from sqlalchemy.orm import Session

from app.config import Settings
from app.rag.config import RagSettings
from app.rag.embeddings import Embeddings
from app.rag.vector_store import VectorStore


@dataclass
class RagContext:
    db: Session
    settings: Settings
    rag_settings: RagSettings
    embeddings: Embeddings
    vector_store: VectorStore
    llm: Any | None = None          # LLMClient，用于 Query 改写 / 生成
    cache: Any | None = None        # 双级缓存（Redis 或内存降级）
    reranker: Any | None = None     # Cross-Encoder 重排器
    graph_store: Any | None = None  # BaseGraphStore，Graph RAG 第三路召回
    sparse_encoder: Any | None = None  # SparseEncoder（SPLADE / BGE-M3），稀疏路编码（None 则回退 BM25）
    retriever: Any | None = None    # 兼容旧 Retriever（可选复用）
    tenant_id: Optional[str] = None
    user_id: Optional[str] = None
