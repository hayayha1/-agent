"""RAG 子系统配置（与主 Settings 解耦，使用 RAG_ 前缀环境变量）。

全部带默认值，保证未配置时走离线降级路径（vector_backend=inmemory、无 Redis 等）。
docker-compose 中通过 RAG_VECTOR_BACKEND=qdrant、RAG_REDIS_URL、RAG_QDRANT_URL 切换到工业链路。
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_prefix="RAG_",
        case_sensitive=False,
    )

    # ---------- 向量库（可插拔） ----------
    vector_backend: str = "inmemory"  # inmemory / qdrant / pgvector / milvus
    qdrant_url: Optional[str] = None  # 如 http://localhost:6333
    milvus_uri: Optional[str] = None  # 如 http://localhost:19530
    pgvector_dsn: Optional[str] = None  # 如 postgresql://...
    collection: str = "knowledge"

    # ---------- 稀疏向量（学习型稀疏，Qdrant 原生混合检索） ----------
    # 开启后 Qdrant 集合同时存稠密 + 稀疏命名向量，稀疏路在服务端检索；
    # 依赖缺失 / 关闭时，稀疏路自动回退本地 BM25（vector_store=inmemory 同样回退）。
    sparse_enabled: bool = False
    # 稀疏后端：fastembed(SPLADE，默认英文模型) / bgem3(BGE-M3，多语言/中文友好)
    sparse_provider: str = "fastembed"
    # 稀疏模型：fastembed 用 prithivida/Splade_PP_en_v1 等；bgem3 用 BAAI/bge-m3
    # （provider=bgem3 时若此处仍为英文 SPLADE 默认名，会自动切换为 BAAI/bge-m3）
    sparse_model: str = "prithivida/Splade_PP_en_v1"
    sparse_vector_name: str = "splade"  # Qdrant 命名稀疏向量字段名
    dense_vector_name: str = "dense"    # 混合模式下 Qdrant 命名稠密向量字段名

    # ---------- 知识图谱 (Graph RAG，可插拔) ----------
    graph_enabled: bool = True
    graph_backend: str = "networkx"  # networkx / neo4j
    graph_hops: int = 2              # 子图扩展跳数（1-hop / 2-hop）
    graph_topk: int = 6              # 图谱召回上限
    graph_persist_path: Optional[str] = None  # NetworkX 本地持久化(JSON/GraphML)路径
    neo4j_uri: Optional[str] = None  # 如 bolt://localhost:7687
    neo4j_user: str = "neo4j"
    neo4j_password: Optional[str] = None

    # ---------- 混合检索 ----------
    dense_topk: int = 8  # 稠密召回数
    sparse_topk: int = 8  # 稀疏(BM25)召回数
    rerank_topn: int = 4  # 精排后保留数
    rrf_k: int = 60  # RRF 常数

    # ---------- 自适应调优 ----------
    adaptive_enabled: bool = True
    topk_min: int = 4
    topk_max: int = 16

    # ---------- 重排 ----------
    rerank_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"

    # ---------- 阈值 / 防幻觉 ----------
    refuse_threshold: float = 0.10  # 精排归一化分低于此值触发拒答
    faithfulness_check: bool = True

    # ---------- 缓存 ----------
    redis_url: Optional[str] = None  # 为空则用本地内存缓存降级
    query_cache_ttl: int = 600  # Query 缓存秒数
    chunk_cache_size: int = 1024  # 热门 chunk 本地 LRU 容量

    # ---------- 限流 ----------
    rate_limit_enabled: bool = True
    qps_limit: int = 20  # 每租户每秒请求数上限

    # ---------- 多轮改写 ----------
    query_rewrite_enabled: bool = True

    # ---------- 可观测 ----------
    metrics_enabled: bool = True
    trace_to_db: bool = True


@lru_cache
def get_rag_settings() -> RagSettings:
    return RagSettings()
