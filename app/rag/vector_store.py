"""向量存储抽象与实现。

- InMemoryVectorStore：基于 numpy 的内存向量库，余弦相似度检索，零依赖、默认实现。
- PgVectorStore：基于 PostgreSQL + pgvector 的生产级实现（可选，懒加载）。

生产环境亦可替换为 Milvus；只需实现相同接口即可对 Retriever 透明。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.utils.logging import get_logger

logger = get_logger(__name__)


def match_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """通用 metadata 过滤（多租户 + 细粒度权限统一走这里）。

    规则（对每个 key/value）：
      - doc 字段是列表（如 allowed_users）：要求 value ∈ 列表（成员匹配 → 权限）
      - filter 值是列表：要求 doc 字段 ∈ 该列表（多选）
      - 否则：相等匹配（如 tenant_id）
    任一不满足即过滤掉。
    """
    if not filters:
        return True
    for key, value in filters.items():
        actual = metadata.get(key)
        if actual is None:
            return False
        if isinstance(actual, (list, tuple, set)):
            if value not in actual:
                return False
        elif isinstance(value, (list, tuple, set)):
            if actual not in value:
                return False
        elif actual != value:
            return False
    return True


@dataclass
class Document:
    """知识库文档块。"""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredDocument:
    document: Document
    score: float


class VectorStore(ABC):
    @abstractmethod
    def add(self, documents: list[Document], vectors: list[np.ndarray]) -> None:
        ...

    @abstractmethod
    def search(
        self, query_vector: np.ndarray, top_k: int = 4, filters: dict[str, Any] | None = None
    ) -> list[ScoredDocument]:
        ...

    @abstractmethod
    def count(self) -> int:
        ...

    def supports_sparse(self) -> bool:
        """是否支持服务端稀疏（SPLADE）检索。默认否，子类（Qdrant 混合）覆盖。"""
        return False

    def sparse_search(
        self,
        indices: list[int],
        values: list[float],
        top_k: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> list["ScoredDocument"]:
        """SPLADE 稀疏向量检索。默认返回空（不支持时由稀疏路回退 BM25）。"""
        return []

    def all_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """返回全部文档（供 BM25 构建语料）。默认返回空，子类按需覆盖。

        生产环境的远端向量库（Qdrant/Milvus）不建议全量拉取，应接独立的
        BM25/Elasticsearch 倒排索引；此处默认空即“BM25 路自动降级为不可用”。
        """
        return []


class InMemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._docs: list[Document] = []
        self._matrix: np.ndarray | None = None  # 形状 (N, dim)，已 L2 归一化

    def add(self, documents: list[Document], vectors: list[np.ndarray]) -> None:
        if not documents:
            return
        normalized = [self._normalize(v) for v in vectors]
        block = np.vstack(normalized)
        self._matrix = block if self._matrix is None else np.vstack([self._matrix, block])
        self._docs.extend(documents)

    def search(
        self, query_vector: np.ndarray, top_k: int = 4, filters: dict[str, Any] | None = None
    ) -> list[ScoredDocument]:
        if self._matrix is None or not self._docs:
            return []
        q = self._normalize(query_vector)
        scores = self._matrix @ q  # 余弦相似度（均已归一化）
        order = np.argsort(-scores)  # 按分数降序的全部下标
        results: list[ScoredDocument] = []
        for i in order:
            doc = self._docs[i]
            if not match_filters(doc.metadata, filters):  # 多租户 / 权限过滤
                continue
            results.append(ScoredDocument(document=doc, score=float(scores[i])))
            if len(results) >= top_k:
                break
        return results

    def count(self) -> int:
        return len(self._docs)

    def all_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        if filters is None:
            return list(self._docs)
        return [d for d in self._docs if match_filters(d.metadata, filters)]

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        v = v.astype(np.float32)
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v


class PgVectorStore(VectorStore):  # pragma: no cover - 需要 PostgreSQL 环境
    """基于 pgvector 的向量库（可选）。需安装 pgvector 扩展与 python 包。"""

    def __init__(self, dsn: str, dim: int, table: str = "kb_vectors"):
        import psycopg2  # 懒加载

        self.dim = dim
        self.table = table
        self.conn = psycopg2.connect(dsn)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    id TEXT PRIMARY KEY,
                    text TEXT,
                    metadata JSONB,
                    embedding vector({self.dim})
                )
                """
            )
            self.conn.commit()

    def add(self, documents: list[Document], vectors: list[np.ndarray]) -> None:
        import json

        with self.conn.cursor() as cur:
            for doc, vec in zip(documents, vectors):
                cur.execute(
                    f"INSERT INTO {self.table} (id, text, metadata, embedding) VALUES (%s,%s,%s,%s) "
                    f"ON CONFLICT (id) DO UPDATE SET text=EXCLUDED.text, embedding=EXCLUDED.embedding",
                    (doc.id, doc.text, json.dumps(doc.metadata), list(map(float, vec))),
                )
            self.conn.commit()

    def search(
        self, query_vector: np.ndarray, top_k: int = 4, filters: dict[str, Any] | None = None
    ) -> list[ScoredDocument]:
        # 用 JSONB @> 做等值类 metadata 过滤（多租户）；列表成员类过滤在应用层兜底。
        where = ""
        params: list[Any] = [list(map(float, query_vector))]
        scalar_filters = {k: v for k, v in (filters or {}).items() if not isinstance(v, (list, tuple, set))}
        if scalar_filters:
            import json

            where = "WHERE metadata @> %s::jsonb "
            params.append(json.dumps(scalar_filters))
        params.extend([list(map(float, query_vector)), top_k])
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT id, text, metadata, 1 - (embedding <=> %s::vector) AS score "
                f"FROM {self.table} {where}ORDER BY embedding <=> %s::vector LIMIT %s",
                tuple(params),
            )
            rows = cur.fetchall()
        out = [
            ScoredDocument(Document(id=r[0], text=r[1], metadata=r[2] or {}), score=float(r[3]))
            for r in rows
        ]
        # 列表成员类过滤（如 allowed_users）在应用层兜底
        return [s for s in out if match_filters(s.document.metadata, filters)]

    def count(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self.table}")
            return int(cur.fetchone()[0])


def build_vector_store(rag_settings: Any, dim: int, sparse_encoder: Any | None = None) -> VectorStore:
    """向量库工厂：按 RagSettings.vector_backend 选择后端，失败优雅降级 InMemory。

    sparse_encoder 非空且后端为 Qdrant 时，启用 dense + SPLADE 稀疏的原生混合检索。
    """
    backend = (getattr(rag_settings, "vector_backend", "inmemory") or "inmemory").lower()
    try:
        if backend == "qdrant":
            from app.rag.qdrant_store import QdrantVectorStore

            return QdrantVectorStore(
                rag_settings.qdrant_url,
                rag_settings.collection,
                dim,
                sparse_encoder=sparse_encoder,
                dense_name=getattr(rag_settings, "dense_vector_name", "dense"),
                sparse_name=getattr(rag_settings, "sparse_vector_name", "splade"),
            )
        if backend == "milvus":
            from app.rag.milvus_store import MilvusVectorStore

            return MilvusVectorStore(rag_settings.milvus_uri, rag_settings.collection, dim)
        if backend == "pgvector":
            return PgVectorStore(rag_settings.pgvector_dsn, dim, table=rag_settings.collection)
        if backend != "inmemory":
            logger.warning("未知向量库后端 %s，降级 InMemory", backend)
    except Exception as exc:  # noqa: BLE001 - 后端不可用时降级，保证可运行
        logger.warning("向量库后端 %s 初始化失败，降级 InMemory：%s", backend, exc)
    return InMemoryVectorStore()
