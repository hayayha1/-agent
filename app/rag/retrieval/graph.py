"""图谱检索路（第三路召回）。

从 Query 中识别核心实体 → 在 graph_store 取 1~hop 子图 → 文本化为 Context 块召回。
图谱不可用时 try/except 自动降级为空，主链路退化为向量+BM25 双路。
"""
from __future__ import annotations

from app.rag.config import RagSettings
from app.rag.knowledge_graph.graph_store import BaseGraphStore
from app.rag.retrieval.types import Candidate
from app.utils.logging import get_logger

logger = get_logger(__name__)


class GraphRetriever:
    def __init__(self, graph_store: BaseGraphStore, rag_settings: RagSettings):
        self.graph_store = graph_store
        self.rs = rag_settings

    def search(
        self, query: str, top_k: int, tenant_id: str | None = None, filters: dict | None = None
    ) -> list[Candidate]:
        tid = tenant_id or "default"
        try:
            seeds = self._seed_entities(query, tid)
            if not seeds:
                return []
            blocks = self.graph_store.subgraph_text(tid, seeds, hops=self.rs.graph_hops, limit=top_k)
            candidates: list[Candidate] = []
            for i, text in enumerate(blocks[:top_k]):
                candidates.append(
                    Candidate(
                        chunk_id=f"graph::{tid}::{i}",
                        text=text,
                        metadata={"tenant_id": tid, "source": "graph", "seeds": seeds},
                        source="graph",
                        score=max(0.0, 1.0 - i * 0.05),  # 按子图顺序赋递减分（仅用于排序）
                    )
                )
            return candidates
        except Exception as exc:  # noqa: BLE001 - 图谱挂了也不能拖垮主链路
            logger.warning("图谱检索失败，自动降级（跳过图谱路）：%s", exc)
            return []

    def _seed_entities(self, query: str, tenant_id: str) -> list[str]:
        """轻量种子实体识别：图中已有实体名直接子串命中（无需 LLM，降级友好）。"""
        try:
            entities = self.graph_store.entities(tenant_id)
        except Exception:  # noqa: BLE001
            return []
        # 长实体优先，避免短词误命中；最多取 5 个种子
        hits = sorted((e for e in entities if e and e in query), key=len, reverse=True)
        return hits[:5]
