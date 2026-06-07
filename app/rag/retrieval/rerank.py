"""Cross-Encoder 精排。

优先用 BGE Cross-Encoder（sentence-transformers）；模型/依赖缺失时优雅降级为
Embedding 余弦相似度伪重排。两种方式输出都归一化到 [0,1]，保证阈值判定一致。
"""
from __future__ import annotations

import math

from app.rag.config import RagSettings
from app.rag.embeddings import Embeddings
from app.rag.retrieval.types import FusedDoc
from app.utils.logging import get_logger

logger = get_logger(__name__)

# 进程级模型缓存，避免重复加载数百 MB 模型
_MODEL_CACHE: dict[str, object] = {}


class Reranker:
    def __init__(self, rag_settings: RagSettings, embeddings: Embeddings):
        self.rs = rag_settings
        self.embeddings = embeddings

    def rerank(self, query: str, docs: list[FusedDoc], top_n: int) -> list[FusedDoc]:
        if not docs:
            return []
        scores = None
        if self.rs.rerank_enabled:
            scores = self._cross_encoder(query, docs)
        if scores is None:
            scores = self._embedding_cosine(query, docs)  # 降级
        for doc, score in zip(docs, scores):
            doc.rerank_score = float(score)
        ranked = sorted(docs, key=lambda d: d.rerank_score or 0.0, reverse=True)
        return ranked[:top_n]

    def _cross_encoder(self, query: str, docs: list[FusedDoc]) -> list[float] | None:
        try:
            from sentence_transformers import CrossEncoder  # 懒加载

            model = _MODEL_CACHE.get(self.rs.reranker_model)
            if model is None:
                model = CrossEncoder(self.rs.reranker_model)
                _MODEL_CACHE[self.rs.reranker_model] = model
            logits = model.predict([(query, d.text) for d in docs])
            return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]  # sigmoid 归一化
        except Exception as exc:  # noqa: BLE001 - 模型缺失/加载失败时降级
            logger.warning("Cross-Encoder 重排不可用，降级 Embedding 余弦：%s", exc)
            return None

    def _embedding_cosine(self, query: str, docs: list[FusedDoc]) -> list[float]:
        import numpy as np

        qv = self.embeddings.embed(query)
        qn = qv / (np.linalg.norm(qv) or 1.0)
        out: list[float] = []
        for d in docs:
            dv = self.embeddings.embed(d.text)
            dn = dv / (np.linalg.norm(dv) or 1.0)
            out.append(float(max(0.0, qn @ dn)))  # clip 到 [0,1]
        return out
