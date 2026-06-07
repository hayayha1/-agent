"""BM25 稀疏检索。

优先用 rank_bm25（工业标准）；未安装时优雅降级为 Jaccard term-overlap，
保证无重依赖也能产出一路稀疏召回结果。
语料从 VectorStore.all_documents() 获取（InMemory 直接返回；远端库默认空 → 该路降级）。
"""
from __future__ import annotations

import re

from app.rag.retrieval.types import Candidate
from app.rag.vector_store import VectorStore
from app.utils.logging import get_logger

logger = get_logger(__name__)

# 中英文混合分词（与 embeddings 中保持一致的粒度）
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[一-鿿]")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


class BM25Retriever:
    def __init__(self, store: VectorStore):
        self.store = store

    def search(self, query: str, top_k: int, filters: dict | None = None) -> list[Candidate]:
        docs = self._corpus(filters)
        if not docs:
            return []
        ranked = self._rank(query, docs, top_k)
        return [
            Candidate(chunk_id=d.id, text=d.text, metadata=d.metadata, source="bm25", score=score)
            for d, score in ranked
        ]

    def _corpus(self, filters: dict | None):
        try:
            return self.store.all_documents(filters)
        except Exception as exc:  # noqa: BLE001
            logger.warning("BM25 获取语料失败，该路降级跳过：%s", exc)
            return []

    def _rank(self, query: str, docs, top_k: int):
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        try:
            from rank_bm25 import BM25Okapi  # 懒加载

            corpus = [_tokenize(d.text) for d in docs]
            bm25 = BM25Okapi(corpus)
            scores = bm25.get_scores(q_tokens)
        except ImportError:
            scores = self._term_overlap(q_tokens, docs)  # 降级
        except Exception as exc:  # noqa: BLE001
            logger.warning("BM25 计算异常，降级 term-overlap：%s", exc)
            scores = self._term_overlap(q_tokens, docs)
        paired = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [(d, float(s)) for d, s in paired[:top_k] if s > 0]

    @staticmethod
    def _term_overlap(q_tokens: list[str], docs) -> list[float]:
        """降级方案：Jaccard 词重叠相似度。"""
        q_set = set(q_tokens)
        out: list[float] = []
        for d in docs:
            d_set = set(_tokenize(d.text))
            inter = len(q_set & d_set)
            union = len(q_set | d_set) or 1
            out.append(inter / union)
        return out
