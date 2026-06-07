"""RRF（Reciprocal Rank Fusion，倒数排名融合）。

多路召回（向量 / BM25 / 图谱）的分数量纲完全不同（余弦相似度、BM25 词频分、
图谱跳数权重），直接相加无意义。RRF 只看每路内部的“排名”，用
    score(d) = Σ_routes  1 / (k + rank_route(d))
把不同量纲对齐到同一尺度并融合，是工业界最稳健的多路融合方法之一。
"""
from __future__ import annotations

from app.rag.retrieval.types import Candidate, FusedDoc


def reciprocal_rank_fusion(
    routes: dict[str, list[Candidate]],
    k: int = 60,
    top_k: int | None = None,
) -> list[FusedDoc]:
    """对多路召回结果做 RRF 融合。

    Args:
        routes: {路名: 该路按相关度降序的候选列表}，路名即来源类型 vector/bm25/graph。
        k: RRF 平滑常数，经验值 60。
        top_k: 截断数量，None 表示返回全部。
    Returns:
        按 rrf_score 降序的 FusedDoc 列表，sources 记录命中的来源路。
    """
    fused: dict[str, FusedDoc] = {}
    for route_name, candidates in routes.items():
        for rank, cand in enumerate(candidates, start=1):
            contribution = 1.0 / (k + rank)
            existing = fused.get(cand.chunk_id)
            if existing is None:
                fused[cand.chunk_id] = FusedDoc(
                    chunk_id=cand.chunk_id,
                    text=cand.text,
                    metadata=cand.metadata,
                    rrf_score=contribution,
                    sources=[route_name],
                )
            else:
                existing.rrf_score += contribution
                if route_name not in existing.sources:
                    existing.sources.append(route_name)
    ordered = sorted(fused.values(), key=lambda d: d.rrf_score, reverse=True)
    return ordered[:top_k] if top_k else ordered
