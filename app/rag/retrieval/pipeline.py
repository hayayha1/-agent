"""三路并行召回检索 Pipeline（Graph RAG 增强版）。

闭环：
  改写 Standalone Query → 自适应 TopK → 【三路并行召回：稠密向量 / SPLADE稀疏(降级BM25) / 图谱】
  → 软 ACL 多租户过滤 → RRF 三路融合 → Cross-Encoder 精排
  → 失败回滚(K 翻倍) → 低分拒答判定。

可插拔+优雅降级：任一路（含图谱）异常都被 try/except 兜住、退化为空，
其余路照常工作；全部为空则触发拒答。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from app.rag.context import RagContext
from app.rag.guardrails.refusal import should_refuse
from app.rag.retrieval.adaptive import AdaptiveController
from app.rag.retrieval.dense import DenseRetriever
from app.rag.retrieval.sparse import SparseRetriever
from app.rag.retrieval.fusion import reciprocal_rank_fusion
from app.rag.retrieval.graph import GraphRetriever
from app.rag.retrieval.query_rewrite import QueryRewriter
from app.rag.retrieval.rerank import Reranker
from app.rag.retrieval.types import Candidate, FusedDoc
from app.rag.tenancy.filters import apply_acl, build_metadata_filter
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievalOutcome:
    standalone_query: str
    candidates: list[FusedDoc] = field(default_factory=list)
    top_score: float | None = None
    routes_used: list[str] = field(default_factory=list)
    refused: bool = False


class RetrievalPipeline:
    def __init__(self, ctx: RagContext):
        self.ctx = ctx
        rs = ctx.rag_settings
        self.rewriter = QueryRewriter(ctx.llm, rs)
        self.adaptive = AdaptiveController(rs)
        self.dense = DenseRetriever(ctx.embeddings, ctx.vector_store)
        # 稀疏路：Qdrant + SPLADE 时走服务端学习型稀疏检索，否则回退本地 BM25
        self.sparse = SparseRetriever(ctx.vector_store, ctx.sparse_encoder)
        self.graph = GraphRetriever(ctx.graph_store, rs) if ctx.graph_store is not None else None
        self.reranker = ctx.reranker or Reranker(rs, ctx.embeddings)

    def run(
        self,
        question: str,
        history: list | None = None,
        tenant_id: str | None = None,
        user_id: str | None = None,
        top_k_override: int | None = None,
    ) -> RetrievalOutcome:
        rs = self.ctx.rag_settings
        # 1) 多轮改写为独立查询
        standalone = self.rewriter.rewrite(question, history)
        # 2) 自适应 TopK
        k = top_k_override or self.adaptive.predict_topk(standalone)

        candidates, top, routes = self._retrieve_and_rerank(standalone, k, tenant_id, user_id)

        # 3) 失败回滚：最高分低于阈值时，K 翻倍二次检索一次
        if should_refuse(top, rs.refuse_threshold):
            k2 = min(k * 2, rs.topk_max * 2)
            if k2 > k:
                logger.info(
                    "精排最高分 %.4f < 阈值 %.2f，触发失败回滚：K %d→%d",
                    (top or 0.0), rs.refuse_threshold, k, k2,
                )
                c2, t2, r2 = self._retrieve_and_rerank(standalone, k2, tenant_id, user_id)
                if (t2 or -1.0) > (top or -1.0):
                    candidates, top, routes = c2, t2, r2

        outcome = RetrievalOutcome(standalone_query=standalone, candidates=candidates, top_score=top, routes_used=routes)
        # 4) 低分拒答：切断后续流，不进生成 LLM
        if should_refuse(top, rs.refuse_threshold):
            outcome.refused = True
        return outcome

    def _retrieve_and_rerank(self, query: str, k: int, tenant_id: str | None, user_id: str | None):
        rs = self.ctx.rag_settings
        hard_filter = build_metadata_filter()  # 预留硬过滤（如 collection）
        routes: dict[str, list[Candidate]] = {}

        # —— 三路并行召回 ——
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = {
                "vector": ex.submit(self._safe, self.dense.search, query, k, hard_filter),
                "sparse": ex.submit(self._safe, self.sparse.search, query, k, hard_filter),
            }
            if self.graph is not None:
                futures["graph"] = ex.submit(
                    self._safe, self.graph.search, query, rs.graph_topk, tenant_id, hard_filter
                )
            for name, fut in futures.items():
                cands = apply_acl(fut.result(), tenant_id, user_id)  # 软 ACL 多租户/权限过滤
                if cands:
                    routes[name] = cands

        if not routes:
            return [], None, []

        # —— 三路 RRF 融合 ——
        fused = reciprocal_rank_fusion(routes, k=rs.rrf_k, top_k=max(rs.rerank_topn * 3, rs.dense_topk))
        # —— Cross-Encoder 精排 ——
        reranked = self.reranker.rerank(query, fused, top_n=rs.rerank_topn)
        top = reranked[0].rerank_score if reranked else None
        return reranked, top, list(routes.keys())

    @staticmethod
    def _safe(fn, *args, **kwargs):
        """召回路防御性包装：任一路抛错都降级为空，不拖垮其它路。"""
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("某召回路异常，降级跳过：%s", exc)
            return []
