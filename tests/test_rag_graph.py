"""Graph RAG 增强：三路召回 / RRF / 图谱 / 降级 / 拒答 / 多租户 单元测试。

均不依赖外部服务，走离线降级路径，验证“可插拔+优雅降级”。
"""
import pytest

from app.config import get_settings
from app.llm.mock_client import MockLLMClient
from app.rag.config import RagSettings
from app.rag.context import RagContext
from app.rag.embeddings import LocalEmbeddings
from app.rag.knowledge import SEED_KNOWLEDGE
from app.rag.knowledge_graph.graph_store import NullGraphStore, build_graph_store
from app.rag.retrieval.fusion import reciprocal_rank_fusion
from app.rag.retrieval.pipeline import RetrievalPipeline
from app.rag.retrieval.types import Candidate
from app.rag.retriever import Retriever
from app.rag.schemas import RagQueryRequest
from app.rag.service import RAGService
from app.rag.vector_store import InMemoryVectorStore


def _build_ctx(with_graph: bool = True, threshold: float | None = None) -> RagContext:
    rs = RagSettings()
    if threshold is not None:
        rs.refuse_threshold = threshold
    emb = LocalEmbeddings(dim=256)
    store = InMemoryVectorStore()
    Retriever(emb, store).ingest(SEED_KNOWLEDGE)
    if with_graph:
        gs = build_graph_store(rs)
        try:  # networkx 可用时灌入图谱；不可用则降级，图谱路自然为空
            gs.add_triplet("default", "数字藏品", "支持", "转赠")
            gs.add_triplet("default", "转赠", "前置条件", "实名认证")
            gs.add_triplet("default", "数字藏品", "包含", "星空漫游者")
        except Exception:
            pass
    else:
        gs = NullGraphStore()
    return RagContext(
        db=None,
        settings=get_settings(),
        rag_settings=rs,
        embeddings=emb,
        vector_store=store,
        llm=MockLLMClient(),
        graph_store=gs,
    )


# ---------------- RRF ----------------
def test_rrf_merges_and_ranks():
    vector = [Candidate("a", "ta", source="vector"), Candidate("b", "tb", source="vector")]
    graph = [Candidate("b", "tb", source="graph"), Candidate("c", "tc", source="graph")]
    fused = reciprocal_rank_fusion({"vector": vector, "graph": graph}, k=60)
    assert {f.chunk_id for f in fused} == {"a", "b", "c"}
    # b 命中两路，RRF 分最高，排第一，且 sources 记录两路
    assert fused[0].chunk_id == "b"
    bdoc = next(f for f in fused if f.chunk_id == "b")
    assert set(bdoc.sources) == {"vector", "graph"}


# ---------------- 图谱存储（NetworkX） ----------------
def test_networkx_graph_store_and_tenant_isolation():
    pytest.importorskip("networkx")
    from app.rag.knowledge_graph.graph_store import NetworkXGraphStore

    gs = NetworkXGraphStore()
    gs.add_triplet("t1", "数字藏品", "包含", "星空漫游者")
    gs.add_triplet("t1", "星空漫游者", "作者", "林墨")
    assert "数字藏品" in gs.entities("t1")
    assert gs.count("t1") == 2
    blocks = gs.subgraph_text("t1", ["数字藏品"], hops=2)
    assert blocks and "星空漫游者" in blocks[0]
    # 逻辑子图隔离：t2 租户看不到 t1 的实体
    assert gs.entities("t2") == []


# ---------------- 三路并行召回 ----------------
def test_pipeline_three_routes():
    pytest.importorskip("networkx")
    ctx = _build_ctx(with_graph=True)
    outcome = RetrievalPipeline(ctx).run("数字藏品的转赠规则是什么")
    assert not outcome.refused
    assert outcome.candidates
    assert "vector" in outcome.routes_used
    all_sources = set()
    for c in outcome.candidates:
        all_sources |= set(c.sources)
    assert all_sources & {"vector", "bm25", "graph"}


# ---------------- 图谱降级（NullGraphStore） ----------------
def test_pipeline_degrades_without_graph():
    ctx = _build_ctx(with_graph=False)
    outcome = RetrievalPipeline(ctx).run("退款规则是什么")
    assert outcome.candidates  # 向量+BM25 双路仍工作
    assert "graph" not in outcome.routes_used


# ---------------- 低分拒答 ----------------
def test_pipeline_refuses_below_threshold():
    ctx = _build_ctx(with_graph=False, threshold=0.95)  # 阈值极高 → 必然拒答
    outcome = RetrievalPipeline(ctx).run("一些与知识库完全无关的随机问题")
    assert outcome.refused is True


# ---------------- 图谱租户隔离（检索层） ----------------
def test_graph_route_respects_tenant():
    pytest.importorskip("networkx")
    ctx = _build_ctx(with_graph=True)
    # 图谱实体在 default 租户；用 other 租户检索，图谱路应无命中
    outcome = RetrievalPipeline(ctx).run("数字藏品的转赠", tenant_id="other")
    assert "graph" not in outcome.routes_used


# ---------------- RAGService 端到端（离线） ----------------
def test_rag_service_answer_with_sources():
    ctx = _build_ctx(with_graph=True)
    answer = RAGService(ctx).answer(RagQueryRequest(question="退款规则是什么"))
    assert answer.refused is False
    assert answer.source_documents
    assert answer.source_documents[0].sources  # 含来源类型标注
    assert answer.answer
    assert answer.trace_id.startswith("rag_")


def test_rag_service_refusal_answer():
    ctx = _build_ctx(with_graph=False, threshold=0.95)
    answer = RAGService(ctx).answer(RagQueryRequest(question="无关问题"))
    assert answer.refused is True
    assert answer.source_documents == []
