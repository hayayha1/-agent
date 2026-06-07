"""RAG 检索单元测试（不经过 HTTP）。"""
from app.rag.embeddings import LocalEmbeddings
from app.rag.knowledge import SEED_KNOWLEDGE
from app.rag.retriever import Retriever
from app.rag.vector_store import Document, InMemoryVectorStore


def _build_retriever():
    retriever = Retriever(LocalEmbeddings(dim=256), InMemoryVectorStore())
    retriever.ingest(SEED_KNOWLEDGE)
    return retriever


def test_retrieve_refund_rule():
    retriever = _build_retriever()
    results = retriever.retrieve("退款规则是怎样的", top_k=3)
    assert results
    top_categories = [r.document.metadata.get("title") for r in results]
    assert any("退款" in (t or "") for t in top_categories)


def test_retrieve_realname():
    retriever = _build_retriever()
    results = retriever.retrieve("如何实名认证", top_k=3)
    assert results
    assert any("实名" in r.document.text for r in results)


def test_local_embeddings_similarity():
    emb = LocalEmbeddings(dim=128)
    v1 = emb.embed("数字藏品 退款 规则")
    v2 = emb.embed("退款 规则 数字藏品")
    v3 = emb.embed("赛博朋克 熊猫 3D")
    # 词重叠高 -> 相似度高；不相关 -> 相似度低
    sim_same = float(v1 @ v2)
    sim_diff = float(v1 @ v3)
    assert sim_same > sim_diff


def test_empty_store_returns_empty():
    retriever = Retriever(LocalEmbeddings(), InMemoryVectorStore())
    assert retriever.retrieve("任意问题") == []
