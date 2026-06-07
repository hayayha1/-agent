"""工具层单元测试。依赖 client 夹具以确保数据库已建表并写入种子数据。"""
from app.agent.tools.base import ToolContext
from app.agent.tools.collectible import GetCollectibleInfoTool, RecommendCollectiblesTool
from app.agent.tools.knowledge import SearchKnowledgeTool
from app.agent.tools.market import GetMarketPriceTool
from app.config import get_settings
from app.db.base import SessionLocal
from app.rag.embeddings import LocalEmbeddings
from app.rag.knowledge import SEED_KNOWLEDGE
from app.rag.retriever import Retriever
from app.rag.vector_store import InMemoryVectorStore


def _ctx(db, user_id=1):
    retriever = Retriever(LocalEmbeddings(), InMemoryVectorStore())
    retriever.ingest(SEED_KNOWLEDGE)
    return ToolContext(db=db, settings=get_settings(), retriever=retriever, user_id=user_id)


def test_collectible_info_tool(client):
    with SessionLocal() as db:
        result = GetCollectibleInfoTool().run(_ctx(db), query="星空漫游者")
    assert result["data"] is not None
    assert "星空漫游者" in result["summary"]


def test_market_price_tool(client):
    with SessionLocal() as db:
        result = GetMarketPriceTool().run(_ctx(db), query="赛博熊猫")
    assert result["data"] is not None
    assert "赛博熊猫" in result["summary"]
    assert "last_price" in result["data"]


def test_recommend_tool(client):
    with SessionLocal() as db:
        result = RecommendCollectiblesTool().run(_ctx(db), query="国风 敦煌", limit=3)
    assert isinstance(result["data"], list)
    assert len(result["data"]) >= 1


def test_search_knowledge_tool(client):
    with SessionLocal() as db:
        result = SearchKnowledgeTool().run(_ctx(db), query="手续费怎么收")
    assert result["data"]
    assert "手续费" in result["summary"]


def test_unknown_collectible(client):
    # 未匹配到具体藏品时，应降级为"列出可选藏品清单"引导用户
    with SessionLocal() as db:
        result = GetMarketPriceTool().run(_ctx(db), query="不存在的藏品xyz")
    assert "available" in result["data"]
    assert result["data"]["available"]  # 非空清单
    assert "可查询的藏品" in result["summary"]


def test_list_collectibles_tool(client):
    from app.agent.tools.collectible import ListCollectiblesTool

    with SessionLocal() as db:
        result = ListCollectiblesTool().run(_ctx(db))
    assert isinstance(result["data"], list)
    assert len(result["data"]) >= 5
    assert "平台目前共有" in result["summary"]
