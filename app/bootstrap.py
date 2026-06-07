"""运行时装配：构建并持有全部单例组件（LLM、检索器、Agent、语音/视觉引擎）。

在应用启动时调用 build_runtime()，结果挂载到 app.state.runtime。
"""
from __future__ import annotations

from dataclasses import dataclass

from app.agent.core import Agent
from app.agent.memory import MemoryStore
from app.agent.tools.base import ToolRegistry
from app.agent.tools.registry import build_registry
from app.config import Settings, get_settings
from app.db.base import SessionLocal, init_db
from app.db.seed import seed_all
from app.llm.base import LLMClient
from app.llm.factory import build_llm_client
from app.rag.cache.redis_cache import TwoLevelCache
from app.rag.config import RagSettings, get_rag_settings
from app.rag.context import RagContext
from app.rag.embeddings import build_embeddings
from app.rag.ingestion.chunker import SemanticChunker
from app.rag.ingestion.pipeline import IngestionPipeline
from app.rag.knowledge import SEED_KNOWLEDGE
from app.rag.knowledge_graph.extractor import TripletExtractor
from app.rag.knowledge_graph.graph_store import build_graph_store
from app.rag.knowledge_graph.index import GraphIndex
from app.rag.retriever import Retriever
from app.rag.service import RAGService
from app.rag.sparse import build_sparse_encoder
from app.rag.vector_store import InMemoryVectorStore, build_vector_store
from app.voice.asr import ASREngine, build_asr
from app.voice.tts import TTSEngine, build_tts
from app.utils.logging import get_logger

logger = get_logger(__name__)

# 内置图谱种子三元组（让 Graph RAG 路开箱有内容；真实场景由 /rag/ingest 自动抽取）
_SEED_TRIPLETS = [
    ("数字藏品", "包含", "星空漫游者 #001"),
    ("数字藏品", "包含", "赛博熊猫"),
    ("数字藏品", "包含", "敦煌飞天·复刻"),
    ("星空漫游者 #001", "创作者", "林墨"),
    ("赛博熊猫", "风格", "赛博朋克"),
    ("数字藏品", "支持", "转赠"),
    ("转赠", "前置条件", "实名认证"),
    ("数字藏品", "退款规则", "一经售出原则上不支持退款"),
    ("数字藏品", "活动", "618数字藏品狂欢节"),
]


def _seed_graph(graph_store) -> None:
    try:
        for h, r, t in _SEED_TRIPLETS:
            graph_store.add_triplet("default", h, r, t)
    except Exception as exc:  # noqa: BLE001 - 图谱不可用则忽略
        logger.warning("图谱种子写入失败（忽略）：%s", exc)


@dataclass
class Runtime:
    settings: Settings
    llm: LLMClient
    registry: ToolRegistry
    retriever: Retriever
    memory_store: MemoryStore
    agent: Agent
    asr: ASREngine
    tts: TTSEngine
    # 增强 RAG（Graph RAG）
    rag_settings: RagSettings
    rag_service: RAGService
    rag_context: RagContext
    ingestion: IngestionPipeline
    graph_store: object
    cache: TwoLevelCache


def build_runtime() -> Runtime:
    settings = get_settings()
    logger.info("正在初始化运行时（env=%s）...", settings.environment)

    # 1) 数据库：建表 + 种子数据
    init_db()
    with SessionLocal() as db:
        seed_all(db)

    # 2) LLM
    llm = build_llm_client(settings)

    # 3) RAG：Embedding + 向量库 + 检索器，并灌入种子知识
    embeddings = build_embeddings(settings)
    store = InMemoryVectorStore()
    retriever = Retriever(embeddings, store)
    retriever.ingest(SEED_KNOWLEDGE)

    # 4) 工具注册表 + 记忆 + Agent
    registry = build_registry()
    memory_store = MemoryStore(max_turns=settings.memory_max_turns)
    agent = Agent(llm=llm, registry=registry, retriever=retriever, memory_store=memory_store, settings=settings)

    # 5) 语音引擎
    asr = build_asr(settings)
    tts = build_tts(settings)

    # 6) 增强 RAG：向量库 / 图谱 / 缓存 / 服务 / 入库链路
    rag_settings = get_rag_settings()
    dim = getattr(embeddings, "dim", 256)
    # SPLADE 稀疏编码器（仅外部向量库 + 开启时构建；缺失/关闭返回 None，稀疏路回退 BM25）
    sparse_encoder = (
        build_sparse_encoder(rag_settings) if rag_settings.vector_backend != "inmemory" else None
    )
    if rag_settings.vector_backend == "inmemory":
        rag_vector_store = store  # 复用已灌入种子知识的内存库
    else:
        rag_vector_store = build_vector_store(rag_settings, dim, sparse_encoder=sparse_encoder)
        try:  # 把种子知识灌入外部向量库（Qdrant 等，混合模式同步写入 SPLADE 稀疏向量）
            vecs = embeddings.embed_batch([d.text for d in SEED_KNOWLEDGE])
            rag_vector_store.add(SEED_KNOWLEDGE, vecs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("种子知识写入外部向量库失败：%s", exc)

    graph_store = build_graph_store(rag_settings)
    _seed_graph(graph_store)
    cache = TwoLevelCache(rag_settings)

    rag_context = RagContext(
        db=None,
        settings=settings,
        rag_settings=rag_settings,
        embeddings=embeddings,
        vector_store=rag_vector_store,
        llm=llm,
        cache=cache,
        graph_store=graph_store,
        sparse_encoder=sparse_encoder,
        retriever=retriever,
    )
    rag_service = RAGService(rag_context)
    graph_index = GraphIndex(graph_store, TripletExtractor(llm))
    ingestion = IngestionPipeline(embeddings, rag_vector_store, SemanticChunker(embeddings), graph_index)

    logger.info("运行时初始化完成。")
    return Runtime(
        settings=settings,
        llm=llm,
        registry=registry,
        retriever=retriever,
        memory_store=memory_store,
        agent=agent,
        asr=asr,
        tts=tts,
        rag_settings=rag_settings,
        rag_service=rag_service,
        rag_context=rag_context,
        ingestion=ingestion,
        graph_store=graph_store,
        cache=cache,
    )
