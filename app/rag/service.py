"""RAGService：RAG 顶层编排门面。

Query缓存 → 检索(三路) → 拒答 → 防幻觉生成 → 事实校验 → source_documents 输出
→ 缓存写回 + 全链路追踪 + Prometheus 指标。
LLM 缺失 / 离线 Mock 时生成降级为抽取式回答，保证离线可跑、可测。
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid

from app.rag.context import RagContext
from app.rag.guardrails.faithfulness import faithfulness_score
from app.rag.guardrails.prompts import build_generation_messages
from app.rag.guardrails.refusal import REFUSAL_MESSAGE
from app.rag.observability import metrics, tracing
from app.rag.retrieval.pipeline import RetrievalPipeline
from app.rag.schemas import RagAnswer, RagQueryRequest, SourceDocument
from app.utils.logging import get_logger

logger = get_logger(__name__)


class RAGService:
    def __init__(self, ctx: RagContext):
        self.ctx = ctx
        self.pipeline = RetrievalPipeline(ctx)

    def answer(
        self,
        req: RagQueryRequest,
        tenant_id: str | None = None,
        user_id: str | None = None,
        db=None,
    ) -> RagAnswer:
        t0 = time.time()
        trace_id = f"rag_{uuid.uuid4().hex[:12]}"
        tenant_id = tenant_id or self.ctx.tenant_id or "default"
        user_id = user_id or self.ctx.user_id

        # 0) Query 缓存命中 → 跳过完整 RAG 链路
        cache = self.ctx.cache
        cache_key = self._cache_key(tenant_id, req)
        if cache is not None:
            hit = cache.get_query(cache_key)
            if hit:
                hit["trace_id"] = trace_id
                hit["latency_ms"] = int((time.time() - t0) * 1000)
                logger.info("[%s] Query 缓存命中", trace_id)
                return RagAnswer(**hit)

        history = [{"role": t.role, "content": t.content} for t in (req.history or [])]
        outcome = self.pipeline.run(req.question, history, tenant_id, user_id, req.top_k)

        if outcome.refused:
            answer = RagAnswer(
                answer=REFUSAL_MESSAGE,
                refused=True,
                standalone_query=outcome.standalone_query,
                source_documents=[],
                trace_id=trace_id,
                latency_ms=int((time.time() - t0) * 1000),
                retrieved=0,
                top_score=outcome.top_score,
            )
        else:
            contexts = [d.text for d in outcome.candidates]
            answer_text = self._generate(outcome.standalone_query, contexts)
            if self.ctx.rag_settings.faithfulness_check:
                score = faithfulness_score(answer_text, contexts)
                if score < 0.5:
                    logger.warning("[%s] 答案忠实度偏低：%.2f", trace_id, score)
            sources = [
                SourceDocument(
                    chunk_id=d.chunk_id,
                    score=round(d.final_score, 4),
                    text=d.text,
                    sources=d.sources,  # 来源类型：vector / bm25 / graph
                    metadata=d.metadata,
                )
                for d in outcome.candidates
            ]
            answer = RagAnswer(
                answer=answer_text,
                refused=False,
                standalone_query=outcome.standalone_query,
                source_documents=sources,
                trace_id=trace_id,
                latency_ms=int((time.time() - t0) * 1000),
                retrieved=len(sources),
                top_score=outcome.top_score,
            )

        # 缓存写回（仅缓存有效答案）+ 可观测
        if cache is not None and not answer.refused:
            cache.set_query(cache_key, answer.model_dump())
        self._observe(db, answer, req, tenant_id, user_id, outcome.routes_used)
        return answer

    # ------------------------------------------------------------------
    def _observe(self, db, answer: RagAnswer, req, tenant_id, user_id, routes) -> None:
        try:
            metrics.observe_query(tenant_id, answer.refused, answer.latency_ms / 1000.0, routes)
            tracing.write_trace(
                db,
                {
                    "trace_id": answer.trace_id,
                    "tenant_id": tenant_id,
                    "user_id": user_id,
                    "question": req.question,
                    "standalone_query": answer.standalone_query or "",
                    "refused": answer.refused,
                    "routes": routes,
                    "top_score": answer.top_score,
                    "retrieved": answer.retrieved,
                    "latency_ms": answer.latency_ms,
                },
            )
        except Exception as exc:  # noqa: BLE001 - 可观测不应影响主响应
            logger.warning("可观测记录失败：%s", exc)

    def _generate(self, query: str, contexts: list[str]) -> str:
        llm = self.ctx.llm
        if llm is None or getattr(llm, "is_mock", False):
            return self._extractive(contexts)
        try:
            messages = build_generation_messages(query, contexts)
            resp = llm.chat(messages, tools=None)
            return (resp.content or "").strip() or self._extractive(contexts)
        except Exception as exc:  # noqa: BLE001
            logger.warning("生成失败，降级抽取式：%s", exc)
            return self._extractive(contexts)

    @staticmethod
    def _extractive(contexts: list[str]) -> str:
        if not contexts:
            return REFUSAL_MESSAGE
        return "根据知识库：" + contexts[0]

    @staticmethod
    def _cache_key(tenant_id: str, req: RagQueryRequest) -> str:
        hist = json.dumps([(t.role, t.content) for t in (req.history or [])], ensure_ascii=False)
        raw = f"{tenant_id}||{req.question}||{req.top_k}||{hist}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()
