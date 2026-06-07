"""RAG 子系统 Pydantic V2 入参/出参模型。"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: str = Field(..., description="user / assistant")
    content: str


class SourceDocument(BaseModel):
    """溯源文档片段，供前端高亮展示。"""

    chunk_id: str
    score: float
    text: str
    sources: list[str] = Field(default_factory=list, description="命中来源类型：vector/bm25/graph")
    metadata: dict[str, Any] = Field(default_factory=dict)


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="当前用户提问")
    history: list[ChatTurn] = Field(default_factory=list, description="历史多轮对话")
    top_k: Optional[int] = Field(default=None, ge=1, le=50, description="覆盖默认初筛 K")
    collection: Optional[str] = Field(default=None, description="指定知识库集合")


class StageScores(BaseModel):
    """各检索阶段得分（可观测）。"""

    dense: Optional[float] = None
    sparse: Optional[float] = None
    rrf: Optional[float] = None
    rerank: Optional[float] = None


class RagAnswer(BaseModel):
    answer: str
    refused: bool = Field(default=False, description="是否触发拒答（无依据）")
    standalone_query: Optional[str] = Field(default=None, description="改写后的独立查询")
    source_documents: list[SourceDocument] = Field(default_factory=list)
    trace_id: str
    latency_ms: int = 0
    retrieved: int = 0
    top_score: Optional[float] = None


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    deduplicated: bool = False
    version: int = 1


class EvalReport(BaseModel):
    samples: int
    context_recall: float
    context_precision: float
    faithfulness: float
    hallucination_rate: float
    detail: list[dict[str, Any]] = Field(default_factory=list)
