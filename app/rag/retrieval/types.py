"""检索链路内部数据结构。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Candidate:
    """单路召回的候选片段。"""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = "vector"  # vector / bm25 / graph
    score: float = 0.0       # 该路原始分（量纲各异，仅用于排序）


@dataclass
class FusedDoc:
    """RRF 融合后的文档（可能命中多路）。"""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    rrf_score: float = 0.0
    sources: list[str] = field(default_factory=list)  # 命中的来源路：vector/bm25/graph
    rerank_score: float | None = None  # Cross-Encoder 精排分（归一化 0~1）

    @property
    def final_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.rrf_score
