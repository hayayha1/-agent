"""自适应语义分块（Semantic Shifting）。

按句切分后，计算相邻句向量的相似度；当语义相似度骤降（话题切换）或当前块
达到长度上限时切分，避免核心上下文被固定长度硬切断。
Embedding 不可用时优雅降级为固定长度分块。
"""
from __future__ import annotations

import re

import numpy as np

from app.rag.embeddings import Embeddings
from app.utils.logging import get_logger

logger = get_logger(__name__)

_SENT_SPLIT = re.compile(r"(?<=[。！？!?\n])")


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    return parts


class SemanticChunker:
    def __init__(
        self,
        embeddings: Embeddings,
        max_chars: int = 500,
        min_chars: int = 80,
        sim_threshold: float = 0.5,
    ):
        self.embeddings = embeddings
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.sim_threshold = sim_threshold

    def chunk(self, text: str) -> list[str]:
        sentences = _split_sentences(text)
        if len(sentences) <= 1:
            return [text.strip()] if text.strip() else []
        try:
            return self._semantic_chunk(sentences)
        except Exception as exc:  # noqa: BLE001 - 向量不可用则降级固定分块
            logger.warning("语义分块失败，降级固定长度：%s", exc)
            return self._fixed_chunk(text)

    def _semantic_chunk(self, sentences: list[str]) -> list[str]: 
        vecs = self.embeddings.embed_batch(sentences)
        norms = [v / (np.linalg.norm(v) or 1.0) for v in vecs]
        chunks: list[str] = []
        cur: list[str] = [sentences[0]]
        cur_len = len(sentences[0])
        for i in range(1, len(sentences)):
            sim = float(norms[i] @ norms[i - 1])  # 相邻句语义相似度，两个单位向量点积 范围约 [-1, 1]，越接近 1 说明两句越"像"。
            shift = sim < self.sim_threshold  # 语义跳变，相似度低于阈值（默认 0.5）→ 认为话题发生了切换（shift=True）。这是该不该"在这里断开"的信号
            too_long = cur_len + len(sentences[i]) > self.max_chars
            if (shift and cur_len >= self.min_chars) or too_long:  # chunk规则：1. 语义变化且当前块长度已达最小值；| 或者 |2. 当前块长度已达最大值（无论是否跳变都切，避免过长）
                chunks.append("".join(cur))
                cur, cur_len = [], 0
            cur.append(sentences[i])
            cur_len += len(sentences[i])
        if cur:
            chunks.append("".join(cur))
        return [c.strip() for c in chunks if c.strip()]

    def _fixed_chunk(self, text: str) -> list[str]:
        text = text.strip()
        return [text[i : i + self.max_chars] for i in range(0, len(text), self.max_chars)]
