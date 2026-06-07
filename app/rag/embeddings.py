"""文本向量化（Embedding）抽象与实现。

- OpenAIEmbeddings：调用 OpenAI Embedding 接口（需 API Key）。
- LocalEmbeddings：纯本地、确定性的哈希词袋向量，零依赖、离线可用，
  足以支撑 Demo 与单元测试的语义检索（基于词重叠的相似度）。
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

from app.config import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

# 简单中英文分词：按非字母数字切分，并对中文按单字切分。
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[一-鿿]")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embeddings(ABC):
    dim: int

    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        ...

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [self.embed(t) for t in texts]


class LocalEmbeddings(Embeddings):
    """哈希词袋 Embedding：将每个 token 哈希到固定维度桶，做 TF 加权并 L2 归一化。"""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _tokenize(text)
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class OpenAIEmbeddings(Embeddings):
    def __init__(self, settings: Settings):
        from openai import OpenAI  # 懒加载

        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.model = settings.embedding_model
        # text-embedding-3-small 维度为 1536
        self.dim = 1536

    def embed(self, text: str) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=text)
        return np.array(resp.data[0].embedding, dtype=np.float32)

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [np.array(d.embedding, dtype=np.float32) for d in resp.data]


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.use_openai_embedding:
        try:
            logger.info("使用 OpenAI Embedding：%s", settings.embedding_model)
            return OpenAIEmbeddings(settings)
        except Exception:  # pragma: no cover
            logger.warning("OpenAI Embedding 初始化失败，降级为本地 Embedding")
    logger.info("使用本地 LocalEmbeddings，dim=%d", settings.embedding_dim)
    return LocalEmbeddings(dim=settings.embedding_dim)
