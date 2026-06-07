"""学习型稀疏向量编码（Qdrant 原生混合检索的稀疏路）。

提供两种可插拔后端，统一输出 (indices, values) 稀疏表示，落入 Qdrant 的 sparse_vectors：

- SpladeEncoder（fastembed / ONNX，无需 torch）：SPLADE 学习型稀疏向量。
  默认模型 prithivida/Splade_PP_en_v1 为英文，中文效果差。
- BGEM3SparseEncoder（FlagEmbedding / torch）：BGE-M3 的词级稀疏权重（lexical_weights），
  多语言、对中文友好，与项目 bge-reranker 同属 BGE 家族。推荐中文场景使用。

懒加载对应依赖；未安装 / 关闭 / 初始化失败时，build_sparse_encoder 返回 None，
稀疏路由 SparseRetriever 自动回退到本地 BM25，保持“可插拔 + 优雅降级”。

通过 RAG_SPARSE_PROVIDER 选择后端（fastembed / bgem3），RAG_SPARSE_MODEL 指定模型；
provider=bgem3 时默认模型为 BAAI/bge-m3。
"""
from __future__ import annotations

from typing import Any, Optional

from app.utils.logging import get_logger

logger = get_logger(__name__)

# (indices, values) —— Qdrant SparseVector 的两个分量
SparseVec = tuple[list[int], list[float]]


class SparseEncoder:
    """稀疏编码器接口：文档/查询统一编码为 (indices, values) 稀疏表示。"""

    model_name: str

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        raise NotImplementedError

    def encode_query(self, text: str) -> SparseVec:
        raise NotImplementedError


class SpladeEncoder(SparseEncoder):
    """SPLADE 学习型稀疏编码器（fastembed 后端）。"""

    def __init__(self, model_name: str):
        from fastembed import SparseTextEmbedding  # 懒加载，缺失则上层降级

        self.model_name = model_name
        self._model = SparseTextEmbedding(model_name=model_name)
        logger.info("SPLADE 稀疏编码器已加载：%s", model_name)

    @staticmethod
    def _to_pair(emb: Any) -> SparseVec:
        # fastembed.SparseEmbedding 暴露 .indices / .values（numpy 数组）
        indices = [int(i) for i in emb.indices]
        values = [float(v) for v in emb.values]
        return indices, values

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        if not texts:
            return []
        return [self._to_pair(e) for e in self._model.embed(texts)]

    def encode_query(self, text: str) -> SparseVec:
        # SPLADE 文档/查询编码一致；新版 fastembed 提供 query_embed，缺失则回退 embed
        embed_fn = getattr(self._model, "query_embed", None) or self._model.embed
        emb = next(iter(embed_fn([text])))
        return self._to_pair(emb)


class BGEM3SparseEncoder(SparseEncoder):
    """BGE-M3 学习型稀疏编码器（FlagEmbedding 后端，多语言 / 中文友好）。

    复用 BGE-M3 的 lexical_weights（词级稀疏权重）：{token_id: weight}，
    转为 (indices, values) 与 SPLADE 一致落入 Qdrant 稀疏向量。
    文档与查询编码对称（同一 encode），中文检索质量优于英文 SPLADE。
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", use_fp16: bool = True, max_length: int = 512):
        from FlagEmbedding import BGEM3FlagModel  # 懒加载，缺失则上层降级

        self.model_name = model_name
        self.max_length = max_length
        # use_fp16 在 CPU 上会被忽略/降级，安全
        self._model = BGEM3FlagModel(model_name, use_fp16=use_fp16)
        logger.info("BGE-M3 稀疏编码器已加载：%s", model_name)

    @staticmethod
    def _to_pair(weights: dict) -> SparseVec:
        # lexical_weights: {token_id(str/int): weight(float)}；过滤非正权重
        indices: list[int] = []
        values: list[float] = []
        for k, v in weights.items():
            fv = float(v)
            if fv <= 0.0:
                continue
            indices.append(int(k))
            values.append(fv)
        return indices, values

    def _encode(self, texts: list[str]) -> list[SparseVec]:
        out = self._model.encode(
            texts,
            return_dense=False,
            return_sparse=True,
            return_colbert_vecs=False,
            max_length=self.max_length,
        )
        return [self._to_pair(w) for w in out["lexical_weights"]]

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        if not texts:
            return []
        return self._encode(texts)

    def encode_query(self, text: str) -> SparseVec:
        return self._encode([text])[0]


def build_sparse_encoder(rag_settings: Any) -> Optional[SparseEncoder]:
    """按配置构建稀疏编码器；关闭或依赖缺失时返回 None（稀疏路回退 BM25）。"""
    if not getattr(rag_settings, "sparse_enabled", False):
        logger.info("学习型稀疏向量未启用（RAG_SPARSE_ENABLED=false），稀疏路使用 BM25")
        return None

    provider = (getattr(rag_settings, "sparse_provider", "fastembed") or "fastembed").lower()
    model_name = getattr(rag_settings, "sparse_model", "prithivida/Splade_PP_en_v1")
    try:
        if provider == "bgem3":
            # bgem3 后端下若仍是英文 SPLADE 默认名，自动切换为多语言 BAAI/bge-m3
            if "splade" in model_name.lower():
                model_name = "BAAI/bge-m3"
            return BGEM3SparseEncoder(model_name)
        if provider not in ("fastembed", "splade"):
            logger.warning("未知稀疏后端 %s，按 fastembed/SPLADE 处理", provider)
        return SpladeEncoder(model_name)
    except Exception as exc:  # noqa: BLE001 - 依赖缺失/下载失败时降级
        logger.warning("稀疏编码器(provider=%s) 初始化失败，稀疏路降级 BM25：%s", provider, exc)
        return None
