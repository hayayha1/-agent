"""自适应 TopK：根据查询长度/复杂度动态决定初筛召回数量。

简单问题少召回（降噪），复杂问题多召回（提供线索），杜绝死板固定 K。
此处用轻量启发式（零成本）；如需更精准，可在 predict_topk 内接入轻量 LLM 复杂度预判。
失败回滚（K 翻倍）逻辑由 RetrievalPipeline 控制。
"""
from __future__ import annotations

from app.rag.config import RagSettings

# 暗示多意图/复杂推理的连接词与疑问词
_COMPLEX_HINTS = ("和", "以及", "对比", "区别", "为什么", "如何", "怎么", "分别", "还有", "并且")


class AdaptiveController:
    def __init__(self, rag_settings: RagSettings):
        self.rs = rag_settings

    def predict_topk(self, query: str) -> int:
        lo, hi = self.rs.topk_min, self.rs.topk_max
        if not self.rs.adaptive_enabled:
            return self.rs.dense_topk
        n = len((query or "").strip())
        if n <= 8:
            k = lo
        elif n <= 24:
            k = (lo + hi) // 2
        else:
            k = hi
        if any(w in query for w in _COMPLEX_HINTS):  # 复杂问题放大召回
            k = hi
        return max(lo, min(hi, k))
