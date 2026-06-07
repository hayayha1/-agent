"""拒答机制：精排最高分低于严格阈值时，直接切断、不进生成 LLM。"""
from __future__ import annotations

REFUSAL_MESSAGE = "根据现有知识库，我没有找到足够可靠的依据来回答这个问题。"


def should_refuse(top_score: float | None, threshold: float) -> bool:
    """是否应拒答：无任何召回，或最高精排分低于阈值。"""
    return top_score is None or top_score < threshold
