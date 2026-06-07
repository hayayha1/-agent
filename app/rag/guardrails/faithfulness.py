"""检索后事实校验（轻量护栏）。

逐句校验生成答案与召回上下文的一致性：计算答案各句与上下文的词重叠覆盖率，
低于阈值的句子标记为“疑似未对齐”，供前端提示或后续处理。
这是轻量启发式护栏；生产可替换为 NLI / RAGAS Faithfulness。
"""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[一-鿿]")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"[。！？\n.!?]+", text or "")
    return [p.strip() for p in parts if p.strip()]


def faithfulness_score(answer: str, contexts: list[str], min_sentence_cover: float = 0.3) -> float:
    """返回答案对上下文的忠实度（0~1）：被上下文支持的句子占比。"""
    sentences = _split_sentences(answer)
    if not sentences:
        return 1.0
    context_tokens = set()
    for c in contexts:
        context_tokens |= _tokens(c)
    if not context_tokens:
        return 0.0
    supported = 0
    for sent in sentences:
        st = _tokens(sent)
        if not st:
            supported += 1
            continue
        cover = len(st & context_tokens) / len(st)
        if cover >= min_sentence_cover:
            supported += 1
    return supported / len(sentences)
