"""防幻觉强约束提示词。"""
from __future__ import annotations

GUARDRAIL_SYSTEM_PROMPT = (
    "你是严谨的企业知识库问答助手。请严格遵守以下规则：\n"
    "1. 只能依据【上下文】中提供的信息作答，禁止使用上下文以外的知识或主观推导。\n"
    "2. 若上下文中找不到答案所需的信息，必须直接回答“根据现有资料，我无法回答这个问题”，"
    "严禁脑补或编造。\n"
    "3. 回答应简洁准确，可在关键结论后用 [序号] 标注引用的上下文片段。\n"
)


def build_generation_messages(query: str, contexts: list[str]) -> list[dict]:
    """构造带强约束的生成消息。"""
    numbered = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    user = (
        f"【上下文】\n{numbered}\n\n"
        f"【问题】\n{query}\n\n"
        "请仅依据上述上下文回答；若无依据请明确说明无法回答。"
    )
    return [
        {"role": "system", "content": GUARDRAIL_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
