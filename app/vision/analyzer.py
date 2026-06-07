"""图片综合理解：结合藏品识别 + OCR + （可选）多模态 LLM 生成自然语言回答。"""
from __future__ import annotations

import base64
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings
from app.llm.base import LLMClient
from app.vision import ocr, recognizer
from app.utils.logging import get_logger

logger = get_logger(__name__)


def analyze_image(
    image_bytes: bytes,
    db: Session,
    settings: Settings,
    llm: LLMClient,
    question: str | None = None,
    mime: str = "image/png",
) -> dict[str, Any]:
    """对图片进行综合理解，返回结构化结果与自然语言回答。"""
    recog = recognizer.recognize(image_bytes, db)
    ocr_text = ocr.extract_text(image_bytes, settings)

    # 若配置了多模态模型，则交给 LLM 做深度理解；否则用规则合成回答。
    if settings.use_openai_llm:
        prompt = _build_vision_prompt(question, recog, ocr_text)
        try:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            answer = llm.vision(prompt, b64, mime=mime)
        except Exception as exc:  # pragma: no cover
            logger.warning("多模态理解失败，降级为规则合成: %s", exc)
            answer = _rule_based_answer(question, recog, ocr_text)
    else:
        answer = _rule_based_answer(question, recog, ocr_text)

    return {
        "answer": answer,
        "recognition": recog,
        "ocr_text": ocr_text,
    }


def _build_vision_prompt(question: str | None, recog: dict, ocr_text: str) -> str:
    base = (
        "你是数字藏品助手。下面是对一张用户上传图片的初步分析结果，"
        f"藏品识别：{recog.get('summary')}；OCR 文字：{ocr_text}。"
    )
    if question:
        return base + f"\n请结合图片回答用户的问题：{question}"
    return base + "\n请用中文简要描述图片内容，并说明它与平台藏品的关系。"


def _rule_based_answer(question: str | None, recog: dict, ocr_text: str) -> str:
    parts = [recog.get("summary", "")]
    if ocr_text:
        parts.append(f"图片中识别到的文字：{ocr_text}")
    if question:
        parts.append(f"关于你的问题「{question}」，建议结合上述识别结果在藏品详情页进一步查看。")
    return "\n".join(p for p in parts if p)
