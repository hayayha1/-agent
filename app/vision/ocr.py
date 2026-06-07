"""OCR 文字识别（海报/截图）。

优先级：tesseract（若安装）> Mock 占位。
配置 ocr_provider=tesseract 且系统安装了 tesseract 时启用真实 OCR。
"""
from __future__ import annotations

import io

from app.config import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


def extract_text(image_bytes: bytes, settings: Settings) -> str:
    """从图片中提取文字。"""
    if settings.ocr_provider in ("auto", "tesseract"):
        text = _try_tesseract(image_bytes)
        if text is not None:
            return text
    return _mock_ocr(image_bytes)


def _try_tesseract(image_bytes: bytes) -> str | None:
    try:
        import pytesseract  # 懒加载，可选依赖
        from PIL import Image
    except ImportError:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes))
        text = pytesseract.image_to_string(img, lang="chi_sim+eng")
        return text.strip()
    except Exception as exc:  # pragma: no cover - 需系统 tesseract
        logger.warning("tesseract OCR 失败，降级为占位: %s", exc)
        return None


def _mock_ocr(image_bytes: bytes) -> str:
    logger.info("MockOCR 处理 %d 字节图片", len(image_bytes))
    return "【离线OCR占位】未检测到可识别文字，或未安装 tesseract。示例文本：618 数字藏品狂欢节 全场9折。"
