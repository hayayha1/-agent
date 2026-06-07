"""文档解析：PDF / Word / Markdown / TXT / Excel（+ 扫描件 OCR）。

全部重依赖懒加载；缺失时对应格式抛 IngestionError（由上层告警/捕获），
TXT/Markdown 始终可用，保证最小可运行。
"""
from __future__ import annotations

import io

from app.rag.errors import IngestionError
from app.utils.logging import get_logger

logger = get_logger(__name__)


def load_document(filename: str, data: bytes) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt" # 默认txt
    if ext in ("txt", "md", "markdown"):
        return data.decode("utf-8", errors="ignore")  # 若是txt", "md", "markdown"直接二进制转文本
    if ext == "pdf":
        return _load_pdf(data)
    if ext in ("doc", "docx"):
        return _load_docx(data)
    if ext in ("xls", "xlsx"):
        return _load_xlsx(data)
    # 未知类型兜底按文本解码
    return data.decode("utf-8", errors="ignore")


def _load_pdf(data: bytes) -> str:
    try:
        import fitz  # PyMuPDF，懒加载
    except ImportError as exc:
        raise IngestionError("解析 PDF 需安装 pymupdf") from exc
    text_parts: list[str] = []
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            for page in doc:
                txt = page.get_text().strip()
                if not txt:  # 扫描件 → 尝试 OCR
                    txt = _ocr_page(page)
                if txt:
                    text_parts.append(txt)
    except Exception as exc:  # noqa: BLE001
        raise IngestionError(f"PDF 解析失败：{exc}") from exc
    return "\n".join(text_parts)  # 把所有页的文字列表拼成一个字符串，页之间用换行分隔。


def _ocr_page(page) -> str:
    """对扫描件页做 OCR（pytesseract，缺失则跳过）。"""
    try:
        import pytesseract  # 懒加载
        from PIL import Image

        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img, lang="chi_sim+eng").strip()
    except Exception as exc:  # noqa: BLE001 - OCR 不可用则跳过
        logger.warning("OCR 不可用，跳过扫描页：%s", exc)
        return ""


def _load_docx(data: bytes) -> str:
    try:
        import docx  # python-docx，懒加载
    except ImportError as exc:
        raise IngestionError("解析 Word 需安装 python-docx") from exc
    try:
        document = docx.Document(io.BytesIO(data))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:  # 表格结构化为“单元格|单元格”
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        return "\n".join(parts)
    except Exception as exc:  # noqa: BLE001
        raise IngestionError(f"Word 解析失败：{exc}") from exc


def _load_xlsx(data: bytes) -> str:
    try:
        import openpyxl  # 懒加载
    except ImportError as exc:
        raise IngestionError("解析 Excel 需安装 openpyxl") from exc
    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        parts: list[str] = []
        for ws in wb.worksheets:
            parts.append(f"# 工作表：{ws.title}")
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    parts.append(" | ".join(cells))  # 表格行结构化
        return "\n".join(parts)
    except Exception as exc:  # noqa: BLE001
        raise IngestionError(f"Excel 解析失败：{exc}") from exc
