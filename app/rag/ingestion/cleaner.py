"""文本清洗：剔除页眉页脚、水印、空行与乱码。"""
from __future__ import annotations

import re
from collections import Counter

# 控制字符（乱码）
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# 常见页码/页眉页脚模式
_PAGE_RE = re.compile(r"^\s*(第?\s*\d+\s*[页/]|page\s*\d+|\-\s*\d+\s*\-)\s*$", re.I)
# 常见水印词
_WATERMARK_HINTS = ("机密", "内部资料", "样本", "watermark", "draft", "仅供参考")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("﻿", "")  # 去 BOM
    text = _CTRL_RE.sub("", text)  # 去控制字符/乱码
    lines = [ln.rstrip() for ln in text.splitlines()]

    # 统计高频短行 → 视为页眉/页脚（在多页中重复出现）
    short_lines = [ln.strip() for ln in lines if 0 < len(ln.strip()) <= 30]
    freq = Counter(short_lines)
    repeated = {ln for ln, c in freq.items() if c >= 3}

    cleaned: list[str] = []
    blank_run = 0
    for ln in lines:
        s = ln.strip()
        if not s:
            blank_run += 1
            if blank_run <= 1:  # 连续空行压缩为一行
                cleaned.append("")
            continue
        blank_run = 0
        if _PAGE_RE.match(s):  # 页码
            continue
        if s in repeated:  # 重复页眉页脚
            continue
        low = s.lower()
        if len(s) <= 12 and any(h in low for h in _WATERMARK_HINTS):  # 短水印行
            continue
        cleaned.append(ln)

    return "\n".join(cleaned).strip()
