"""内容安全过滤。

对用户输入与模型输出做基础敏感词校验/脱敏。
生产环境建议接入专业内容安全服务（如阿里云内容安全、腾讯天御等）。
"""
from __future__ import annotations

import re

from app.utils.errors import ContentSafetyError

# 演示用敏感词库（生产应从配置/外部服务加载）
_BANNED_WORDS = [
    "诈骗", "洗钱", "私钥泄露", "暴力", "赌博",
]

# 输出需脱敏的模式（如疑似私钥、超长十六进制串）
_SECRET_PATTERN = re.compile(r"0x[a-fA-F0-9]{40,}")


def check_input(text: str) -> None:
    """校验用户输入，命中敏感词抛出 ContentSafetyError。"""
    if not text:
        return
    for word in _BANNED_WORDS:
        if word in text:
            raise ContentSafetyError(f"输入包含敏感内容（{word}），请调整后重试")


def filter_output(text: str) -> str:
    """对模型输出做脱敏处理，返回安全文本。"""
    if not text:
        return text
    return _SECRET_PATTERN.sub("[已脱敏]", text)
