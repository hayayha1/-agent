"""异常告警钩子（预留钉钉/邮件对接）。

当文档解析失败、向量库断连、LLM 超时等关键异常发生时调用，
默认仅记录错误日志；配置 webhook 后可推送钉钉/邮件（此处留出对接点）。
"""
from __future__ import annotations

import os

from app.utils.logging import get_logger

logger = get_logger(__name__)


def alert(event: str, message: str, **context) -> None:
    """触发告警。event 为事件类型（如 vdb_down / llm_timeout / ingest_failed）。"""
    logger.error("[ALERT][%s] %s | context=%s", event, message, context)
    webhook = os.environ.get("ALERT_DINGTALK_WEBHOOK")
    if webhook:
        _dispatch_dingtalk(webhook, event, message)


def _dispatch_dingtalk(webhook: str, event: str, message: str) -> None:  # pragma: no cover - 需外网
    try:
        import httpx

        httpx.post(
            webhook,
            json={"msgtype": "text", "text": {"content": f"[RAG告警][{event}] {message}"}},
            timeout=3.0,
        )
    except Exception as exc:  # noqa: BLE001 - 告警失败不应影响主流程
        logger.warning("钉钉告警推送失败：%s", exc)
