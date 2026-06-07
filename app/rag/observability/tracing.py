"""全链路追踪：结构化日志 + 落库（RagTrace）。"""
from __future__ import annotations

import json
from typing import Any

from app.utils.logging import get_logger

logger = get_logger(__name__)


def write_trace(db: Any, trace: dict[str, Any]) -> None:
    """结构化日志输出，并在有 db 会话时落库到 rag_traces。"""
    logger.info("RAG_TRACE %s", json.dumps(trace, ensure_ascii=False, default=str))
    if db is None:
        return
    try:
        from app.db.models import RagTrace

        row = RagTrace(
            trace_id=trace.get("trace_id", ""),
            tenant_id=trace.get("tenant_id") or "default",
            user_id=trace.get("user_id"),
            question=trace.get("question", ""),
            standalone_query=trace.get("standalone_query", ""),
            refused=bool(trace.get("refused", False)),
            routes=trace.get("routes", []),
            top_score=trace.get("top_score"),
            retrieved=int(trace.get("retrieved", 0)),
            latency_ms=int(trace.get("latency_ms", 0)),
            llm_tokens=int(trace.get("llm_tokens", 0)),
        )
        db.add(row)
        db.commit()
    except Exception as exc:  # noqa: BLE001 - 落库失败不应影响主响应
        logger.warning("RagTrace 落库失败：%s", exc)
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass
