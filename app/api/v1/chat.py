"""聊天接口：文本多轮对话。"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.agent.core import Agent
from app.db.base import get_db
from app.db.models import User
from app.dependencies import get_agent, get_runtime
from app.bootstrap import Runtime
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    ToolTraceModel,
)
from app.security.auth import get_current_user

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse, summary="文本对话（多轮）")
def chat(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    agent: Agent = Depends(get_agent),
    user: User = Depends(get_current_user),
) -> ChatResponse:
    session_id = payload.session_id or f"sess_{uuid.uuid4().hex[:12]}"
    result = agent.chat(session_id=session_id, user_text=payload.message, db=db, user_id=user.id)
    return ChatResponse(
        session_id=result.session_id,
        answer=result.answer,
        tool_trace=[
            ToolTraceModel(name=t.name, arguments=t.arguments, summary=t.result.get("summary"))
            for t in result.tool_trace
        ],
    )


@router.get("/{session_id}/history", response_model=HistoryResponse, summary="获取会话历史")
def get_history(
    session_id: str,
    runtime: Runtime = Depends(get_runtime),
    user: User = Depends(get_current_user),
) -> HistoryResponse:
    memory = runtime.memory_store.get(session_id)
    return HistoryResponse(session_id=session_id, messages=memory.to_messages())


@router.delete("/{session_id}", summary="清空会话记忆")
def reset_session(
    session_id: str,
    runtime: Runtime = Depends(get_runtime),
    user: User = Depends(get_current_user),
) -> dict:
    runtime.memory_store.reset(session_id)
    return {"message": "会话已清空", "session_id": session_id}
