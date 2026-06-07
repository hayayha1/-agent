"""语音接口：ASR、TTS、语音对话（ASR -> Agent）。封装供前端调用。"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.bootstrap import Runtime
from app.db.base import get_db
from app.db.models import User
from app.dependencies import get_runtime
from app.schemas.chat import ToolTraceModel
from app.schemas.voice import ASRResponse, TTSRequest, VoiceChatResponse
from app.security.auth import get_current_user

router = APIRouter(prefix="/voice", tags=["voice"])


@router.post("/asr", response_model=ASRResponse, summary="语音转文字 (ASR)")
async def asr(
    file: UploadFile = File(..., description="音频文件（wav/mp3 等）"),
    runtime: Runtime = Depends(get_runtime),
    user: User = Depends(get_current_user),
) -> ASRResponse:
    audio_bytes = await file.read()
    text = runtime.asr.transcribe(audio_bytes, filename=file.filename or "audio.wav")
    return ASRResponse(text=text)


@router.post("/tts", summary="文字转语音 (TTS)", response_class=StreamingResponse)
def tts(
    payload: TTSRequest,
    runtime: Runtime = Depends(get_runtime),
    user: User = Depends(get_current_user),
) -> StreamingResponse:
    audio_bytes, mime = runtime.tts.synthesize(payload.text)
    import io

    return StreamingResponse(
        io.BytesIO(audio_bytes),
        media_type=mime,
        headers={"Content-Disposition": "inline; filename=speech.wav"},
    )


@router.post("/chat", response_model=VoiceChatResponse, summary="语音对话（ASR -> Agent）")
async def voice_chat(
    file: UploadFile = File(..., description="音频文件"),
    session_id: str | None = Form(default=None),
    runtime: Runtime = Depends(get_runtime),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> VoiceChatResponse:
    audio_bytes = await file.read()
    transcript = runtime.asr.transcribe(audio_bytes, filename=file.filename or "audio.wav")
    sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
    result = runtime.agent.chat(session_id=sid, user_text=transcript, db=db, user_id=user.id)
    return VoiceChatResponse(
        session_id=result.session_id,
        transcript=transcript,
        answer=result.answer,
        tool_trace=[
            ToolTraceModel(name=t.name, arguments=t.arguments, summary=t.result.get("summary"))
            for t in result.tool_trace
        ],
    )
