"""增强 RAG 接口：三路召回问答 / 文档入库 / 闭环评测。

鉴权复用 get_current_user；租户通过请求头 X-Tenant-Id 传入（默认 default）。
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Header, UploadFile
from sqlalchemy.orm import Session

from app.bootstrap import Runtime
from app.db.base import get_db
from app.db.models import User
from app.dependencies import get_runtime
from app.rag.schemas import EvalReport, IngestResponse, RagAnswer, RagQueryRequest
from app.security.auth import get_current_user

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/query", response_model=RagAnswer, summary="增强 RAG 问答（三路召回+RRF+重排+防幻觉）")
def rag_query(
    payload: RagQueryRequest,
    x_tenant_id: str | None = Header(default=None, description="租户 ID，多租户隔离"),
    runtime: Runtime = Depends(get_runtime),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> RagAnswer:
    tenant_id = x_tenant_id or "default"
    return runtime.rag_service.answer(payload, tenant_id=tenant_id, user_id=str(user.id), db=db)


@router.post("/ingest", response_model=IngestResponse, summary="文档入库（解析/清洗/语义分块/去重/向量化）")
async def rag_ingest(
    file: UploadFile = File(..., description="PDF/Word/Markdown/TXT/Excel"),
    x_tenant_id: str | None = Header(default=None),
    build_graph: bool = Form(default=False, description="是否同步构建知识图谱"),
    runtime: Runtime = Depends(get_runtime),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> IngestResponse:
    data = await file.read()
    tenant_id = x_tenant_id or "default"
    return runtime.ingestion.ingest(
        db, file.filename or "upload.txt", data, tenant_id=tenant_id, owner_id=None, build_graph=build_graph
    )


@router.get("/eval", response_model=EvalReport, summary="闭环评测（召回率/精准率/忠实度/幻觉率）")
def rag_eval(
    runtime: Runtime = Depends(get_runtime),
    user: User = Depends(get_current_user),
) -> EvalReport:
    from app.rag.eval.ragas_eval import evaluate

    return evaluate(runtime.rag_service)
