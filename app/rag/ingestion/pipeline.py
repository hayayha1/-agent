"""文档入库 Pipeline：解析 → 清洗 → 语义分块 → MD5 去重 → 版本管理 → 增量向量化。"""
from __future__ import annotations

import hashlib
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.rag.embeddings import Embeddings
from app.rag.ingestion.chunker import SemanticChunker
from app.rag.ingestion.cleaner import clean_text
from app.rag.ingestion.loaders import load_document
from app.rag.observability import alerts
from app.rag.schemas import IngestResponse
from app.rag.vector_store import Document, VectorStore
from app.utils.logging import get_logger

logger = get_logger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        embeddings: Embeddings,
        vector_store: VectorStore,
        chunker: SemanticChunker,
        graph_index: Any | None = None,
    ):
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.chunker = chunker
        self.graph_index = graph_index

    def ingest(
        self,
        db: Session,
        filename: str,
        data: bytes,
        tenant_id: str = "default",
        owner_id: str | None = None,
        build_graph: bool = False,
    ) -> IngestResponse:
        from app.db.models import RagDocument

        try:
            text = clean_text(load_document(filename, data))
        except Exception as exc:  # noqa: BLE001
            alerts.alert("ingest_failed", f"{filename} 解析失败：{exc}", filename=filename)
            raise
        if not text:
            raise ValueError("文档内容为空或无法解析")

        content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()

        # —— 去重：同租户同内容已存在且 active → 直接返回 ——
        dup = db.scalar(
            select(RagDocument).where(
                RagDocument.tenant_id == tenant_id,
                RagDocument.content_hash == content_hash,
                RagDocument.status == "active",
            )
        )
        if dup:
            return IngestResponse(
                doc_id=dup.doc_id, filename=filename, chunks=dup.chunks, deduplicated=True, version=dup.version
            )

        # —— 版本管理：同名旧版本逻辑删除（archived），版本号+1 ——
        prev = db.scalar(
            select(RagDocument)
            .where(RagDocument.tenant_id == tenant_id, RagDocument.filename == filename, RagDocument.status == "active")
            .order_by(RagDocument.version.desc())
        )
        version = (prev.version + 1) if prev else 1
        if prev:
            prev.status = "archived"  # 逻辑删除旧版本（向量库物理删除建议生产实现 delete_by_doc_id）

        # —— 语义分块 ——
        chunks = self.chunker.chunk(text)
        doc_id = f"doc_{content_hash[:12]}"
        docs = [
            Document(
                id=f"{doc_id}::v{version}::{i}",
                text=c,
                metadata={
                    "doc_id": doc_id,
                    "tenant_id": tenant_id,
                    "filename": filename,
                    "version": version,
                    "chunk_index": i,
                    **({"owner_id": owner_id} if owner_id else {}),
                },
            )
            for i, c in enumerate(chunks)
        ]

        # —— 增量向量化入库 ——
        if docs:
            vectors = self.embeddings.embed_batch([d.text for d in docs])
            self.vector_store.add(docs, vectors)

        # —— 可选：同步构建知识图谱 ——
        if build_graph and self.graph_index is not None and docs:
            try:
                self.graph_index.build_from_documents_sync(docs, tenant_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("图谱索引构建失败（不影响入库）：%s", exc)

        db.add(
            RagDocument(
                doc_id=doc_id,
                tenant_id=tenant_id,
                filename=filename,
                content_hash=content_hash,
                version=version,
                chunks=len(docs),
                status="active",
            )
        )
        db.commit()
        logger.info("入库完成：%s（doc_id=%s, v%d, %d chunks）", filename, doc_id, version, len(docs))
        return IngestResponse(doc_id=doc_id, filename=filename, chunks=len(docs), deduplicated=False, version=version)
