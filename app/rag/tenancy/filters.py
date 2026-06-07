"""多租户隔离与细粒度权限过滤。

两层设计：
  1. build_metadata_filter：硬过滤条件（如 collection），传给向量库做物理过滤。
  2. is_visible / apply_acl：软 ACL，在召回后统一判定可见性。
     语义“未标记即公开”——文档无 tenant_id/allowed_users 字段时对所有人可见，
     从而兼容现有未打标的种子知识（零侵入），同时对已打标文档严格隔离。
"""
from __future__ import annotations

from typing import Any

from app.rag.retrieval.types import Candidate


def build_metadata_filter(extra: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """构建传给向量库的硬过滤条件。租户/权限走软 ACL，不在此处硬过滤。"""
    return dict(extra) if extra else None


def is_visible(metadata: dict[str, Any], tenant_id: str | None, user_id: str | None) -> bool:
    """判定单个文档对 (tenant_id, user_id) 是否可见。"""
    # 租户隔离：文档若标了 tenant_id，则必须与请求租户一致
    doc_tenant = metadata.get("tenant_id")
    if tenant_id is not None and doc_tenant is not None and doc_tenant != tenant_id:
        return False
    # 细粒度权限：allowed_users（白名单）/ owner_id（私有）
    acl = metadata.get("allowed_users")
    owner = metadata.get("owner_id")
    if user_id is not None:
        if acl is not None and user_id not in acl:
            return False
        if acl is None and owner is not None and owner != user_id:
            return False
    return True


def apply_acl(candidates: list[Candidate], tenant_id: str | None, user_id: str | None) -> list[Candidate]:
    """过滤掉对当前租户/用户不可见的候选。"""
    return [c for c in candidates if is_visible(c.metadata, tenant_id, user_id)]
