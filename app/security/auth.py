"""认证与权限校验。

采用 Bearer Token 方案：令牌对应 users 表中的 token 字段。
演示令牌 demo-token 对应 seed 中的 demo 用户。
"""
from __future__ import annotations

from fastapi import Depends, Header
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.base import get_db
from app.db.models import User
from app.utils.errors import AuthError


def _extract_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return authorization.strip()


def get_current_user(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """强制认证依赖：返回当前用户，失败抛出 401。"""
    if not settings.require_auth:
        # 关闭鉴权时返回 demo 用户，便于本地调试。
        user = db.scalar(select(User).where(User.username == "demo"))
        if user:
            return user

    token = _extract_token(authorization)
    if not token:
        raise AuthError("缺少认证令牌，请在 Authorization 头中携带 Bearer Token")

    user = db.scalar(select(User).where(User.token == token))
    if not user:
        raise AuthError("无效的认证令牌")
    return user


def get_optional_user(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> User | None:
    """可选认证依赖：无令牌时返回 None，不抛错。"""
    token = _extract_token(authorization)
    if not token:
        return None
    return db.scalar(select(User).where(User.token == token))
