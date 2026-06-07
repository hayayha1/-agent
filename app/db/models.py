"""ORM 数据模型：藏品、用户、资产、交易、活动、收藏、分享。"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class Collectible(Base):
    """数字藏品。"""

    __tablename__ = "collectibles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), index=True)
    category: Mapped[str] = mapped_column(String(64), index=True)  # 如：绘画、3D、音乐
    creator: Mapped[str] = mapped_column(String(128))
    description: Mapped[str] = mapped_column(Text, default="")
    image_url: Mapped[str] = mapped_column(String(512), default="")
    total_supply: Mapped[int] = mapped_column(Integer, default=1)
    current_price: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(16), default="CNY")
    rarity: Mapped[str] = mapped_column(String(32), default="普通")  # 普通/稀有/史诗/传说
    tags: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class User(Base):
    """平台用户。"""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    token: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    balance: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    assets: Mapped[list["Asset"]] = relationship(back_populates="user")


class Asset(Base):
    """用户持有的藏品资产。"""

    __tablename__ = "assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    collectible_id: Mapped[int] = mapped_column(ForeignKey("collectibles.id"), index=True)
    quantity: Mapped[int] = mapped_column(Integer, default=1)
    acquired_price: Mapped[float] = mapped_column(Float, default=0.0)
    acquired_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    user: Mapped["User"] = relationship(back_populates="assets")
    collectible: Mapped["Collectible"] = relationship()


class Trade(Base):
    """历史交易记录。"""

    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    collectible_id: Mapped[int] = mapped_column(ForeignKey("collectibles.id"), index=True)
    seller: Mapped[str] = mapped_column(String(128))
    buyer: Mapped[str] = mapped_column(String(128))
    price: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(16), default="CNY")
    tx_hash: Mapped[str] = mapped_column(String(128), default="")
    traded_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    collectible: Mapped["Collectible"] = relationship()


class Event(Base):
    """平台活动 / 公告。"""

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(256), index=True)
    type: Mapped[str] = mapped_column(String(32), default="活动")  # 活动 / 公告 / 空投
    description: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="进行中")  # 进行中/已结束/即将开始
    starts_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    ends_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Favorite(Base):
    """用户收藏（关注，不一定持有）。"""

    __tablename__ = "favorites"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    collectible_id: Mapped[int] = mapped_column(ForeignKey("collectibles.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ShareRecord(Base):
    """分享行为记录。"""

    __tablename__ = "share_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    collectible_id: Mapped[int] = mapped_column(ForeignKey("collectibles.id"), index=True)
    channel: Mapped[str] = mapped_column(String(32), default="link")  # link/wechat/weibo
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


# ===================== RAG 增强：文档版本管理 + 全链路追踪 =====================


class RagDocument(Base):
    """RAG 入库文档的版本与去重记录（增量入库 / 同名淘汰）。"""

    __tablename__ = "rag_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(128), index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, default="default")
    filename: Mapped[str] = mapped_column(String(256))
    content_hash: Mapped[str] = mapped_column(String(64), index=True)  # MD5，用于去重
    version: Mapped[int] = mapped_column(Integer, default=1)
    chunks: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(16), default="active")  # active / archived(逻辑删除)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class RagTrace(Base):
    """RAG 全链路可观测：每次查询的各阶段指标落库。"""

    __tablename__ = "rag_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, default="default")
    user_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    question: Mapped[str] = mapped_column(Text, default="")
    standalone_query: Mapped[str] = mapped_column(Text, default="")
    refused: Mapped[bool] = mapped_column(default=False)
    routes: Mapped[list] = mapped_column(JSON, default=list)  # 实际命中的召回路
    top_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    retrieved: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    llm_tokens: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
