"""数据库种子数据：藏品、用户、资产、交易、活动。

仅在对应表为空时写入，保证幂等。
"""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Asset, Collectible, Event, Trade, User
from app.utils.logging import get_logger

logger = get_logger(__name__)


def seed_all(db: Session) -> None:
    """写入全部种子数据（幂等）。"""
    _seed_collectibles(db)
    _seed_users_and_assets(db)
    _seed_trades(db)
    _seed_events(db)
    db.commit()


def _seed_collectibles(db: Session) -> None:
    if db.scalar(select(Collectible).limit(1)):
        return
    items = [
        Collectible(
            name="星空漫游者 #001",
            category="数字绘画",
            creator="艺术家·林墨",
            description="以梵高星空为灵感的限量数字绘画，融合东方水墨笔触。",
            image_url="https://cdn.example.com/nft/starwalker001.png",
            total_supply=100,
            current_price=1280.0,
            rarity="史诗",
            tags=["星空", "绘画", "限量"],
        ),
        Collectible(
            name="赛博熊猫",
            category="3D模型",
            creator="工作室·NEON",
            description="赛博朋克风格的 3D 熊猫，可用于元宇宙形象。",
            image_url="https://cdn.example.com/nft/cyberpanda.png",
            total_supply=500,
            current_price=399.0,
            rarity="稀有",
            tags=["3D", "熊猫", "赛博朋克"],
        ),
        Collectible(
            name="敦煌飞天·复刻",
            category="文物数字化",
            creator="敦煌研究院",
            description="基于莫高窟壁画复刻的数字藏品，含高精度细节。",
            image_url="https://cdn.example.com/nft/dunhuang.png",
            total_supply=2000,
            current_price=199.0,
            rarity="稀有",
            tags=["文物", "敦煌", "国风"],
        ),
        Collectible(
            name="像素勇者 Genesis",
            category="像素艺术",
            creator="独立开发者·阿宅",
            description="8bit 像素风勇者头像，创世系列。",
            image_url="https://cdn.example.com/nft/pixelhero.png",
            total_supply=10000,
            current_price=66.0,
            rarity="普通",
            tags=["像素", "头像", "创世"],
        ),
        Collectible(
            name="量子音律 No.7",
            category="数字音乐",
            creator="音乐人·SoundWave",
            description="附带独家音轨与可视化封面的音乐藏品。",
            image_url="https://cdn.example.com/nft/quantum7.png",
            total_supply=300,
            current_price=520.0,
            rarity="史诗",
            tags=["音乐", "可视化", "限量"],
        ),
    ]
    db.add_all(items)
    db.flush()
    logger.info("已写入 %d 条藏品种子数据", len(items))


def _seed_users_and_assets(db: Session) -> None:
    if db.scalar(select(User).limit(1)):
        return
    settings = get_settings()
    demo = User(username="demo", token=settings.demo_token, balance=8888.0)
    alice = User(username="alice", token="alice-token", balance=12000.0)
    db.add_all([demo, alice])
    db.flush()

    collectibles = list(db.scalars(select(Collectible)).all())
    if collectibles:
        db.add_all(
            [
                Asset(user_id=demo.id, collectible_id=collectibles[0].id, quantity=1, acquired_price=1000.0),
                Asset(user_id=demo.id, collectible_id=collectibles[3].id, quantity=3, acquired_price=60.0),
                Asset(user_id=alice.id, collectible_id=collectibles[1].id, quantity=2, acquired_price=380.0),
            ]
        )
    logger.info("已写入用户与资产种子数据")


def _seed_trades(db: Session) -> None:
    if db.scalar(select(Trade).limit(1)):
        return
    collectibles = list(db.scalars(select(Collectible)).all())
    if not collectibles:
        return
    now = datetime.utcnow()
    trades = []
    for i, c in enumerate(collectibles):
        for j in range(3):
            trades.append(
                Trade(
                    collectible_id=c.id,
                    seller=f"user_{i}{j}",
                    buyer=f"user_{j}{i}",
                    price=round(c.current_price * (0.8 + 0.1 * j), 2),
                    tx_hash=f"0x{i:02d}{j:02d}abcdef",
                    traded_at=now - timedelta(days=j * 5 + i),
                )
            )
    db.add_all(trades)
    logger.info("已写入 %d 条交易种子数据", len(trades))


def _seed_events(db: Session) -> None:
    if db.scalar(select(Event).limit(1)):
        return
    now = datetime.utcnow()
    events = [
        Event(
            title="618 数字藏品狂欢节",
            type="活动",
            description="活动期间购买任意藏品享 9 折，并有机会抽取限量空投。",
            status="进行中",
            starts_at=now - timedelta(days=2),
            ends_at=now + timedelta(days=10),
        ),
        Event(
            title="敦煌飞天系列限量发售公告",
            type="公告",
            description="敦煌飞天·复刻将于本周五 20:00 限量发售 2000 份。",
            status="即将开始",
            starts_at=now + timedelta(days=3),
        ),
        Event(
            title="新用户专属空投",
            type="空投",
            description="完成实名认证的新用户可领取像素勇者 Genesis 数字藏品 1 份。",
            status="进行中",
            starts_at=now - timedelta(days=5),
            ends_at=now + timedelta(days=20),
        ),
    ]
    db.add_all(events)
    logger.info("已写入 %d 条活动种子数据", len(events))
