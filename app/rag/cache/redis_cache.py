"""双级缓存：Query 缓存 + 热门 Chunk 本地缓存。

- Query 缓存：命中高频问题 → 直接返回最终答案+来源，跳过完整 RAG 链路。
- 热门 Chunk 缓存：本地 LRU 缓存高频 chunk，降低向量库 IO。
Redis 优先；未配置 / 连接失败 → 自动降级为进程内内存缓存（带 TTL / LRU）。
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from typing import Any

from app.rag.config import RagSettings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class TwoLevelCache:
    def __init__(self, rag_settings: RagSettings):
        self.rs = rag_settings
        self._redis = self._connect_redis(rag_settings.redis_url)
        # 内存降级：query -> (expire_ts, value)；chunk -> vector/text
        self._mem_query: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._mem_chunk: OrderedDict[str, Any] = OrderedDict()

    @staticmethod
    def _connect_redis(url: str | None):
        if not url:
            return None
        try:
            import redis  # 懒加载

            client = redis.from_url(url, decode_responses=True, socket_connect_timeout=2)
            client.ping()
            logger.info("Query 缓存使用 Redis：%s", url)
            return client
        except Exception as exc:  # noqa: BLE001 - Redis 不可用则降级内存
            logger.warning("Redis 连接失败，降级内存缓存：%s", exc)
            return None

    # ---------- Query 缓存 ----------
    def get_query(self, key: str) -> dict | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(f"rag:q:{key}")
                return json.loads(raw) if raw else None
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis 读取失败：%s", exc)
                return None
        item = self._mem_query.get(key)
        if not item:
            return None
        expire, raw = item
        if expire < time.time():
            self._mem_query.pop(key, None)
            return None
        return json.loads(raw)

    def set_query(self, key: str, value: dict, ttl: int | None = None) -> None:
        ttl = ttl or self.rs.query_cache_ttl
        raw = json.dumps(value, ensure_ascii=False, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(f"rag:q:{key}", ttl, raw)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis 写入失败：%s", exc)
        self._mem_query[key] = (time.time() + ttl, raw)
        self._mem_query.move_to_end(key)
        while len(self._mem_query) > 2048:
            self._mem_query.popitem(last=False)

    # ---------- 热门 Chunk 本地缓存（LRU） ----------
    def get_chunk(self, chunk_id: str) -> Any | None:
        val = self._mem_chunk.get(chunk_id)
        if val is not None:
            self._mem_chunk.move_to_end(chunk_id)
        return val

    def set_chunk(self, chunk_id: str, value: Any) -> None:
        self._mem_chunk[chunk_id] = value
        self._mem_chunk.move_to_end(chunk_id)
        while len(self._mem_chunk) > self.rs.chunk_cache_size:
            self._mem_chunk.popitem(last=False)
