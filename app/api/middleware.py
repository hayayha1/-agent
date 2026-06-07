"""接口治理中间件：按租户对 RAG 接口做 QPS 限流。

内存滑动窗口（单实例）；生产多实例可换 Redis 计数。
仅作用于 RAG 接口前缀，不影响其它接口。
"""
from __future__ import annotations

import time
from collections import defaultdict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.rag.config import get_rag_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, prefix: str = "/api/v1/rag"):
        super().__init__(app)
        self.prefix = prefix
        self._buckets: dict[tuple[str, int], int] = defaultdict(int)

    async def dispatch(self, request, call_next):
        rs = get_rag_settings()
        if rs.rate_limit_enabled and request.url.path.startswith(self.prefix):
            # 限流 key：优先租户头，其次令牌，最后匿名
            key = (
                request.headers.get("x-tenant-id")
                or request.headers.get("authorization")
                or "anon"
            )
            now = int(time.time())
            self._buckets[(key, now)] += 1
            # 清理过期窗口，避免内存膨胀
            for k in [k for k in self._buckets if k[1] < now - 1]:
                self._buckets.pop(k, None)
            if self._buckets[(key, now)] > rs.qps_limit:
                logger.warning("限流触发：key=%s qps>%d", key[:16], rs.qps_limit)
                return JSONResponse(
                    status_code=429,
                    content={"error": {"code": "RAG_RATE_LIMIT", "message": "请求过于频繁，请稍后再试"}},
                )
        return await call_next(request)
