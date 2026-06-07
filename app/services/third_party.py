"""第三方市场数据 API 客户端。

封装外部行情服务调用。未配置 market_api_key 时降级为本地估算，保证可运行。
"""
from __future__ import annotations

from typing import Any

import httpx

from app.config import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class MarketDataClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.base = settings.market_api_base.rstrip("/")
        self.api_key = settings.market_api_key

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def get_realtime_price(self, collectible_name: str, fallback_price: float) -> dict[str, Any]:
        """获取实时行情；外部不可用时返回基于 fallback 的估算。"""
        if not self.enabled:
            return self._mock_price(collectible_name, fallback_price)
        try:
            resp = httpx.get(
                f"{self.base}/v1/price",
                params={"name": collectible_name},
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=5.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # pragma: no cover - 外部网络
            logger.warning("第三方行情接口调用失败，降级为本地估算: %s", exc)
            return self._mock_price(collectible_name, fallback_price)

    @staticmethod
    def _mock_price(name: str, fallback_price: float) -> dict[str, Any]:
        # 基于名称哈希产生稳定的小幅波动，模拟实时行情。
        seed = sum(ord(c) for c in name)
        change_pct = ((seed % 21) - 10) / 100.0  # -10% ~ +10%
        last = round(fallback_price * (1 + change_pct), 2)
        return {
            "name": name,
            "last_price": last,
            "change_pct": round(change_pct * 100, 2),
            "currency": "CNY",
            "source": "local-estimate",
        }
