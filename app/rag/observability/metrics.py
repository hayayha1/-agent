"""Prometheus 指标。

prometheus_client 未安装时降级为 no-op，render_metrics 返回占位文本，
保证 /metrics 端点不报错、系统照常运行。
"""
from __future__ import annotations

from app.utils.logging import get_logger

logger = get_logger(__name__)

try:  # 真实 Prometheus 指标
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

    _ENABLED = True
    RAG_REQUESTS = Counter("rag_requests_total", "RAG 查询总数", ["tenant", "refused"])
    RAG_LATENCY = Histogram("rag_latency_seconds", "RAG 查询时延（秒）", ["tenant"])
    RAG_ROUTE_HITS = Counter("rag_route_hits_total", "各召回路命中次数", ["route"])
    RAG_ERRORS = Counter("rag_errors_total", "RAG 异常计数", ["stage"])
except Exception:  # noqa: BLE001 - 未安装则 no-op 降级
    _ENABLED = False

    class _NoopMetric:
        def labels(self, *a, **k):
            return self

        def inc(self, *a, **k):
            return None

        def observe(self, *a, **k):
            return None

    RAG_REQUESTS = RAG_LATENCY = RAG_ROUTE_HITS = RAG_ERRORS = _NoopMetric()
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"


def is_enabled() -> bool:
    return _ENABLED


def render_metrics() -> tuple[bytes, str]:
    """供 /metrics 端点输出。"""
    if _ENABLED:
        return generate_latest(), CONTENT_TYPE_LATEST
    return b"# prometheus_client not installed\n", CONTENT_TYPE_LATEST


def observe_query(tenant: str, refused: bool, latency_s: float, routes: list[str]) -> None:
    try:
        RAG_REQUESTS.labels(tenant=tenant, refused=str(refused).lower()).inc()
        RAG_LATENCY.labels(tenant=tenant).observe(latency_s)
        for r in routes:
            RAG_ROUTE_HITS.labels(route=r).inc()
    except Exception:  # noqa: BLE001 - 指标不应影响主流程
        pass
