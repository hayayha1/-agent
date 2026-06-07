"""知识图谱存储抽象与实现（Graph RAG 核心）。

- BaseGraphStore：抽象基类，定义三元组写入与子图检索接口。
- NetworkXGraphStore：默认实现，基于 NetworkX 内存图，按 tenant_id 逻辑子图隔离，
  支持本地 JSON / GraphML 持久化。NetworkX 未安装 → 工厂降级 NullGraphStore。
- Neo4jGraphStore：生产级接口骨架（Cypher）。连接失败 → 工厂自动降级 NetworkX。
- NullGraphStore：空实现，保证“图谱路停用但系统照常运行”。

可插拔+优雅降级：任一后端不可用都不会让主链路崩溃，图谱路退化为空召回。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Triplet:
    """实体-关系-实体 三元组。"""

    head: str
    relation: str
    tail: str
    props: dict[str, Any] = field(default_factory=dict)


class BaseGraphStore(ABC):
    """图谱存储抽象基类。所有方法均以 tenant_id 实现逻辑子图隔离。"""

    @abstractmethod
    def add_triplet(self, tenant_id: str, head: str, relation: str, tail: str, props: dict | None = None) -> None:
        ...

    def add_triplets(self, tenant_id: str, triplets: list[Triplet]) -> None:
        """批量写入（基于 add_triplet，子类一般无需覆盖）。"""
        for t in triplets:
            self.add_triplet(tenant_id, t.head, t.relation, t.tail, t.props)

    @abstractmethod
    def entities(self, tenant_id: str) -> list[str]:
        ...

    @abstractmethod
    def neighbors(self, tenant_id: str, entity: str, hops: int = 1) -> list[Triplet]:
        ...

    @abstractmethod
    def subgraph_text(self, tenant_id: str, seeds: list[str], hops: int = 2, limit: int = 20) -> list[str]:
        """把种子实体的 1~hop 子图文本化为若干 Context 块。"""

    @abstractmethod
    def count(self, tenant_id: str | None = None) -> int:
        ...

    # 持久化默认 no-op，子类可覆盖
    def persist(self, path: str) -> None:  # noqa: D401
        pass

    def load(self, path: str) -> None:
        pass


class NetworkXGraphStore(BaseGraphStore):
    """基于 NetworkX 的内存图谱，按租户分子图（逻辑隔离）。"""

    def __init__(self) -> None:
        import networkx as nx  # 懒加载；未安装则抛 ImportError，由工厂降级

        self._nx = nx
        self._graphs: dict[str, Any] = {}  # tenant_id -> MultiDiGraph

    # 创建图
    def _graph(self, tenant_id: str):
        g = self._graphs.get(tenant_id)
        if g is None:
            g = self._nx.MultiDiGraph()
            self._graphs[tenant_id] = g
        return g

    def add_triplet(self, tenant_id: str, head: str, relation: str, tail: str, props: dict | None = None) -> None:
        if not head or not tail:
            return
        g = self._graph(tenant_id)
        g.add_edge(head, tail, key=relation, relation=relation, **(props or {}))

    def entities(self, tenant_id: str) -> list[str]:
        g = self._graphs.get(tenant_id)
        return list(g.nodes) if g is not None else []

    def neighbors(self, tenant_id: str, entity: str, hops: int = 1) -> list[Triplet]:
        g = self._graphs.get(tenant_id)
        if g is None or entity not in g:
            return []
        return self._collect(g, [entity], hops)

    def subgraph_text(self, tenant_id: str, seeds: list[str], hops: int = 2, limit: int = 20) -> list[str]:
        g = self._graphs.get(tenant_id)
        if g is None:
            return []
        blocks: list[str] = []
        for seed in seeds:
            if seed not in g:
                continue
            trips = self._collect(g, [seed], hops)[:limit]
            if not trips:
                continue
            lines = "；".join(f"{t.head} {t.relation} {t.tail}" for t in trips)
            blocks.append(f"关于「{seed}」的关联知识：{lines}。")
        return blocks

    def count(self, tenant_id: str | None = None) -> int:
        if tenant_id is not None:
            g = self._graphs.get(tenant_id)
            return g.number_of_edges() if g is not None else 0
        return sum(g.number_of_edges() for g in self._graphs.values())

    def _collect(self, g, seeds: list[str], hops: int) -> list[Triplet]:
        """从种子做无向 BFS，收集 hops 跳内的边作为三元组。"""
        visited = set(seeds)
        frontier = set(seeds)
        seen_edges: set[tuple] = set()
        triplets: list[Triplet] = []
        for _ in range(max(1, hops)):
            nxt: set[str] = set()
            for node in frontier:
                if node not in g:
                    continue
                for _, v, key, data in g.out_edges(node, keys=True, data=True):
                    eid = (node, v, key)
                    if eid not in seen_edges:
                        seen_edges.add(eid)
                        triplets.append(Triplet(node, data.get("relation", key), v, dict(data)))
                    nxt.add(v)
                for u, _, key, data in g.in_edges(node, keys=True, data=True):
                    eid = (u, node, key)
                    if eid not in seen_edges:
                        seen_edges.add(eid)
                        triplets.append(Triplet(u, data.get("relation", key), node, dict(data)))
                    nxt.add(u)
            nxt -= visited
            visited |= nxt
            frontier = nxt
            if not frontier:
                break
        return triplets

    # ---------- 持久化 ----------
    def persist(self, path: str) -> None:
        import json

        payload = {t: self._nx.node_link_data(g) for t, g in self._graphs.items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        logger.info("图谱已持久化到 %s（%d 个租户子图）", path, len(payload))

    def load(self, path: str) -> None:
        import json
        import os

        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        self._graphs = {
            t: self._nx.node_link_graph(d, multigraph=True, directed=True) for t, d in payload.items()
        }

    def export_graphml(self, tenant_id: str, path: str) -> None:
        g = self._graphs.get(tenant_id)
        if g is not None:
            self._nx.write_graphml(g, path)


class Neo4jGraphStore(BaseGraphStore):  # pragma: no cover - 需要 Neo4j 环境
    """Neo4j 生产级实现（骨架）。连接失败由工厂捕获并降级。"""

    def __init__(self, uri: str, user: str, password: str | None):
        from neo4j import GraphDatabase  # 懒加载

        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._driver.verify_connectivity()  # 连不上立即抛 → 工厂降级 NetworkX

    def add_triplet(self, tenant_id: str, head: str, relation: str, tail: str, props: dict | None = None) -> None:
        with self._driver.session() as s:
            s.run(
                "MERGE (a:Entity {name:$h, tenant:$t}) "
                "MERGE (b:Entity {name:$tl, tenant:$t}) "
                "MERGE (a)-[r:REL {name:$r, tenant:$t}]->(b)",
                h=head, tl=tail, r=relation, t=tenant_id,
            )

    def entities(self, tenant_id: str) -> list[str]:
        with self._driver.session() as s:
            res = s.run("MATCH (n:Entity {tenant:$t}) RETURN n.name AS name", t=tenant_id)
            return [r["name"] for r in res]

    def neighbors(self, tenant_id: str, entity: str, hops: int = 1) -> list[Triplet]:
        with self._driver.session() as s:
            res = s.run(
                f"MATCH (a:Entity {{name:$e, tenant:$t}})-[r:REL*1..{hops}]-(b:Entity) "
                "RETURN a.name AS h, b.name AS tl, r AS rels LIMIT 100",
                e=entity, t=tenant_id,
            )
            out: list[Triplet] = []
            for rec in res:
                out.append(Triplet(rec["h"], "相关", rec["tl"]))
            return out

    def subgraph_text(self, tenant_id: str, seeds: list[str], hops: int = 2, limit: int = 20) -> list[str]:
        blocks: list[str] = []
        for seed in seeds:
            trips = self.neighbors(tenant_id, seed, hops)[:limit]
            if trips:
                lines = "；".join(f"{t.head} {t.relation} {t.tail}" for t in trips)
                blocks.append(f"关于「{seed}」的关联知识：{lines}。")
        return blocks

    def count(self, tenant_id: str | None = None) -> int:
        with self._driver.session() as s:
            if tenant_id is not None:
                res = s.run("MATCH (:Entity {tenant:$t})-[r:REL]->() RETURN count(r) AS c", t=tenant_id)
            else:
                res = s.run("MATCH ()-[r:REL]->() RETURN count(r) AS c")
            return int(res.single()["c"])

    def close(self) -> None:
        self._driver.close()


class NullGraphStore(BaseGraphStore):
    """空实现：图谱不可用时的兜底，所有操作无副作用、检索返回空。"""

    def add_triplet(self, tenant_id, head, relation, tail, props=None):
        return None

    def entities(self, tenant_id):
        return []

    def neighbors(self, tenant_id, entity, hops=1):
        return []

    def subgraph_text(self, tenant_id, seeds, hops=2, limit=20):
        return []

    def count(self, tenant_id=None):
        return 0


def build_graph_store(rag_settings: Any) -> BaseGraphStore:
    """图谱存储工厂：按配置选择后端，逐级优雅降级。

    neo4j（连不上）→ networkx（未装）→ null（图谱路停用，系统照常运行）。
    """
    if not getattr(rag_settings, "graph_enabled", True):
        return NullGraphStore()
    backend = (getattr(rag_settings, "graph_backend", "networkx") or "networkx").lower()
    if backend == "neo4j":
        try:
            return Neo4jGraphStore(rag_settings.neo4j_uri, rag_settings.neo4j_user, rag_settings.neo4j_password)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4j 连接失败，降级 NetworkX 内存图谱：%s", exc)
    try:
        store = NetworkXGraphStore()
        if getattr(rag_settings, "graph_persist_path", None):
            try:
                store.load(rag_settings.graph_persist_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("图谱持久化文件加载失败，使用空图：%s", exc)
        return store
    except Exception as exc:  # noqa: BLE001 - networkx 未安装
        logger.warning("NetworkX 不可用，降级 NullGraphStore（图谱路停用）：%s", exc)
        return NullGraphStore()
