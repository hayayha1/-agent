"""构建并返回包含全部工具的注册表。"""
from __future__ import annotations

from app.agent.tools.asset import (
    FavoriteCollectibleTool,
    GetUserAssetsTool,
    ShareCollectibleTool,
)
from app.agent.tools.base import ToolRegistry
from app.agent.tools.collectible import (
    GetCollectibleInfoTool,
    ListCollectiblesTool,
    RecommendCollectiblesTool,
)
from app.agent.tools.event import GetEventsTool
from app.agent.tools.knowledge import SearchKnowledgeTool
from app.agent.tools.market import GetMarketPriceTool, GetTradeHistoryTool


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (
        ListCollectiblesTool(),
        GetCollectibleInfoTool(),
        RecommendCollectiblesTool(),
        GetMarketPriceTool(),
        GetTradeHistoryTool(),
        GetUserAssetsTool(),
        FavoriteCollectibleTool(),
        ShareCollectibleTool(),
        GetEventsTool(),
        SearchKnowledgeTool(),
    ):
        registry.register(tool)
    return registry
