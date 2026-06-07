"""离线 Mock LLM 客户端。

在未配置 OPENAI_API_KEY 时启用，使用确定性的关键词路由模拟 Function Calling，
并基于工具返回结果合成自然语言回答。保证项目在无外网/无密钥时完全可运行、可测试。

策略：
  1. 若最后一条消息是工具结果(role=tool) -> 汇总工具 summary 生成最终回答。
  2. 否则根据用户问题关键词，选择一个工具发起调用。
  3. 无匹配工具时直接给出兜底回答。
"""
from __future__ import annotations

import json
from typing import Any

from app.llm.base import LLMClient, LLMResponse, ToolCall

# 关键词 -> 工具名 路由表（按优先级从上到下匹配）
_ROUTES: list[tuple[tuple[str, ...], str]] = [
    # 个人资产优先（含"我的"，避免被"藏品"等通用词抢路由）
    (("我的资产", "我持有", "我的藏品", "我的钱包", "我的收藏", "持仓", "我有哪些"), "get_user_assets"),
    (("价格", "多少钱", "市值", "报价", "现价", "price", "市场价"), "get_market_price"),
    (("成交", "交易记录", "买卖记录", "历史交易", "trade", "transaction"), "get_trade_history"),
    (("推荐", "有什么好", "热门", "recommend", "值得买", "值得入"), "recommend_collectibles"),
    # 浏览/列举类（泛化提问）—— 必须在"查具体藏品"之前
    (
        ("都有什么", "有哪些", "有什么藏品", "藏品列表", "全部藏品", "所有藏品", "列出",
         "逛一逛", "逛逛", "看看有什么", "展示藏品", "都有哪些"),
        "list_collectibles",
    ),
    (("收藏", "关注", "favorite", "加入收藏"), "favorite_collectible"),
    (("分享", "share", "转发"), "share_collectible"),
    (("活动", "公告", "空投", "event", "促销", "618"), "get_events"),
    (("规则", "平台", "如何", "怎么", "为什么", "是什么", "faq", "退款", "手续费", "实名", "转赠"), "search_knowledge"),
    # 查具体藏品详情（兜底会列出清单引导）
    (("藏品", "介绍", "详情", "信息", "作者", "创作者", "稀有度"), "get_collectible_info"),
]


class MockLLMClient(LLMClient):
    # 标识：供 RAG 改写/提取/生成等模块判断是否为离线 Mock，从而走降级逻辑而非调用“假回答”。
    is_mock = True

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        last = messages[-1] if messages else {"role": "user", "content": ""}

        # 阶段二：已有工具结果 -> 合成最终回答
        if last.get("role") == "tool":
            return LLMResponse(content=self._compose_answer(messages))

        user_text = self._last_user_text(messages)

        # 阶段一：根据问题路由到工具
        if tools:
            tool_name = self._route(user_text, {t["function"]["name"] for t in tools})
            if tool_name:
                return LLMResponse(tool_calls=[ToolCall(name=tool_name, arguments=self._build_args(tool_name, user_text))])

        # 兜底：无工具或无匹配
        return LLMResponse(content=self._fallback(user_text))

    def vision(self, prompt: str, image_b64: str, mime: str = "image/png") -> str:
        return (
            "【离线视觉占位】未配置多模态模型，无法进行深度图像理解。"
            "已基于 OCR 与藏品识别给出结构化信息，建议配置 OPENAI_API_KEY 获得更佳效果。"
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _last_user_text(messages: list[dict[str, Any]]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):  # 多模态内容
                    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
                return content or ""
        return ""

    @staticmethod
    def _route(text: str, available: set[str]) -> str | None:
        lowered = text.lower()
        for keywords, tool in _ROUTES:
            if tool not in available:
                continue
            if any(kw.lower() in lowered for kw in keywords):
                return tool
        return None

    @staticmethod
    def _build_args(tool_name: str, user_text: str) -> dict[str, Any]:
        # 统一把用户原文作为 query 传给工具，由工具内部做模糊匹配/检索。
        if tool_name == "get_user_assets":
            return {}
        if tool_name == "share_collectible":
            channel = "wechat" if "微信" in user_text else ("weibo" if "微博" in user_text else "link")
            return {"query": user_text, "channel": channel}
        return {"query": user_text}

    @staticmethod
    def _compose_answer(messages: list[dict[str, Any]]) -> str:
        """收集自上一条 user 之后的全部工具结果，拼装回答。"""
        summaries: list[str] = []
        for msg in reversed(messages):
            if msg.get("role") == "user":
                break
            if msg.get("role") == "tool":
                try:
                    payload = json.loads(msg.get("content", "{}"))
                    summary = payload.get("summary")
                    if summary:
                        summaries.append(summary)
                except (json.JSONDecodeError, AttributeError):
                    continue
        summaries.reverse()
        if not summaries:
            return "抱歉，我暂时没有查询到相关信息，请换个问法或稍后再试。"
        if len(summaries) == 1:
            return summaries[0]
        return "为你整理如下：\n\n" + "\n\n".join(f"· {s}" for s in summaries)

    @staticmethod
    def _fallback(user_text: str) -> str:
        return (
            "你好，我是数字藏品智能助手 🤖。我可以帮你查询藏品信息、市场价格、历史交易、"
            "平台活动与规则，也能为你推荐藏品、查询资产以及收藏/分享。请问需要什么帮助？"
        )
