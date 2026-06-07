"""知识库种子语料：FAQ、平台规则、公告。

生产中应从 CMS / 文档系统同步；此处内置示例语料用于 RAG 问答演示。
"""
from __future__ import annotations

from app.rag.vector_store import Document

# 每条 = 一个知识块（已是较小粒度，无需再切分）
SEED_KNOWLEDGE: list[Document] = [
    Document(
        id="rule-purchase",
        text="购买规则：用户需完成实名认证后方可购买数字藏品。每个藏品限购数量以详情页为准，"
        "支付成功后藏品将自动发放至用户钱包，区块链上链通常在 5 分钟内完成。",
        metadata={"category": "rule", "title": "购买规则"},
    ),
    Document(
        id="rule-transfer",
        text="转赠规则：数字藏品在购买满 180 天后可发起转赠，受赠方需为已实名认证用户。"
        "平台不支持二级市场买卖，仅支持非营利性转赠，严禁炒作。",
        metadata={"category": "rule", "title": "转赠规则"},
    ),
    Document(
        id="rule-fee",
        text="手续费规则：平台对一级市场首次发售不收取额外手续费；转赠功能免手续费。"
        "充值与提现可能产生第三方支付通道费，具体以结算页提示为准。",
        metadata={"category": "rule", "title": "手续费规则"},
    ),
    Document(
        id="rule-refund",
        text="退款规则：数字藏品为虚拟商品，一经售出原则上不支持退款。"
        "若因平台技术故障导致重复扣款或发放失败，可在 7 天内提交工单申请退款。",
        metadata={"category": "rule", "title": "退款规则"},
    ),
    Document(
        id="faq-what-is-nft",
        text="什么是数字藏品？数字藏品是基于区块链技术生成的唯一数字凭证，对应特定的数字作品"
        "（如绘画、音乐、3D 模型）。每份藏品都有唯一编号与链上记录，不可篡改、可永久溯源。",
        metadata={"category": "faq", "title": "数字藏品是什么"},
    ),
    Document(
        id="faq-wallet",
        text="如何查看我的藏品？登录 App 后进入「我的-数字钱包」即可查看持有的全部藏品、"
        "购买时间与当前估值。也可以直接问智能助手「我的资产有哪些」。",
        metadata={"category": "faq", "title": "如何查看藏品"},
    ),
    Document(
        id="faq-realname",
        text="如何完成实名认证？进入「我的-账户安全-实名认证」，按提示填写真实姓名与身份证号，"
        "并完成人脸识别即可。实名认证是购买与转赠的前置条件。",
        metadata={"category": "faq", "title": "实名认证流程"},
    ),
    Document(
        id="faq-rarity",
        text="稀有度说明：平台藏品稀有度分为普通、稀有、史诗、传说四个等级，"
        "等级越高发行量通常越少，收藏价值与市场关注度也越高。",
        metadata={"category": "faq", "title": "稀有度说明"},
    ),
    Document(
        id="announce-618",
        text="公告：618 数字藏品狂欢节正在进行，活动期间购买任意藏品享 9 折优惠，"
        "并有机会抽取限量空投，活动持续 10 天。",
        metadata={"category": "announcement", "title": "618 狂欢节公告"},
    ),
    Document(
        id="announce-security",
        text="安全提示：平台工作人员不会以任何理由索要您的账户密码、验证码或私钥。"
        "请勿点击不明链接，谨防诈骗。如遇异常请通过官方客服反馈。",
        metadata={"category": "announcement", "title": "安全提示"},
    ),
]
