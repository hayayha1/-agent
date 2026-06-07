"""聊天 / Function Calling / 多轮记忆 端到端测试。"""


def _tool_names(data):
    return {t["name"] for t in data.get("tool_trace", [])}


def test_chat_market_price_triggers_tool(client, auth_headers):
    resp = client.post(
        "/api/v1/chat",
        json={"message": "星空漫游者现在价格多少？"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "get_market_price" in _tool_names(data)
    assert "星空漫游者" in data["answer"]


def test_chat_knowledge_rag(client, auth_headers):
    resp = client.post(
        "/api/v1/chat",
        json={"message": "平台的退款规则是什么？"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "search_knowledge" in _tool_names(data)
    assert "退款" in data["answer"]


def test_chat_recommend(client, auth_headers):
    resp = client.post(
        "/api/v1/chat",
        json={"message": "给我推荐几款热门数字藏品"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert "recommend_collectibles" in _tool_names(resp.json())


def test_chat_user_assets(client, auth_headers):
    resp = client.post(
        "/api/v1/chat",
        json={"message": "我的资产有哪些？"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "get_user_assets" in _tool_names(data)


def test_multi_turn_memory(client, auth_headers):
    # 第一轮
    r1 = client.post(
        "/api/v1/chat",
        json={"message": "敦煌飞天的价格是多少？"},
        headers=auth_headers,
    )
    sid = r1.json()["session_id"]
    # 第二轮（同 session）
    client.post(
        "/api/v1/chat",
        json={"message": "敦煌飞天的历史成交记录呢？", "session_id": sid},
        headers=auth_headers,
    )
    # 校验历史记忆累计了两轮（4 条消息）
    hist = client.get(f"/api/v1/chat/{sid}/history", headers=auth_headers)
    assert hist.status_code == 200
    messages = hist.json()["messages"]
    assert len(messages) == 4
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"


def test_reset_session(client, auth_headers):
    r = client.post("/api/v1/chat", json={"message": "你好"}, headers=auth_headers)
    sid = r.json()["session_id"]
    client.delete(f"/api/v1/chat/{sid}", headers=auth_headers)
    hist = client.get(f"/api/v1/chat/{sid}/history", headers=auth_headers)
    assert hist.json()["messages"] == []
