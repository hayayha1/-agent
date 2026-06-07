def test_health(client):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    # 测试环境强制使用 mock / local
    assert data["llm"] == "mock"
    assert data["embedding"] == "local"


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["api_prefix"] == "/api/v1"
