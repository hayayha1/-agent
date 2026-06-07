def test_chat_requires_auth(client):
    resp = client.post("/api/v1/chat", json={"message": "你好"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "auth_error"


def test_chat_invalid_token(client):
    resp = client.post(
        "/api/v1/chat",
        json={"message": "你好"},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert resp.status_code == 401


def test_chat_with_valid_token(client, auth_headers):
    resp = client.post("/api/v1/chat", json={"message": "你好"}, headers=auth_headers)
    assert resp.status_code == 200
    assert "answer" in resp.json()
