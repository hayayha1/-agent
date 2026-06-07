"""图片接口测试。"""

# 1x1 PNG（合法图片字节）
_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6360000002000154a24f5b0000000049454e44ae426082"
)


def test_ocr(client, auth_headers):
    files = {"file": ("p.png", _PNG, "image/png")}
    resp = client.post("/api/v1/vision/ocr", files=files, headers=auth_headers)
    assert resp.status_code == 200
    assert isinstance(resp.json()["text"], str)


def test_recognize(client, auth_headers):
    files = {"file": ("p.png", _PNG, "image/png")}
    resp = client.post("/api/v1/vision/recognize", files=files, headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["matched"] is True
    assert data["collectible"] is not None
    assert 0.0 < data["confidence"] <= 1.0


def test_analyze(client, auth_headers):
    files = {"file": ("p.png", _PNG, "image/png")}
    resp = client.post(
        "/api/v1/vision/analyze",
        files=files,
        data={"question": "这是什么藏品？"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"]
    assert "recognition" in data
