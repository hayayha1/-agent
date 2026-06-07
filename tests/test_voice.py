"""语音接口测试。"""
import io
import struct
import wave


def _make_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"".join(struct.pack("<h", 0) for _ in range(800)))
    return buf.getvalue()


def test_asr(client, auth_headers):
    files = {"file": ("a.wav", _make_wav(), "audio/wav")}
    resp = client.post("/api/v1/voice/asr", files=files, headers=auth_headers)
    assert resp.status_code == 200
    assert isinstance(resp.json()["text"], str)
    assert resp.json()["text"]  # 非空


def test_tts(client, auth_headers):
    resp = client.post("/api/v1/voice/tts", json={"text": "你好，数字藏品"}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/")
    assert len(resp.content) > 44  # 至少包含 WAV 头


def test_voice_chat(client, auth_headers):
    files = {"file": ("a.wav", _make_wav(), "audio/wav")}
    resp = client.post("/api/v1/voice/chat", files=files, headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["transcript"]
    assert data["answer"]
