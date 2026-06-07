"""示例调用脚本：演示文本对话、语音、图片接口。

前提：已启动服务 `uvicorn app.main:app`（默认 http://127.0.0.1:8000）。
用法：python -m scripts.demo_client
"""
from __future__ import annotations

import io
import struct
import wave

import httpx

BASE = "http://127.0.0.1:8000/api/v1"
TOKEN = "demo-user-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def _make_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"".join(struct.pack("<h", 0) for _ in range(1600)))
    return buf.getvalue()


def _make_png() -> bytes:
    # 1x1 透明 PNG
    return bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
        "890000000a49444154789c6360000002000154a24f5b0000000049454e44ae426082"
    )


def main() -> None:
    with httpx.Client(timeout=30) as client:
        # 1) 文本多轮对话
        print("== 文本对话 ==")
        r = client.post(f"{BASE}/chat", json={"message": "星空漫游者现在多少钱？"}, headers=HEADERS)
        data = r.json()
        sid = data["session_id"]
        print("Q1: 星空漫游者现在多少钱？")
        print("A1:", data["answer"])

        r = client.post(
            f"{BASE}/chat",
            json={"message": "星空漫游者的历史成交记录呢？", "session_id": sid},
            headers=HEADERS,
        )
        print("Q2: 星空漫游者的历史成交记录呢？（同一会话，多轮记忆）")
        print("A2:", r.json()["answer"])

        r = client.post(f"{BASE}/chat", json={"message": "平台的退款规则是什么？"}, headers=HEADERS)
        print("Q3: 退款规则？（RAG）")
        print("A3:", r.json()["answer"])

        # 2) 语音对话
        print("\n== 语音对话 (ASR -> Agent) ==")
        files = {"file": ("demo.wav", _make_wav(), "audio/wav")}
        r = client.post(f"{BASE}/voice/chat", files=files, data={"session_id": sid}, headers=HEADERS)
        vc = r.json()
        print("识别文本:", vc["transcript"])
        print("回答:", vc["answer"])

        # 3) TTS
        print("\n== TTS ==")
        r = client.post(f"{BASE}/voice/tts", json={"text": "欢迎使用数字藏品助手"}, headers=HEADERS)
        print("TTS 返回音频字节数:", len(r.content), "MIME:", r.headers.get("content-type"))

        # 4) 图片识别 + 综合理解
        print("\n== 图片识别 ==")
        files = {"file": ("demo.png", _make_png(), "image/png")}
        r = client.post(f"{BASE}/vision/recognize", files=files, headers=HEADERS)
        print(r.json()["summary"])

        files = {"file": ("demo.png", _make_png(), "image/png")}
        r = client.post(f"{BASE}/vision/analyze", files=files, data={"question": "这是什么藏品？"}, headers=HEADERS)
        print("综合理解:", r.json()["answer"])


if __name__ == "__main__":
    main()
