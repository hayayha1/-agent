"""多轮对话记忆。

按 session_id 维护对话历史，仅保留最近 N 轮（user/assistant）。
默认内存实现；生产可替换为 Redis / 数据库（实现相同接口即可）。
"""
from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str


class ConversationMemory:
    """单会话的对话记忆。"""

    def __init__(self, max_turns: int = 12):
        self.max_turns = max_turns
        self._turns: list[Turn] = []

    def add(self, role: str, content: str) -> None:
        self._turns.append(Turn(role=role, content=content))
        # 保留最近 max_turns 条（user+assistant 合计）
        if len(self._turns) > self.max_turns:
            self._turns = self._turns[-self.max_turns :]

    def to_messages(self) -> list[dict[str, Any]]:
        return [{"role": t.role, "content": t.content} for t in self._turns]

    def clear(self) -> None:
        self._turns.clear()


class MemoryStore:
    """线程安全的多会话记忆存储。"""

    def __init__(self, max_turns: int = 12):
        self.max_turns = max_turns
        self._lock = threading.Lock()
        self._sessions: dict[str, ConversationMemory] = defaultdict(lambda: ConversationMemory(max_turns))

    def get(self, session_id: str) -> ConversationMemory:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = ConversationMemory(self.max_turns)
            return self._sessions[session_id]

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
