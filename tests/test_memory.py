"""对话记忆单元测试。"""
from app.agent.memory import MemoryStore


def test_memory_add_and_retrieve():
    store = MemoryStore(max_turns=4)
    mem = store.get("s1")
    mem.add("user", "你好")
    mem.add("assistant", "你好，有什么可以帮你？")
    msgs = store.get("s1").to_messages()
    assert len(msgs) == 2
    assert msgs[0] == {"role": "user", "content": "你好"}


def test_memory_max_turns_truncation():
    store = MemoryStore(max_turns=2)
    mem = store.get("s2")
    for i in range(5):
        mem.add("user", f"msg{i}")
    msgs = store.get("s2").to_messages()
    assert len(msgs) == 2
    assert msgs[-1]["content"] == "msg4"


def test_memory_sessions_isolated():
    store = MemoryStore()
    store.get("a").add("user", "A")
    store.get("b").add("user", "B")
    assert store.get("a").to_messages()[0]["content"] == "A"
    assert store.get("b").to_messages()[0]["content"] == "B"


def test_memory_reset():
    store = MemoryStore()
    store.get("x").add("user", "hi")
    store.reset("x")
    assert store.get("x").to_messages() == []
