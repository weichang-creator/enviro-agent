"""Tests for ConversationMemory."""

import pytest

from enviro_agent.memory.conversation import ConversationMemory


class TestConversationMemory:
    async def test_add_and_get_history(self):
        memory = ConversationMemory(window_size=10)
        await memory.add_message("user", "Hello")
        await memory.add_message("assistant", "Hi there!")
        history = memory.get_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["content"] == "Hi there!"

    async def test_sliding_window_evicts_old(self):
        memory = ConversationMemory(window_size=3)
        for i in range(5):
            await memory.add_message("user", f"msg {i}")
        history = memory.get_history()
        assert len(history) == 3
        assert history[0]["content"] == "msg 2"

    async def test_store_and_search(self):
        memory = ConversationMemory()
        await memory.store("key1", "Paris climate agreement targets", {"tag": "policy"})
        await memory.store("key2", "Beijing PM2.5 data 2023")
        results = await memory.search("Beijing")
        assert len(results) == 1
        assert results[0].key == "key2"

    async def test_forget_removes_entry(self):
        memory = ConversationMemory()
        await memory.store("temp", "temporary data")
        assert len(await memory.search("temporary")) == 1
        await memory.forget("temp")
        assert len(await memory.search("temporary")) == 0

    async def test_clear_all(self):
        memory = ConversationMemory()
        await memory.store("a", "data a")
        await memory.add_message("user", "hi")
        await memory.clear()
        assert len(memory.get_history()) == 0
        assert len(await memory.search("data")) == 0

    async def test_bulk_add_messages(self):
        memory = ConversationMemory()
        msgs = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
        ]
        await memory.add_messages(msgs)
        assert len(memory.get_history()) == 2
