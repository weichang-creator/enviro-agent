"""Tests for token counter."""

from enviro_agent.cognition.token_counter import (
    count_tokens,
    budget_left,
    should_compress,
)


class TestCountTokens:
    def test_empty_messages(self):
        assert count_tokens([]) == 1

    def test_estimates_from_content(self):
        msgs = [{"role": "user", "content": "Hello, how are you today?"}]
        tokens = count_tokens(msgs)
        assert tokens > 0

    def test_multiple_messages(self):
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        tokens = count_tokens(msgs)
        assert tokens > 0


class TestBudgetLeft:
    def test_full_budget_initially(self):
        msgs = [{"role": "user", "content": "Hi"}]
        remaining = budget_left(msgs, max_tokens=4096)
        assert remaining > 4000

    def test_zero_when_exceeded(self):
        msgs = [{"role": "user", "content": "x" * 20000}]
        remaining = budget_left(msgs, max_tokens=4096)
        assert remaining == 0


class TestShouldCompress:
    def test_no_compress_when_low_usage(self):
        msgs = [{"role": "user", "content": "Hi"}]
        assert not should_compress(msgs, threshold_ratio=0.8, max_tokens=4096)

    def test_compress_when_high_usage(self):
        msgs = [{"role": "user", "content": "x" * 40000}]
        assert should_compress(msgs, threshold_ratio=0.8, max_tokens=4096)
