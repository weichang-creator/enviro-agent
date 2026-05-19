"""Tests for thinking router."""

from enviro_agent.cognition.thinking_router import ThinkingRouter


class TestThinkingRouter:
    def test_fast_for_simple_query(self):
        router = ThinkingRouter()
        model = router.classify("hello")
        assert model == "deepseek-chat"

    def test_slow_for_keyword_analyze(self):
        router = ThinkingRouter()
        model = router.classify("analyze the carbon data")
        assert model == "deepseek-reasoner"

    def test_slow_for_keyword_research(self):
        router = ThinkingRouter()
        model = router.classify("research climate patterns")
        assert model == "deepseek-reasoner"

    def test_slow_for_long_query(self):
        router = ThinkingRouter()
        long_query = "Please help me " * 100
        model = router.classify(long_query)
        assert model == "deepseek-reasoner"
