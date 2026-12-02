"""Regression tests: real-data mode must never silently use demo POIs."""
import pytest
from server import searcher

@pytest.fixture(autouse=True)
def no_live_amap(monkeypatch):
    monkeypatch.setattr(searcher, "AMAP_KEY", "")

@pytest.mark.asyncio
async def test_real_mode_without_keys_returns_empty(monkeypatch):
    monkeypatch.setattr(searcher, "MOCK_MODE", False)
    monkeypatch.setattr(searcher, "BOCHA_API_KEY", "")
    monkeypatch.setattr(searcher, "TAVILY_API_KEY", "")
    result = await searcher.search_pois("成都", "attraction")
    assert result == []

@pytest.mark.asyncio
async def test_no_cross_city_demo_fallback(monkeypatch):
    monkeypatch.setattr(searcher, "MOCK_MODE", False)
    monkeypatch.setattr(searcher, "BOCHA_API_KEY", "")
    monkeypatch.setattr(searcher, "TAVILY_API_KEY", "")
    assert await searcher.search_pois("不存在的城市", "attraction") == []

@pytest.mark.asyncio
async def test_real_mode_search_failure_returns_empty(monkeypatch):
    monkeypatch.setattr(searcher, "MOCK_MODE", False)
    monkeypatch.setattr(searcher, "BOCHA_API_KEY", "fake-key")
    monkeypatch.setattr(searcher, "TAVILY_API_KEY", "")
    async def fail(query):
        raise RuntimeError("service unavailable")
    monkeypatch.setattr(searcher, "_bocha_search", fail)
    monkeypatch.setattr(searcher, "search_mock", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("demo fallback used")))
    result = await searcher.search_pois("成都", "attraction")
    assert result == []

@pytest.mark.asyncio
async def test_mock_mode_still_uses_demo_data(monkeypatch):
    expected = [{"title": "示例景点"}]
    monkeypatch.setattr(searcher, "MOCK_MODE", True)
    monkeypatch.setattr(searcher, "search_mock", lambda *a, **kw: expected)
    assert await searcher.search_pois("成都", "attraction") == expected
