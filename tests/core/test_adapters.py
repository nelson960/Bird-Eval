"""Unit tests for model adapters."""
from __future__ import annotations

import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

# Mock google.generativeai in sys.modules to prevent ModuleNotFoundError when not installed
mock_genai_module = MagicMock()
sys.modules["google.generativeai"] = mock_genai_module

from bird.core.adapters import (
    get_model_adapter,
    BaseAdapter,
    OpenAIAdapter,
    AnthropicAdapter,
    GeminiAdapter,
    OllamaAdapter,
)


@pytest.mark.asyncio
async def test_mock_fallback_adapter():
    """Test get_model_adapter returns mock adapter when provider is unknown."""
    adapter = get_model_adapter("unknown_provider", "some_model")
    assert isinstance(adapter, BaseAdapter)
    
    response = await adapter.generate_response("hello")
    assert "Mock response for model 'some_model'" in response


@pytest.mark.asyncio
async def test_openai_adapter_mock_response(monkeypatch):
    """Test OpenAIAdapter mock fallback when API key is missing."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    adapter = OpenAIAdapter("gpt-4o")
    response = await adapter.generate_response("hello")
    assert "OPENAI_API_KEY env var not set" in response


@pytest.mark.asyncio
async def test_openai_adapter_success(monkeypatch):
    """Test OpenAIAdapter success when API key is set."""
    monkeypatch.setenv("OPENAI_API_KEY", "fake_key")
    adapter = OpenAIAdapter("gpt-4o")
    
    mock_choice = MagicMock()
    mock_choice.message.content = "OpenAI test reply"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    
    with patch("openai.resources.chat.completions.AsyncCompletions.create", new_callable=AsyncMock) as mock_create:
        mock_create.return_value = mock_response
        reply = await adapter.generate_response("hello", system_prompt="be nice")
        assert reply == "OpenAI test reply"
        mock_create.assert_called_once()
        args, kwargs = mock_create.call_args
        assert kwargs["model"] == "gpt-4o"
        assert kwargs["messages"] == [
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": "hello"}
        ]


@pytest.mark.asyncio
async def test_anthropic_adapter_mock_response(monkeypatch):
    """Test AnthropicAdapter mock fallback when API key is missing."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    adapter = AnthropicAdapter("claude-3")
    response = await adapter.generate_response("hello")
    assert "ANTHROPIC_API_KEY env var not set" in response


@pytest.mark.asyncio
async def test_anthropic_adapter_success(monkeypatch):
    """Test AnthropicAdapter success when API key is set."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake_key")
    adapter = AnthropicAdapter("claude-3")
    
    mock_block = MagicMock()
    mock_block.text = "Anthropic test reply"
    mock_response = MagicMock()
    mock_response.content = [mock_block]
    
    with patch("anthropic.resources.messages.AsyncMessages.create", new_callable=AsyncMock) as mock_create:
        mock_create.return_value = mock_response
        reply = await adapter.generate_response("hello", system_prompt="be nice")
        assert reply == "Anthropic test reply"
        mock_create.assert_called_once()
        args, kwargs = mock_create.call_args
        assert kwargs["model"] == "claude-3"
        assert kwargs["system"] == "be nice"
        assert kwargs["messages"] == [{"role": "user", "content": "hello"}]


@pytest.mark.asyncio
async def test_gemini_adapter_mock_response(monkeypatch):
    """Test GeminiAdapter mock fallback when API key is missing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    adapter = GeminiAdapter("gemini-1.5")
    response = await adapter.generate_response("hello")
    assert "GEMINI_API_KEY/GOOGLE_API_KEY env var not set" in response


@pytest.mark.asyncio
async def test_gemini_adapter_success(monkeypatch):
    """Test GeminiAdapter success when API key is set."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake_key")
    adapter = GeminiAdapter("gemini-1.5")
    
    mock_model_instance = mock_genai_module.GenerativeModel.return_value
    mock_model_instance.generate_content_async = AsyncMock()
    mock_response = MagicMock()
    mock_response.text = "Gemini test reply"
    mock_model_instance.generate_content_async.return_value = mock_response
    
    reply = await adapter.generate_response("hello", system_prompt="be nice")
    assert reply == "Gemini test reply"
    mock_genai_module.GenerativeModel.assert_called_once_with(
        model_name="gemini-1.5",
        system_instruction="be nice"
    )
    mock_model_instance.generate_content_async.assert_called_once()


@pytest.mark.asyncio
async def test_ollama_adapter(monkeypatch):
    """Test OllamaAdapter invoking HTTP mock."""
    adapter = OllamaAdapter("llama3")
    assert adapter.model_id == "llama3"
    
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"message": {"content": "Ollama test reply"}}
    
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp
        reply = await adapter.generate_response("hello", system_prompt="be nice")
        assert reply == "Ollama test reply"
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        payload = kwargs["json"]
        assert payload["model"] == "llama3"
        assert payload["messages"] == [
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": "hello"}
        ]
