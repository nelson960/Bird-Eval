"""Model client adapters.

Provides a unified interface for invoking models from OpenAI, Anthropic, Google,
and local Ollama services.
"""
from __future__ import annotations

import os
from typing import Any


class BaseAdapter:
    """Base model adapter interface."""

    async def generate_response(self, prompt: str, system_prompt: str | None = None, **kwargs) -> str:
        """Call the underlying API to generate a response string."""
        raise NotImplementedError()


class OpenAIAdapter(BaseAdapter):
    """Adapter for OpenAI ChatCompletion API."""

    def __init__(self, model_id: str = "gpt-4o"):
        self.model_id = model_id

    async def generate_response(self, prompt: str, system_prompt: str | None = None, **kwargs) -> str:
        from openai import AsyncOpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return f"Mock response for {self.model_id}: OPENAI_API_KEY env var not set."
            
        client = AsyncOpenAI(api_key=api_key)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            temperature=kwargs.get("temperature", 0.0),
            max_tokens=kwargs.get("max_tokens", 1000)
        )
        return response.choices[0].message.content or ""


class AnthropicAdapter(BaseAdapter):
    """Adapter for Anthropic Messages API."""

    def __init__(self, model_id: str = "claude-3-5-sonnet-20241022"):
        self.model_id = model_id

    async def generate_response(self, prompt: str, system_prompt: str | None = None, **kwargs) -> str:
        from anthropic import AsyncAnthropic
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return f"Mock response for {self.model_id}: ANTHROPIC_API_KEY env var not set."

        client = AsyncAnthropic(api_key=api_key)
        response = await client.messages.create(
            model=self.model_id,
            max_tokens=kwargs.get("max_tokens", 1000),
            system=system_prompt or "",
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.0)
        )
        # Parse output content block
        return response.content[0].text if response.content else ""


class GeminiAdapter(BaseAdapter):
    """Adapter for Google Gemini API."""

    def __init__(self, model_id: str = "gemini-1.5-pro"):
        self.model_id = model_id

    async def generate_response(self, prompt: str, system_prompt: str | None = None, **kwargs) -> str:
        import google.generativeai as genai
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return f"Mock response for {self.model_id}: GEMINI_API_KEY/GOOGLE_API_KEY env var not set."

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=self.model_id,
            system_instruction=system_prompt
        )
        # Call generate_content (blocking by default, run in thread pool or use async counterpart)
        # For simplicity, we make the async call
        response = await model.generate_content_async(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=kwargs.get("temperature", 0.0),
                max_output_tokens=kwargs.get("max_tokens", 1000)
            )
        )
        return response.text


class OllamaAdapter(BaseAdapter):
    """Adapter for locally hosted Ollama instances."""

    def __init__(self, model_id: str = "llama3"):
        self.model_id = model_id
        self.endpoint = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    async def generate_response(self, prompt: str, system_prompt: str | None = None, **kwargs) -> str:
        import httpx
        url = f"{self.endpoint}/api/chat"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.0)
            }
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(url, json=payload, timeout=60.0)
            if response.status_code == 200:
                data = response.json()
                return data.get("message", {}).get("content", "")
            return f"Ollama Error (Code {response.status_code}): {response.text}"


def get_model_adapter(provider: str, model_id: str) -> BaseAdapter:
    """Helper factory to retrieve the appropriate model adapter."""
    p_lower = provider.lower()
    if p_lower == "openai":
        return OpenAIAdapter(model_id)
    elif p_lower == "anthropic":
        return AnthropicAdapter(model_id)
    elif p_lower in ("google", "gemini"):
        return GeminiAdapter(model_id)
    elif p_lower == "ollama":
        return OllamaAdapter(model_id)
    else:
        # Simple mock fallback adapter
        class MockAdapter(BaseAdapter):
            async def generate_response(self, prompt: str, system_prompt: str | None = None, **kwargs) -> str:
                return f"Mock response for model '{model_id}' under provider '{provider}'."
        return MockAdapter()
