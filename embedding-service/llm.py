"""
LLM provider abstraction — supports Ollama (local), OpenAI, Anthropic, and Hugging Face.

Configure via environment variables:
  LLM_PROVIDER=ollama|openai|anthropic|huggingface  (default: ollama)
  LLM_MODEL=<model name>                            (default: provider-specific, see DEFAULTS)
  OPENAI_API_KEY=sk-...                             (required when LLM_PROVIDER=openai)
  ANTHROPIC_API_KEY=sk-ant-...                      (required when LLM_PROVIDER=anthropic)
  HF_TOKEN=hf_...                                   (recommended when LLM_PROVIDER=huggingface)
  GROQ_API_KEY=gsk_...                              (required when LLM_PROVIDER=groq)
  OLLAMA_HOST=http://...                            (optional, default: http://localhost:11434)
"""

import os
from abc import ABC, abstractmethod
from typing import Iterator

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "")

# Default model per provider — override with LLM_MODEL env var
DEFAULTS = {
    "ollama":       "llama3.2",
    "openai":       "gpt-4o-mini",
    "anthropic":    "claude-haiku-4-5-20251001",
    "huggingface":  "mistralai/Mistral-7B-Instruct-v0.3",
    "groq":         "llama-3.3-70b-versatile",
}


class LLMProvider(ABC):
    @abstractmethod
    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield text tokens as they arrive from the LLM."""


class OllamaProvider(LLMProvider):
    def __init__(self, model: str):
        import ollama as _ollama  # lazy import — not installed if using cloud providers
        self._ollama = _ollama
        self.model = model

    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        try:
            stream = self._ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=True,
            )
            for chunk in stream:
                token = chunk["message"]["content"]
                if token:
                    yield token
        except self._ollama.ResponseError as e:
            if "not found" in str(e).lower():
                yield f"[Ollama] Model '{self.model}' not found. Run: ollama pull {self.model}"
            else:
                raise


class OpenAIProvider(LLMProvider):
    def __init__(self, model: str):
        from openai import OpenAI  # reads OPENAI_API_KEY from env automatically
        self.client = OpenAI()
        self.model = model

    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class AnthropicProvider(LLMProvider):
    def __init__(self, model: str):
        import anthropic as _anthropic  # reads ANTHROPIC_API_KEY from env automatically
        self.client = _anthropic.Anthropic()
        self.model = model

    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        with self.client.messages.stream(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            for text in stream.text_stream:
                yield text


class GroqProvider(LLMProvider):
    """
    Groq — free tier, very fast LPU inference.
    Get a key at https://console.groq.com
    Free models: llama-3.3-70b-versatile, llama3-8b-8192, mixtral-8x7b-32768
    """
    def __init__(self, model: str):
        from openai import OpenAI  # reuse openai SDK with Groq's base URL
        self.client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = model

    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class HuggingFaceProvider(LLMProvider):
    """
    Hugging Face Serverless Inference API — free tier available.
    Get a token at https://huggingface.co/settings/tokens
    Free-tier models (no approval required): mistralai/Mistral-7B-Instruct-v0.3,
    HuggingFaceH4/zephyr-7b-beta, microsoft/Phi-3-mini-4k-instruct
    """
    def __init__(self, model: str):
        from huggingface_hub import InferenceClient  # already installed via sentence-transformers
        token = os.getenv("HF_TOKEN")  # optional for public models, recommended for rate limits
        self.client = InferenceClient(token=token)
        self.model = model

    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        stream = self.client.chat_completion(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
            max_tokens=1024,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


def get_llm_provider() -> LLMProvider:
    """Factory — reads LLM_PROVIDER and LLM_MODEL from environment."""
    provider = LLM_PROVIDER.lower()
    if provider not in DEFAULTS:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. Choose from: {', '.join(DEFAULTS)}"
        )
    model = LLM_MODEL or DEFAULTS[provider]
    if provider == "ollama":
        return OllamaProvider(model)
    if provider == "openai":
        return OpenAIProvider(model)
    if provider == "anthropic":
        return AnthropicProvider(model)
    if provider == "groq":
        return GroqProvider(model)
    if provider == "huggingface":
        return HuggingFaceProvider(model)
