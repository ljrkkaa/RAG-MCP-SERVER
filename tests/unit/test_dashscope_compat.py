"""Tests for DashScope OpenAI-compatible LLM configuration."""

from __future__ import annotations

from dataclasses import dataclass

from src.libs.llm.openai_llm import OpenAILLM
from src.libs.llm.openai_vision_llm import OpenAIVisionLLM


@dataclass
class LLMSettings:
    provider: str = "openai"
    model: str = "qwen-plus"
    temperature: float = 0.0
    max_tokens: int = 4096
    api_key: str | None = None
    base_url: str | None = None


@dataclass
class VisionSettings:
    enabled: bool = True
    provider: str = "openai"
    model: str = "qwen-vl-plus"
    max_image_size: int = 2048
    api_key: str | None = None
    base_url: str | None = None
    deployment_name: str | None = None
    azure_endpoint: str | None = None
    api_version: str | None = None


@dataclass
class Settings:
    llm: LLMSettings
    vision_llm: VisionSettings | None = None


def test_openai_llm_uses_dashscope_env(monkeypatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dashscope-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.example/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    llm = OpenAILLM(Settings(llm=LLMSettings()))

    assert llm.api_key == "dashscope-key"
    assert llm.base_url == "https://dashscope.example/v1"
    assert llm.model == "qwen-plus"


def test_openai_llm_settings_base_url_overrides_dashscope_env(monkeypatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dashscope-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.example/v1")

    llm = OpenAILLM(
        Settings(
            llm=LLMSettings(
                api_key="settings-key",
                base_url="https://configured.example/v1",
            )
        )
    )

    assert llm.api_key == "settings-key"
    assert llm.base_url == "https://configured.example/v1"


def test_openai_vision_llm_uses_dashscope_env(monkeypatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dashscope-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.example/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    vision_llm = OpenAIVisionLLM(
        Settings(
            llm=LLMSettings(),
            vision_llm=VisionSettings(),
        )
    )

    assert vision_llm.api_key == "dashscope-key"
    assert vision_llm.base_url == "https://dashscope.example/v1"
    assert vision_llm.model == "qwen-vl-plus"


def test_openai_vision_settings_base_url_overrides_dashscope_env(monkeypatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dashscope-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.example/v1")

    vision_llm = OpenAIVisionLLM(
        Settings(
            llm=LLMSettings(),
            vision_llm=VisionSettings(
                api_key="vision-key",
                base_url="https://vision-configured.example/v1",
            ),
        )
    )

    assert vision_llm.api_key == "vision-key"
    assert vision_llm.base_url == "https://vision-configured.example/v1"
