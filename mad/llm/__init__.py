"""Фабрика ИИ-бэкендов. Оркестратор/роли получают LLMClient, не зная бэкенда."""
from __future__ import annotations

from mad.config import Config
from mad.llm.base import LLMClient
from mad.llm.claude import ClaudeLLM
from mad.llm.stub import StubLLM

__all__ = ["LLMClient", "StubLLM", "ClaudeLLM", "get_llm"]


def get_llm(cfg: Config) -> LLMClient:
    """Собрать бэкенд по конфигу: 'claude' → живой, иначе → офлайн Stub."""
    backend = (cfg.llm_backend or "stub").strip().lower()
    if backend == "claude":
        return ClaudeLLM(cfg)
    return StubLLM()
