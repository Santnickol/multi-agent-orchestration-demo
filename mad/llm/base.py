"""Интерфейс ИИ-клиента для агентов.

Все роли (Planner/Worker/Critic/Synthesizer) зависят ТОЛЬКО от этого интерфейса.
StubLLM (офлайн, детерминированный) и ClaudeLLM (живой) реализуют его. Оркестратор
и роли не знают, какой бэкенд под капотом.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class LLMClient(ABC):
    name: str = "base"

    @abstractmethod
    def complete(self, system: str, user: str, role: str = "") -> str:
        """Вернуть текстовый ответ модели на пару system/user.

        role — подсказка роли ("planner"/"worker"/"critic"/"synthesizer"): живому
        бэкенду не обязательна, StubLLM использует её для детерминированного ответа.
        """
        raise NotImplementedError
