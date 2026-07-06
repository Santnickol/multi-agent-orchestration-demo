"""Живой ИИ-бэкенд на Claude через anthropic SDK.

Реальные агенты работают на дешёвой модели (Haiku). Бэкенд построен как
fail-safe: любая проблема (нет ключа, превышен бюджет вызовов, сетевая/API
ошибка) НЕ роняет оркестрацию — возвращается безопасная строка-заглушка, а
причина пишется в stderr. Так демо остаётся устойчивым.
"""
from __future__ import annotations

import sys
import time

from mad.config import Config
from mad.llm.base import LLMClient

try:  # anthropic — зависимость только живого бэкенда
    import anthropic
except Exception:  # pragma: no cover - окружение без SDK
    anthropic = None  # type: ignore

def _is_transient(exc: Exception) -> bool:
    """Транзиентная ли ошибка (перегрузка/лимит скорости) — стоит ли повторить."""
    status = getattr(exc, "status_code", None)
    if status in (429, 529, 500, 502, 503):
        return True
    msg = str(exc).lower()
    return any(w in msg for w in ("overloaded", "rate limit", "429", "529", "timeout"))


_SAFE_FALLBACK = (
    "[claude:fallback] живой бэкенд недоступен — возвращена безопасная заглушка."
)


class ClaudeLLM(LLMClient):
    """Живой клиент Claude с предохранителем бюджета и fail-safe."""

    name = "claude"

    # Классовый счётчик бюджета — общий на все экземпляры (защита от
    # неконтролируемого числа вызовов и затрат в рамках одного прогона).
    _calls_made: int = 0

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.model = cfg.claude_model
        self.temperature = 0.2
        self.max_llm_calls = cfg.max_llm_calls
        self._client = None
        if anthropic is not None and cfg.anthropic_api_key:
            try:
                self._client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
            except Exception as exc:  # pragma: no cover - конструктор SDK
                print(f"[ClaudeLLM] init error: {exc}", file=sys.stderr)
                self._client = None

    @classmethod
    def reset_budget(cls) -> None:
        """Обнулить общий счётчик вызовов (для тестов/нового прогона)."""
        cls._calls_made = 0

    def complete(self, system: str, user: str, role: str = "") -> str:
        # Предохранитель 1: нет клиента (нет SDK или нет ключа).
        if self._client is None:
            print(
                "[ClaudeLLM] нет клиента (нет ключа/SDK) — заглушка",
                file=sys.stderr,
            )
            return _SAFE_FALLBACK

        # Предохранитель 2: бюджет вызовов исчерпан.
        if ClaudeLLM._calls_made >= self.max_llm_calls:
            print(
                f"[ClaudeLLM] бюджет вызовов исчерпан "
                f"({ClaudeLLM._calls_made}/{self.max_llm_calls}) — заглушка",
                file=sys.stderr,
            )
            return _SAFE_FALLBACK

        # Считаем попытку ДО вызова — даже неуспешный вызов тратит бюджет.
        ClaudeLLM._calls_made += 1
        # Один повтор на транзиентные ошибки (перегрузка/лимит скорости 429/529):
        # единичный сетевой глюк не должен ронять роль в заглушку (для критика это
        # означало бы потерю круга доработки).
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = self._client.messages.create(
                    model=self.model,
                    max_tokens=1024,
                    temperature=self.temperature,
                    system=system or "",
                    messages=[{"role": "user", "content": user or ""}],
                )
                return self._extract_text(resp)
            except Exception as exc:  # предохранитель 3: любая ошибка API/сети
                last_exc = exc
                if attempt == 0 and _is_transient(exc):
                    time.sleep(0.6)
                    continue
                break
        print(f"[ClaudeLLM] ошибка вызова: {last_exc}", file=sys.stderr)
        return _SAFE_FALLBACK

    @staticmethod
    def _extract_text(resp) -> str:
        """Достать текст из ответа Messages API устойчиво."""
        try:
            parts = []
            for block in getattr(resp, "content", []) or []:
                text = getattr(block, "text", None)
                if text:
                    parts.append(text)
            joined = "\n".join(parts).strip()
            return joined if joined else _SAFE_FALLBACK
        except Exception as exc:  # pragma: no cover - неожиданный формат
            print(f"[ClaudeLLM] не разобран ответ: {exc}", file=sys.stderr)
            return _SAFE_FALLBACK
