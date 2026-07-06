"""Офлайн, детерминированный, role-aware бэкенд ИИ.

StubLLM не ходит в сеть и не стоит денег — он возвращает предсказуемые, легко
парсящиеся ответы, зависящие от роли (planner/worker/critic/synthesizer). Это
позволяет гонять тесты и демонстрировать ПОЛНЫЙ цикл оркестрации (включая ветку
«критик просит доработку → ACCEPT») без ключей и без затрат.

Соглашение о формате: роли кладут в user-промпт строки-маркеры
«Цель: <...>» и «Подзадача: <...>», а StubLLM их вычленяет, чтобы ответ был
осмысленным и завязанным на вход. Если маркеров нет — используется весь текст.
"""
from __future__ import annotations

import re

from mad.llm.base import LLMClient


def _collapse(text: str, limit: int = 120) -> str:
    """Схлопнуть переводы строк/пробелы в одну строку и обрезать."""
    one = re.sub(r"\s+", " ", text or "").strip()
    if len(one) > limit:
        one = one[:limit].rstrip() + "…"
    return one


def _extract(user: str, marker: str, default: str = "") -> str:
    """Достать текст строки, начинающейся с маркера (без регистра).

    Напр. _extract("Цель: план запуска", "цель") -> "план запуска".
    Если маркер не найден — вернуть default (или схлопнутый весь user).
    """
    for line in (user or "").splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith(marker.lower()):
            rest = stripped[len(marker):]
            rest = rest.lstrip(" :—-\t")
            if rest:
                return _collapse(rest)
    return default if default else _collapse(user)


def _numbered_lines(user: str) -> list[str]:
    """Вернуть содержимое пронумерованных строк «N. ...» из текста."""
    out: list[str] = []
    for line in (user or "").splitlines():
        m = re.match(r"\s*\d+[.)]\s+(.*\S)", line)
        if m:
            out.append(_collapse(m.group(1)))
    return out


class StubLLM(LLMClient):
    """Детерминированный офлайн-бэкенд для тестов и демо."""

    name = "stub"

    def __init__(self) -> None:
        # Внутренний счётчик вызовов критика: 1-й раз REVISE, далее ACCEPT.
        self._critic_calls = 0

    def reset(self) -> None:
        """Сбросить внутреннее состояние (счётчик критика) — для тестов/демо."""
        self._critic_calls = 0

    # --- основной интерфейс ---------------------------------------------
    def complete(self, system: str, user: str, role: str = "") -> str:
        role = (role or "").strip().lower()
        if role == "planner":
            return self._planner(user)
        if role == "worker":
            return self._worker(user)
        if role == "critic":
            return self._critic(user)
        if role == "synthesizer":
            return self._synthesizer(user)
        return self._echo(user)

    # --- роли ------------------------------------------------------------
    def _planner(self, user: str) -> str:
        goal = _extract(user, "Цель", _collapse(user))
        return (
            f"1. Проанализировать исходные данные и контекст задачи: {goal}\n"
            f"2. Разработать основной вариант решения по цели: {goal}\n"
            f"3. Проверить результат и оформить его для задачи: {goal}"
        )

    def _worker(self, user: str) -> str:
        subtask = _extract(user, "Подзадача", "")
        if not subtask:
            subtask = _extract(user, "Цель", _collapse(user))
        reworked = "замечани" in (user or "").lower()
        text = (
            f"Проработка подзадачи «{subtask}»: разобраны ключевые аспекты, "
            f"предложен конкретный практический шаг и обоснование выбора."
        )
        if reworked:
            text += (
                " Черновик доработан с учётом замечаний критика: устранён "
                "пробел и добавлена недостающая деталь."
            )
        return text

    def _critic(self, user: str) -> str:
        self._critic_calls += 1
        if self._critic_calls == 1:
            return (
                "REVISE: черновик по «"
                f"{_extract(user, 'Цель', _collapse(user, 60))}"
                "» неполон — раскройте детали и добавьте конкретики."
            )
        return "ACCEPT"

    def _synthesizer(self, user: str) -> str:
        goal = _extract(user, "Цель", _collapse(user))
        parts = _numbered_lines(user)
        if parts:
            body = " ".join(f"({i}) {p}" for i, p in enumerate(parts, 1))
        else:
            body = _collapse(user)
        return (
            f"Итоговый ответ по задаче «{goal}». "
            f"Собрано из проработанных частей: {body} "
            f"Вместе они дают целостное решение поставленной цели."
        )

    def _echo(self, user: str) -> str:
        return f"[stub:echo] {_collapse(user)}"
