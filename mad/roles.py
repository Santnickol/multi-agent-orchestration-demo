"""Четыре роли-агента поверх интерфейса LLMClient.

Каждая роль формирует пару промптов (system + user), зовёт llm.complete(...) с
подсказкой role и УСТОЙЧИВО парсит ответ в структуру из mad.models. Роли зависят
только от интерфейса LLMClient — не от конкретного бэкенда и не от оркестратора.

В user-промпты кладутся строки-маркеры «Цель: ...» и «Подзадача: ...» — их
понимает офлайн StubLLM (для осмысленных детерминированных ответов), а живому
Claude они просто помогают контекстом.
"""
from __future__ import annotations

import re

from mad.llm.base import LLMClient
from mad.models import Critique, StepResult, SubTask, Verdict

# Пункт списка: «1.», «1)», «1:», а также буллеты «- », «* », «• ».
# Живой LLM непредсказуем в формате — принимаем оба, иначе декомпозиция (главная
# фича демо) молча схлопнулась бы в одну подзадачу.
_ITEM_RE = re.compile(r"^\s*(?:\d+[.):]|[-*•])\s+(.*\S)\s*$")


def _parse_numbered(text: str) -> list[str]:
    """Вытащить пункты списка из ответа LLM (нумерованные ИЛИ буллеты)."""
    items: list[str] = []
    for line in (text or "").splitlines():
        m = _ITEM_RE.match(line)
        if m:
            items.append(m.group(1).strip())
    return items


class Planner:
    """Раскладывает цель на подзадачи."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def plan(self, goal: str, max_subtasks: int) -> list[SubTask]:
        system = (
            "Ты — Планировщик в мульти-агентной команде. Разложи цель на "
            "2-4 самостоятельные подзадачи. Ответ — пронумерованный список "
            "вида «1. ...», по одной подзадаче в строке, без вступления."
        )
        user = f"Цель: {goal}\n\nРазбей эту цель на подзадачи."
        raw = self.llm.complete(system, user, role="planner")
        items = _parse_numbered(raw)
        if not items:
            # Фолбэк: не удалось распарсить — вся цель как единственная подзадача.
            return [SubTask(id=1, description=goal.strip() or "выполнить цель")]
        limit = max(1, int(max_subtasks))
        items = items[:limit]
        return [SubTask(id=i, description=d) for i, d in enumerate(items, 1)]


class Worker:
    """Прорабатывает одну подзадачу (при доработке учитывает замечания критика)."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def work(self, subtask: SubTask, goal: str, feedback: str = "") -> StepResult:
        system = (
            "Ты — Исполнитель в мульти-агентной команде. Проработай ОДНУ "
            "подзадачу в контексте общей цели. Дай короткий, конкретный, "
            "практичный абзац."
        )
        user = f"Цель: {goal}\nПодзадача: {subtask.description}"
        if feedback:
            user += (
                f"\n\nЗАМЕЧАНИЯ КРИТИКА (учти при доработке): {feedback}"
            )
        output = self.llm.complete(system, user, role="worker")
        return StepResult(subtask=subtask, output=output.strip())


class Critic:
    """Оценивает черновик: ACCEPT либо REVISE с замечаниями."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def review(self, goal: str, step_results: list[StepResult]) -> Critique:
        system = (
            "Ты — Критик в мульти-агентной команде. Оцени черновик на полноту "
            "и качество относительно цели. Ответь СТРОГО одной из форм: "
            "«ACCEPT» — если черновик хорош; либо «REVISE: <короткое "
            "замечание>» — если нужна доработка."
        )
        draft = "\n".join(
            f"{i}. [{sr.subtask.description}] {sr.output}"
            for i, sr in enumerate(step_results, 1)
        )
        user = f"Цель: {goal}\n\nЧерновик команды:\n{draft}"
        raw = (self.llm.complete(system, user, role="critic") or "").strip()
        low = raw.lower()
        if low.startswith("revise"):
            feedback = raw[len("revise"):].lstrip(" :—-\t").strip()
            return Critique(verdict=Verdict.REVISE, feedback=feedback)
        if low.startswith("accept"):
            return Critique(verdict=Verdict.ACCEPT, feedback="")
        # Безопасный дефолт: не поняли формат — не зацикливаемся, принимаем.
        return Critique(verdict=Verdict.ACCEPT, feedback="")


class Synthesizer:
    """Собирает финальный связный ответ из проработанных подзадач."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def synthesize(self, goal: str, step_results: list[StepResult]) -> str:
        system = (
            "Ты — Синтезатор в мульти-агентной команде. Собери из "
            "проработанных подзадач единый связный, законченный ответ на цель. "
            "Без списков-заготовок — цельный текст."
        )
        parts = "\n".join(
            f"{i}. {sr.output}" for i, sr in enumerate(step_results, 1)
        )
        user = f"Цель: {goal}\n\nПроработанные части:\n{parts}"
        return self.llm.complete(system, user, role="synthesizer").strip()


def make_roles(llm: LLMClient) -> tuple[Planner, Worker, Critic, Synthesizer]:
    """Собрать все четыре роли из одного LLMClient (для оркестратора)."""
    return Planner(llm), Worker(llm), Critic(llm), Synthesizer(llm)


def build_roles(llm: LLMClient) -> dict[str, object]:
    """То же, но словарём по имени роли — удобно для трейса/логов."""
    planner, worker, critic, synthesizer = make_roles(llm)
    return {
        "planner": planner,
        "worker": worker,
        "critic": critic,
        "synthesizer": synthesizer,
    }
