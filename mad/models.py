"""Модели данных мульти-агентной оркестрации. Контракты между ролями и движком."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass
class SubTask:
    """Подзадача, выделенная планировщиком."""
    id: int
    description: str


@dataclass
class StepResult:
    """Результат проработки одной подзадачи исполнителем."""
    subtask: SubTask
    output: str


class Verdict(str, Enum):
    ACCEPT = "accept"
    REVISE = "revise"


@dataclass
class Critique:
    """Вердикт критика по черновику."""
    verdict: Verdict
    feedback: str = ""


@dataclass
class TraceEntry:
    """Запись в трейсе оркестрации: кто, что сделал."""
    agent: str          # "planner" | "worker" | "critic" | "synthesizer"
    action: str         # краткое описание действия
    detail: str = ""    # краткий вход/выход


@dataclass
class OrchestrationResult:
    """Итог оркестрации: финал + вся подноготная (для прозрачности)."""
    goal: str
    subtasks: list[SubTask] = field(default_factory=list)
    step_results: list[StepResult] = field(default_factory=list)
    critique: Critique | None = None
    revisions: int = 0
    final: str = ""
    trace: list[TraceEntry] = field(default_factory=list)
