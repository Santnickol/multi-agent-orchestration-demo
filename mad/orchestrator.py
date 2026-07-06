"""Оркестратор мульти-агентной оркестрации — детерминированный управляющий цикл.

Ядро демо: связывает четыре роли-агента (Planner → Worker×N → Critic → Synthesizer)
в один прозрачный конвейер с ОГРАНИЧЕННЫМ циклом доработки.

Ключевые принципы:
- Контроллер детерминирован: последовательность шагов и условие выхода из цикла
  задаёт код, а не «сам агент». Это защита от бесконечной болтовни (см. R1 в SPEC.md).
- Цикл доработки ограничен cfg.max_revisions — жёсткий предохранитель против зацикливания.
- Каждый шаг пишется в трейс (роль, действие, деталь) — прозрачность оркестрации.
- Зависимость от ролей — через их интерфейс (duck typing), не от конкретного LLM.
  Роли можно подменить (инъекция зависимостей) — это делает оркестратор тестируемым
  без сети и без живого LLM.
"""
from __future__ import annotations

from mad.config import Config
from mad.models import (
    Critique,
    OrchestrationResult,
    StepResult,
    SubTask,
    TraceEntry,
    Verdict,
)


class Orchestrator:
    """Управляющий цикл мульти-агентной оркестрации.

    Роли инъецируются ради тестируемости. Если они не переданы — собираются лениво
    из LLM-бэкенда (чтобы импорт оркестратора не тянул за собой anthropic SDK и др.).
    """

    def __init__(
        self,
        cfg: Config,
        planner=None,
        worker=None,
        critic=None,
        synthesizer=None,
        llm=None,
    ) -> None:
        self.cfg = cfg

        if planner is not None and worker is not None \
                and critic is not None and synthesizer is not None:
            # Явная инъекция всех ролей — так работают тесты (фейковые роли).
            self.planner = planner
            self.worker = worker
            self.critic = critic
            self.synthesizer = synthesizer
        else:
            # Ленивая сборка из LLM: импортируем внутри, чтобы файл-оркестратор
            # оставался независимым от конкретного бэкенда на уровне импорта.
            if llm is None:
                from mad.llm import get_llm
                llm = get_llm(cfg)
            from mad.roles import build_roles
            roles = build_roles(llm)  # dict: planner/worker/critic/synthesizer
            self.planner = planner if planner is not None else roles["planner"]
            self.worker = worker if worker is not None else roles["worker"]
            self.critic = critic if critic is not None else roles["critic"]
            self.synthesizer = (
                synthesizer if synthesizer is not None else roles["synthesizer"]
            )

    def run(self, goal: str) -> OrchestrationResult:
        """Прогнать цель через весь конвейер ролей и вернуть итог с трейсом."""
        trace: list[TraceEntry] = []

        # 1. Планирование: цель → подзадачи.
        subtasks: list[SubTask] = self.planner.plan(goal, self.cfg.max_subtasks)
        trace.append(
            TraceEntry(
                "planner",
                f"разложил цель на {len(subtasks)} подзадач",
                _fmt_subtasks(subtasks),
            )
        )

        # 2. Исполнение: по одному запуску Worker на подзадачу (черновик).
        step_results: list[StepResult] = []
        for st in subtasks:
            res = self.worker.work(st, goal)
            step_results.append(res)
            trace.append(
                TraceEntry(
                    "worker",
                    f"проработал подзадачу #{st.id}",
                    _snippet(res.output),
                )
            )

        # 3. Критика черновика.
        critique: Critique = self.critic.review(goal, step_results)
        trace.append(
            TraceEntry(
                "critic",
                f"вердикт: {critique.verdict.value}",
                _snippet(critique.feedback),
            )
        )

        # 4. Ограниченный цикл доработки (анти-зацикливание — обязательно).
        #    Пока критик просит доработку И не исчерпан лимит доработок — гоняем
        #    Worker'ов ещё раз, передавая им замечания критика.
        revisions = 0
        while critique.verdict == Verdict.REVISE and revisions < self.cfg.max_revisions:
            revisions += 1
            step_results = []
            for st in subtasks:
                res = self.worker.work(st, goal, feedback=critique.feedback)
                step_results.append(res)
                trace.append(
                    TraceEntry(
                        "worker",
                        f"дорабатывает подзадачу #{st.id} (круг {revisions})",
                        _snippet(res.output),
                    )
                )
            critique = self.critic.review(goal, step_results)
            trace.append(
                TraceEntry(
                    "critic",
                    f"повторный вердикт: {critique.verdict.value}",
                    _snippet(critique.feedback),
                )
            )

        # 5. Синтез финального ответа (происходит ВСЕГДА, даже если лимит доработок
        #    исчерпан, а критик всё ещё недоволен — иначе демо не вернуло бы результат).
        final: str = self.synthesizer.synthesize(goal, step_results)
        trace.append(
            TraceEntry("synthesizer", "собрал финальный ответ", _snippet(final))
        )

        return OrchestrationResult(
            goal=goal,
            subtasks=subtasks,
            step_results=step_results,
            critique=critique,
            revisions=revisions,
            final=final,
            trace=trace,
        )


def _snippet(text: str, limit: int = 120) -> str:
    """Короткая однострочная выжимка для трейса."""
    if text is None:
        return ""
    one_line = " ".join(str(text).split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


def _fmt_subtasks(subtasks: list[SubTask]) -> str:
    return "; ".join(f"#{st.id} {st.description}" for st in subtasks)
