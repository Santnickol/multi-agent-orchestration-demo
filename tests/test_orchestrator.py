"""Тесты оркестратора на ФЕЙКОВЫХ ролях (duck typing).

Специально НЕ импортируем mad.roles / mad.llm.* — оркестратор должен работать
с любыми объектами, реализующими интерфейс ролей. Это и есть смысл инъекции
зависимостей: ядро проверяется без сети и без живого LLM.

Интерфейс ролей, на который опирается оркестратор:
    planner.plan(goal, n) -> list[SubTask]
    worker.work(subtask, goal, feedback="") -> StepResult
    critic.review(goal, step_results) -> Critique
    synthesizer.synthesize(goal, step_results) -> str
"""
from __future__ import annotations

from mad.config import Config
from mad.models import Critique, StepResult, SubTask, Verdict
from mad.orchestrator import Orchestrator


# ---------------------------------------------------------------------------
# Фейковые роли
# ---------------------------------------------------------------------------

class FakePlanner:
    def __init__(self, n: int = 3):
        self.n = n
        self.calls: list[tuple[str, int]] = []

    def plan(self, goal: str, max_subtasks: int) -> list[SubTask]:
        self.calls.append((goal, max_subtasks))
        count = min(self.n, max_subtasks)
        return [SubTask(id=i + 1, description=f"подзадача {i + 1}") for i in range(count)]


class FakeWorker:
    """Пишет каждый вызов, чтобы тесты могли проверить факт доработки и feedback."""

    def __init__(self):
        self.calls: list[dict] = []

    def work(self, subtask: SubTask, goal: str, feedback: str = "") -> StepResult:
        self.calls.append(
            {"subtask": subtask, "goal": goal, "feedback": feedback}
        )
        suffix = f" [доработка: {feedback}]" if feedback else " [черновик]"
        return StepResult(subtask=subtask, output=f"вывод #{subtask.id}{suffix}")


class ScriptedCritic:
    """Выдаёт заранее заданную последовательность вердиктов.

    Последний элемент повторяется, если вызовов больше, чем сценарных шагов.
    """

    def __init__(self, verdicts: list[Verdict]):
        self.verdicts = verdicts
        self.calls: list[list[StepResult]] = []

    def review(self, goal: str, step_results: list[StepResult]) -> Critique:
        idx = min(len(self.calls), len(self.verdicts) - 1)
        self.calls.append(list(step_results))
        v = self.verdicts[idx]
        fb = "" if v == Verdict.ACCEPT else f"замечание #{len(self.calls)}"
        return Critique(verdict=v, feedback=fb)


class FakeSynth:
    def __init__(self):
        self.calls: list[list[StepResult]] = []

    def synthesize(self, goal: str, step_results: list[StepResult]) -> str:
        self.calls.append(list(step_results))
        return "ФИНАЛ: " + " | ".join(sr.output for sr in step_results)


def _build(cfg, planner, worker, critic, synth) -> Orchestrator:
    return Orchestrator(
        cfg, planner=planner, worker=worker, critic=critic, synthesizer=synth
    )


# ---------------------------------------------------------------------------
# Happy path: критик сразу ACCEPT → 0 доработок
# ---------------------------------------------------------------------------

def test_happy_path_accept_zero_revisions():
    cfg = Config(max_revisions=1)
    planner, worker = FakePlanner(n=3), FakeWorker()
    critic, synth = ScriptedCritic([Verdict.ACCEPT]), FakeSynth()
    orch = _build(cfg, planner, worker, critic, synth)

    result = orch.run("моя цель")

    assert result.revisions == 0
    assert len(result.subtasks) == 3
    # Worker вызван ровно по разу на подзадачу, без доработок.
    assert len(worker.calls) == 3
    assert all(c["feedback"] == "" for c in worker.calls)
    # Критик вызван один раз, вердикт accept.
    assert len(critic.calls) == 1
    assert result.critique.verdict == Verdict.ACCEPT
    # Финал собран синтезатором.
    assert result.final.startswith("ФИНАЛ:")
    assert len(synth.calls) == 1
    # Трейс содержит все роли.
    agents = {e.agent for e in result.trace}
    assert agents == {"planner", "worker", "critic", "synthesizer"}


# ---------------------------------------------------------------------------
# Ветка revise: один REVISE, затем ACCEPT → revisions == 1
# ---------------------------------------------------------------------------

def test_revise_once_then_accept():
    cfg = Config(max_revisions=1)
    planner, worker = FakePlanner(n=2), FakeWorker()
    critic = ScriptedCritic([Verdict.REVISE, Verdict.ACCEPT])
    synth = FakeSynth()
    orch = _build(cfg, planner, worker, critic, synth)

    result = orch.run("цель с доработкой")

    assert result.revisions == 1
    # 2 подзадачи × (черновик + 1 доработка) = 4 вызова worker.
    assert len(worker.calls) == 4
    # Первые два вызова — черновик (без feedback), последние два — с feedback.
    draft_calls = worker.calls[:2]
    revise_calls = worker.calls[2:]
    assert all(c["feedback"] == "" for c in draft_calls)
    assert all(c["feedback"] != "" for c in revise_calls)
    # Критик вызван дважды (черновик + после доработки).
    assert len(critic.calls) == 2
    assert result.critique.verdict == Verdict.ACCEPT
    assert result.final.startswith("ФИНАЛ:")


# ---------------------------------------------------------------------------
# Feedback реально доходит до worker при доработке
# ---------------------------------------------------------------------------

def test_feedback_propagates_to_worker():
    cfg = Config(max_revisions=1)
    planner, worker = FakePlanner(n=1), FakeWorker()
    critic = ScriptedCritic([Verdict.REVISE, Verdict.ACCEPT])
    synth = FakeSynth()
    orch = _build(cfg, planner, worker, critic, synth)

    result = orch.run("цель")

    # Первый вызов — черновик без feedback.
    assert worker.calls[0]["feedback"] == ""
    # Второй вызов — доработка с непустым feedback от критика.
    revise_feedback = worker.calls[1]["feedback"]
    assert revise_feedback
    # Именно замечание критика с первого ревью долетело до worker.
    assert revise_feedback == "замечание #1"
    # И это отражено в выводе worker (доработанный черновик).
    assert "доработка" in result.step_results[0].output


# ---------------------------------------------------------------------------
# Ограничение: критик ВСЕГДА REVISE → цикл не бесконечен
# ---------------------------------------------------------------------------

def test_always_revise_capped_at_max_revisions():
    cfg = Config(max_revisions=2)
    planner, worker = FakePlanner(n=2), FakeWorker()
    critic = ScriptedCritic([Verdict.REVISE])  # всегда revise
    synth = FakeSynth()
    orch = _build(cfg, planner, worker, critic, synth)

    result = orch.run("упрямая цель")

    # Доработок ровно max_revisions — не больше.
    assert result.revisions == cfg.max_revisions == 2
    # Worker: черновик (2) + 2 круга доработки × 2 = 6 вызовов, не бесконечность.
    assert len(worker.calls) == 2 + cfg.max_revisions * 2
    # Критик вызван max_revisions + 1 раз (черновик + после каждой доработки).
    assert len(critic.calls) == cfg.max_revisions + 1
    # Итоговый вердикт всё ещё revise, НО синтез всё равно произошёл.
    assert result.critique.verdict == Verdict.REVISE
    assert len(synth.calls) == 1
    assert result.final.startswith("ФИНАЛ:")


def test_max_revisions_zero_no_revision_loop():
    """max_revisions=0 — цикл доработки не запускается вовсе, даже при revise."""
    cfg = Config(max_revisions=0)
    planner, worker = FakePlanner(n=2), FakeWorker()
    critic = ScriptedCritic([Verdict.REVISE])
    synth = FakeSynth()
    orch = _build(cfg, planner, worker, critic, synth)

    result = orch.run("цель")

    assert result.revisions == 0
    assert len(worker.calls) == 2          # только черновик
    assert len(critic.calls) == 1          # только одно ревью
    assert len(synth.calls) == 1           # синтез всё равно есть
    assert result.final.startswith("ФИНАЛ:")


# ---------------------------------------------------------------------------
# Трейс: порядок и наличие записей planner → worker → critic → synthesizer
# ---------------------------------------------------------------------------

def test_trace_order_and_presence_happy():
    cfg = Config(max_revisions=1)
    planner, worker = FakePlanner(n=2), FakeWorker()
    critic, synth = ScriptedCritic([Verdict.ACCEPT]), FakeSynth()
    orch = _build(cfg, planner, worker, critic, synth)

    result = orch.run("цель")
    agents = [e.agent for e in result.trace]

    # Первая запись — planner, последняя — synthesizer.
    assert agents[0] == "planner"
    assert agents[-1] == "synthesizer"
    # Между ними — воркеры (по числу подзадач), затем critic.
    assert agents == ["planner", "worker", "worker", "critic", "synthesizer"]


def test_trace_includes_revision_steps():
    cfg = Config(max_revisions=1)
    planner, worker = FakePlanner(n=1), FakeWorker()
    critic = ScriptedCritic([Verdict.REVISE, Verdict.ACCEPT])
    synth = FakeSynth()
    orch = _build(cfg, planner, worker, critic, synth)

    result = orch.run("цель")
    agents = [e.agent for e in result.trace]

    # planner, worker(черновик), critic(revise), worker(доработка), critic(accept), synth
    assert agents == [
        "planner", "worker", "critic", "worker", "critic", "synthesizer",
    ]
    # Все четыре роли присутствуют.
    assert {"planner", "worker", "critic", "synthesizer"} <= set(agents)


# ---------------------------------------------------------------------------
# Инъекция зависимостей: оркестратор НЕ трогает mad.roles/mad.llm при явных ролях
# ---------------------------------------------------------------------------

def test_no_llm_import_when_roles_injected():
    """При инъекции всех ролей ленивая сборка из LLM не запускается."""
    cfg = Config()
    planner, worker = FakePlanner(), FakeWorker()
    critic, synth = ScriptedCritic([Verdict.ACCEPT]), FakeSynth()
    # Если бы оркестратор дёргал get_llm/make_roles — тут был бы импорт-эффект.
    orch = _build(cfg, planner, worker, critic, synth)
    result = orch.run("цель")
    assert result.final
    assert planner.calls  # роли реально использованы
