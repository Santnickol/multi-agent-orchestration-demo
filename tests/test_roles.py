"""Тесты ролей-агентов на подставном LLMClient (без оркестратора и без сети)."""
from __future__ import annotations

from mad.llm.base import LLMClient
from mad.models import StepResult, SubTask, Verdict
from mad.roles import (
    Critic,
    Planner,
    Synthesizer,
    Worker,
    build_roles,
    make_roles,
)


class FakeLLM(LLMClient):
    """Подставной клиент: отдаёт заранее заданный ответ по роли и пишет вызовы."""

    name = "fake"

    def __init__(self, answers: dict[str, str] | None = None, default: str = ""):
        self.answers = answers or {}
        self.default = default
        self.calls: list[tuple[str, str, str]] = []

    def complete(self, system: str, user: str, role: str = "") -> str:
        self.calls.append((system, user, role))
        return self.answers.get(role, self.default)


# --- Planner -------------------------------------------------------------
def test_planner_parses_numbered_list():
    llm = FakeLLM({"planner": "1. Изучить рынок\n2. Собрать команду\n3. Запуск"})
    subtasks = Planner(llm).plan("открыть кофейню", max_subtasks=4)
    assert [s.id for s in subtasks] == [1, 2, 3]
    assert subtasks[0].description == "Изучить рынок"
    assert isinstance(subtasks[0], SubTask)


def test_planner_truncates_to_max():
    llm = FakeLLM({"planner": "1. a\n2. b\n3. c\n4. d\n5. e"})
    subtasks = Planner(llm).plan("goal", max_subtasks=2)
    assert len(subtasks) == 2
    assert [s.id for s in subtasks] == [1, 2]


def test_planner_fallback_on_unparseable():
    llm = FakeLLM({"planner": "тут нет никакого списка вообще"})
    subtasks = Planner(llm).plan("моя цель", max_subtasks=4)
    assert len(subtasks) == 1
    assert subtasks[0].id == 1
    assert subtasks[0].description == "моя цель"


def test_planner_uses_role_hint():
    llm = FakeLLM({"planner": "1. x"})
    Planner(llm).plan("g", max_subtasks=4)
    assert llm.calls[-1][2] == "planner"


# --- Worker --------------------------------------------------------------
def test_worker_returns_step_result():
    llm = FakeLLM({"worker": "готовая проработка"})
    st = SubTask(id=1, description="сделать меню")
    res = Worker(llm).work(st, goal="кофейня")
    assert isinstance(res, StepResult)
    assert res.subtask is st
    assert res.output == "готовая проработка"


def test_worker_includes_feedback_in_prompt():
    llm = FakeLLM({"worker": "ok"})
    st = SubTask(id=1, description="меню")
    Worker(llm).work(st, goal="кофейня", feedback="мало деталей")
    _, user, role = llm.calls[-1]
    assert role == "worker"
    assert "мало деталей" in user
    assert "меню" in user


def test_worker_no_feedback_omits_block():
    llm = FakeLLM({"worker": "ok"})
    st = SubTask(id=1, description="меню")
    Worker(llm).work(st, goal="кофейня")
    _, user, _ = llm.calls[-1]
    assert "ЗАМЕЧАНИЯ КРИТИКА" not in user


# --- Critic --------------------------------------------------------------
def _steps():
    return [StepResult(SubTask(1, "a"), "draft a"), StepResult(SubTask(2, "b"), "draft b")]


def test_critic_accept():
    llm = FakeLLM({"critic": "ACCEPT"})
    c = Critic(llm).review("goal", _steps())
    assert c.verdict is Verdict.ACCEPT
    assert c.feedback == ""


def test_critic_revise_extracts_feedback():
    llm = FakeLLM({"critic": "REVISE: добавьте цифры и сроки"})
    c = Critic(llm).review("goal", _steps())
    assert c.verdict is Verdict.REVISE
    assert c.feedback == "добавьте цифры и сроки"


def test_critic_garbage_defaults_to_accept():
    llm = FakeLLM({"critic": "непонятный мусор без вердикта"})
    c = Critic(llm).review("goal", _steps())
    assert c.verdict is Verdict.ACCEPT


def test_critic_case_insensitive():
    llm = FakeLLM({"critic": "revise - переделать"})
    c = Critic(llm).review("goal", _steps())
    assert c.verdict is Verdict.REVISE
    assert c.feedback == "переделать"


def test_critic_prompt_contains_draft():
    llm = FakeLLM({"critic": "ACCEPT"})
    Critic(llm).review("моя цель", _steps())
    _, user, role = llm.calls[-1]
    assert role == "critic"
    assert "draft a" in user and "draft b" in user


# --- Synthesizer ---------------------------------------------------------
def test_synthesizer_returns_text():
    llm = FakeLLM({"synthesizer": "финальный связный ответ"})
    out = Synthesizer(llm).synthesize("goal", _steps())
    assert out == "финальный связный ответ"


def test_synthesizer_prompt_includes_parts():
    llm = FakeLLM({"synthesizer": "final"})
    Synthesizer(llm).synthesize("goal", _steps())
    _, user, role = llm.calls[-1]
    assert role == "synthesizer"
    assert "draft a" in user and "draft b" in user


# --- фабрики -------------------------------------------------------------
def test_make_roles_returns_four():
    llm = FakeLLM()
    planner, worker, critic, synth = make_roles(llm)
    assert isinstance(planner, Planner)
    assert isinstance(worker, Worker)
    assert isinstance(critic, Critic)
    assert isinstance(synth, Synthesizer)


def test_build_roles_dict():
    roles = build_roles(FakeLLM())
    assert set(roles) == {"planner", "worker", "critic", "synthesizer"}
    assert isinstance(roles["planner"], Planner)


# --- интеграция ролей со StubLLM (revise→accept сквозным циклом) ----------
def test_roles_with_stub_full_critique_cycle():
    from mad.llm import StubLLM

    stub = StubLLM()
    planner, worker, critic, synth = make_roles(stub)
    subtasks = planner.plan("запустить бота для кофейни", max_subtasks=3)
    assert len(subtasks) >= 2
    steps = [worker.work(st, "запустить бота для кофейни") for st in subtasks]
    first = critic.review("запустить бота для кофейни", steps)
    assert first.verdict is Verdict.REVISE
    # доработка с учётом замечаний
    steps2 = [
        worker.work(st, "запустить бота для кофейни", feedback=first.feedback)
        for st in subtasks
    ]
    second = critic.review("запустить бота для кофейни", steps2)
    assert second.verdict is Verdict.ACCEPT
    final = synth.synthesize("запустить бота для кофейни", steps2)
    assert "кофейни" in final


def test_planner_parses_bullets_and_colon():
    """ФИКС Мартина #1: планировщик парсит буллеты и 'N:' , не только 'N.'"""
    from mad.roles import _parse_numbered
    assert _parse_numbered("- один\n- два\n- три") == ["один", "два", "три"]
    assert _parse_numbered("1: альфа\n2: бета") == ["альфа", "бета"]
    assert _parse_numbered("• пункт\n* другой") == ["пункт", "другой"]
