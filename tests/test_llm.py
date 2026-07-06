"""Тесты ИИ-бэкендов: детерминизм StubLLM, fail-safe ClaudeLLM (без сети), фабрика."""
from __future__ import annotations

from mad.config import Config
from mad.llm import ClaudeLLM, StubLLM, get_llm


# --- StubLLM: детерминизм и role-aware ----------------------------------
def test_stub_planner_returns_parseable_numbered_list():
    stub = StubLLM()
    out = stub.complete("sys", "Цель: запустить кофейню", role="planner")
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) >= 2
    assert lines[0].lstrip().startswith("1.")
    assert lines[1].lstrip().startswith("2.")
    # завязан на user
    assert "кофейню" in out


def test_stub_is_deterministic():
    a = StubLLM().complete("s", "Цель: X", role="planner")
    b = StubLLM().complete("s", "Цель: X", role="planner")
    assert a == b


def test_stub_worker_reflects_critic_feedback():
    stub = StubLLM()
    plain = stub.complete("s", "Подзадача: сделать меню", role="worker")
    assert "меню" in plain
    assert "доработан" not in plain
    reworked = stub.complete(
        "s", "Подзадача: сделать меню\nЗАМЕЧАНИЯ КРИТИКА: мало деталей", role="worker"
    )
    assert "доработан" in reworked


def test_stub_critic_revise_then_accept():
    stub = StubLLM()
    first = stub.complete("s", "Цель: X", role="critic")
    second = stub.complete("s", "Цель: X", role="critic")
    third = stub.complete("s", "Цель: X", role="critic")
    assert first.lower().startswith("revise")
    assert second.strip().lower() == "accept"
    assert third.strip().lower() == "accept"


def test_stub_reset_restarts_critic_cycle():
    stub = StubLLM()
    assert stub.complete("s", "u", role="critic").lower().startswith("revise")
    assert stub.complete("s", "u", role="critic").lower().startswith("accept")
    stub.reset()
    assert stub.complete("s", "u", role="critic").lower().startswith("revise")


def test_stub_synthesizer_combines_parts():
    stub = StubLLM()
    user = "Цель: собрать отчёт\n\nПроработанные части:\n1. часть альфа\n2. часть бета"
    out = stub.complete("s", user, role="synthesizer")
    assert "альфа" in out and "бета" in out
    assert "собрать отчёт" in out


def test_stub_unknown_role_echoes():
    stub = StubLLM()
    out = stub.complete("s", "привет", role="weirdo")
    assert "привет" in out


# --- ClaudeLLM: предохранители БЕЗ сети ----------------------------------
def test_claude_no_key_returns_safe_fallback():
    ClaudeLLM.reset_budget()
    cfg = Config(anthropic_api_key="")  # нет ключа → нет клиента
    llm = ClaudeLLM(cfg)
    out = llm.complete("s", "u", role="worker")
    assert "fallback" in out.lower()


def test_claude_budget_exhausted_returns_fallback(monkeypatch):
    ClaudeLLM.reset_budget()
    cfg = Config(anthropic_api_key="sk-test", max_llm_calls=0)
    llm = ClaudeLLM(cfg)
    # Даже если клиента бы удалось создать — бюджет 0 не даёт вызвать API.
    # Подставим фиктивный клиент, чтобы проверять именно предохранитель бюджета.
    llm._client = object()
    out = llm.complete("s", "u", role="planner")
    assert "fallback" in out.lower()
    assert ClaudeLLM._calls_made == 0  # вызов не состоялся


def test_claude_api_error_returns_fallback(monkeypatch):
    ClaudeLLM.reset_budget()
    cfg = Config(anthropic_api_key="sk-test", max_llm_calls=10)
    llm = ClaudeLLM(cfg)

    class _Boom:
        class messages:
            @staticmethod
            def create(**kwargs):
                raise RuntimeError("network down")

    llm._client = _Boom()
    out = llm.complete("s", "u", role="worker")
    assert "fallback" in out.lower()
    assert ClaudeLLM._calls_made == 1  # неуспешный вызов тратит бюджет


def test_claude_success_extracts_text(monkeypatch):
    ClaudeLLM.reset_budget()
    cfg = Config(anthropic_api_key="sk-test", max_llm_calls=10)
    llm = ClaudeLLM(cfg)

    class _Block:
        text = "живой ответ"

    class _Resp:
        content = [_Block()]

    class _Fake:
        class messages:
            @staticmethod
            def create(**kwargs):
                return _Resp()

    llm._client = _Fake()
    out = llm.complete("s", "u", role="synthesizer")
    assert out == "живой ответ"
    assert ClaudeLLM._calls_made == 1


# --- фабрика get_llm -----------------------------------------------------
def test_get_llm_stub_default():
    assert isinstance(get_llm(Config(llm_backend="stub")), StubLLM)
    assert isinstance(get_llm(Config(llm_backend="unknown")), StubLLM)


def test_get_llm_claude():
    llm = get_llm(Config(llm_backend="claude", anthropic_api_key=""))
    assert isinstance(llm, ClaudeLLM)
    assert llm.name == "claude"


def test_claude_retries_once_on_transient_then_succeeds(monkeypatch):
    """ФИКС Мартина #2: один повтор на транзиентную ошибку (429/overloaded)."""
    import mad.llm.claude as cl
    from mad.config import Config

    class _Resp:
        content = [type("B", (), {"text": "готово"})()]

    class _FlakyMessages:
        def __init__(self): self.n = 0
        def create(self, **kw):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("Error 529 overloaded")
            return _Resp()

    class _Client:
        def __init__(self): self.messages = _FlakyMessages()

    monkeypatch.setattr(cl.time, "sleep", lambda s: None)  # без реальной задержки
    cl.ClaudeLLM.reset_budget()
    g = cl.ClaudeLLM(Config(anthropic_api_key="x"))
    g._client = _Client()
    assert g.complete("s", "u", role="worker") == "готово"  # второй заход успешен
