"""Консольный адаптер к оркестратору — тонкий транспорт поверх ядра.

Запуск:
    python3 -m mad.console "составь план запуска Telegram-бота для кофейни"
    python3 -m mad.console            # цель спросит интерактивно

Бэкенд по умолчанию — офлайн StubLLM (детерминированный, без сети и затрат).
Включить живой Claude:
    MAD_LLM_BACKEND=claude ANTHROPIC_API_KEY=... python3 -m mad.console "..."
"""
from __future__ import annotations

import sys

from mad.config import Config
from mad.models import OrchestrationResult
from mad.orchestrator import Orchestrator


def _read_goal(argv: list[str]) -> str:
    """Цель — из аргументов командной строки или из интерактивного ввода."""
    args = [a for a in argv[1:] if a.strip()]
    if args:
        return " ".join(args).strip()
    try:
        return input("Цель: ").strip()
    except EOFError:
        return ""


def _hr(title: str = "") -> str:
    line = "─" * 64
    return f"{line}\n{title}\n{line}" if title else line


def render(result: OrchestrationResult) -> str:
    """Человекочитаемый отчёт: подзадачи → вердикт+доработки → финал → трейс."""
    out: list[str] = []

    out.append(_hr(f"ЦЕЛЬ: {result.goal}"))

    out.append("\nПОДЗАДАЧИ (Planner):")
    for st in result.subtasks:
        out.append(f"  {st.id}. {st.description}")

    verdict = result.critique.verdict.value if result.critique else "—"
    out.append(f"\nВЕРДИКТ КРИТИКА: {verdict}   |   доработок: {result.revisions}")
    if result.critique and result.critique.feedback:
        out.append(f"  замечания: {result.critique.feedback}")

    out.append("\n" + _hr("ФИНАЛ (Synthesizer)"))
    out.append(result.final)

    out.append("\n" + _hr("ТРЕЙС (кто что сделал)"))
    for i, e in enumerate(result.trace, 1):
        line = f"  {i:>2}. [{e.agent:<11}] {e.action}"
        if e.detail:
            line += f"\n        → {e.detail}"
        out.append(line)

    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    goal = _read_goal(argv)
    if not goal:
        print("Не указана цель. Пример: python3 -m mad.console \"план запуска бота\"")
        return 2

    cfg = Config.from_env()
    orch = Orchestrator(cfg)
    result = orch.run(goal)
    print(render(result))

    # Видимое предупреждение при полной деградации живого бэкенда: если ВСЕ ответы
    # агентов свелись к заглушке (напр. неверный ключ/модель), демо «работает», но
    # по сути пустое — не даём принять это за настоящий прогон.
    outputs = [result.final] + [s.output for s in result.step_results]
    if outputs and all("[claude:fallback]" in o for o in outputs):
        print(
            "\n⚠️  ВНИМАНИЕ: все агенты вернули заглушку — живой бэкенд недоступен "
            "(проверьте ANTHROPIC_API_KEY и id модели). Это не настоящий прогон.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
