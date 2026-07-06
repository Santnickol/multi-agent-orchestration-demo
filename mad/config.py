"""Конфигурация мульти-агентного демо. Через env, секреты только из окружения."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Config:
    llm_backend: str = "stub"          # "stub" (офлайн) | "claude" (живой)
    max_revisions: int = 1             # ограничение циклов доработки (анти-зацикливание)
    max_subtasks: int = 4
    # Claude
    anthropic_api_key: str = ""
    claude_model: str = "claude-haiku-4-5-20251001"
    max_llm_calls: int = 300

    @staticmethod
    def from_env() -> "Config":
        return Config(
            llm_backend=os.getenv("MAD_LLM_BACKEND", "stub").strip().lower(),
            max_revisions=int(os.getenv("MAD_MAX_REVISIONS", "1")),
            max_subtasks=int(os.getenv("MAD_MAX_SUBTASKS", "4")),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            claude_model=os.getenv("MAD_CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
            max_llm_calls=int(os.getenv("MAD_MAX_LLM_CALLS", "300")),
        )
