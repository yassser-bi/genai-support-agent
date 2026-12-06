from pathlib import Path

import pytest

from agent.knowledge import HashingEmbedding, KnowledgeBase
from agent.llm.base import LLMResponse
from agent.tools.business import SupportBackend, build_registry

ROOT = Path(__file__).parent.parent


class ScriptedLLM:
    """Faux LLM qui renvoie une suite de réponses prédéfinies et enregistre les appels."""

    name = "scripted"

    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.calls = []

    def chat(self, system, messages, tools):
        self.calls.append({"system": system, "messages": list(messages), "tools": tools})
        return self.responses.pop(0) if self.responses else LLMResponse(text="fin")


@pytest.fixture(scope="session")
def kb():
    return KnowledgeBase(ROOT / "data" / "faq", HashingEmbedding(), top_k=3)


@pytest.fixture
def backend():
    return SupportBackend(ROOT / "data" / "orders.json")


@pytest.fixture
def registry(kb, backend):
    return build_registry(kb, backend)
