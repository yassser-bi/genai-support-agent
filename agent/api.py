"""API FastAPI de l'agent, avec mémoire de conversation par session."""
import logging
import uuid
from dataclasses import asdict
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.config import get_settings
from agent.core import Agent, trim_history
from agent.knowledge import KnowledgeBase, build_embedding
from agent.llm.base import Message
from agent.llm.factory import build_llm
from agent.tools.business import SupportBackend, build_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

settings = get_settings()
app = FastAPI(title="GenAI Support Agent", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

SESSIONS: dict[str, list[Message]] = {}


@lru_cache
def get_agent() -> Agent:
    kb = KnowledgeBase(settings.knowledge_dir, build_embedding(settings), settings.kb_top_k)
    backend = SupportBackend("data/orders.json")
    return Agent(build_llm(settings), build_registry(kb, backend), settings.max_steps, settings.max_input_chars)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    blocked: bool
    steps: int
    trace: list[dict]
    usage: dict


@app.get("/health")
def health(agent: Agent = Depends(get_agent)):
    return {"status": "ok", "llm": agent.llm.name, "tools": [s.name for s in agent.tools.specs()]}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, agent: Agent = Depends(get_agent)):
    session_id = req.session_id or uuid.uuid4().hex
    history = SESSIONS.setdefault(session_id, [])
    result = agent.run(req.message, history)
    SESSIONS[session_id] = trim_history(history, settings.max_history_messages)
    return ChatResponse(
        session_id=session_id,
        answer=result.answer,
        blocked=result.blocked,
        steps=result.steps,
        trace=[asdict(t) for t in result.trace],
        usage=asdict(result.usage),
    )


@app.delete("/sessions/{session_id}")
def reset(session_id: str):
    if SESSIONS.pop(session_id, None) is None:
        raise HTTPException(status_code=404, detail="Session inconnue")
    return {"status": "deleted"}
