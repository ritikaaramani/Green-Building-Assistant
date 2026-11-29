"""'Ask the assistant' endpoints: a grounded chatbot over the project's data (src/green_building/assistant).

POST /api/v1/assistant/chat    {question, history?, building_id?} -> answer, facts, sources, links
GET  /api/v1/assistant/status  whether the LLM is configured, and which model (never the key)

Public like the site's other read-only endpoints; protected by a question length limit and a per-IP rate limit.
"""
from __future__ import annotations

import os
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from src.green_building.assistant import llm, service

router = APIRouter(prefix="/api/v1/assistant", tags=["assistant"])
LIMITER = service.RateLimiter(limit=int(os.environ.get("GBA_ASSISTANT_RATE_PER_MIN", "12") or 12))


class Turn(BaseModel):
    role: str = Field(..., max_length=16)
    text: str = Field("", max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(..., max_length=4000, description=f"at most {service.MAX_QUESTION} characters are answered")
    history: List[Turn] = Field(default_factory=list, max_length=20)
    building_id: Optional[str] = Field(None, max_length=120, description="building of the previous answer (follow-ups)")


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")   # Vercel puts the client first
    if fwd.strip():
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@router.get("/status")
def status() -> dict:
    return {"available": llm.configured(), "model": llm.model(), "max_question_chars": service.MAX_QUESTION,
            "period": ["2016-01-01", "2017-12-31"]}


@router.post("/chat")
def chat(req: ChatRequest, request: Request) -> dict:
    if not LIMITER.allow(client_ip(request)):
        raise HTTPException(429, "Too many questions in a short time; please wait a minute and try again.")
    try:
        return service.answer(req.question, [t.model_dump() for t in req.history[-6:]], req.building_id)
    except service.TooLong as exc:
        raise HTTPException(413, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
