import os
from typing import List

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from demo.llm_client import NotConfigured, OpenAICompatLLM
from demo.pipeline import MAX_CHARS, MAX_MESSAGES, run_turn
from demo.ratelimit import RateLimiter

app = FastAPI(title="Voice agent demo", docs_url=None, redoc_url=None, openapi_url=None)

origins = [o.strip() for o in os.environ.get("DEMO_ALLOWED_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["content-type"])

limiter = RateLimiter(
    per_minute=int(os.environ.get("DEMO_PER_MINUTE", "6")),
    per_day=int(os.environ.get("DEMO_PER_DAY", "40")),
    global_per_day=int(os.environ.get("DEMO_GLOBAL_PER_DAY", "400")),
)
_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = OpenAICompatLLM()
    return _llm


class Msg(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=MAX_CHARS)


class ChatIn(BaseModel):
    messages: List[Msg] = Field(min_length=1, max_length=MAX_MESSAGES)


def client_id(request: Request) -> str:
    # Rightmost entry: appended by the platform's proxy, so a visitor cannot choose it
    # (the first entry can be forged). The global daily cap backs this up either way.
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/chat")
def chat(body: ChatIn, request: Request):
    msgs = [m.model_dump() for m in body.messages]
    if msgs[-1]["role"] != "user":
        raise HTTPException(400, "last message must be from the user")
    ok, why = limiter.check(client_id(request))
    if not ok:
        raise HTTPException(429, {"daily_cap": "The demo's daily limit has been reached. Try again tomorrow.",
                                  "per_day": "You've reached today's limit for this demo.",
                                  "per_minute": "Slow down a little and try again in a minute."}[why])
    try:
        llm = get_llm()
    except NotConfigured:
        raise HTTPException(503, "The demo model is not configured on the server.")
    try:
        return run_turn(msgs, llm)
    except HTTPException:
        raise
    except Exception:
        # Never echo internals or the user's text. The message is deliberately generic.
        raise HTTPException(502, "The language model did not answer. Please try again.")
