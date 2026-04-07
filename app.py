"""
Email Triage Agent — FastAPI Server
====================================
Serves the OpenEnv environment over HTTP for HF Spaces deployment.
Endpoints follow the OpenEnv HTTP spec.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from email_triage_env import Action, EmailTriageEnv

app = FastAPI(
    title="Email Triage Agent — OpenEnv",
    description="Real-world email triage environment for RL agent evaluation.",
    version="1.0.0",
)

# In-memory session store (one session per task for simplicity)
_sessions: Dict[str, EmailTriageEnv] = {}


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task: str = "easy"
    session_id: Optional[str] = None


class StepRequest(BaseModel):
    session_id: str
    action: Dict[str, Any]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "name": "email-triage-agent",
        "version": "1.0.0",
        "tasks": ["easy", "medium", "hard"],
        "status": "ok",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
def reset(req: ResetRequest):
    session_id = req.session_id or str(uuid.uuid4())
    try:
        env = EmailTriageEnv(task=req.task)
        _sessions[session_id] = env
        obs = env.reset()
        return {
            "session_id": session_id,
            "observation": obs.model_dump(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step")
def step(req: StepRequest):
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found. Call /reset first.")
    try:
        action = Action(**req.action)
        obs, reward, done, info = env.step(action)
        return {
            "observation": obs.model_dump(),
            "reward": reward,
            "done": done,
            "info": info,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/state")
def state(session_id: str):
    env = _sessions.get(session_id)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return env.state()


@app.post("/close")
def close(session_id: str):
    env = _sessions.pop(session_id, None)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    env.close()
    return {"status": "closed", "score": env.episode_score()}


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {
                "name": "easy",
                "description": "Spam detection and basic priority classification (6 emails)",
                "difficulty": "easy",
                "max_steps": 6,
            },
            {
                "name": "medium",
                "description": "Multi-label triage with SLA-awareness (6 emails)",
                "difficulty": "medium",
                "max_steps": 6,
            },
            {
                "name": "hard",
                "description": "Full inbox-zero: priority + labels + reply stubs (8 emails)",
                "difficulty": "hard",
                "max_steps": 8,
            },
        ]
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)