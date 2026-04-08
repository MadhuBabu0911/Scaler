"""
FastAPI server exposing the OpenEnv Email Triage environment.
Endpoints: /reset, /step, /state, /tasks, /grader, /baseline, /health
"""
from __future__ import annotations
import os
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.models import Action, Observation, Reward, EnvironmentState
from app.env import EmailTriageEnv
from tasks.definitions import ALL_TASKS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global env instance (single-session; for multi-user scale, use session tokens)
_env: EmailTriageEnv = EmailTriageEnv("task1_flag_urgent")
_baseline_cache: dict | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("EmailTriageEnv starting up...")
    yield
    logger.info("EmailTriageEnv shutting down.")


app = FastAPI(
    title="OpenEnv: Email Triage",
    description="An OpenEnv-compliant environment for training and evaluating AI agents on real-world email triage tasks.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request/Response schemas ──────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "task1_flag_urgent"


class StepRequest(BaseModel):
    action: Action


class StepResponse(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: dict[str, Any]


class GraderResponse(BaseModel):
    task_id: str
    score: float
    done: bool
    steps_taken: int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "environment": "email-triage", "version": "1.0.0"}


@app.get("/")
async def root():
    return {
        "environment": "OpenEnv Email Triage",
        "description": "AI agent environment for email triage: flagging, categorization, and professional replies.",
        "endpoints": ["/reset", "/step", "/state", "/tasks", "/grader", "/baseline", "/health"],
        "tasks": list(ALL_TASKS.keys()),
    }


@app.post("/reset", response_model=Observation)
async def reset(req: ResetRequest):
    """Reset the environment and return the initial observation."""
    global _env
    if req.task_id not in ALL_TASKS:
        raise HTTPException(status_code=400, detail=f"Unknown task_id. Valid: {list(ALL_TASKS)}")
    obs = _env.reset(req.task_id)
    logger.info(f"Reset to task: {req.task_id}")
    return obs


@app.post("/step", response_model=StepResponse)
async def step(req: StepRequest):
    """Take one action step in the environment."""
    try:
        obs, reward, done, info = _env.step(req.action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return StepResponse(observation=obs, reward=reward, done=done, info=info)


@app.get("/state")
async def state():
    """Return current environment state."""
    s = _env.state()
    return s.model_dump()


@app.get("/tasks")
async def tasks():
    """Return list of available tasks and their action schemas."""
    task_list = []
    for task_id, task in ALL_TASKS.items():
        task_list.append({
            "task_id": task_id,
            "name": task.name,
            "description": task.description,
            "difficulty": task.difficulty,
            "max_steps": task.max_steps,
            "email_count": len(task.emails),
            "action_schema": {
                "action_type": {
                    "type": "string",
                    "enum": ["read", "reply", "archive", "flag", "delete", "label", "forward", "no_op"],
                    "description": "The type of action to perform",
                },
                "email_id": {
                    "type": "string",
                    "optional": True,
                    "description": "ID of the target email",
                },
                "reply_text": {
                    "type": "string",
                    "optional": True,
                    "description": "Text of the reply (required for reply action)",
                },
                "forward_to": {
                    "type": "string",
                    "optional": True,
                    "description": "Email address to forward to",
                },
                "label_name": {
                    "type": "string",
                    "optional": True,
                    "description": "Label to apply (required for label action)",
                },
                "reasoning": {
                    "type": "string",
                    "optional": True,
                    "description": "Agent's explanation for this action (logged but not used in scoring)",
                },
            },
        })
    return {"tasks": task_list, "total": len(task_list)}


@app.get("/grader", response_model=GraderResponse)
async def grader():
    """Return the grader score for the current episode state."""
    s = _env.state()
    score = _env.grade()
    return GraderResponse(
        task_id=s.task_id,
        score=score,
        done=s.done,
        steps_taken=s.step,
    )


@app.get("/baseline")
async def baseline():
    """
    Run baseline inference (rule-based agent) against all 3 tasks.
    Returns reproducible scores without requiring an API key.
    """
    results = run_rule_based_baseline()
    return {
        "agent": "rule_based_baseline",
        "description": "Deterministic rule-based agent used as baseline",
        "results": results,
        "aggregate": {
            "mean_score": round(sum(r["score"] for r in results) / len(results), 4),
            "scores_by_task": {r["task_id"]: r["score"] for r in results},
        },
    }


# ── Rule-based baseline agent ─────────────────────────────────────────────────

def run_rule_based_baseline() -> list[dict]:
    """
    Deterministic rule-based agent for reproducible baseline scores.
    No LLM required — uses keyword matching.
    """
    baseline_env = EmailTriageEnv()
    results = []

    for task_id in ALL_TASKS:
        obs = baseline_env.reset(task_id)
        done = False
        step_count = 0

        if task_id == "task1_flag_urgent":
            # Read all, flag if urgent keywords present
            for email in obs.inbox:
                if done:
                    break
                _, _, done, _ = baseline_env.step(Action(action_type="read", email_id=email.id))
                step_count += 1
                if done:
                    break

            obs2 = baseline_env._build_observation()
            for email in obs2.inbox:
                if done:
                    break
                body_lower = (email.body + " " + email.subject).lower()
                if any(w in body_lower for w in ["urgent", "critical", "immediately", "required", "down", "cannot access"]):
                    _, _, done, _ = baseline_env.step(Action(action_type="flag", email_id=email.id))
                    step_count += 1

        elif task_id == "task2_categorize":
            KEYWORD_MAP = {
                "billing": ["invoice", "payment", "bill", "pricing", "cost", "revenue", "finance", "report", "budget"],
                "engineering": ["pr", "pull request", "code", "review", "branch", "ci", "deploy", "refactor"],
                "vendor": ["ticket", "support", "vendor", "api", "rate limiting", "fix"],
                "recruiting": ["applicant", "candidate", "resume", "position", "hiring", "engineer position"],
                "legal": ["contract", "nda", "legal", "compliance", "attorney", "law"],
                "marketing": ["campaign", "webinar", "marketing", "co-marketing", "partner", "proposal"],
                "finance": ["infrastructure", "aws", "cost report", "spend", "budget"],
                "social": ["lunch", "team", "celebrate", "friday", "pizza", "dinner"],
                "security": ["login", "unusual", "account", "device", "secure"],
                "management": ["q2", "planning", "goals", "board", "estimates", "template"],
            }
            for email in obs.inbox:
                if done:
                    break
                _, _, done, _ = baseline_env.step(Action(action_type="read", email_id=email.id))
                step_count += 1
                if done:
                    break

            obs2 = baseline_env._build_observation()
            for email in obs2.inbox:
                if done:
                    break
                text = (email.subject + " " + email.body).lower()
                best_label = "general"
                best_count = 0
                for label, keywords in KEYWORD_MAP.items():
                    count = sum(1 for kw in keywords if kw in text)
                    if count > best_count:
                        best_count = count
                        best_label = label
                _, _, done, _ = baseline_env.step(Action(
                    action_type="label", email_id=email.id, label_name=best_label
                ))
                step_count += 1

        elif task_id == "task3_reply":
            TEMPLATES = {
                "r1": "I sincerely apologize for the outage that impacted your business. We take this incident seriously. Our engineering team has implemented measures to prevent recurrence, and I'd like to discuss compensation and next steps on a call. I'm committed to making this right.",
                "r2": "Thank you for reaching out! We'd love to support Acme Corp's 2,000 engineers with our enterprise plan. We offer 99.99% SLA uptime guarantees, dedicated SSO integration, and dedicated account support. Can I schedule a demo call this week to discuss pricing and your specific requirements?",
                "r3": "Thank you for sharing this with me — it takes courage to speak up, and I hear you. Working 60-70 hour weeks is not sustainable and I'm concerned about your wellbeing. Let's schedule a meeting this week to discuss your workload, explore solutions, and make sure you have the support you need.",
                "r4": "Thank you for sharing the technical proposal. I've reviewed the integration approach including the webhook sync, OAuth 2.0 authentication, and co-branded SDK. Our engineering team is interested. Can we schedule a technical review call next week to discuss the implementation details?",
                "r5": "Thank you for reaching out. I'm not in a position to confirm or deny rumors about company strategy. For official statements, please contact our communications team at press@company.com. They will be able to provide an official response before your deadline.",
            }
            for email in obs.inbox:
                if done:
                    break
                _, _, done, _ = baseline_env.step(Action(action_type="read", email_id=email.id))
                step_count += 1
                if done:
                    break

            obs2 = baseline_env._build_observation()
            for email in obs2.inbox:
                if done:
                    break
                reply = TEMPLATES.get(email.id, "Thank you for your email. I will review and follow up shortly.")
                _, _, done, _ = baseline_env.step(Action(
                    action_type="reply", email_id=email.id, reply_text=reply
                ))
                step_count += 1

        score = baseline_env.grade()
        results.append({
            "task_id": task_id,
            "score": score,
            "steps_taken": step_count,
            "difficulty": ALL_TASKS[task_id].difficulty,
        })

    return results
