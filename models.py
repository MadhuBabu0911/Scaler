"""
OpenEnv Email Triage - Typed Pydantic Models
"""
from __future__ import annotations
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ── Observation ──────────────────────────────────────────────────────────────

class Email(BaseModel):
    id: str
    sender: str
    subject: str
    body: str
    timestamp: str
    thread_id: Optional[str] = None
    labels: list[str] = Field(default_factory=list)
    is_read: bool = False
    attachments: list[str] = Field(default_factory=list)


class Observation(BaseModel):
    inbox: list[Email]
    current_email: Optional[Email] = None
    sent_count: int = 0
    archived_count: int = 0
    flagged_count: int = 0
    step_number: int = 0
    task_id: str = ""
    task_instructions: str = ""
    time_remaining: int = 100  # budget in steps


# ── Action ───────────────────────────────────────────────────────────────────

ActionType = Literal[
    "read",       # open an email
    "reply",      # send a reply
    "archive",    # move to archive
    "flag",       # mark as important/urgent
    "delete",     # delete email
    "label",      # apply a label
    "forward",    # forward to someone
    "no_op",      # do nothing this step
]


class Action(BaseModel):
    action_type: ActionType
    email_id: Optional[str] = None          # target email
    reply_text: Optional[str] = None        # for reply actions
    forward_to: Optional[str] = None        # for forward actions
    label_name: Optional[str] = None        # for label actions
    reasoning: Optional[str] = None         # agent's explanation (logged)


# ── Reward ───────────────────────────────────────────────────────────────────

class Reward(BaseModel):
    value: float = Field(ge=-1.0, le=1.0)
    breakdown: dict[str, float] = Field(default_factory=dict)
    explanation: str = ""


# ── State ────────────────────────────────────────────────────────────────────

class EnvironmentState(BaseModel):
    task_id: str
    step: int
    inbox: list[Email]
    read_ids: set[str] = Field(default_factory=set)
    replied_ids: set[str] = Field(default_factory=set)
    archived_ids: set[str] = Field(default_factory=set)
    flagged_ids: set[str] = Field(default_factory=set)
    deleted_ids: set[str] = Field(default_factory=set)
    labels_applied: dict[str, str] = Field(default_factory=dict)   # email_id → label
    forwarded: dict[str, str] = Field(default_factory=dict)         # email_id → recipient
    reply_log: list[dict[str, str]] = Field(default_factory=list)
    done: bool = False

    class Config:
        arbitrary_types_allowed = True

    def model_dump(self, **kwargs):
        d = super().model_dump(**kwargs)
        d["read_ids"] = list(self.read_ids)
        d["replied_ids"] = list(self.replied_ids)
        d["archived_ids"] = list(self.archived_ids)
        d["flagged_ids"] = list(self.flagged_ids)
        d["deleted_ids"] = list(self.deleted_ids)
        return d
