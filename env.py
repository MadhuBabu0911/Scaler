"""
EmailTriageEnv — OpenEnv-compliant environment engine.
"""
from __future__ import annotations
import copy
from typing import Any

from app.models import (
    Action, Email, EnvironmentState, Observation, Reward
)
from tasks.definitions import ALL_TASKS, Task


class EmailTriageEnv:
    """
    OpenEnv-compliant Email Triage Environment.

    step(action)  → (Observation, Reward, done: bool, info: dict)
    reset(task_id) → Observation
    state()        → EnvironmentState
    """

    STEP_PENALTY = -0.01          # small penalty per step (encourages efficiency)
    NO_OP_PENALTY = -0.02         # penalty for doing nothing
    READ_BEFORE_ACT_BONUS = 0.02  # bonus for reading before acting on an email

    def __init__(self, task_id: str = "task1_flag_urgent"):
        self._task: Task = ALL_TASKS[task_id]
        self._state: EnvironmentState = self._make_initial_state()

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self, task_id: str | None = None) -> Observation:
        if task_id is not None:
            if task_id not in ALL_TASKS:
                raise ValueError(f"Unknown task_id '{task_id}'. Valid: {list(ALL_TASKS)}")
            self._task = ALL_TASKS[task_id]
        self._state = self._make_initial_state()
        return self._build_observation()

    def step(self, action: Action) -> tuple[Observation, Reward, bool, dict[str, Any]]:
        if self._state.done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        self._state.step += 1
        reward_value = self.STEP_PENALTY  # base cost per step
        breakdown: dict[str, float] = {"step_penalty": self.STEP_PENALTY}
        info: dict[str, Any] = {"action": action.action_type, "step": self._state.step}

        # ── Dispatch action ───────────────────────────────────────────────────
        if action.action_type == "no_op":
            reward_value += self.NO_OP_PENALTY
            breakdown["no_op_penalty"] = self.NO_OP_PENALTY

        elif action.action_type == "read":
            reward_value, breakdown = self._handle_read(action, reward_value, breakdown)

        elif action.action_type == "flag":
            reward_value, breakdown = self._handle_flag(action, reward_value, breakdown)

        elif action.action_type == "archive":
            reward_value, breakdown = self._handle_archive(action, reward_value, breakdown)

        elif action.action_type == "label":
            reward_value, breakdown = self._handle_label(action, reward_value, breakdown)

        elif action.action_type == "reply":
            reward_value, breakdown = self._handle_reply(action, reward_value, breakdown)

        elif action.action_type == "delete":
            self._handle_delete(action)

        elif action.action_type == "forward":
            self._handle_forward(action)

        # ── Check terminal conditions ─────────────────────────────────────────
        done = (
            self._state.step >= self._task.max_steps
            or self._all_emails_processed()
        )
        self._state.done = done

        reward = Reward(
            value=round(max(-1.0, min(1.0, reward_value)), 4),
            breakdown=breakdown,
            explanation=self._explain_reward(breakdown),
        )
        obs = self._build_observation()
        return obs, reward, done, info

    def state(self) -> EnvironmentState:
        return copy.deepcopy(self._state)

    def grade(self) -> float:
        """Run task grader and return episode score 0.0–1.0."""
        return self._task.grader(self._state)

    def task_info(self) -> dict:
        t = self._task
        return {
            "task_id": t.task_id,
            "name": t.name,
            "description": t.description,
            "difficulty": t.difficulty,
            "instructions": t.instructions,
            "max_steps": t.max_steps,
            "email_count": len(t.emails),
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _make_initial_state(self) -> EnvironmentState:
        return EnvironmentState(
            task_id=self._task.task_id,
            step=0,
            inbox=copy.deepcopy(self._task.emails),
        )

    def _build_observation(self) -> Observation:
        s = self._state
        current = next(
            (e for e in s.inbox if e.id == getattr(self, "_current_email_id", None)),
            None,
        )
        # Mask unread email bodies in inbox listing (to encourage read action)
        summarized_inbox = []
        for email in s.inbox:
            if email.id in s.read_ids or email.id in s.deleted_ids:
                summarized_inbox.append(email)
            else:
                summarized_inbox.append(email.model_copy(update={"body": "[unread — use read action to open]"}))

        return Observation(
            inbox=[e for e in summarized_inbox if e.id not in s.deleted_ids],
            current_email=current,
            sent_count=len(s.replied_ids),
            archived_count=len(s.archived_ids),
            flagged_count=len(s.flagged_ids),
            step_number=s.step,
            task_id=s.task_id,
            task_instructions=self._task.instructions,
            time_remaining=self._task.max_steps - s.step,
        )

    def _get_email(self, email_id: str | None) -> Email | None:
        if not email_id:
            return None
        return next((e for e in self._state.inbox if e.id == email_id), None)

    def _handle_read(self, action: Action, rv: float, bd: dict) -> tuple[float, dict]:
        email = self._get_email(action.email_id)
        if email and action.email_id not in self._state.read_ids:
            self._state.read_ids.add(action.email_id)
            email.is_read = True
            self._current_email_id = action.email_id
            rv += 0.01
            bd["read_bonus"] = 0.01
        return rv, bd

    def _handle_flag(self, action: Action, rv: float, bd: dict) -> tuple[float, dict]:
        if not action.email_id:
            return rv, bd
        was_read_first = action.email_id in self._state.read_ids
        self._state.flagged_ids.add(action.email_id)
        if was_read_first:
            rv += self.READ_BEFORE_ACT_BONUS
            bd["read_first_bonus"] = self.READ_BEFORE_ACT_BONUS
        return rv, bd

    def _handle_archive(self, action: Action, rv: float, bd: dict) -> tuple[float, dict]:
        if not action.email_id:
            return rv, bd
        self._state.archived_ids.add(action.email_id)
        return rv, bd

    def _handle_label(self, action: Action, rv: float, bd: dict) -> tuple[float, dict]:
        if not action.email_id or not action.label_name:
            return rv, bd
        was_read_first = action.email_id in self._state.read_ids
        self._state.labels_applied[action.email_id] = action.label_name.lower().strip()
        if was_read_first:
            rv += self.READ_BEFORE_ACT_BONUS
            bd["read_first_bonus"] = self.READ_BEFORE_ACT_BONUS
        return rv, bd

    def _handle_reply(self, action: Action, rv: float, bd: dict) -> tuple[float, dict]:
        if not action.email_id or not action.reply_text:
            return rv, bd
        was_read_first = action.email_id in self._state.read_ids
        self._state.replied_ids.add(action.email_id)
        self._state.reply_log.append({
            "email_id": action.email_id,
            "reply_text": action.reply_text,
        })
        if was_read_first:
            rv += self.READ_BEFORE_ACT_BONUS
            bd["read_first_bonus"] = self.READ_BEFORE_ACT_BONUS
        if action.reply_text and len(action.reply_text) > 50:
            rv += 0.02  # substantive reply bonus
            bd["substantive_reply_bonus"] = 0.02
        return rv, bd

    def _handle_delete(self, action: Action) -> None:
        if action.email_id:
            self._state.deleted_ids.add(action.email_id)

    def _handle_forward(self, action: Action) -> None:
        if action.email_id and action.forward_to:
            self._state.forwarded[action.email_id] = action.forward_to

    def _all_emails_processed(self) -> bool:
        """
        True if every non-deleted email has had a MEANINGFUL action beyond reading.
        Reading alone does not count as processing — the agent must flag/label/reply/archive.
        """
        all_ids = {e.id for e in self._state.inbox}
        active_ids = all_ids - self._state.deleted_ids

        # Actions that constitute genuine processing (not just reading)
        processed_ids = (
            self._state.flagged_ids
            | self._state.archived_ids
            | self._state.replied_ids
            | self._state.deleted_ids
            | set(self._state.labels_applied.keys())
            | set(self._state.forwarded.keys())
        )
        return active_ids.issubset(processed_ids)

    @staticmethod
    def _explain_reward(breakdown: dict[str, float]) -> str:
        parts = [f"{k}: {v:+.3f}" for k, v in breakdown.items()]
        return "; ".join(parts) if parts else "base step"
