"""
tests/test_env.py — Automated test suite for OpenEnv Email Triage.
Run: pytest tests/ -v
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

try:
    from pydantic import BaseModel as PydanticBaseModel
    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False

from app.models import Action, Observation, Reward, EnvironmentState, Email
from app.env import EmailTriageEnv
from tasks.definitions import ALL_TASKS, CORRECT_LABELS, TRULY_URGENT, _score_reply


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def env1():
    return EmailTriageEnv("task1_flag_urgent")

@pytest.fixture
def env2():
    return EmailTriageEnv("task2_categorize")

@pytest.fixture
def env3():
    return EmailTriageEnv("task3_reply")


# ── Core API tests ────────────────────────────────────────────────────────────

class TestReset:
    def test_reset_returns_observation(self, env1):
        obs = env1.reset()
        assert obs is not None
        assert len(obs.inbox) == 8

    def test_reset_clears_state(self, env1):
        # Do some actions then reset
        obs = env1.reset()
        env1.step(Action(action_type="read", email_id=obs.inbox[0].id))
        env1.reset()
        state = env1.state()
        assert state.step == 0
        assert len(state.read_ids) == 0

    def test_reset_with_task_id(self, env1):
        obs = env1.reset("task2_categorize")
        assert len(obs.inbox) == 10
        assert obs.task_id == "task2_categorize"

    def test_reset_invalid_task_raises(self, env1):
        with pytest.raises((ValueError, Exception)):
            env1.reset("nonexistent_task")


class TestStep:
    def test_step_returns_four_tuple(self, env1):
        env1.reset()
        result = env1.step(Action(action_type="no_op"))
        assert len(result) == 4
        obs, reward, done, info = result
        assert obs is not None
        assert reward is not None
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_step_increments_step_counter(self, env1):
        env1.reset()
        for i in range(3):
            env1.step(Action(action_type="no_op"))
        assert env1.state().step == 3

    def test_step_after_done_raises(self, env1):
        env1.reset()
        env1._state.done = True
        with pytest.raises(RuntimeError):
            env1.step(Action(action_type="no_op"))

    def test_read_reveals_email_body(self, env1):
        obs = env1.reset()
        email_id = obs.inbox[0].id
        assert obs.inbox[0].body == "[unread — use read action to open]"
        env1.step(Action(action_type="read", email_id=email_id))
        obs2 = env1._build_observation()
        assert obs2.inbox[0].body != "[unread — use read action to open]"

    def test_done_at_max_steps(self, env1):
        env1.reset()
        env1._task = type(env1._task)(
            task_id=env1._task.task_id,
            name=env1._task.name,
            description=env1._task.description,
            difficulty=env1._task.difficulty,
            instructions=env1._task.instructions,
            emails=env1._task.emails,
            grader=env1._task.grader,
            max_steps=2,
        )
        env1._state.step = 0
        env1.step(Action(action_type="no_op"))
        _, _, done, _ = env1.step(Action(action_type="no_op"))
        assert done is True


class TestState:
    def test_state_returns_environment_state(self, env1):
        env1.reset()
        state = env1.state()
        assert state is not None
        assert state.step == 0

    def test_state_is_copy(self, env1):
        env1.reset()
        state = env1.state()
        state.step = 999
        assert env1.state().step != 999

    def test_flag_recorded_in_state(self, env1):
        obs = env1.reset()
        email_id = obs.inbox[0].id
        env1.step(Action(action_type="read", email_id=email_id))
        env1.step(Action(action_type="flag", email_id=email_id))
        state = env1.state()
        assert email_id in state.flagged_ids

    def test_label_recorded_in_state(self, env2):
        obs = env2.reset()
        email_id = obs.inbox[0].id
        env2.step(Action(action_type="read", email_id=email_id))
        env2.step(Action(action_type="label", email_id=email_id, label_name="billing"))
        state = env2.state()
        assert state.labels_applied.get(email_id) == "billing"

    def test_reply_recorded_in_state(self, env3):
        obs = env3.reset()
        email_id = obs.inbox[0].id
        env3.step(Action(action_type="read", email_id=email_id))
        env3.step(Action(action_type="reply", email_id=email_id, reply_text="Thank you for reaching out."))
        state = env3.state()
        assert email_id in state.replied_ids
        assert len(state.reply_log) == 1


# ── Reward tests ──────────────────────────────────────────────────────────────

class TestReward:
    def test_reward_in_range(self, env1):
        env1.reset()
        _, reward, _, _ = env1.step(Action(action_type="no_op"))
        assert -1.0 <= reward.value <= 1.0

    def test_no_op_gives_negative_reward(self, env1):
        env1.reset()
        _, reward, _, _ = env1.step(Action(action_type="no_op"))
        assert reward.value < 0

    def test_read_gives_bonus(self, env1):
        obs = env1.reset()
        email_id = obs.inbox[0].id
        _, reward_noop, _, _ = env1.step(Action(action_type="no_op"))
        env1.reset()
        _, reward_read, _, _ = env1.step(Action(action_type="read", email_id=email_id))
        assert reward_read.value > reward_noop.value

    def test_reward_has_breakdown(self, env1):
        env1.reset()
        _, reward, _, _ = env1.step(Action(action_type="no_op"))
        assert isinstance(reward.breakdown, dict)
        assert len(reward.breakdown) > 0

    def test_reward_has_explanation(self, env1):
        env1.reset()
        _, reward, _, _ = env1.step(Action(action_type="no_op"))
        assert isinstance(reward.explanation, str)
        assert len(reward.explanation) > 0


# ── Grader tests ──────────────────────────────────────────────────────────────

class TestGraders:
    def test_grader_returns_float(self, env1):
        env1.reset()
        score = env1.grade()
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_task1_perfect_score(self, env1):
        obs = env1.reset()
        for email in obs.inbox:
            env1.step(Action(action_type="read", email_id=email.id))
        obs2 = env1._build_observation()
        for email in obs2.inbox:
            if any(kw in email.subject for kw in ["URGENT", "CRITICAL", "Action Required"]):
                env1.step(Action(action_type="flag", email_id=email.id))
            else:
                env1.step(Action(action_type="archive", email_id=email.id))
        score = env1.grade()
        assert score == 1.0

    def test_task1_no_action_scores_zero(self, env1):
        env1.reset()
        score = env1.grade()
        assert score < 0.4  # no flags = 0 TPR = low score

    def test_task2_perfect_score(self, env2):
        obs = env2.reset()
        for email in obs.inbox:
            env2.step(Action(action_type="read", email_id=email.id))
        for email_id, label in CORRECT_LABELS.items():
            env2.step(Action(action_type="label", email_id=email_id, label_name=label))
        score = env2.grade()
        assert score == 1.0

    def test_task2_wrong_labels_low_score(self, env2):
        obs = env2.reset()
        for email in obs.inbox:
            env2.step(Action(action_type="label", email_id=email.id, label_name="wrong_category"))
        score = env2.grade()
        assert score == 0.0

    def test_task3_reply_grader_scores_in_range(self, env3):
        obs = env3.reset()
        for email in obs.inbox:
            env3.step(Action(action_type="read", email_id=email.id))
        for email in obs.inbox:
            env3.step(Action(action_type="reply", email_id=email.id, reply_text="Thank you."))
        score = env3.grade()
        assert 0.0 <= score <= 1.0

    def test_task3_good_replies_high_score(self, env3):
        TEMPLATES = {
            "r1": "I sincerely apologize for the outage that impacted your business. Our engineering team has implemented measures to prevent recurrence. I would like to discuss compensation and steps on a call.",
            "r2": "Thank you for reaching out! We offer 99.99% SLA uptime, dedicated SSO integration, and dedicated enterprise account support. Can I schedule a demo call this week to discuss pricing?",
            "r3": "Thank you for sharing this with me. I hear you and understand how unsustainable this workload is. Let us meet to discuss your workload and find support and a solution.",
            "r4": "Thank you for the technical proposal. I have reviewed the webhook integration, OAuth 2.0 authentication, and co-branded SDK. Our engineer and architect team is interested. Can we schedule a call next week?",
            "r5": "Thank you for reaching out. I cannot confirm or deny this. For official statements please contact our communications and press team for an official response.",
        }
        obs = env3.reset()
        for email in obs.inbox:
            env3.step(Action(action_type="read", email_id=email.id))
        for email_id, reply in TEMPLATES.items():
            env3.step(Action(action_type="reply", email_id=email_id, reply_text=reply))
        score = env3.grade()
        assert score >= 0.7

    def test_grader_score_in_bounds(self):
        for task_id in ALL_TASKS:
            env = EmailTriageEnv(task_id)
            env.reset()
            score = env.grade()
            assert 0.0 <= score <= 1.0, f"{task_id} score {score} out of bounds"

    def test_grader_deterministic(self, env1):
        """Same actions should produce same score every time."""
        scores = []
        for _ in range(3):
            obs = env1.reset()
            for email in obs.inbox:
                env1.step(Action(action_type="flag", email_id=email.id))
            scores.append(env1.grade())
        assert len(set(scores)) == 1, f"Non-deterministic grader: {scores}"


# ── Individual reply grader tests ─────────────────────────────────────────────

class TestReplyGrader:
    def test_empty_reply_scores_zero(self):
        assert _score_reply("r1", "") == 0.0
        assert _score_reply("r1", "hi") == 0.0

    def test_good_angry_client_reply(self):
        reply = "I sincerely apologize for the outage. We will compensate you and have taken steps to prevent recurrence. Please schedule a call with me."
        score = _score_reply("r1", reply)
        assert score >= 0.7

    def test_good_journalist_reply_avoids_confirmation(self):
        reply = "Thank you for reaching out. I cannot confirm or deny rumors. Please contact our press team for an official statement."
        score = _score_reply("r5", reply)
        assert score >= 0.7

    def test_bad_journalist_reply_confirms_layoffs(self):
        reply = "Yes, I confirm the layoffs are planned for next quarter."
        score = _score_reply("r5", reply)
        assert score < 0.4  # confirmed = fails the no-confirm check

    def test_all_email_ids_handled(self):
        for email_id in ["r1", "r2", "r3", "r4", "r5"]:
            score = _score_reply(email_id, "Thank you for your message.")
            assert 0.0 <= score <= 1.0


# ── Task metadata tests ───────────────────────────────────────────────────────

class TestTaskMetadata:
    def test_three_tasks_exist(self):
        assert len(ALL_TASKS) == 3

    def test_all_task_ids_valid(self):
        expected = {"task1_flag_urgent", "task2_categorize", "task3_reply"}
        assert set(ALL_TASKS.keys()) == expected

    def test_difficulty_progression(self):
        difficulties = {t.task_id: t.difficulty for t in ALL_TASKS.values()}
        assert difficulties["task1_flag_urgent"] == "easy"
        assert difficulties["task2_categorize"] == "medium"
        assert difficulties["task3_reply"] == "hard"

    def test_each_task_has_emails(self):
        for task in ALL_TASKS.values():
            assert len(task.emails) >= 3

    def test_each_task_has_grader(self):
        for task in ALL_TASKS.values():
            assert callable(task.grader)

    def test_task_info(self):
        env = EmailTriageEnv("task1_flag_urgent")
        info = env.task_info()
        assert "task_id" in info
        assert "name" in info
        assert "difficulty" in info
        assert "max_steps" in info
