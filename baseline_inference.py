#!/usr/bin/env python3
"""
baseline_inference.py — OpenAI-based LLM agent for OpenEnv Email Triage.

Usage:
    OPENAI_API_KEY=sk-... python baseline_inference.py
    OPENAI_API_KEY=sk-... python baseline_inference.py --task task2_categorize
    OPENAI_API_KEY=sk-... python baseline_inference.py --all --model gpt-4o-mini

The agent observes the environment, thinks via chain-of-thought, and emits
a structured Action JSON on every step.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import textwrap
import time

# ── Allow running from project root ──────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.env import EmailTriageEnv
from app.models import Action
from tasks.definitions import ALL_TASKS

try:
    from openai import OpenAI
except ImportError:
    print("openai package not found. Run: pip install openai")
    sys.exit(1)


SYSTEM_PROMPT = """You are an expert email management AI agent operating inside an email triage environment.

On each turn, you receive:
- A list of emails in the inbox (with id, sender, subject, body, labels)
- Current stats (sent, archived, flagged count)
- Task instructions
- Steps remaining

You must output EXACTLY one JSON object with this schema:
{
  "action_type": <one of: "read", "reply", "archive", "flag", "delete", "label", "forward", "no_op">,
  "email_id": <string or null>,
  "reply_text": <string or null>,
  "forward_to": <string or null>,
  "label_name": <string or null>,
  "reasoning": <string — brief explanation of your choice>
}

Rules:
- Always READ an email before acting on it (flagging, labeling, replying, archiving)
- Email bodies show "[unread — use read action to open]" until you read them
- Be efficient — complete the task within the step budget
- Output ONLY the JSON object, no markdown, no explanation outside the JSON
"""


def build_user_prompt(obs: dict, task_instructions: str) -> str:
    inbox_lines = []
    for email in obs.get("inbox", []):
        inbox_lines.append(
            f"  ID: {email['id']} | From: {email['sender']} | Subject: {email['subject']}\n"
            f"  Body: {email['body'][:300]}"
        )
    inbox_str = "\n\n".join(inbox_lines) if inbox_lines else "(empty)"

    return textwrap.dedent(f"""
    === TASK ===
    {task_instructions}

    === INBOX ({len(obs.get('inbox', []))} emails) ===
    {inbox_str}

    === STATS ===
    Step: {obs.get('step_number', '?')} | Steps remaining: {obs.get('time_remaining', '?')}
    Flagged: {obs.get('flagged_count', 0)} | Archived: {obs.get('archived_count', 0)} | Sent: {obs.get('sent_count', 0)}

    What is your next action? Output ONLY the JSON action object.
    """).strip()


def run_llm_agent(task_id: str, model: str = "gpt-4o-mini", max_steps: int = 50, verbose: bool = True) -> dict:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable not set.")

    client = OpenAI(api_key=api_key)
    env = EmailTriageEnv(task_id)
    obs = env.reset(task_id)
    obs_dict = obs.model_dump()

    total_reward = 0.0
    step = 0
    done = False

    if verbose:
        print(f"\n{'='*60}")
        print(f"Task: {task_id} | Model: {model}")
        print(f"{'='*60}")

    while not done and step < max_steps:
        user_msg = build_user_prompt(obs_dict, obs_dict.get("task_instructions", ""))

        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.2,
                    max_tokens=512,
                )
                raw = response.choices[0].message.content.strip()
                # Strip markdown code fences if present
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                action_dict = json.loads(raw)
                break
            except (json.JSONDecodeError, Exception) as e:
                if attempt == 2:
                    action_dict = {"action_type": "no_op", "reasoning": f"parse error: {e}"}
                time.sleep(1)

        try:
            action = Action(**action_dict)
        except Exception:
            action = Action(action_type="no_op")

        obs_obj, reward, done, info = env.step(action)
        obs_dict = obs_obj.model_dump()
        total_reward += reward.value
        step += 1

        if verbose:
            print(
                f"Step {step:02d} | {action.action_type:8s} | "
                f"email={action.email_id or '-':4s} | "
                f"reward={reward.value:+.3f} | "
                f"reason: {(action.reasoning or '')[:60]}"
            )

    final_score = env.grade()
    result = {
        "task_id": task_id,
        "model": model,
        "score": final_score,
        "steps_taken": step,
        "total_reward": round(total_reward, 4),
        "done": done,
    }

    if verbose:
        print(f"\n  Final grader score: {final_score:.4f}")
        print(f"  Steps taken: {step} | Total reward: {total_reward:.4f}")

    return result


def run_rule_based_baseline_local(task_id: str, verbose: bool = True) -> dict:
    """Run without API key using the rule-based agent."""
    import requests
    resp = requests.get("http://localhost:8000/baseline", timeout=30)
    data = resp.json()
    for r in data["results"]:
        if r["task_id"] == task_id:
            return r
    return {"task_id": task_id, "score": 0.0, "error": "not found"}


def main():
    parser = argparse.ArgumentParser(description="OpenEnv Email Triage — Baseline Inference")
    parser.add_argument("--task", default=None, help="Specific task_id to run")
    parser.add_argument("--all", action="store_true", help="Run all tasks")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--rule-based", action="store_true", help="Use rule-based agent (no API key needed)")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    if args.rule_based:
        # Pure local baseline — no API needed
        from app.main import run_rule_based_baseline
        results = run_rule_based_baseline()
        print("\n=== RULE-BASED BASELINE SCORES ===")
        for r in results:
            print(f"  {r['task_id']:30s} | difficulty={r['difficulty']:6s} | score={r['score']:.4f} | steps={r['steps_taken']}")
        mean = sum(r["score"] for r in results) / len(results)
        print(f"\n  Mean score: {mean:.4f}")
        return

    task_ids = list(ALL_TASKS) if args.all else [args.task or "task1_flag_urgent"]
    results = []

    for task_id in task_ids:
        if task_id not in ALL_TASKS:
            print(f"Unknown task: {task_id}. Valid: {list(ALL_TASKS)}")
            continue
        result = run_llm_agent(task_id, model=args.model, verbose=args.verbose)
        results.append(result)

    print("\n=== FINAL SCORES ===")
    for r in results:
        print(f"  {r['task_id']:30s} | score={r['score']:.4f} | steps={r['steps_taken']}")

    if len(results) > 1:
        mean = sum(r["score"] for r in results) / len(results)
        print(f"\n  Mean score: {mean:.4f}")

    # Write results to JSON
    out_path = "baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
