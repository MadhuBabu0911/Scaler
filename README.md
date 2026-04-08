# 📧 OpenEnv: Email Triage

**A real-world AI agent environment for email management — flag urgent messages, categorize by topic, compose professional replies.**

[![OpenEnv](https://img.shields.io/badge/OpenEnv-1.0.0-blue)](https://openenv.dev)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Spaces-orange)](https://huggingface.co/spaces/openenv/email-triage)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Why This Environment?

Email triage is one of the most universal knowledge-work tasks — every professional does it daily. Yet it requires a nuanced blend of:

- **Classification** — urgency detection, topic categorization
- **Natural language understanding** — reading intent behind polite/angry/sensitive messages
- **Generation** — crafting contextually-appropriate replies with the right tone

It's a perfect test for real-world agent capability, with clear ground truth and graders that can evaluate performance programmatically.

---

## Environment Overview

| Property | Value |
|---|---|
| Domain | Productivity / Email Management |
| Tasks | 3 (Easy → Medium → Hard) |
| Action space | `{read, reply, archive, flag, delete, label, forward, no_op}` |
| Observation space | Inbox of Email objects (bodies masked until read) |
| Reward range | −1.0 to +1.0 per step |
| Grader score | 0.0 – 1.0 per episode |

---

## Tasks

### Task 1: Urgent Email Identification (`task1_flag_urgent`) — **Easy**

**Objective:** Given 8 emails (3 truly urgent, 5 noise), flag all urgent emails and avoid flagging the rest.

**Emails include:**
- CEO message: board meeting moved to 9am tomorrow
- SysAdmin: production server down, customers impacted
- HR: benefits enrollment closes today (hard deadline)
- Newsletters, LinkedIn notifications, promotional emails (should NOT be flagged)

**Grader:** `score = recall(urgent) * 0.7 + (1 - FPR) * 0.3`  
*A perfect agent scores 1.0. Flagging all emails scores ~0.3.*

**Expected difficulty:** A good LLM should score 0.85–1.0.

---

### Task 2: Email Categorization & Routing (`task2_categorize`) — **Medium**

**Objective:** Apply exactly one category label to each of 10 business emails for routing.

**Valid labels:** `billing`, `engineering`, `vendor`, `recruiting`, `legal`, `marketing`, `finance`, `social`, `security`, `management`

**Emails include:** Invoice payment follow-up, PR review request, support ticket update, job applicant notification, NDA review, co-marketing proposal, AWS cost report, team lunch invite, unusual login alert, Q2 planning request.

**Grader:** Full credit (1.0) per correct label, partial credit (0.5) for related category. Mean across 10 emails.  
*A perfect agent scores 1.0. Random labeling scores ~0.1.*

**Expected difficulty:** Strong LLMs score 0.75–0.95; weaker models struggle with ambiguous emails (e.g., an AWS cost report could be "finance" or "engineering").

---

### Task 3: Professional Email Reply Composition (`task3_reply`) — **Hard**

**Objective:** Compose appropriate professional replies to 5 high-stakes emails, each with different tone requirements.

**Emails include:**
1. **Angry enterprise client** — 6-hour outage cost them $50k, threatening to leave
2. **Fortune 500 VIP prospect** — VP of Engineering at 2,000-person company, requesting enterprise pricing + 99.99% SLA
3. **Burned-out employee** — Working 60-70hr weeks, considering leaving
4. **Technical partnership proposal** — Deep integration with webhooks, OAuth, co-branded SDK
5. **Journalist from TechCrunch** — Asking for comment on layoff rumors, 5pm deadline

**Grader:** Keyword-heuristic scorer per email checks for required elements (apology + action plan, SLA mention + meeting ask, empathy + concrete next steps, etc.). Mean score across 5 replies.  
*A perfect agent scores 0.95–1.0. Vanilla GPT-3.5 scores ~0.60–0.75.*

**Expected difficulty:** Genuinely hard. The journalist email requires careful deflection. The employee email requires empathy without over-promising. Frontier models (GPT-4o) score ~0.85.

---

## Action & Observation Space

### Observation (`GET /state` or returned from `/step` and `/reset`)

```json
{
  "inbox": [
    {
      "id": "u1",
      "sender": "ceo@company.com",
      "subject": "URGENT: Board meeting moved to 9am tomorrow",
      "body": "Everyone, the board meeting has been moved...",
      "timestamp": "2024-01-15T08:00:00Z",
      "labels": [],
      "is_read": false,
      "attachments": []
    }
  ],
  "current_email": null,
  "sent_count": 0,
  "archived_count": 0,
  "flagged_count": 0,
  "step_number": 0,
  "task_id": "task1_flag_urgent",
  "task_instructions": "...",
  "time_remaining": 25
}
```

> **Important:** Email `body` is masked as `"[unread — use read action to open]"` until the agent takes a `read` action on it. This simulates realistic information-gathering behavior.

### Action (posted to `/step`)

```json
{
  "action": {
    "action_type": "flag",
    "email_id": "u1",
    "reasoning": "CEO message about moved board meeting — clearly urgent"
  }
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `action_type` | string | ✅ | One of: `read`, `reply`, `archive`, `flag`, `delete`, `label`, `forward`, `no_op` |
| `email_id` | string | For most actions | ID of the target email |
| `reply_text` | string | For `reply` | The reply body |
| `forward_to` | string | For `forward` | Recipient email address |
| `label_name` | string | For `label` | Category label to apply |
| `reasoning` | string | Optional | Agent's reasoning (logged, not scored) |

---

## Reward Function

The reward function provides signal at every step, not just episode end:

| Event | Reward |
|---|---|
| Base step cost | −0.01 |
| `no_op` action | −0.02 |
| Reading an unread email | +0.01 |
| Acting on an email you read first | +0.02 |
| Writing a substantive reply (>50 chars) | +0.02 |
| **Episode grader score (primary)** | **0.0 – 1.0** |

The step penalty encourages efficient agents. The read-before-act bonus encourages proper information gathering before taking action. The grader score (from `/grader`) is the primary metric used in evaluation.

---

## Baseline Scores

### Rule-Based Agent (No LLM, deterministic)

| Task | Difficulty | Score | Steps |
|---|---|---|---|
| `task1_flag_urgent` | Easy | **1.00** | 16 |
| `task2_categorize` | Medium | **1.00** | 20 |
| `task3_reply` | Hard | **0.91** | 10 |
| **Mean** | | **0.97** | |

*The rule-based agent uses keyword matching for Tasks 1 & 2 and pre-written templates for Task 3.*

### LLM Agent (GPT-4o-mini, expected)

| Task | Difficulty | Expected Score |
|---|---|---|
| `task1_flag_urgent` | Easy | 0.85 – 1.00 |
| `task2_categorize` | Medium | 0.70 – 0.90 |
| `task3_reply` | Hard | 0.55 – 0.80 |

---

## Setup & Usage

### Option 1: Docker (recommended)

```bash
# Build
docker build -t openenv-email-triage .

# Run
docker run -p 8000:8000 openenv-email-triage

# Verify
curl http://localhost:8000/health
```

### Option 2: Local Python

```bash
# Install dependencies
pip install -r requirements.txt

# Start server
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Verify
curl http://localhost:8000/health
```

### Option 3: Hugging Face Spaces

Visit: `https://huggingface.co/spaces/openenv/email-triage`

The Space starts automatically. No setup required.

---

## API Usage

### Reset to a task

```bash
curl -X POST http://localhost:8000/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task1_flag_urgent"}'
```

### Take a step

```bash
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{
    "action": {
      "action_type": "read",
      "email_id": "u1",
      "reasoning": "Reading first email"
    }
  }'
```

### Get current grader score

```bash
curl http://localhost:8000/grader
```

### Get baseline scores (no API key needed)

```bash
curl http://localhost:8000/baseline
```

### List tasks and action schema

```bash
curl http://localhost:8000/tasks
```

---

## Running the LLM Baseline Agent

```bash
# Rule-based (no API key needed)
python baseline_inference.py --rule-based

# LLM agent (requires OpenAI API key)
OPENAI_API_KEY=sk-... python baseline_inference.py --all --model gpt-4o-mini

# Single task
OPENAI_API_KEY=sk-... python baseline_inference.py --task task3_reply
```

Results are written to `baseline_results.json`.

---

## Project Structure

```
openenv-email-triage/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI server (all HTTP endpoints)
│   ├── env.py           # EmailTriageEnv (step/reset/state logic)
│   └── models.py        # Typed Pydantic models (Observation, Action, Reward)
├── tasks/
│   ├── __init__.py
│   └── definitions.py   # All 3 tasks with email corpora and graders
├── baseline_inference.py # LLM + rule-based agent scripts
├── openenv.yaml          # OpenEnv spec metadata
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## OpenEnv Spec Compliance

| Requirement | Status |
|---|---|
| Typed Pydantic models (Observation, Action, Reward) | ✅ |
| `step(action)` → `(obs, reward, done, info)` | ✅ |
| `reset()` → initial observation | ✅ |
| `state()` → current state | ✅ |
| `openenv.yaml` with metadata | ✅ |
| 3+ tasks with difficulty range | ✅ |
| Graders produce 0.0–1.0 scores | ✅ |
| Deterministic, reproducible graders | ✅ |
| Partial progress reward signal | ✅ |
| `/baseline` endpoint | ✅ |
| `/grader` endpoint | ✅ |
| `/tasks` endpoint with action schema | ✅ |
| Dockerfile | ✅ |
| Baseline inference script | ✅ |

---

## License

MIT License. See [LICENSE](LICENSE).
