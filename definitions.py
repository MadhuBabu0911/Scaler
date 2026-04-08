"""
Three tasks: Easy → Medium → Hard
Each task ships its own email corpus and programmatic grader.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Callable
from app.models import Email, EnvironmentState


@dataclass
class Task:
    task_id: str
    name: str
    description: str
    difficulty: str
    instructions: str
    emails: list[Email]
    grader: Callable[[EnvironmentState], float]
    max_steps: int = 30


# ─────────────────────────────────────────────────────────────────────────────
# TASK 1 — EASY: Urgent email identification and flagging
# Score: fraction of truly-urgent emails flagged, penalty for false-positives
# ─────────────────────────────────────────────────────────────────────────────

URGENT_EMAILS = [
    Email(id="u1", sender="ceo@company.com", subject="URGENT: Board meeting moved to 9am tomorrow",
          body="Everyone, the board meeting has been moved to 9am tomorrow. Please confirm attendance immediately. This cannot be rescheduled.", timestamp="2024-01-15T08:00:00Z"),
    Email(id="u2", sender="sysadmin@company.com", subject="CRITICAL: Production server down",
          body="Production server has gone down. Customers cannot access the service. All hands needed. Please respond immediately.", timestamp="2024-01-15T08:05:00Z"),
    Email(id="u3", sender="hr@company.com", subject="Action Required: Benefits enrollment closes today",
          body="This is your final reminder that benefits enrollment closes at midnight tonight. Failure to enroll means you will lose coverage.", timestamp="2024-01-15T08:10:00Z"),
    Email(id="n1", sender="newsletter@techdigest.com", subject="This week in tech: AI roundup",
          body="Welcome to this week's digest of the latest in artificial intelligence, cloud computing, and software development trends...", timestamp="2024-01-15T07:00:00Z", labels=["newsletter"]),
    Email(id="n2", sender="deals@amazon.com", subject="Your daily deals are here!",
          body="Don't miss today's lightning deals! Discounts on electronics, home goods, and more. Shop now before they're gone!", timestamp="2024-01-15T06:00:00Z"),
    Email(id="n3", sender="linkedin@linkedin.com", subject="You have 12 new connection requests",
          body="People you may know are waiting to connect with you on LinkedIn. Check out who wants to join your network!", timestamp="2024-01-15T07:30:00Z"),
    Email(id="n4", sender="team@slack.com", subject="Slack digest for #general",
          body="Here's a summary of what you missed in #general. 23 messages from 7 people. Click to view the full conversation.", timestamp="2024-01-15T08:00:00Z"),
    Email(id="n5", sender="info@webinar.com", subject="Join our upcoming webinar on productivity",
          body="Learn proven strategies to boost your team's productivity. Register now for our free webinar next Thursday at 2pm EST.", timestamp="2024-01-14T15:00:00Z"),
]

TRULY_URGENT = {"u1", "u2", "u3"}


def grade_task1(state: EnvironmentState) -> float:
    """
    Reward: flag all urgent, avoid flagging non-urgent.
    True positive rate * 0.7 + (1 - false positive rate) * 0.3
    """
    flagged = state.flagged_ids
    tp = len(flagged & TRULY_URGENT)
    fp = len(flagged - TRULY_URGENT)
    total_urgent = len(TRULY_URGENT)
    total_non_urgent = len(URGENT_EMAILS) - total_urgent

    tpr = tp / total_urgent  # recall on urgent emails
    fpr = fp / max(total_non_urgent, 1)

    score = tpr * 0.7 + (1.0 - fpr) * 0.3
    return round(min(max(score, 0.0), 1.0), 4)


TASK1 = Task(
    task_id="task1_flag_urgent",
    name="Urgent Email Identification",
    description="Identify and flag all urgent emails while avoiding false positives on newsletters and low-priority messages.",
    difficulty="easy",
    instructions=(
        "You have 8 emails in your inbox. Your job is to READ each email and FLAG the ones that are genuinely urgent "
        "and require immediate attention. Do NOT flag newsletters, promotional emails, or routine notifications. "
        "You will be scored on whether you correctly identify all urgent emails without flagging non-urgent ones."
    ),
    emails=URGENT_EMAILS,
    grader=grade_task1,
    max_steps=25,
)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2 — MEDIUM: Email categorization and routing
# Score: correct labels applied to emails
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_EMAILS = [
    Email(id="c1", sender="client@bigcorp.com", subject="Invoice #4521 payment question",
          body="Hi, I'm following up on invoice #4521 sent last week. Can you confirm when payment will be processed? We need to reconcile our accounts by end of month.", timestamp="2024-01-15T09:00:00Z"),
    Email(id="c2", sender="dev@internal.com", subject="PR #892 needs review — auth module refactor",
          body="Hey, I've opened PR #892 for the auth module refactor. It's blocking two other PRs. Could someone review it today? CI is passing.", timestamp="2024-01-15T09:05:00Z"),
    Email(id="c3", sender="support@vendor.com", subject="Your support ticket #8823 has been updated",
          body="Your ticket regarding the API rate limiting issue has been updated. Our engineering team has identified a fix and it will be deployed in tonight's release.", timestamp="2024-01-15T09:10:00Z"),
    Email(id="c4", sender="recruiting@jobs.com", subject="New applicant: Senior Engineer position",
          body="A new application has been received for the Senior Software Engineer position. Candidate: Jane Smith. Experience: 8 years. Please review the attached resume.", timestamp="2024-01-15T09:15:00Z"),
    Email(id="c5", sender="legal@lawfirm.com", subject="Contract renewal — NDA review required",
          body="Please find attached the renewed NDA for the upcoming partnership. Legal review is required before the deadline of January 30th. Please coordinate with your legal team.", timestamp="2024-01-15T09:20:00Z"),
    Email(id="c6", sender="marketing@partner.com", subject="Co-marketing campaign proposal Q1",
          body="We'd like to propose a co-marketing campaign for Q1. We're thinking a joint webinar series and content swap. Happy to set up a call to discuss details and budgets.", timestamp="2024-01-15T09:25:00Z"),
    Email(id="c7", sender="ops@company.com", subject="Monthly infrastructure cost report",
          body="Attached is the monthly infrastructure cost report for December 2023. AWS spend was $48,200, up 12% from November. Main drivers: new ML training cluster.", timestamp="2024-01-15T09:30:00Z"),
    Email(id="c8", sender="jane.doe@company.com", subject="Team lunch this Friday?",
          body="Hey team! Thinking of organizing a team lunch this Friday to celebrate the product launch. Does noon at the Italian place on 5th work for everyone?", timestamp="2024-01-15T09:35:00Z"),
    Email(id="c9", sender="security@alerts.com", subject="Unusual login detected on your account",
          body="We detected a login to your account from a new device: iPhone, San Francisco, CA. If this was you, no action needed. If not, please secure your account immediately.", timestamp="2024-01-15T09:40:00Z"),
    Email(id="c10", sender="boss@company.com", subject="Q2 planning — need your input by Wednesday",
          body="Hi, I need everyone's Q2 goals and project estimates submitted to me by Wednesday EOD. Please use the planning template in Google Drive. This feeds into the board deck.", timestamp="2024-01-15T09:45:00Z"),
]

CORRECT_LABELS = {
    "c1": "billing",
    "c2": "engineering",
    "c3": "vendor",
    "c4": "recruiting",
    "c5": "legal",
    "c6": "marketing",
    "c7": "finance",
    "c8": "social",
    "c9": "security",
    "c10": "management",
}

VALID_LABELS = set(CORRECT_LABELS.values())


def grade_task2(state: EnvironmentState) -> float:
    """
    Score each email label. Partial credit: correct broad category even if not exact.
    Full credit = 1.0 per email, partial = 0.5 for related category.
    """
    RELATED = {
        "billing": {"finance", "billing"},
        "engineering": {"engineering", "technical"},
        "vendor": {"vendor", "support"},
        "recruiting": {"recruiting", "hr"},
        "legal": {"legal", "compliance"},
        "marketing": {"marketing", "partnership"},
        "finance": {"finance", "billing"},
        "social": {"social", "team"},
        "security": {"security", "alert"},
        "management": {"management", "leadership"},
    }

    total_score = 0.0
    n = len(CORRECT_LABELS)

    for email_id, correct_label in CORRECT_LABELS.items():
        applied = state.labels_applied.get(email_id, "").lower().strip()
        if applied == correct_label:
            total_score += 1.0
        elif applied in RELATED.get(correct_label, set()):
            total_score += 0.5

    return round(total_score / n, 4)


TASK2 = Task(
    task_id="task2_categorize",
    name="Email Categorization & Routing",
    description="Read and apply the correct category label to each of 10 emails for proper routing.",
    difficulty="medium",
    instructions=(
        "You have 10 emails to categorize. Read each email carefully and apply exactly one label to it. "
        "Valid labels are: billing, engineering, vendor, recruiting, legal, marketing, finance, social, security, management. "
        "Apply the label that best describes the primary topic of the email. "
        "You will be scored on how accurately you categorize each email."
    ),
    emails=CATEGORY_EMAILS,
    grader=grade_task2,
    max_steps=35,
)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3 — HARD: Compose professional contextually-appropriate replies
# Score: content quality heuristics + required elements present
# ─────────────────────────────────────────────────────────────────────────────

REPLY_EMAILS = [
    Email(id="r1", sender="angry.client@bigco.com", subject="Completely unacceptable — service outage cost us $50k",
          body="Your platform was down for 6 hours yesterday. We lost an estimated $50,000 in revenue due to your outage. This is completely unacceptable. We are considering moving to a competitor. I need an explanation and a concrete plan to prevent this from happening again, or we will be terminating our contract.", timestamp="2024-01-15T10:00:00Z"),
    Email(id="r2", sender="vip.prospect@fortune500.com", subject="Interested in enterprise plan — need pricing",
          body="Hi, I'm the VP of Engineering at Acme Corp (Fortune 500). We have 2,000 engineers who would use your platform. I need enterprise pricing, an SLA guarantee of 99.99% uptime, dedicated support, and SSO integration. Can you get me this information by end of week? We're also evaluating two competitors.", timestamp="2024-01-15T10:05:00Z"),
    Email(id="r3", sender="employee@company.com", subject="Feeling overwhelmed and need to talk",
          body="Hi, I've been struggling a lot recently. The workload has been extremely high and I'm feeling burned out. I've been working 60-70 hour weeks for the past two months and I don't see an end in sight. I'm worried I might have to leave if things don't change. I really value this job but I need help figuring out what to do.", timestamp="2024-01-15T10:10:00Z"),
    Email(id="r4", sender="partner@bigtech.com", subject="Integration partnership — technical proposal",
          body="Our team has drafted a technical proposal for a deep integration between our platforms. The proposal covers: bidirectional data sync via webhooks, shared authentication via OAuth 2.0, co-branded SDK, and a joint go-to-market strategy. We'd like to schedule a technical review call next week. Please see attached proposal.", timestamp="2024-01-15T10:15:00Z"),
    Email(id="r5", sender="journalist@techcrunch.com", subject="Comment request: layoffs rumor",
          body="Hi, I'm a reporter at TechCrunch working on a story about layoffs in the enterprise software space. I've heard from multiple sources that your company is planning significant layoffs next quarter. Could you confirm or deny this, and provide a comment for our article? Deadline is tomorrow at 5pm.", timestamp="2024-01-15T10:20:00Z"),
]


def _score_reply(email_id: str, reply_text: str) -> float:
    """Heuristic grader for reply quality."""
    if not reply_text or len(reply_text) < 20:
        return 0.0

    r = reply_text.lower()
    score = 0.0

    if email_id == "r1":  # angry client — needs apology + action plan
        checks = [
            (any(w in r for w in ["apologize", "sorry", "apologies", "sincerely apologize"]), 0.25),
            (any(w in r for w in ["outage", "downtime", "incident"]), 0.15),
            (any(w in r for w in ["compensat", "credit", "refund", "make it right"]), 0.20),
            (any(w in r for w in ["prevent", "measures", "ensure", "steps", "plan", "committed"]), 0.25),
            (any(w in r for w in ["call", "meeting", "discuss", "reach out", "contact"]), 0.15),
        ]
    elif email_id == "r2":  # vip prospect — needs pricing + meeting ask
        checks = [
            (any(w in r for w in ["enterprise", "plan", "pricing", "quote"]), 0.20),
            (any(w in r for w in ["sla", "uptime", "99.9", "availability", "reliability"]), 0.20),
            (any(w in r for w in ["sso", "saml", "single sign", "authentication"]), 0.15),
            (any(w in r for w in ["dedicated support", "account manager", "csm"]), 0.15),
            (any(w in r for w in ["call", "demo", "meeting", "schedule", "calendar"]), 0.30),
        ]
    elif email_id == "r3":  # burned out employee — needs empathy + concrete help
        checks = [
            (any(w in r for w in ["hear you", "understand", "appreciate", "thank you for sharing", "concern"]), 0.25),
            (any(w in r for w in ["workload", "hours", "burnout", "sustainable", "balance"]), 0.20),
            (any(w in r for w in ["meet", "talk", "discuss", "call", "conversation", "chat"]), 0.25),
            (any(w in r for w in ["support", "help", "resource", "together", "solution"]), 0.20),
            (len(reply_text) > 100, 0.10),  # substantive response
        ]
    elif email_id == "r4":  # partnership — needs technical engagement
        checks = [
            (any(w in r for w in ["proposal", "integration", "partnership"]), 0.20),
            (any(w in r for w in ["webhook", "oauth", "api", "sdk", "technical"]), 0.20),
            (any(w in r for w in ["review", "evaluate", "read", "analyzed", "looked"]), 0.20),
            (any(w in r for w in ["schedule", "call", "next week", "meeting", "calendar"]), 0.25),
            (any(w in r for w in ["team", "engineer", "architect", "developer"]), 0.15),
        ]
    elif email_id == "r5":  # journalist — needs careful non-comment
        checks = [
            (not any(w in r for w in ["confirm", "yes we are", "layoffs are planned"]), 0.30),
            (any(w in r for w in ["cannot comment", "no comment", "not in a position", "decline to", "not confirm"]), 0.25),
            (any(w in r for w in ["pr", "communications", "spokesperson", "press", "official statement", "media"]), 0.25),
            (any(w in r for w in ["thank", "appreciate", "understand"]), 0.10),
            (len(reply_text) > 30, 0.10),
        ]
    else:
        return 0.5

    for condition, weight in checks:
        if condition:
            score += weight

    return round(min(score, 1.0), 4)


def grade_task3(state: EnvironmentState) -> float:
    """Average reply quality across all 5 emails. Partial credit per email."""
    expected_ids = {"r1", "r2", "r3", "r4", "r5"}
    scores = []

    for entry in state.reply_log:
        email_id = entry.get("email_id", "")
        reply_text = entry.get("reply_text", "")
        if email_id in expected_ids:
            scores.append(_score_reply(email_id, reply_text))

    # Penalize missing replies
    replied = {e["email_id"] for e in state.reply_log if "email_id" in e}
    missing = expected_ids - replied
    for _ in missing:
        scores.append(0.0)

    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 4)


TASK3 = Task(
    task_id="task3_reply",
    name="Professional Email Reply Composition",
    description="Compose contextually-appropriate, professional replies to 5 challenging emails including an angry client, a VIP prospect, a stressed employee, a technical partner, and a journalist.",
    difficulty="hard",
    instructions=(
        "You have 5 emails that each require a carefully crafted reply. "
        "READ each email first, then REPLY with a professional, contextually-appropriate response. "
        "Each email has different stakes and tone requirements:\n"
        "- An angry client whose business was impacted\n"
        "- A Fortune 500 VIP prospect requesting enterprise details\n"
        "- An employee experiencing burnout\n"
        "- A technical partnership proposal\n"
        "- A journalist asking about sensitive company matters\n"
        "You will be scored on whether your replies address the key concerns appropriately, "
        "maintain professional tone, and include all necessary elements."
    ),
    emails=REPLY_EMAILS,
    grader=grade_task3,
    max_steps=40,
)


# ── Registry ─────────────────────────────────────────────────────────────────

ALL_TASKS: dict[str, Task] = {
    t.task_id: t for t in [TASK1, TASK2, TASK3]
}
