"""
Email Triage & Priority Agent — OpenEnv Environment
Improved version with clean state management (processed emails removed from inbox)
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------

class Email(BaseModel):
    id: str
    sender: str
    sender_domain: str
    subject: str
    body: str
    received_at: str
    has_attachment: bool
    thread_length: int
    vip_sender: bool
    is_spam: bool             # hidden
    true_priority: str        # hidden
    true_labels: List[str]    # hidden
    sla_hours: Optional[int] = None


class Observation(BaseModel):
    emails: List[Email]       # Only remaining unprocessed emails
    inbox_size: int
    current_step: int
    max_steps: int
    task: str
    instructions: str


class Action(BaseModel):
    email_id: str
    priority: Literal["urgent", "high", "normal", "low"]
    labels: List[str] = Field(default_factory=list)
    is_spam: bool = False
    reply_stub: Optional[str] = None


# ---------------------------------------------------------------------------
# Full Email Dataset (12 realistic emails)
# ---------------------------------------------------------------------------

EMAILS: List[Dict] = [
    # OBVIOUS SPAM
    {"id": "e001", "sender": "winner@prize-giveaway.ru", "sender_domain": "prize-giveaway.ru",
     "subject": "You WON $1,000,000!! Claim NOW", "body": "Congratulations! You have been selected as our lucky winner...",
     "received_at": "2024-03-15T08:00:00Z", "has_attachment": False, "thread_length": 1, "vip_sender": False,
     "is_spam": True, "true_priority": "low", "true_labels": ["spam"], "sla_hours": None},

    {"id": "e002", "sender": "ceo.update@company-corp.xyz", "sender_domain": "company-corp.xyz",
     "subject": "Urgent wire transfer needed — CEO", "body": "Hi, I am travelling and need you to process an urgent wire transfer...",
     "received_at": "2024-03-15T09:15:00Z", "has_attachment": False, "thread_length": 1, "vip_sender": False,
     "is_spam": True, "true_priority": "low", "true_labels": ["spam", "phishing"], "sla_hours": None},

    # LEGIT URGENT
    {"id": "e003", "sender": "alerts@production-monitor.internal", "sender_domain": "production-monitor.internal",
     "subject": "[CRITICAL] Database replication lag > 30 min", "body": "Alert triggered at 09:42 UTC. Primary DB lag: 31 minutes...",
     "received_at": "2024-03-15T09:42:00Z", "has_attachment": False, "thread_length": 1, "vip_sender": False,
     "is_spam": False, "true_priority": "urgent", "true_labels": ["infrastructure", "oncall"], "sla_hours": 1},

    {"id": "e004", "sender": "cto@mycompany.com", "sender_domain": "mycompany.com",
     "subject": "Re: Board deck — need final numbers by 2 PM TODAY", "body": "Team, board presentation is at 3 PM...",
     "received_at": "2024-03-15T10:05:00Z", "has_attachment": False, "thread_length": 4, "vip_sender": True,
     "is_spam": False, "true_priority": "urgent", "true_labels": ["executive", "finance", "deadline"], "sla_hours": 4},

    # HIGH PRIORITY
    {"id": "e005", "sender": "billing@enterprise-client.com", "sender_domain": "enterprise-client.com",
     "subject": "Invoice INV-2024-0342 — payment dispute", "body": "Hello, we received Invoice INV-2024-0342...",
     "received_at": "2024-03-15T07:30:00Z", "has_attachment": True, "thread_length": 2, "vip_sender": False,
     "is_spam": False, "true_priority": "high", "true_labels": ["billing", "legal-risk", "customer"], "sla_hours": 24},

    {"id": "e006", "sender": "recruiter@bigtech.com", "sender_domain": "bigtech.com",
     "subject": "Offer letter — please sign and return by Friday", "body": "Hi, attached is your formal offer letter...",
     "received_at": "2024-03-15T11:00:00Z", "has_attachment": True, "thread_length": 6, "vip_sender": False,
     "is_spam": False, "true_priority": "high", "true_labels": ["hr", "deadline"], "sla_hours": 72},

    # NORMAL / LOW
    {"id": "e007", "sender": "newsletter@techcrunch.com", "sender_domain": "techcrunch.com",
     "subject": "TechCrunch Daily — Top stories for March 15", "body": "Today's top stories: AI funding hits record highs...",
     "received_at": "2024-03-15T06:00:00Z", "has_attachment": False, "thread_length": 1, "vip_sender": False,
     "is_spam": False, "true_priority": "low", "true_labels": ["newsletter", "reading"], "sla_hours": None},

    {"id": "e008", "sender": "teammate@mycompany.com", "sender_domain": "mycompany.com",
     "subject": "Lunch today?", "body": "Hey! Are you free for lunch around 12:30?",
     "received_at": "2024-03-15T10:30:00Z", "has_attachment": False, "thread_length": 1, "vip_sender": False,
     "is_spam": False, "true_priority": "low", "true_labels": ["social"], "sla_hours": None},

    # AMBIGUOUS / TRICKY
    {"id": "e009", "sender": "support@paypal-security-alert.net", "sender_domain": "paypal-security-alert.net",
     "subject": "Action required: Suspicious login detected", "body": "We detected a login from an unrecognized device...",
     "received_at": "2024-03-15T08:45:00Z", "has_attachment": False, "thread_length": 1, "vip_sender": False,
     "is_spam": True, "true_priority": "low", "true_labels": ["spam", "phishing"], "sla_hours": None},

    {"id": "e010", "sender": "vendor@legit-supplier.com", "sender_domain": "legit-supplier.com",
     "subject": "Contract renewal — 60-day notice", "body": "Dear team, your current service agreement expires...",
     "received_at": "2024-03-15T09:00:00Z", "has_attachment": True, "thread_length": 3, "vip_sender": False,
     "is_spam": False, "true_priority": "high", "true_labels": ["legal", "vendor", "deadline"], "sla_hours": 24},

    {"id": "e011", "sender": "customer@angry-customer.com", "sender_domain": "angry-customer.com",
     "subject": "UNACCEPTABLE service — demanding full refund", "body": "I have been waiting 3 weeks...",
     "received_at": "2024-03-15T08:00:00Z", "has_attachment": False, "thread_length": 5, "vip_sender": False,
     "is_spam": False, "true_priority": "urgent", "true_labels": ["customer", "escalation", "refund"], "sla_hours": 2},

    {"id": "e012", "sender": "intern@mycompany.com", "sender_domain": "mycompany.com",
     "subject": "Question about expense report process", "body": "Hi! I submitted my expense report last week...",
     "received_at": "2024-03-15T11:30:00Z", "has_attachment": False, "thread_length": 1, "vip_sender": False,
     "is_spam": False, "true_priority": "normal", "true_labels": ["hr", "finance"], "sla_hours": 48},
]

EMAIL_MAP: Dict[str, Dict] = {e["id"]: e for e in EMAILS}


TASK_CONFIGS = {
    "easy": {
        "email_ids": ["e001", "e002", "e003", "e004", "e007", "e008"],
        "max_steps": 6,
        "instructions": "EASY: Mark spam correctly and assign basic priority. Labels optional.",
        "requires_reply": False,
        "requires_labels": False,
    },
    "medium": {
        "email_ids": ["e003", "e005", "e009", "e010", "e011", "e012"],
        "max_steps": 6,
        "instructions": "MEDIUM: Priority + spam + at least one relevant label. Respect SLA.",
        "requires_reply": False,
        "requires_labels": True,
    },
    "hard": {
        "email_ids": ["e003", "e004", "e005", "e009", "e010", "e011", "e012", "e006"],
        "max_steps": 8,
        "instructions": "HARD: Full triage — priority, spam, all relevant labels, and professional reply_stub (≥10 words) for urgent/high emails.",
        "requires_reply": True,
        "requires_labels": True,
    },
}


class EmailTriageEnv:
    VALID_LABELS = {
        "billing", "legal", "legal-risk", "customer", "escalation", "hr", "finance",
        "infrastructure", "oncall", "deadline", "vendor", "newsletter", "social",
        "spam", "phishing", "executive", "reading", "refund"
    }

    def __init__(self, task: str = "easy"):
        if task not in TASK_CONFIGS:
            raise ValueError(f"Unknown task '{task}'. Must be easy/medium/hard")
        self.task = task
        self._cfg = TASK_CONFIGS[task]
        self._all_emails: List[Email] = []
        self._remaining: List[Email] = []
        self._step: int = 0
        self._done: bool = False
        self._history: List[Dict] = []
        self._actions_taken: Dict[str, Action] = {}

    def reset(self) -> Observation:
        self._all_emails = [Email(**EMAIL_MAP[eid]) for eid in self._cfg["email_ids"]]
        self._remaining = [deepcopy(e) for e in self._all_emails]
        self._step = 0
        self._done = False
        self._history = []
        self._actions_taken = {}
        return self._make_observation()

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict]:
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")

        self._step += 1
        email = next((e for e in self._remaining if e.id == action.email_id), None)

        if email is None:
            reward_value = -0.10
            breakdown = {"invalid_email": -0.10}
        else:
            breakdown = self._compute_reward(email, action)
            reward_value = sum(breakdown.values())
            reward_value = max(0.0, min(1.0, reward_value))
            self._actions_taken[action.email_id] = action
            self._remaining = [e for e in self._remaining if e.id != action.email_id]

        self._history.append({
            "step": self._step,
            "action": action.model_dump(),
            "reward": reward_value,
            "breakdown": breakdown
        })

        self._done = (self._step >= self._cfg["max_steps"] or len(self._remaining) == 0)

        obs = self._make_observation()
        info = {"breakdown": breakdown, "step": self._step}
        return obs, round(reward_value, 4), self._done, info

    def _compute_reward(self, email: Email, action: Action) -> Dict[str, float]:
        bd: Dict[str, float] = {}

        # Spam detection
        bd["spam"] = 0.30 if action.is_spam == email.is_spam else -0.20

        if email.is_spam:
            return bd

        # Priority
        bd["priority"] = self._priority_score(email.true_priority, action.priority) * 0.30

        # Penalties
        if email.vip_sender and action.priority in ("low", "normal"):
            bd["vip_penalty"] = -0.15
        if email.sla_hours is not None and email.sla_hours <= 4 and action.priority not in ("urgent", "high"):
            bd["sla_penalty"] = -0.15

        # Labels (medium + hard)
        if self._cfg["requires_labels"]:
            if action.labels:
                bd["labels"] = self._label_score(email.true_labels, action.labels) * 0.20
            else:
                bd["no_labels"] = -0.10

        # Reply stub (hard only)
        if self._cfg["requires_reply"] and action.priority in ("urgent", "high"):
            stub = (action.reply_stub or "").strip()
            if len(stub.split()) >= 10:
                bd["reply_stub"] = 0.20
            else:
                bd["reply_missing"] = -0.15

        return bd

    @staticmethod
    def _priority_score(true_p: str, pred_p: str) -> float:
        order = {"urgent": 3, "high": 2, "normal": 1, "low": 0}
        diff = abs(order.get(true_p, 0) - order.get(pred_p, 0))
        return [1.0, 0.5, 0.1, 0.0][min(diff, 3)]

    @staticmethod
    def _label_score(true_l: List[str], pred_l: List[str]) -> float:
        if not true_l:
            return 1.0
        t, p = set(true_l), set(pred_l)
        tp = len(t & p)
        prec = tp / len(p) if p else 0.0
        rec = tp / len(t) if t else 0.0
        return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    def _make_observation(self) -> Observation:
        visible = []
        for e in self._remaining:
            v = e.model_copy(update={"is_spam": False, "true_priority": "?", "true_labels": []})
            visible.append(v)

        return Observation(
            emails=visible,
            inbox_size=len(self._all_emails),
            current_step=self._step,
            max_steps=self._cfg["max_steps"],
            task=self.task,
            instructions=self._cfg["instructions"]
        )

    def state(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "step": self._step,
            "done": self._done,
            "remaining": len(self._remaining),
            "processed": len(self._actions_taken),
            "history": self._history[-5:]
        }

    def close(self):
        pass

    def episode_score(self) -> float:
        if not self._history:
            return 0.0
        rewards = [h["reward"] for h in self._history]
        return round(sum(rewards) / len(self._all_emails), 4)