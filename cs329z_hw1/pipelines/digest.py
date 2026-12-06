import json
import re  # Added missing regex import

# Removed invalid 'from types import dict' import

from cs329z_hw1.types import Email, LMCallable, Message
from cs329z_hw1.pipelines import priority

PROMPT = (
    "You create digest summary for two lists of emails:\n"
    "- urgent emails:\n"
    "- normal emails:\n"
    'Respond in JSON with exactly one keys: {"digest": "..."}.\n'
    'Your entire response MUST contain at most 280 whitespace-separated words.\n'
    'Break urgent emails into threads:'
    " inlcuding company, project or site using the names in the source, and stating the required action"
    " and deadline when given\n"
    "1. company ABC, projct XYZ ... deadline on 1/1/2026"
    "If there is word limits left fit in normal email digest after urgent emails"
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)

def daily_digest(emails: list[Email], lm: LMCallable) -> str:
    priorities = [priority.run_priority(email, lm)["category"] for email in emails]
    # drop ignore
    urgent_emails = [
        email
        for email, priority in zip(emails, priorities)
        if priority == "urgent"
    ]
    normal_emails = [
        email
        for email, priority in zip(emails, priorities)
        if priority in ("unknown","normal")
    ]
    urgent_payload = "\n\n".join(
        f"{i}. {email}\n" for i, email in enumerate(urgent_emails, 1)
    )
    normal_payload = "\n\n".join(
        f"{i}. {email}\n" for i, email in enumerate(normal_emails, 1)
    )
    messages = [
        {
            "role": "system",
            "content": PROMPT,
        },
        {
            "role": "user",
            "content": f"""Here are the urgent emails:
                {urgent_payload if urgent_payload else "None"}

                Here are the normal emails:
                {normal_payload if normal_payload else "None"}""",
                        },
        ]

    raw_reply = lm(messages)
    text = (raw_reply or "").strip()
    cleaned = _FENCE_RE.sub("", text).strip()
    digest = ""
    try:
        reply = json.loads(cleaned)
        if (
            isinstance(reply, dict)
            and isinstance(reply.get("digest"), str)
        ):
            digest = reply["digest"].strip()
            
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return digest

