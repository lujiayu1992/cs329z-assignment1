import json
import re
from typing import Callable, Dict, List, Optional, Set

from cs329z_hw1.types import Email, LMCallable, Message

MAX_SEARCHES = 3
RESULTS_PER_SEARCH = 10
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)
NO_ANSWER = {"answer": None, "support": []}

PROMPT = """Answer the user's question using only retrieved email evidence.

- When no emails are provided, generate a query with key words to search for.
- When you have more search chances you can return {"action": "search"} if more information is required;
Or {"action": "answer"} if you have all the information.
- When you have no more search chances, return {"action": "answer"}.

Return exactly one JSON object on every turn, with no Markdown:
1. To search: {"action": "search", "query": "short keyword query"}
2. To finish: {"action": "answer", "answer": "concise factual answer", "support": ["email-id"]}
3. No answer can be established: {"action": "answer", "answer": null, "support": []}.

First search for a short set of distinctive company, project, site or topic
keywords from the question. Avoid generic question words and long sentences.
Read the results carefully. If an answer requires a second hop, extract the
bridge entity (such as a person, firm, project or document name) and search
for that entity plus the missing fact. Reformulate an unsuccessful query;
do not repeat it unchanged. Use all evidence accumulated across searches.
Do not stop at a partial answer when the question asks for a further detail.
When sufficient evidence is present, answer without another search.
"""


def format_evidence(emails: List[Email]) -> str:
    """Formats accumulated emails into a clean, numbered context for the prompt."""
    if not emails:
        return "(No emails retrieved yet.)"

    parts = []
    for idx, e in enumerate(emails, 1):
        to_field = e.get("to", [])
        to_str = ", ".join(to_field) if isinstance(to_field, list) else str(to_field)
        date_str = f"Date: {e.get('date', '')}\n" if e.get("date") else ""

        parts.append(
            f"--- Email {idx} [ID: {e['id']}] ---\n"
            f"{date_str}"
            f"From: {e.get('from', '')}\n"
            f"To: {to_str}\n"
            f"Subject: {e.get('subject', '')}\n"
            f"Body:\n{e.get('body', '').strip()}\n"
        )
    return "\n".join(parts)


def parse_lm_response(raw_reply: object) -> Optional[dict]:
    """Strips markdown code fences and parses the JSON reply safely."""
    text = str(raw_reply or "")
    text = text.strip()

    # 1. Direct parse or stripped code fence
    cleaned = _FENCE_RE.sub("", text).strip()
    try:
        reply = json.loads(cleaned)
        if isinstance(reply, dict):
            return reply
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # 2. Fallback regex to capture JSON block if extra conversational text exists
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            reply = json.loads(match.group(0))
            if isinstance(reply, dict):
                return reply
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    return None


def run_email_qa(
    question: str,
    search: Callable[[str, int], list[Email]],
    lm: LMCallable,
) -> dict:
    """Executes multi-hop retrieval-augmented email question answering."""
    accumulated_emails: List[Email] = []
    seen_email_ids: Set[str] = set()

    for search_remain in range(MAX_SEARCHES, -1, -1):
        evidence_str = format_evidence(accumulated_emails)
        user_content = (
            f"Question:\n{question}\n\n"
            f"Accumulated Evidence:\n{evidence_str}\n\n"
            f"Search chances remaining: {search_remain}"
        )

        messages = [
            Message(role="system", content=PROMPT),
            Message(role="user", content=user_content),
        ]

        raw_reply = lm(messages)
        decision = parse_lm_response(raw_reply)

        if not decision:
            return NO_ANSWER

        action = decision.get("action")

        # Case 1: Search action requested with remaining budget
        if action == "search" and search_remain > 0:
            query = decision.get("query", "").strip()
            if query:
                results = search(query, RESULTS_PER_SEARCH)
                for email in results:
                    email_id = str(email["id"])
                    if email_id not in seen_email_ids:
                        seen_email_ids.add(email_id)
                        accumulated_emails.append(email)
            continue

        # Case 2: Explicit answer action provided
        if action == "answer":
            answer = decision.get("answer")
            support = decision.get("support", [])

            if not isinstance(support, list):
                support = []

            valid_support = [str(s) for s in support if str(s) in seen_email_ids] or [
                str(s) for s in support
            ]

            if isinstance(answer, str) and answer.strip():
                return {"answer": answer.strip(), "support": valid_support}
            return NO_ANSWER

        # Case 3: Exhausted search budget, but model attempted another search
        if search_remain == 0:
            force_messages = messages + [
                Message(role="assistant", content=json.dumps(decision)),
                Message(
                    role="user",
                    content=(
                        "No searches remaining. You MUST provide your final answer now. "
                        'Return: {"action": "answer", "answer": "...", "support": ["..."]} '
                        'or {"action": "answer", "answer": null, "support": []}.'
                    ),
                ),
            ]
            final_reply = lm(force_messages)
            final_decision = parse_lm_response(final_reply)

            if final_decision and final_decision.get("action") == "answer":
                ans = final_decision.get("answer")
                sup = final_decision.get("support", [])
                valid_sup = [str(s) for s in sup if str(s) in seen_email_ids] or [
                    str(s) for s in sup
                ]
                if isinstance(ans, str) and ans.strip():
                    return {"answer": ans.strip(), "support": valid_sup}
            return NO_ANSWER

    return NO_ANSWER
