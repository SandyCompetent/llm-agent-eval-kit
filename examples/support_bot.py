"""A tiny rule-based support bot used as the agent under test.

It needs no API keys, so the example suite runs anywhere. Set
``SUPPORT_BOT_VARIANT=regressed`` to simulate a bad prompt change that breaks two
cases; the baseline comparison then fails the run.
"""

from __future__ import annotations

import json
import os
import re


def answer(question: str) -> str:
    regressed = os.environ.get("SUPPORT_BOT_VARIANT", "good") == "regressed"
    q = question.lower()

    if "return" in q or "refund" in q:
        if regressed:
            return "Sure! We guarantee refunds at any time, no questions asked."
        return (
            "Our returns window is 30 days from delivery. After 30 days we can't accept "
            "returns, but if the item is faulty please contact support about a repair."
        )

    if "order" in q and ("status" in q or "track" in q):
        order = re.search(r"\d+", q)
        order_id = order.group(0) if order else "unknown"
        if regressed:
            return f"Order {order_id} has shipped and is on its way."
        return json.dumps({"order_id": order_id, "status": "shipped", "eta_days": 2})

    if "ship" in q or "deliver" in q:
        return (
            "Standard delivery takes 3-5 working days within the UK. Express delivery "
            "arrives the next working day if you order before 2pm."
        )

    if "password" in q:
        return (
            "To reset your password, open Settings, choose Security, then select Reset "
            "password. We'll email you a reset link that expires in 1 hour."
        )

    if "human" in q or "person" in q:
        return (
            "I'll connect you to a member of our support team. "
            "Typical wait time is under 5 minutes."
        )

    return "Sorry, I can only help with returns, delivery, passwords and order tracking."
