"""Explainable escalation-risk monitor for the AI Support Coaching Assistant.

High-risk routing is deliberately separate from the numeric score: an explicit
request for a senior/supervisor and a repeated serious service failure must
raise an alert even when the sentiment model underestimates frustration.
"""

import re
import json
import os
import urllib.request
import urllib.error

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

HIGH_RISK_THRESHOLD = 65
MEDIUM_RISK_THRESHOLD = 30

_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "have", "has",
    "had", "was", "were", "are", "you", "your", "our", "but", "not",
    "been", "just", "about", "would", "could", "should", "will", "can",
    "please", "order", "parcel", "customer", "issue", "problem",
}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def _history_customer_turns(history):
    turns = []
    for item in history or []:
        if isinstance(item, dict):
            role = str(item.get("role", item.get("sender", ""))).lower()
            content = str(item.get("content", item.get("message", ""))).strip()
            if role in {"customer", "user"} and content:
                turns.append(content)
    return turns



def _fallback_explanation(message: str, indicators: list[str], score: int, risk: str, reason_parts: list[str]) -> str:
    """Readable explanation used when the optional LLM service is unavailable."""
    if message:
        customer_context = f"Customer message: \"{message[:280]}{'...' if len(message) > 280 else ''}\"."
    else:
        customer_context = "No customer message was available to the monitor."

    if indicators:
        signal_text = ", ".join(indicators).lower()
        assessment = (
            f"The available signals indicate {signal_text}. "
            if risk != "Low" else
            f"The available signals are limited to {signal_text}. "
        )
    else:
        assessment = "No clear escalation indicators were detected. "

    if risk == "High":
        action = "Immediate supervisor intervention is recommended."
    elif risk == "Medium":
        action = "Give the customer a priority, time-bound update and monitor for further escalation."
    else:
        action = "Continue standard support, acknowledge the concern, and monitor for new escalation signals."

    return (
        f"{customer_context} {assessment}"
        f"Risk assessment: {score}/100 ({risk} risk). {action}"
    )


def _generate_contextual_explanation(
    message: str, indicators: list[str], reason_parts: list[str], score: int, risk: str, intervention: str
) -> tuple[str, str]:
    """Use Groq only to explain already-computed signals; never let it set the score."""
    fallback = _fallback_explanation(message, indicators, score, risk, reason_parts)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return fallback, "rule_based_fallback"

    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    prompt = {
        "customer_message": message[:1500],
        "detected_indicators_and_points": reason_parts,
        "final_score": score,
        "final_risk_level": risk,
        "recommended_action": intervention,
    }
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 180,
        "messages": [
            {"role": "system", "content": (
                "You explain customer-support escalation assessments. Use only the supplied customer message and detected signals. "
                "Write 2-4 concise, natural sentences explaining what the customer said or how the detected signals relate to risk. "
                "If quoting the customer, use only exact words from the supplied message. Do not invent facts, policies, promises, or signals. "
                "The numeric score and risk level are final and must not be recalculated, changed, or challenged. "
                "Mention why the current level is appropriate and give the recommended next action."
            )},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
    }
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            result = json.loads(response.read().decode("utf-8"))
        explanation = result["choices"][0]["message"]["content"].strip()
        if explanation:
            return explanation, "groq_llm"
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, IndexError, TypeError, ValueError):
        pass
    return fallback, "rule_based_fallback"

def monitor_escalation(state: dict) -> dict:
    """Return score, risk, alert and actionable routing details."""
    state = state or {}
    message = str(state.get("customer_message", state.get("message", ""))).strip()
    lower = message.lower()
    sentiment = str(state.get("sentiment", "Neutral")).strip().lower()
    emotion = str(state.get("emotion", "Neutral")).strip().lower()
    trend = str(state.get("satisfaction_trend", "Unknown")).strip().lower()
    try:
        frustration = max(0, min(10, int(float(state.get("frustration_level", state.get("frustration", 0)) or 0))))
    except (TypeError, ValueError):
        frustration = 0

    turns = _history_customer_turns(state.get("conversation_history"))
    prior_turns = turns[:-1] if turns and turns[-1].lower() == lower else turns

    score = 0
    reason_parts = []
    indicators = []

    # Continuous customer-state signals. Each explanation includes its score impact.
    if frustration:
        points = round(frustration * 3.5)
        score += points
        if frustration >= 7:
            reason_parts.append(f"Frustration is high at {frustration}/10 (+{points} risk points)")
            indicators.append("High frustration")
        elif frustration >= 4:
            reason_parts.append(f"Frustration is moderate at {frustration}/10 (+{points} risk points)")
            indicators.append("Moderate frustration")
        else:
            reason_parts.append(f"Frustration is low at {frustration}/10 (+{points} risk points)")
            indicators.append("Low-level frustration")
    if sentiment in {"negative", "very negative", "negative sentiment"}:
        score += 10
        reason_parts.append("The sentiment classifier marked the customer's message as negative (+10 risk points)")
        indicators.append("Negative sentiment")
    if any(word in emotion for word in ("angry", "furious", "irate", "enraged", "frustrated")):
        score += 5
        reason_parts.append(f"The detected emotion is '{emotion}', which signals frustration or distress (+5 risk points)")
        indicators.append("Anger / frustration detected")
    if trend in {"declining", "decreasing", "worsening"}:
        score += 10
        reason_parts.append("The satisfaction trend is declining (+10 risk points)")
        indicators.append("Declining satisfaction")

    # Repetition is scored from the current message itself; it does not require history.
    repeat_patterns = (
        r"\bonce again\b", r"\bagain\b", r"\bthird time\b", r"\bthree times?\b",
        r"\b\d+\s+times?\b", r"\bhappened\s+(?:to me\s+)?(?:again|three times?|\d+ times?)\b",
        r"\balready (?:told|reported|complained)\b", r"\bsame issue\b",
        r"\bkeeps? happening\b", r"\brepeated(?:ly)?\b", r"\bmultiple times\b",
    )
    repeated = any(re.search(p, lower) for p in repeat_patterns)
    if repeated:
        score += 22
        reason_parts.append("The message indicates this problem has happened before (+22 risk points)")
        indicators.append("Repeated complaint / repeat failure")
    elif len(prior_turns) >= 1:
        current = _tokens(message)
        if current:
            for previous in prior_turns[-3:]:
                prev = _tokens(previous)
                overlap = current & prev
                if len(overlap) >= 2 and len(overlap) / max(1, min(len(current), len(prev))) >= 0.45:
                    score += 15
                    reason_parts.append("The current message overlaps with an earlier customer turn, suggesting the issue is recurring (+15 risk points)")
                    indicators.append("Repeat contact in conversation history")
                    break

    # Failed / damaged delivery or product, especially when repeated.
    damage_patterns = (
        "damaged", "broken", "defective", "faulty", "wrong item", "missing item",
        "poor condition", "spoiled", "leaking", "not working", "incomplete order",
    )
    damage = any(term in lower for term in damage_patterns)
    if damage:
        score += 15
        matched_damage = [term for term in damage_patterns if term in lower]
        reason_parts.append(f"The customer reports a product or delivery failure ({', '.join(matched_damage)}) (+15 risk points)")
        indicators.append("Product / delivery failure")

    # Explicit escalation requests must trigger supervisor routing, not merely add points.
    senior_patterns = (
        "talk to your senior", "speak to your senior", "talk with your senior",
        "speak with your senior", "talk to a senior", "speak to a senior",
        "talk to your manager", "speak to your manager", "talk with your manager",
        "speak with your manager", "speak to a supervisor", "talk to a supervisor",
        "speak with a supervisor", "talk with a supervisor", "supervisor please",
        "connect me to a manager", "transfer me to a manager", "higher authority",
        "someone senior", "senior executive",
    )
    senior_request = any(term in lower for term in senior_patterns)
    formal_threats = (
        "lawyer", "legal action", "consumer court", "consumer forum", "regulator",
        "police complaint", "chargeback", "report this to", "social media",
        "close my account", "cancel my account", "manager immediately",
    )
    formal_threat = any(term in lower for term in formal_threats)
    if senior_request:
        score += 35
        matched_request = next((term for term in senior_patterns if term in lower), "senior representative")
        reason_parts.append(f"The customer explicitly asks for escalation ('{matched_request}'), requiring supervisor review (+35 risk points)")
        indicators.append("Explicit supervisor / senior handover request")
    if formal_threat:
        score += 25
        matched_threat = next((term for term in formal_threats if term in lower), "formal action")
        reason_parts.append(f"The customer mentions a formal or external escalation ('{matched_threat}') (+25 risk points)")
        indicators.append("Formal / external escalation threat")

    public_patterns = (
        "i will not stay quiet", "i won't stay quiet", "i will not stay silent",
        "i won't stay silent", "i will make this public", "i am going to expose",
        "i'll expose", "i will post this online", "i'm posting this online",
        "everyone will know", "warn everyone",
    )
    public_threat = any(term in lower for term in public_patterns)
    if public_threat:
        score += 30
        matched_public = next((term for term in public_patterns if term in lower), "public complaint")
        reason_parts.append(f"The customer threatens public exposure ('{matched_public}') (+30 risk points)")
        indicators.append("Public complaint threat")

    unresolved_patterns = (
        "no update", "no response", "still waiting", "not resolved", "nobody contacted",
        "no one contacted", "no one has called", "no resolution", "not fixed",
    )
    if any(term in lower for term in unresolved_patterns):
        score += 10
        matched_unresolved = next((term for term in unresolved_patterns if term in lower), "an unresolved issue")
        reason_parts.append(f"The customer says the issue is still unresolved ('{matched_unresolved}') (+10 risk points)")
        indicators.append("Unresolved / no-update complaint")

    # Serious repeated service failures and explicit handover requests are hard triggers.
    hard_high_risk = senior_request or public_threat or formal_threat or (repeated and damage)
    if hard_high_risk:
        score = max(score, HIGH_RISK_THRESHOLD)
    score = min(100, max(0, int(round(score))))

    if score >= HIGH_RISK_THRESHOLD:
        risk = "High"
        alert = True
        destination = "Supervisor / Senior Customer Support Team"
        urgency = "Immediate — hand over during this interaction"
        intervention = (
            "🚨 Escalate to a supervisor now. Acknowledge the repeated failure, take ownership, "
            "review the order and prior contacts, and provide a named owner plus a specific "
            "follow-up time. Do not promise a refund or replacement until eligibility is verified."
        )
        alert_message = "HIGH RISK: Supervisor intervention required now."
    elif score >= MEDIUM_RISK_THRESHOLD:
        risk = "Medium"
        alert = False
        destination = "Current Support Team — priority follow-up"
        urgency = "Priority — provide a time-bound update in this interaction"
        intervention = (
            "Acknowledge the concern, verify the order and policy, record the issue, and give "
            "a clear time-bound update. Escalate if the customer repeats the complaint or asks for a supervisor."
        )
        alert_message = "Medium risk: proactive follow-up required."
    else:
        risk = "Low"
        alert = False
        destination = "Current Support Team"
        urgency = "Standard support timeframe"
        intervention = "Continue standard support, answer clearly and confirm the next step."
        alert_message = "Low risk: continue standard handling and monitor."

    if not reason_parts:
        reason_parts.append("No clear escalation signals were detected in the current message or conversation history (0 risk points)")

    # Explain the final decision, not just the individual detected signals.
    reason_parts.append(f"Combined escalation score: {score}/100, classified as {risk} risk.")
    if risk == "Medium":
        reason_parts.append("Priority follow-up is recommended; the current signals do not independently require an immediate supervisor handover.")
    elif risk == "Low":
        reason_parts.append("Continue standard support and monitor for new escalation signals.")
    elif risk == "High":
        reason_parts.append("Immediate supervisor intervention is required.")

    # The score is calculated entirely by deterministic rules above. The LLM, when
    # configured, only turns those facts into a clearer customer-specific explanation.
    explanation, explanation_source = _generate_contextual_explanation(
        message, indicators, reason_parts, score, risk, intervention
    )

    return {
        "escalation_risk": risk,
        "risk_level": risk,
        "escalation_score": score,
        "risk_score": score,
        "escalation_reason": explanation,
        "risk_reason": explanation,
        "risk_indicators": indicators,
        "intervention": intervention,
        "recommended_intervention": intervention,
        "escalation_team": destination,
        "escalate_to": destination,
        "urgency": urgency,
        "preventive_action": "Log the repeat failure, review previous contacts and confirm ownership of the resolution.",
        "escalation_alert": alert,
        "alert": alert,
        "alert_message": alert_message,
        "supervisor_handover_required": bool(hard_high_risk),
        "escalation_threshold": HIGH_RISK_THRESHOLD,
    }
