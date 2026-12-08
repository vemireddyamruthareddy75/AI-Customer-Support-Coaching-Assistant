"""Agent 4: grounded response suggestion and communication coaching."""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from backend.answer_generator import generate_answer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "openai/gpt-oss-20b"


def _client():
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from the project-root .env file.")
    return Groq(api_key=api_key)


def _parse_json(raw):
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("Coaching agent did not return valid JSON.")
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("Coaching agent response must be a JSON object.")
    return data


def coach_interaction(state: dict) -> dict:
    """
    Generate a policy-grounded suggested response and evaluate the trainee's
    reply (when supplied). If there is no trainee reply, coach the suggested
    response itself and provide practical guidance for the next turn.
    """
    customer_message = str(state.get("customer_message", "")).strip()
    if not customer_message:
        raise ValueError("Customer message cannot be empty.")

    history = state.get("conversation_history") or []
    knowledge = state.get("retrieved_knowledge") or []
    trainee_response = str(state.get("trainee_response", "")).strip()

    # Reuse the project's existing policy-grounded answer generator. It
    # filters weak matches and refuses to invent unsupported company facts.
    answer_data = generate_answer(
        customer_message,
        knowledge,
        history=history,
    )
    suggested_response = str(answer_data.get("answer", "")).strip()
    if not suggested_response:
        suggested_response = (
            "I understand your concern, and I'm sorry for the inconvenience. "
            "Let me review the details and confirm the next step using the "
            "applicable company policy."
        )

    candidate = trainee_response or suggested_response
    evaluation_target = (
        "the support representative's reply"
        if trainee_response
        else "the AI-suggested response"
    )

    prompt = f"""
Customer message:
{customer_message}

Support representative's reply (may be empty):
{trainee_response or "Not provided"}

Policy-grounded suggested response:
{suggested_response}

Customer analysis:
Intent: {state.get("intent", "Unknown")}
Sentiment: {state.get("sentiment", "Unknown")}
Emotion: {state.get("emotion", "Unknown")}
Frustration: {state.get("frustration_level", 0)}/10

Evaluate {evaluation_target}. Return one JSON object with:
{{
  "tone_feedback": "one or two concise sentences",
  "tone_score": 0,
  "clarity_score": 0,
  "professionalism_score": 0,
  "empathy_score": 0,
  "helpfulness_score": 0,
  "coaching_guidance": "specific recommended approach for this customer",
  "strengths": ["specific strength in the suggested or trainee response"],
  "areas_to_improve": ["specific gap or risk to watch for"],
  "customer_handling_plan": ["1. acknowledge concern", "2. verify details", "3. explain next step"],
  "recommended_actions": ["concrete next action for the representative"],
  "improved_response": "a better version only when the representative response needs improvement",
  "coaching_tips": ["one concise actionable improvement", "one concise next step"],
  "communication_score": 0
}}

Scoring: each score is an integer from 0 to 100.
Score tone, clarity, professionalism, empathy, and helpfulness separately.
Professionalism includes respectful language and ownership. Empathy includes
acknowledging the customer's concern. Helpfulness includes a relevant,
actionable, policy-grounded next step. Also assess ownership and accuracy.
Do not reward promises unsupported by the policy-grounded response.
If the representative's reply is absent, do NOT pretend a trainee reply was evaluated.
Instead, coach the representative on how to handle the customer next. Provide:
- strengths of the AI suggested response,
- likely gaps or risks to watch for,
- a practical ordered customer-handling plan,
- concrete next actions.
If a representative reply exists, assess that exact reply, identify specific strengths
and gaps, and provide a better version when needed. Tailor every point to the
customer's intent, emotion, frustration, conversation history and retrieved policy.
Never invent company policy or promise an unapproved outcome. Return concise but
useful points (up to four items per list). Return valid JSON only.
"""

    response = _client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict but constructive customer-support "
                    "communication coach. Never invent company policy. "
                    "Return valid JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_completion_tokens=1400,
    )
    raw = response.choices[0].message.content or ""
    result = _parse_json(raw)

    def score(name):
        try:
            value = result.get(name, 70)
            if value is None or str(value).strip() == "":
                return 70
            return max(0, min(100, int(float(value))))
        except (TypeError, ValueError):
            return 70

    tips = result.get("coaching_tips", [])
    if not isinstance(tips, list):
        tips = [str(tips)]
    tips = [str(t).strip() for t in tips if str(t).strip()][:2]

    return {
        "suggested_response": suggested_response,
        "suggested_response_sources": answer_data.get("sources", []),
        "tone_feedback": str(result.get("tone_feedback", "")).strip()
            or "Use an empathetic, professional tone and acknowledge the customer's concern.",
        "tone_score": score("tone_score"),
        "clarity_score": score("clarity_score"),
        "professionalism_score": score("professionalism_score"),
        "empathy_score": score("empathy_score"),
        "helpfulness_score": score("helpfulness_score"),
        "coaching_guidance": str(result.get("coaching_guidance", "")).strip()
            or "Acknowledge the concern, take ownership, and explain one clear policy-based next step.",
        "strengths": result.get("strengths", []) if isinstance(result.get("strengths", []), list) else [str(result.get("strengths"))],
        "areas_to_improve": result.get("areas_to_improve", []) if isinstance(result.get("areas_to_improve", []), list) else [str(result.get("areas_to_improve"))],
        "customer_handling_plan": result.get("customer_handling_plan", []) if isinstance(result.get("customer_handling_plan", []), list) else [str(result.get("customer_handling_plan"))],
        "recommended_actions": result.get("recommended_actions", []) if isinstance(result.get("recommended_actions", []), list) else [str(result.get("recommended_actions"))],
        "improved_response": str(result.get("improved_response", "")).strip(),
        "communication_score": score("communication_score"),
        "coaching_tips": tips or [
            "Acknowledge the customer's concern before explaining the next step.",
            "Use concise, plain language.",
            "Avoid promising an outcome before checking the applicable policy.",
        ],
        "evaluated_response": candidate,
        "evaluation_target": "trainee_reply" if trainee_response else "suggested_response",
    }
