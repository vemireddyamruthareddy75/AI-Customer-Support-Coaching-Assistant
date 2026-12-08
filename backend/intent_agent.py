import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from backend.state import SupportState


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = "openai/gpt-oss-20b"


# ============================================================
# GROQ CLIENT
# ============================================================

def get_groq_client():
    """Initialize the Groq client."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from the project .env file."
        )

    return Groq(api_key=api_key)


# ============================================================
# JSON PARSING
# ============================================================

def parse_analysis_response(raw_response: str) -> dict:
    """Parse a complete JSON response returned by the model."""

    if not raw_response or not raw_response.strip():
        raise ValueError(
            "The analysis model returned an empty response."
        )

    raw_response = raw_response.strip()

    # First, try parsing the complete response.
    try:
        result = json.loads(raw_response)

    except json.JSONDecodeError:
        # If the model included extra text, extract the JSON object.
        start = raw_response.find("{")
        end = raw_response.rfind("}")

        if start == -1 or end <= start:
            raise ValueError(
                "The model did not return a complete JSON object. "
                f"Response received: {raw_response}"
            )

        json_text = raw_response[start:end + 1]

        try:
            result = json.loads(json_text)

        except json.JSONDecodeError as exc:
            raise ValueError(
                "The model returned malformed or incomplete JSON. "
                f"Response received: {raw_response}"
            ) from exc

    if not isinstance(result, dict):
        raise ValueError(
            "The analysis response must be a JSON object."
        )

    return result


# ============================================================
# AGENT 2: INTENT AND SENTIMENT ANALYSIS
# ============================================================

def analyze_customer(state: SupportState) -> dict:
    """
    Analyze the customer's intent, sentiment, emotion,
    frustration level, and satisfaction trend.
    """

    message = state.get("customer_message", "").strip()

    if not message:
        raise ValueError(
            "Customer message cannot be empty."
        )

    conversation_history = state.get(
        "conversation_history",
        []
    )

    client = get_groq_client()

    # --------------------------------------------------------
    # ASK THE MODEL TO ANALYZE THE CUSTOMER
    # --------------------------------------------------------

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert customer-support conversation "
                    "analyst. Analyze the customer's current message "
                    "and conversation history. Return one complete, "
                    "valid JSON object only. Never use markdown. "
                    "Never return null values. Every field must "
                    "contain a meaningful value. Ensure every JSON "
                    "string and the entire JSON object are closed."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Conversation history:\n"
                    f"{json.dumps(conversation_history, ensure_ascii=False)}"
                    f"\n\nCurrent customer message:\n{message}\n\n"

                    "Return exactly these five fields:\n"
                    "{\n"
                    '  "intent": "short description of the main intent",\n'
                    '  "sentiment": "Positive, Neutral, or Negative",\n'
                    '  "emotion": "specific emotional state",\n'
                    '  "frustration_level": 5,\n'
                    '  "satisfaction_trend": "Improving, Declining, '
                    'Stable, or Unknown"\n'
                    "}\n\n"

                    "Rules:\n"
                    "1. Intent must describe what the customer wants.\n"
                    "2. Sentiment must be Positive, Neutral, or Negative.\n"
                    "3. Emotion must never be null or empty.\n"
                    "4. Calibrate frustration from the customer's wording, not the seriousness of the issue alone: "
                    "0-2 calm, 3-4 mildly concerned, 5-6 clearly frustrated, 7-8 angry/strongly frustrated, "
                    "9-10 extreme anger or explicit threat. A late parcel or refund request by itself is not 8/10.\n"
                    "5. Satisfaction trend must be Improving, Declining, Stable, or Unknown.\n"
                    "6. Use Unknown unless at least two earlier customer turns show a clear change over time. "
                    "A single negative message does not prove a Declining trend.\n"
                    "7. Do not infer anger from a neutral request for an update or refund.\n"
                    "8. Return all five fields with meaningful values.\n"
                    "9. Return valid JSON only."
                ),
            },
        ],
        temperature=0,
        max_tokens=600,
    )

    raw_response = (
        response.choices[0].message.content or ""
    ).strip()

    result = parse_analysis_response(raw_response)

    # --------------------------------------------------------
    # VALIDATE INTENT
    # --------------------------------------------------------

    intent_value = result.get("intent")

    if (
        isinstance(intent_value, str)
        and intent_value.strip()
        and intent_value.strip().lower() not in {"none", "null"}
    ):
        intent = intent_value.strip()
    else:
        intent = "General Enquiry"

    # --------------------------------------------------------
    # VALIDATE SENTIMENT
    # --------------------------------------------------------

    sentiment_value = result.get("sentiment")

    if isinstance(sentiment_value, str):
        sentiment_text = sentiment_value.strip().lower()
        # Accept common model variants such as "Negative (frustrated)".
        if "negative" in sentiment_text:
            sentiment = "Negative"
        elif "positive" in sentiment_text:
            sentiment = "Positive"
        elif "neutral" in sentiment_text:
            sentiment = "Neutral"
        else:
            sentiment = "Neutral"
    else:
        sentiment = "Neutral"

    # Correct an overly-neutral LLM label when the customer's wording contains
    # clear emotional evidence. A routine request for a refund/update alone is
    # not treated as anger.
    message_lower = message.lower()
    strong_negative = ("furious", "angry", "unacceptable", "ridiculous", "terrible",
                       "worst", "useless", "fed up", "sick of", "not acceptable",
                       "not resolved", "not fixed", "will complain", "lawyer",
                       "never ordering", "waste of time", "no one is helping")
    moderate_negative = ("disappointed", "upset", "frustrated", "annoyed", "not happy",
                         "not satisfied", "poor service", "still waiting", "no update",
                         "late again", "delayed again", "again and again")
    positive_cues = ("thank you", "thanks", "appreciate", "great", "excellent",
                     "perfect", "wonderful", "happy", "satisfied", "resolved now",
                     "fixed now", "working now", "that helps")
    if any(term in message_lower for term in ("not happy", "not satisfied", "not resolved", "not fixed")):
        sentiment = "Negative"
    elif sentiment == "Neutral" and any(term in message_lower for term in strong_negative + moderate_negative):
        sentiment = "Negative"
    elif sentiment == "Neutral" and any(term in message_lower for term in positive_cues):
        sentiment = "Positive"

    # --------------------------------------------------------
    # VALIDATE EMOTION
    # --------------------------------------------------------

    emotion_value = result.get("emotion")

    if (
        isinstance(emotion_value, str)
        and emotion_value.strip()
        and emotion_value.strip().lower() not in {"none", "null"}
    ):
        emotion = emotion_value.strip().capitalize()

    else:
        # Use simple keyword-based fallback rules.
        message_lower = message.lower()

        if any(
            word in message_lower
            for word in [
                "ridiculous",
                "unacceptable",
                "furious",
                "angry",
                "immediately",
                "refund right now",
            ]
        ):
            emotion = "Frustrated"

        elif any(
            word in message_lower
            for word in [
                "disappointed",
                "inconvenient",
                "upset",
            ]
        ):
            emotion = "Disappointed"

        elif any(
            word in message_lower
            for word in [
                "worried",
                "concerned",
                "when will",
            ]
        ):
            emotion = "Concerned"

        elif sentiment == "Positive":
            emotion = "Happy"

        elif sentiment == "Negative":
            emotion = "Concerned"

        else:
            emotion = "Neutral"

    # --------------------------------------------------------
    # VALIDATE FRUSTRATION LEVEL
    # --------------------------------------------------------

    frustration_value = result.get("frustration_level")

    try:
        if isinstance(frustration_value, bool):
            raise ValueError("Invalid frustration level.")

        if frustration_value is None:
            raise ValueError("Missing frustration level.")

        frustration_level = int(frustration_value)

        if not 0 <= frustration_level <= 10:
            raise ValueError("Frustration level is out of range.")

    except (ValueError, TypeError):
        # Estimate frustration if the model returns an invalid value.
        message_lower = message.lower()

        if any(
            word in message_lower
            for word in [
                "furious",
                "ridiculous",
                "unacceptable",
                "immediately",
                "refund right now",
            ]
        ):
            frustration_level = 8

        elif any(
            word in message_lower
            for word in [
                "disappointed",
                "inconvenient",
                "upset",
                "late",
                "delay",
            ]
        ):
            frustration_level = 5

        elif sentiment == "Negative":
            frustration_level = 4

        else:
            frustration_level = 2

    # Keep the numeric frustration score consistent with clear sentiment cues.
    if sentiment == "Negative" and frustration_level <= 2:
        if any(term in message_lower for term in strong_negative):
            frustration_level = 8
        elif any(term in message_lower for term in moderate_negative):
            frustration_level = 5
        else:
            frustration_level = 4
    elif sentiment == "Positive" and frustration_level > 3:
        frustration_level = 1

    frustration_level = max(0, min(frustration_level, 10))

    # --------------------------------------------------------
    # VALIDATE SATISFACTION TREND
    # --------------------------------------------------------

    trend_value = result.get("satisfaction_trend")

    if isinstance(trend_value, str):
        satisfaction_trend = trend_value.strip().capitalize()
    else:
        satisfaction_trend = "Unknown"

    if satisfaction_trend not in {
        "Improving",
        "Declining",
        "Stable",
        "Unknown",
    }:
        satisfaction_trend = "Unknown"

    # --------------------------------------------------------
    # UPDATE CONVERSATION HISTORY
    # --------------------------------------------------------

    updated_history = list(conversation_history)

    message_already_recorded = (
        bool(updated_history)
        and updated_history[-1].get("role") == "customer"
        and updated_history[-1].get("content") == message
    )

    if not message_already_recorded:
        updated_history.append(
            {
                "role": "customer",
                "content": message,
            }
        )

    # --------------------------------------------------------
    # RETURN ANALYSIS RESULTS
    # --------------------------------------------------------

    return {
        "intent": intent,
        "sentiment": sentiment,
        "emotion": emotion,
        "frustration_level": frustration_level,
        "satisfaction_trend": satisfaction_trend,
        "conversation_history": updated_history,
    }


# ============================================================
# TEST THE AGENT INDEPENDENTLY
# ============================================================

if __name__ == "__main__":

    test_state = {
        "session_id": "test-001",
        "mode": "Manual",
        "scenario": (
            "A customer is complaining about a delayed parcel."
        ),
        "persona": "Frustrated customer",
        "customer_message": (
            "My parcel is seven days late! This is ridiculous. "
            "I want a refund immediately."
        ),
        "conversation_history": [],
        "session_complete": False,
    }

    analysis = analyze_customer(test_state)

    print("\nINTENT AND SENTIMENT ANALYSIS")
    print("=" * 45)

    print(
        json.dumps(
            analysis,
            indent=4,
            ensure_ascii=False,
        )
    )