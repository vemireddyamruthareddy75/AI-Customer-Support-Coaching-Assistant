from typing import TypedDict


class SupportState(TypedDict, total=False):
    # Session information
    session_id: str
    mode: str
    scenario: str
    persona: str

    # Customer interaction
    customer_message: str
    message: str
    conversation_history: list[dict[str, str]]
    session_complete: bool

    # Agent 1: Customer Simulator
    # Generates realistic customer messages.

    # Agent 2: Intent and Sentiment Analysis
    intent: str
    sentiment: str
    emotion: str
    frustration_level: int
    satisfaction_trend: str

    # Agent 3: Knowledge Recommendation
    retrieved_knowledge: list[str]

    # Agent 4: Coaching and Response Suggestion
    suggested_response: str
    coaching_tips: list[str]
    tone_feedback: str

    # Agent 5: Escalation Risk Monitor
    escalation_risk: str
    risk_level: str
    escalation_score: int
    risk_score: int
    escalation_reason: str
    risk_reason: str
    risk_indicators: list[str]
    intervention: str
    recommended_intervention: str
    escalation_team: str
    escalate_to: str
    urgency: str
    preventive_action: str
    escalation_alert: bool
    alert: bool
    alert_message: str
    supervisor_handover_required: bool
    escalation_threshold: int

    # Agent 6: Post-Interaction Summary
    summary: str
    sentiment_journey: str
    resolution_quality_score: int
    improvement_recommendations: list[str]

