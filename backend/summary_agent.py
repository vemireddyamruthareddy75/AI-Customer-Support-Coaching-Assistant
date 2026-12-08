"""Milestone 4: post-interaction summary and analytics."""
from collections import Counter
from datetime import datetime, timezone


def _clamp(value, low=0, high=100):
    return max(low, min(high, int(round(value))))


def _text(value):
    return str(value or "").strip()


def _estimate(message):
    text = _text(message).lower()
    if any(x in text for x in ("furious", "unacceptable", "ridiculous", "lawyer", "will complain", "not resolved", "not fixed", "fed up", "useless")):
        return "Negative", 8, "Frustrated"
    if any(x in text for x in ("disappointed", "upset", "frustrated", "annoyed", "late", "delay", "not received", "no update", "wrong item", "refund")):
        return "Negative", 4, "Concerned"
    if any(x in text for x in ("thank you", "thanks", "appreciate", "great", "excellent", "perfect", "resolved", "fixed now", "working now")):
        return "Positive", 1, "Satisfied"
    return "Neutral", 2, "Neutral"


def build_interaction_report(session: dict) -> dict:
    history = session.get("conversation_history") or []
    turns = session.get("milestone3_results") or []
    customer_messages = [m for m in history if str(m.get("role", "")).lower() in ("customer", "user") and _text(m.get("content"))]
    agent_messages = [m for m in history if str(m.get("role", "")).lower() in ("agent", "assistant", "support", "trainee") and _text(m.get("content"))]

    per_turn, frustrations, escalation_scores, sentiments, intents = [], [], [], [], []
    for idx, turn in enumerate(turns, 1):
        analysis = turn.get("analysis_result") or {}
        escalation = turn.get("escalation_result") or {}
        message = _text(turn.get("customer_message"))
        estimated_sentiment, estimated_frustration, estimated_emotion = _estimate(message)
        sentiment = _text(analysis.get("sentiment")) or estimated_sentiment
        emotion = _text(analysis.get("emotion")) or estimated_emotion
        intent = _text(analysis.get("intent")) or "Not available"
        raw_frustration = analysis.get("frustration_level")
        try:
            frustration = _clamp(float(raw_frustration), 0, 10) if raw_frustration is not None else estimated_frustration
        except (TypeError, ValueError):
            frustration = estimated_frustration
        raw_risk = escalation.get("escalation_score")
        try: risk = _clamp(float(raw_risk)) if raw_risk is not None else None
        except (TypeError, ValueError): risk = None
        sentiments.append(sentiment)
        intents.append(intent)
        frustrations.append(frustration)
        if risk is not None: escalation_scores.append(risk)
        per_turn.append({
            "turn": idx,
            "customer_message": message[:240],
            "intent": intent,
            "sentiment": sentiment,
            "emotion": emotion,
            "frustration_0_to_10": frustration,
            "escalation_score_0_to_100": risk,
            "escalation_risk": _text(escalation.get("escalation_risk")) or "Not available",
        })

    # Older saved sessions may have no per-turn snapshots. Derive a clearly
    # labelled estimate from the customer transcript instead of displaying an empty graph.
    if not per_turn and customer_messages:
        for idx, msg in enumerate(customer_messages, 1):
            sentiment, frustration, emotion = _estimate(msg.get("content"))
            per_turn.append({"turn": idx, "customer_message": _text(msg.get("content"))[:240],
                             "intent": "Not available (not stored)", "sentiment": sentiment,
                             "emotion": emotion, "frustration_0_to_10": frustration,
                             "escalation_score_0_to_100": None, "escalation_risk": "Not available"})
            sentiments.append(sentiment); frustrations.append(frustration)

    avg_frustration = round(sum(frustrations)/len(frustrations), 1) if frustrations else 0
    peak_frustration = max(frustrations, default=0)
    avg_risk = round(sum(escalation_scores)/len(escalation_scores), 1) if escalation_scores else 0
    high_risk_turns = sum(1 for x in escalation_scores if x >= 70)
    first_sentiment = sentiments[0] if sentiments else "Unknown"
    last_sentiment = sentiments[-1] if sentiments else "Unknown"
    positive = {"positive", "satisfied", "very positive"}
    negative = {"negative", "dissatisfied", "very negative"}
    if last_sentiment.lower() in positive: journey = "Positive at the end"
    elif last_sentiment.lower() in negative: journey = "Negative sentiment remains at the end"
    elif first_sentiment.lower() in negative: journey = "Improved from negative toward neutral"
    elif len(set(x.lower() for x in sentiments)) > 1: journey = "Sentiment changed during the conversation"
    elif sentiments: journey = f"Mostly {last_sentiment.lower()} throughout"
    else: journey = "Insufficient sentiment data"

    transcript = " ".join(_text(m.get("content")) for m in history).lower()
    unresolved = ("still not", "not resolved", "not fixed", "not received", "not delivered", "still waiting", "no update", "no solution", "unresolved", "will complain", "cancel my")
    resolved = ("resolved", "fixed", "working now", "received", "delivered", "thank you", "thanks, that helps", "issue is solved")
    if any(x in transcript for x in unresolved): resolution = "Unresolved / follow-up required"
    elif any(x in transcript for x in resolved): resolution = "Likely resolved (keyword-based evidence)"
    elif high_risk_turns or avg_risk >= 70: resolution = "Escalated / supervisor review recommended"
    else: resolution = "Not confirmed from transcript"
    closure_bonus = 20 if resolution.startswith("Likely resolved") else 0
    score = _clamp(45 + closure_bonus + max(0, 10-avg_frustration)*2 - avg_risk*.25 - high_risk_turns*5)
    common_intents = Counter(x for x in intents if x and x != "Not available")
    recs = []
    if peak_frustration >= 7: recs.append("Acknowledge the customer's impact early and take clear ownership before explaining policy.")
    if avg_risk >= 50 or high_risk_turns: recs.append("Use a time-bound action plan and involve a senior/supervisor when the escalation threshold is reached.")
    if not resolution.startswith("Likely resolved"): recs.append("Confirm the outcome explicitly with the customer; do not mark the issue resolved without confirmation.")
    if not agent_messages: recs.append("Capture the support representative's replies to evaluate communication quality.")
    if not recs: recs.append("Continue concise, empathetic, policy-grounded replies and confirm customer satisfaction before closing.")

    opening = "; ".join(_text(m.get("content"))[:150] for m in customer_messages[:2]) or "No customer messages were recorded."
    top_intent = common_intents.most_common(1)[0][0] if common_intents else "General Enquiry"
    summary = f"Customer issue: {opening}. Main intent: {top_intent}. Final sentiment: {last_sentiment}. Outcome: {resolution}."
    return {
        "report_version": "1.1", "generated_at": datetime.now(timezone.utc).isoformat(),
        "session": {"id": session.get("id"), "name": session.get("session_name"), "mode": session.get("mode"), "scenario": session.get("scenario"), "created_at": session.get("created_at"), "updated_at": session.get("updated_at")},
        "conversation_overview": {"message_count": len(history), "customer_turns": len(customer_messages), "agent_turns": len(agent_messages), "summary": summary},
        "sentiment_journey": {"first_detected": first_sentiment, "last_detected": last_sentiment, "journey": journey, "frustration_trend": frustrations, "turns": per_turn},
        "resolution_assessment": {"status": resolution, "quality_score_0_to_100": score, "method": "Transparent heuristic using stored agent outputs and transcript evidence; estimates are labelled when original analysis is unavailable."},
        "risk_analytics": {"average_escalation_score": avg_risk, "high_risk_turns": high_risk_turns, "peak_frustration_0_to_10": peak_frustration, "average_frustration_0_to_10": avg_frustration},
        "common_intents": [{"intent": k, "count": v} for k, v in common_intents.most_common(5)],
        "coaching_recommendations": recs,
        "agent_health": {"agent_errors": [e for t in turns for e in (t.get("agent_errors") or [])], "turns_analysed": len(turns)},
    }


def build_performance_analytics(sessions: list[dict]) -> dict:
    reports = [build_interaction_report(s) for s in sessions if (s.get("conversation_history") or s.get("milestone3_results"))]
    if not reports:
        return {"session_count": 0, "message": "No analysed sessions are available yet.", "resolution_rate_percent": 0, "average_resolution_score": 0, "average_frustration": 0, "high_risk_sessions": 0, "common_intents": [], "sessions": []}
    resolved = sum(1 for r in reports if r["resolution_assessment"]["status"].startswith("Likely resolved"))
    return {"session_count": len(reports), "resolution_rate_percent": round(resolved/len(reports)*100,1),
            "average_resolution_score": round(sum(r["resolution_assessment"]["quality_score_0_to_100"] for r in reports)/len(reports),1),
            "average_frustration": round(sum(r["risk_analytics"]["average_frustration_0_to_10"] for r in reports)/len(reports),1),
            "high_risk_sessions": sum(1 for r in reports if r["risk_analytics"]["high_risk_turns"]),
            "common_intents": Counter(x["intent"] for r in reports for x in r["common_intents"]).most_common(5),
            "sessions": [{"session_id":r["session"].get("id"),"session_name":r["session"].get("name"),"mode":r["session"].get("mode"),"resolution_score":r["resolution_assessment"]["quality_score_0_to_100"],"average_frustration":r["risk_analytics"]["average_frustration_0_to_10"],"resolution_status":r["resolution_assessment"]["status"]} for r in reports]}
