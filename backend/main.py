"""Unified FastAPI backend for the AI Customer Support Coaching Assistant.

Combines the existing LangGraph simulator/intent/knowledge workflow with the
RAG knowledge-base and saved-session API. Existing agent, database, and Chroma
files are intentionally not modified by this module.
"""
from backend.intent_agent import analyze_customer
from backend.knowledge_agent import recommend_knowledge
from backend.coaching_agent import coach_interaction
from backend.escalation_agent import monitor_escalation
from backend.summary_agent import build_interaction_report, build_performance_analytics
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.answer_generator import generate_answer
from backend.customer_simulator import generate_customer_message
from backend.graph import support_graph
from backend.knowledge_base import (
    add_pdf_to_knowledge_base,
    search_knowledge_base,
    collection,
)
from backend.session_store import (
    SessionCreate,
    SessionUpdate,
    create_session,
    get_session,
    list_sessions,
    update_session,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
MAX_PDF_BYTES = 20 * 1024 * 1024



@asynccontextmanager
async def lifespan(app: FastAPI):
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    for pdf_path in DOCS_DIR.glob("*.pdf"):
        try:
            existing = collection.get(
                where={"source": pdf_path.name},
                limit=1,
            )

            if existing.get("ids"):
                print(f"Already indexed: {pdf_path.name}")
                continue

            result = add_pdf_to_knowledge_base(pdf_path)
            print(
                f"Indexed {pdf_path.name}: "
                f"{result['chunks_stored']} chunks"
            )

        except Exception as exc:
            print(f"Failed to index {pdf_path.name}: {exc}")

    yield

app = FastAPI(
    title="AI Customer Support Coaching Assistant",
    description=(
        "Customer conversation simulation, intent and sentiment analysis, "
        "policy-grounded RAG, and saved practice sessions."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    errors = []
    for error in exc.errors():
        location = [str(part) for part in error.get("loc", [])]
        field = ".".join(location[1:]) or "input"
        errors.append({"field": field, "message": error.get("msg", "Invalid value.")})
    summary = errors[0]["message"] if errors else "Please check your input."
    return JSONResponse(
        status_code=422,
        content={"detail": f"Invalid input: {summary}", "errors": errors},
    )


class CustomerRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    session_id: str = Field(default="test-001", min_length=1, max_length=100)
    mode: str = Field(default="Simulator", min_length=1, max_length=30)
    scenario: str = Field(min_length=1, max_length=500)
    persona: str = Field(default="Frustrated customer", min_length=1, max_length=100)
    conversation_history: list[dict[str, str]] = Field(default_factory=list)


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=5000)
    top_k: int = Field(default=3, ge=1, le=3)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Query cannot be empty.")
        return value


class StartConversationRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    session_id: str = Field(min_length=1, max_length=100)


class CustomerReplyRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    session_id: str = Field(min_length=1, max_length=100)
    trainee_message: str = Field(min_length=1, max_length=5000)

    @field_validator("trainee_message")
    @classmethod
    def trainee_message_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Reply cannot be empty.")
        return value


class ManualAnswerRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=5000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Question cannot be empty.")
        return value


class ManualReplyRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    reply: str = Field(min_length=1, max_length=5000)

    @field_validator("reply")
    @classmethod
    def reply_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Reply cannot be empty.")
        return value

class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    customer_message: str = Field(min_length=1, max_length=3000)

    @field_validator("customer_message")
    @classmethod
    def message_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Customer message cannot be empty.")
        return value


# -------------------- Milestone 3 shared pipeline --------------------

def _fallback_sentiment_analysis(message: str) -> dict:
    """Rule-based fallback used only when the LLM intent agent fails."""
    text = (message or "").lower()
    strong_negative = (
        "furious", "angry", "unacceptable", "ridiculous", "disgusting",
        "terrible", "worst", "useless", "scam", "fed up", "sick of",
        "never ordering", "cancel my order", "will complain", "lawyer",
        "not acceptable", "this is pathetic", "waste of time", "still waiting",
        "no one is helping", "not resolved", "not fixed", "not received",
        "you people", "again and again", "third time", "fourth time",
    )
    moderate_negative = (
        "disappointed", "upset", "frustrated", "annoyed", "inconvenient",
        "late", "delayed", "delay", "no update", "haven't received",
        "have not received", "not happy", "not satisfied", "poor service",
        "refund", "wrong item", "missing item", "problem", "issue",
    )
    positive = (
        "thank you", "thanks", "appreciate", "great", "excellent", "perfect",
        "wonderful", "happy", "satisfied", "resolved", "fixed now",
        "working now", "that helps", "much better",
    )
    # Explicit negation takes priority over positive tokens (e.g. "not happy").
    if any(term in text for term in ("not happy", "not satisfied", "not resolved", "not fixed")):
        return {"sentiment": "Negative", "emotion": "Disappointed", "frustration_level": 5}
    if any(term in text for term in strong_negative):
        return {"sentiment": "Negative", "emotion": "Frustrated", "frustration_level": 8}
    if any(term in text for term in moderate_negative):
        return {"sentiment": "Negative", "emotion": "Concerned", "frustration_level": 4}
    if any(term in text for term in positive):
        return {"sentiment": "Positive", "emotion": "Satisfied", "frustration_level": 1}
    return {"sentiment": "Neutral", "emotion": "Neutral", "frustration_level": 2}


def run_milestone3(customer_message: str, conversation_history=None,
                   trainee_response: str = "") -> dict:
    """Run each analysis agent independently so one failure is isolated."""
    history = list(conversation_history or [])
    state = {
        "customer_message": customer_message,
        "conversation_history": history,
        "trainee_response": trainee_response,
        "intent": "General Enquiry",
        "sentiment": "Neutral",
        "emotion": "Neutral",
        "frustration_level": 0,
        "satisfaction_trend": "Unknown",
        "retrieved_knowledge": [],
    }
    errors = []

    try:
        state.update(analyze_customer(state))
    except Exception as exc:
        errors.append({"agent": "Intent & Sentiment Agent", "error": str(exc)})
        # Keep the rest of the pipeline running with a meaningful, transparent
        # lexical fallback instead of leaving the initialized Neutral/0 values.
        state.update(_fallback_sentiment_analysis(customer_message))

    try:
        state.update(recommend_knowledge(state))
    except Exception as exc:
        errors.append({"agent": "Knowledge Recommendation Agent", "error": str(exc)})
        state["retrieved_knowledge"] = []

    try:
        state.update(coach_interaction(state))
    except Exception as exc:
        errors.append({"agent": "Coaching Agent", "error": str(exc)})
        state.update({
            "suggested_response": (
                "I understand your concern, and I'm sorry for the inconvenience. "
                "Let me review the details and confirm the next step using the "
                "applicable company policy."
            ),
            "suggested_response_sources": [],
            "tone_feedback": "Coaching evaluation could not be completed. Use an empathetic, clear and policy-grounded response.",
            "tone_score": 0,
            "clarity_score": 0,
            "professionalism_score": 0,
            "empathy_score": 0,
            "helpfulness_score": 0,
            "coaching_guidance": "Acknowledge the concern, take ownership, verify the order details and explain the next confirmed policy-based step.",
            "strengths": [],
            "areas_to_improve": ["The coaching model did not complete; review the representative reply manually."],
            "customer_handling_plan": ["Acknowledge the customer's frustration.", "Verify the order and parcel details.", "Check the wrong-item/replacement policy.", "Explain the confirmed next step and timeframe."],
            "recommended_actions": ["Check the order ID, parcel label and received-item evidence before confirming a remedy."],
            "improved_response": "",
            "communication_score": 0,
            "coaching_tips": [
                "Acknowledge the customer's concern.",
                "Explain the next step clearly.",
                "Do not promise an outcome that has not been confirmed by policy.",
            ],
            "evaluated_response": trainee_response or "",
            "evaluation_target": "trainee_reply" if trainee_response else "suggested_response",
        })

    try:
        state.update(monitor_escalation(state))
    except Exception as exc:
        errors.append({"agent": "Escalation Risk Monitor", "error": str(exc)})
        state.update({
            "escalation_risk": "Medium",
            "escalation_score": 40,
            "escalation_reason": "Risk calculation could not be completed.",
            "intervention": "Review the conversation manually and monitor customer frustration.",
            "escalation_alert": False,
            "escalation_threshold": 65,
        })

    state["agent_errors"] = errors
    state["analyzed_at"] = datetime.now(timezone.utc).isoformat()
    return state


def _persist_milestone3(session_id: str, session: dict, result: dict,
                        conversation_history: list, customer_message: str):
    """Append a complete per-customer-turn result without losing earlier turns."""
    saved = list(session.get("milestone3_results") or [])
    turn = {
        "customer_message": customer_message,
        "trainee_response": result.get("trainee_response", ""),
        "analyzed_at": result.get("analyzed_at"),
        "analysis_result": {
            key: result.get(key) for key in (
                "intent", "sentiment", "emotion", "frustration_level",
                "satisfaction_trend",
            )
        },
        "coaching_result": {
            key: result.get(key) for key in (
                "suggested_response", "suggested_response_sources",
                "tone_feedback", "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score", "coaching_tips",
                "evaluated_response", "evaluation_target",
            )
        },
        "escalation_result": {
            key: result.get(key) for key in (
                "escalation_risk", "escalation_score", "escalation_reason",
                "intervention", "escalation_alert", "escalation_threshold",
            )
        },
        "retrieved_knowledge": result.get("retrieved_knowledge", []),
        "agent_errors": result.get("agent_errors", []),
    }
    saved.append(turn)
    analysis_snapshot = {
        **turn["analysis_result"],
        **turn["coaching_result"],
        **turn["escalation_result"],
    }
    return update_session(
        session_id,
        SessionUpdate(
            customer_message=customer_message,
            conversation_history=conversation_history,
            retrieved_chunks=result.get("retrieved_knowledge", []),
            last_answer=result.get("suggested_response", ""),
            analysis_result=analysis_snapshot,
            milestone3_results=saved,
        ),
    )


# -------------------- Basic status --------------------

@app.get("/")
def home():
    return {"message": "AI Customer Support Coaching Assistant is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


# -------------------- Three-agent LangGraph workflow --------------------
@app.post("/analyze")
def analyze_manual_message(request: AnalyzeRequest):
    """Run intent, knowledge, coaching and escalation agents for a message."""
    result = run_milestone3(request.customer_message, [])
    keys = (
        "intent", "sentiment", "emotion", "frustration_level", "satisfaction_trend",
        "retrieved_knowledge", "suggested_response", "suggested_response_sources",
        "tone_feedback",  "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score",
        "coaching_tips", "escalation_risk", "escalation_score", "escalation_reason",
        "intervention", "escalation_alert", "escalation_threshold", "agent_errors",
    )
    return {"customer_message": request.customer_message, **{key: result.get(key) for key in keys}}


@app.post("/simulate")
def simulate_customer(request: CustomerRequest):
    """Run the complete simulator -> intent -> knowledge -> coaching -> escalation graph."""
    try:
        initial_state = {
            "session_id": request.session_id, "mode": request.mode,
            "scenario": request.scenario, "persona": request.persona,
            "conversation_history": request.conversation_history,
            "customer_message": "", "trainee_response": "",
            "intent": "", "sentiment": "", "emotion": "",
            "frustration_level": 0, "satisfaction_trend": "Unknown",
            "retrieved_knowledge": [],
        }
        result = support_graph.invoke(initial_state)
        keys = (
            "session_id", "mode", "scenario", "customer_message", "intent",
            "sentiment", "emotion", "frustration_level", "satisfaction_trend",
            "retrieved_knowledge", "suggested_response", "suggested_response_sources",
            "tone_feedback",  "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score",
            "coaching_tips", "escalation_risk", "escalation_score",
            "escalation_reason", "intervention", "escalation_alert",
            "escalation_threshold",
        )
        return {key: result.get(key) for key in keys}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Customer simulation workflow failed: {str(exc)}") from exc


# -------------------- Knowledge base / RAG --------------------

@app.get("/knowledge-base/status")
def knowledge_base_status():
    try:
        return {"stored_chunks": collection.count()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not read knowledge-base status.") from exc


@app.post("/knowledge-base/upload")
async def upload_and_ingest(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    if not filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename. Choose a PDF file.")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")

    pdf_path = DOCS_DIR / filename
    try:
        content = await file.read(MAX_PDF_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(content) > MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail="PDF is too large. Maximum upload size is 20 MB.")
        if not content.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="This file does not appear to be a PDF.")
        if pdf_path.exists():
            raise HTTPException(status_code=409, detail=f"{filename} already exists in docs. Rename it first.")

        pdf_path.write_bytes(content)
        try:
            result = add_pdf_to_knowledge_base(pdf_path)
        except Exception:
            pdf_path.unlink(missing_ok=True)
            raise
        return {"message": "PDF uploaded and ingested successfully.", **result}
    except HTTPException:
        raise
    except ValueError as exc:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="PDF ingestion failed. Check backend logs.") from exc
    finally:
        await file.close()


@app.post("/knowledge-base/ingest")
def ingest_existing_pdf(filename: str = Query(min_length=5, max_length=255)):
    if Path(filename).name != filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Provide a PDF filename stored in the docs folder.")
    pdf_path = DOCS_DIR / filename
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="PDF not found in the docs folder.")
    try:
        result = add_pdf_to_knowledge_base(pdf_path)
        return {"message": "PDF ingested successfully.", **result}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="PDF ingestion failed. Check backend logs.") from exc


@app.post("/knowledge-base/search")
def search_pdf(request: SearchRequest):
    try:
        results = search_knowledge_base(request.query, top_k=request.top_k)
        return {"query": request.query, "results": results, "result_count": len(results)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Knowledge-base search failed. Check backend logs.") from exc


@app.post("/knowledge-base/ask")
def ask_question(request: SearchRequest):
    try:
        matches = search_knowledge_base(request.query, top_k=request.top_k)
        result = generate_answer(request.query, matches)
        relevant_results = result.get("relevant_results", matches)
        return {
            "query": request.query,
            "results": relevant_results,
            "result_count": len(relevant_results),
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Answer generation failed. Check API configuration and logs.") from exc


# -------------------- Saved sessions --------------------

@app.post("/sessions", status_code=201)
def create_saved_session(request: SessionCreate):
    return create_session(request)


@app.get("/sessions")
def get_saved_sessions():
    return {"sessions": list_sessions()}


@app.get("/sessions/{session_id}")
def load_saved_session(session_id: str):
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    return session


@app.post("/sessions/{session_id}/report")
def generate_post_interaction_report(session_id: str):
    """Generate and persist the Milestone 4 post-interaction report."""
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    report = build_interaction_report(session)
    updated = update_session(session_id, SessionUpdate(post_interaction_report=report))
    return {"report": report, "session": updated}


@app.get("/sessions/{session_id}/report")
def get_post_interaction_report(session_id: str):
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    report = session.get("post_interaction_report") or build_interaction_report(session)
    return {"report": report}


@app.get("/analytics/performance")
def get_performance_analytics():
    return build_performance_analytics(list_sessions())


@app.patch("/sessions/{session_id}")
def update_saved_session(session_id: str, request: SessionUpdate):
    session = update_session(session_id, request)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    return session


@app.post("/sessions/{session_id}/manual-answer")
def answer_manual_session(session_id: str, request: ManualAnswerRequest):
    """Analyse a customer message and prepare response, coaching and risk results."""
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    if session["mode"] != "Manual":
        raise HTTPException(status_code=400, detail="Manual answers are only available in Manual mode.")
    previous_history = list(session.get("conversation_history") or [])
    updated_history = previous_history + [{"role": "customer", "content": request.question}]
    result = run_milestone3(request.question, updated_history)
    updated = _persist_milestone3(session_id, session, result, updated_history, request.question)
    return {
        "session_id": session_id, "mode": "Manual", "question": request.question,
        "intent": result.get("intent"), "sentiment": result.get("sentiment"),
        "emotion": result.get("emotion"), "frustration_level": result.get("frustration_level"),
        "satisfaction_trend": result.get("satisfaction_trend"),
        "results": result.get("retrieved_knowledge", []),
        "result_count": len(result.get("retrieved_knowledge", [])),
        "answer": result.get("suggested_response", ""),
        "sources": result.get("suggested_response_sources", []),
        "suggested_response": result.get("suggested_response", ""),
        "tone_feedback": result.get("tone_feedback", ""),
        "tone_score": result.get("tone_score", 0),
        "clarity_score": result.get("clarity_score", 0),
        "professionalism_score": result.get("professionalism_score", 0),
        "empathy_score": result.get("empathy_score", 0),
        "helpfulness_score": result.get("helpfulness_score", 0),
        "coaching_guidance": result.get("coaching_guidance", ""),
        "strengths": result.get("strengths", []),
        "areas_to_improve": result.get("areas_to_improve", []),
        "customer_handling_plan": result.get("customer_handling_plan", []),
        "recommended_actions": result.get("recommended_actions", []),
        "improved_response": result.get("improved_response", ""),
        "communication_score": result.get("communication_score", 0),
        "coaching_tips": result.get("coaching_tips", []),
        "escalation_risk": result.get("escalation_risk", "Medium"),
        "escalation_score": result.get("escalation_score", 0),
        "escalation_reason": result.get("escalation_reason", ""),
        "intervention": result.get("intervention", ""),
        "escalation_alert": result.get("escalation_alert", False),
        "agent_errors": result.get("agent_errors", []), "session": updated,
    }


@app.post("/sessions/{session_id}/manual-reply")
def save_manual_reply(session_id: str, request: ManualReplyRequest):
    """Save and evaluate the trainee reply for tone, clarity and risk."""
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    if session["mode"] != "Manual":
        raise HTTPException(status_code=400, detail="Manual replies are only available in Manual mode.")
    history = list(session.get("conversation_history") or [])
    if not history or history[-1].get("role") != "customer":
        raise HTTPException(status_code=409, detail="Analyse a customer message before sending a reply.")
    customer_message = str(history[-1].get("content", ""))
    reply = request.reply.strip()
    history_with_reply = history + [{"role": "trainee", "content": reply}]
    result = run_milestone3(customer_message, history, trainee_response=reply)
    saved = list(session.get("milestone3_results") or [])
    if saved and saved[-1].get("customer_message") == customer_message:
        saved[-1]["trainee_response"] = reply
        saved[-1]["coaching_result"] = {key: result.get(key) for key in (
            "suggested_response", "suggested_response_sources", "tone_feedback",
             "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score",
            "coaching_tips", "evaluated_response", "evaluation_target")}
        saved[-1]["escalation_result"] = {key: result.get(key) for key in (
            "escalation_risk", "escalation_score", "escalation_reason",
            "intervention", "escalation_alert", "escalation_threshold")}
    updated = update_session(session_id, SessionUpdate(
        last_answer=reply, conversation_history=history_with_reply,
        analysis_result={key: result.get(key) for key in (
            "intent", "sentiment", "emotion", "frustration_level",
            "satisfaction_trend", "suggested_response", "tone_feedback",
             "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score",
            "coaching_tips", "escalation_risk", "escalation_score",
            "escalation_reason", "intervention", "escalation_alert")},
        milestone3_results=saved))
    return {
        "session_id": session_id, "mode": "Manual", "trainee_message": reply,
        "conversation_history": (updated or {}).get("conversation_history", history_with_reply),
        "tone_feedback": result.get("tone_feedback", ""),
        "tone_score": result.get("tone_score", 0), "clarity_score": result.get("clarity_score", 0),
        "professionalism_score": result.get("professionalism_score", 0),
        "empathy_score": result.get("empathy_score", 0), "helpfulness_score": result.get("helpfulness_score", 0),
        "coaching_guidance": result.get("coaching_guidance", ""),
        "strengths": result.get("strengths", []),
        "areas_to_improve": result.get("areas_to_improve", []),
        "customer_handling_plan": result.get("customer_handling_plan", []),
        "recommended_actions": result.get("recommended_actions", []), "improved_response": result.get("improved_response", ""),
        "communication_score": result.get("communication_score", 0),
        "coaching_tips": result.get("coaching_tips", []),
        "escalation_risk": result.get("escalation_risk", "Medium"),
        "escalation_score": result.get("escalation_score", 0),
        "escalation_reason": result.get("escalation_reason", ""),
        "intervention": result.get("intervention", ""),
        "escalation_alert": result.get("escalation_alert", False), "session": updated,
    }


@app.get("/sessions/{session_id}/replay")
def replay_session(session_id: str):
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    if session["mode"] != "Replay":
        raise HTTPException(status_code=400, detail="Replay is only available for Replay-mode sessions.")
    history = session.get("conversation_history") or []
    if not history and not session.get("customer_message"):
        raise HTTPException(status_code=409, detail="This Replay session has no saved conversation yet.")
    return {
        "session_id": session_id, "mode": "Replay",
        "session_name": session["session_name"], "scenario": session["scenario"],
        "customer_message": session.get("customer_message", ""),
        "conversation_history": history,
        "last_answer": session.get("last_answer", ""),
        "retrieved_chunks": session.get("retrieved_chunks", []),
        **(session.get("analysis_result") or {}),
        "analysis_result": session.get("analysis_result") or {},
        "milestone3_results": session.get("milestone3_results") or [],
    }


@app.post("/sessions/{session_id}/replay/analyze")
def analyze_replay_session(session_id: str):
    """Run all Milestone 3 agents for each customer turn in a saved transcript."""
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    if session["mode"] != "Replay":
        raise HTTPException(status_code=400, detail="Replay analysis is only available for Replay-mode sessions.")
    history = list(session.get("conversation_history") or [])
    if not history and session.get("customer_message"):
        history = [{"role": "customer", "content": session["customer_message"]}]
    if not history:
        raise HTTPException(status_code=409, detail="This Replay session has no conversation to analyse.")

    results = []
    for index, item in enumerate(history):
        if not isinstance(item, dict) or str(item.get("role", "")).lower() not in {"customer", "user"}:
            continue
        message = str(item.get("content", "")).strip()
        if not message:
            continue
        trainee_reply = ""
        for following in history[index + 1:]:
            if not isinstance(following, dict):
                continue
            role = str(following.get("role", "")).lower()
            if role in {"customer", "user"}:
                break
            if role in {"trainee", "agent", "representative", "assistant", "support"}:
                trainee_reply = str(following.get("content", "")).strip()
                if trainee_reply:
                    break
        result = run_milestone3(message, history[:index + 1], trainee_reply)
        results.append({
            "customer_message": message, "trainee_response": trainee_reply,
            "analyzed_at": result.get("analyzed_at"),
            "analysis_result": {key: result.get(key) for key in (
                "intent", "sentiment", "emotion", "frustration_level", "satisfaction_trend")},
            "coaching_result": {key: result.get(key) for key in (
                "suggested_response", "suggested_response_sources", "tone_feedback",
                 "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score", "coaching_tips",
                "evaluated_response", "evaluation_target")},
            "escalation_result": {key: result.get(key) for key in (
                "escalation_risk", "escalation_score", "escalation_reason",
                "intervention", "escalation_alert", "escalation_threshold")},
            "retrieved_knowledge": result.get("retrieved_knowledge", []),
            "agent_errors": result.get("agent_errors", []),
        })
    if not results:
        raise HTTPException(status_code=422, detail="No customer messages were found. Use role 'customer' or 'user' in the transcript.")
    latest = results[-1]
    snapshot = {**latest["analysis_result"], **latest["coaching_result"], **latest["escalation_result"]}
    updated = update_session(session_id, SessionUpdate(
        milestone3_results=results,
        analysis_result=snapshot,
        retrieved_chunks=latest.get("retrieved_knowledge", []),
    ))
    return {"session_id": session_id, "mode": "Replay", "turn_count": len(results),
            "milestone3_results": results, "session": updated}


# -------------------- Multi-turn customer conversation --------------------

@app.post("/conversation/start")
def start_conversation(request: StartConversationRequest):
    session = get_session(request.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    if session["mode"] != "Simulator":
        raise HTTPException(status_code=400, detail="Conversation can only start in Simulator mode.")
    if session.get("conversation_history"):
        raise HTTPException(status_code=409, detail="This session already has conversation history.")
    try:
        customer_message = generate_customer_message(
            scenario=session["scenario"],
            persona=session.get("persona", "Frustrated customer"),
            conversation_history=[],
        )
        history = [{"role": "customer", "content": customer_message}]
        result = run_milestone3(customer_message, history)
        updated = _persist_milestone3(session["id"], session, result, history, customer_message)
        return {
            "session_id": session["id"], "customer_message": customer_message,
            "conversation_history": (updated or {}).get("conversation_history", history),
            "analysis_result": {key: result.get(key) for key in (
                "intent", "sentiment", "emotion", "frustration_level", "satisfaction_trend")},
            "coaching_result": {key: result.get(key) for key in (
                "suggested_response", "tone_feedback", "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response",
                "communication_score", "coaching_tips")},
            "escalation_result": {key: result.get(key) for key in (
                "escalation_risk", "escalation_score", "escalation_reason",
                "intervention", "escalation_alert")},
            "agent_errors": result.get("agent_errors", []),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Could not start customer simulation. Check backend logs.") from exc


@app.post("/conversation/reply")
def reply_to_customer(request: CustomerReplyRequest):
    session = get_session(request.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Saved session not found.")
    if session["mode"] != "Simulator":
        raise HTTPException(status_code=400, detail="Conversation replies are only available in Simulator mode.")
    history = list(session.get("conversation_history") or [])
    if not history:
        raise HTTPException(status_code=409, detail="Start the conversation before sending a reply.")
    try:
        current_customer = next(
            (str(item.get("content", "")) for item in reversed(history)
             if isinstance(item, dict) and str(item.get("role", "")).lower() == "customer"),
            "",
        )
        evaluation = run_milestone3(current_customer, history, trainee_response=request.trainee_message)
        updated_history = history + [{"role": "trainee", "content": request.trainee_message}]
        customer_message = generate_customer_message(
            scenario=session["scenario"],
            persona=session.get("persona", "Frustrated customer"),
            conversation_history=updated_history,
        )
        updated_history.append({"role": "customer", "content": customer_message})
        next_result = run_milestone3(customer_message, updated_history)
        saved = list(session.get("milestone3_results") or [])
        if saved and saved[-1].get("customer_message") == current_customer:
            saved[-1]["trainee_response"] = request.trainee_message
            saved[-1]["coaching_result"] = {key: evaluation.get(key) for key in (
                "suggested_response", "suggested_response_sources", "tone_feedback",
                 "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score",
                "coaching_tips", "evaluated_response", "evaluation_target")}
            saved[-1]["escalation_result"] = {key: evaluation.get(key) for key in (
                "escalation_risk", "escalation_score", "escalation_reason",
                "intervention", "escalation_alert", "escalation_threshold")}
        new_turn = {
            "customer_message": customer_message, "trainee_response": "",
            "analyzed_at": next_result.get("analyzed_at"),
            "analysis_result": {key: next_result.get(key) for key in (
                "intent", "sentiment", "emotion", "frustration_level", "satisfaction_trend")},
            "coaching_result": {key: next_result.get(key) for key in (
                "suggested_response", "suggested_response_sources", "tone_feedback",
                 "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score", "coaching_tips",
                "evaluated_response", "evaluation_target")},
            "escalation_result": {key: next_result.get(key) for key in (
                "escalation_risk", "escalation_score", "escalation_reason",
                "intervention", "escalation_alert", "escalation_threshold")},
            "retrieved_knowledge": next_result.get("retrieved_knowledge", []),
            "agent_errors": next_result.get("agent_errors", []),
        }
        saved.append(new_turn)
        snapshot = {**new_turn["analysis_result"], **new_turn["coaching_result"], **new_turn["escalation_result"]}
        updated_session = update_session(session["id"], SessionUpdate(
            customer_message=customer_message, conversation_history=updated_history,
            retrieved_chunks=next_result.get("retrieved_knowledge", []),
            last_answer=next_result.get("suggested_response", ""),
            analysis_result=snapshot, milestone3_results=saved))
        return {
            "session_id": session["id"], "trainee_message": request.trainee_message,
            "customer_message": customer_message,
            "conversation_history": (updated_session or {}).get("conversation_history", updated_history),
            "previous_turn_coaching": {key: evaluation.get(key) for key in (
                "tone_feedback",  "tone_score", "clarity_score", "professionalism_score",
                "empathy_score", "helpfulness_score", "coaching_guidance", "strengths", "areas_to_improve", "customer_handling_plan", "recommended_actions",
                "improved_response", "communication_score", "coaching_tips")},
            "analysis_result": new_turn["analysis_result"],
            "coaching_result": new_turn["coaching_result"],
            "escalation_result": new_turn["escalation_result"],
            "agent_errors": next_result.get("agent_errors", []),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Could not process simulator reply. Check backend logs.") from exc
