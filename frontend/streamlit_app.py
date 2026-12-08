import html
import os
from datetime import datetime
import requests
import json
from io import BytesIO
import streamlit as st

st.set_page_config(
    page_title="AI Customer Support Coaching Assistant",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded"
)

DEFAULT_API_URL = os.getenv(
    "SUPPORT_API_URL",
    "http://127.0.0.1:8000"
)


# ---------------------------- State ----------------------------

def init_state():
    defaults = {
        "api_url": DEFAULT_API_URL,
        "mode": "Simulator",
        "active_session_id": None,
        "active_session": None,
        "conversation_messages": [],
        "analysis_result": {},
        "agent_results": {},
        "last_reply_feedback": {},
        "reply_error": "",
        "knowledge_results": [],
        "suggested_reply": "",
        "reply_input": "",
        "trainee_reply_input": "",
        "scenario": "A customer's parcel is seven days late and they want a refund.",
        "persona": "Frustrated customer",
        "notice": "",
        "replay_id": None,
        "milestone4_report": {},
        "milestone4_analytics": {},
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# ---------------------------- API ----------------------------

def api(path, method="GET", **kwargs):
    try:
        response = requests.request(
            method,
            st.session_state.api_url.rstrip("/") + path,
            timeout=kwargs.pop("timeout", 90),
            **kwargs
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Cannot connect to FastAPI at {st.session_state.api_url}. "
            "Start the backend first."
        ) from exc

    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text

        raise RuntimeError(f"API {response.status_code}: {detail}")

    return response.json() if response.content else {}


# ---------------------------- Helpers ----------------------------

def navigate_to(page_name):
    st.session_state.active_page = page_name


def insert_suggested_reply():
    # This callback runs before Streamlit redraws the reply widget, so the
    # suggested text is placed into the actual editable reply field.
    st.session_state["trainee_reply_input"] = st.session_state.get(
        "suggested_reply", ""
    )
    st.session_state["reply_error"] = ""


def use_suggestion_in_composer():
    st.session_state["trainee_reply_input"] = st.session_state.get("suggested_reply", "")
    st.session_state["reply_error"] = ""


def submit_simulator_reply():
    # Run as a callback so the text-area state can safely be cleared only
    # after the API confirms that the reply was accepted.
    reply = str(st.session_state.get("trainee_reply_input", "")).strip()
    try:
        sent = send_simulator_reply(reply)
        if sent:
            st.session_state["trainee_reply_input"] = ""
            st.session_state["reply_error"] = ""
    except RuntimeError as exc:
        st.session_state["reply_error"] = str(exc)


def open_saved_session(session_id):
    loaded = api(f"/sessions/{session_id}")

    st.session_state.active_session_id = session_id
    st.session_state.active_session = loaded

    st.session_state.conversation_messages = (
        loaded.get("conversation_history", [])
        or (
            [{"role": "customer", "content": loaded.get("customer_message", "")}]
            if loaded.get("customer_message")
            else []
        )
    )

    st.session_state.knowledge_results = (
        loaded.get("retrieved_chunks", []) or []
    )
    st.session_state.analysis_result = loaded.get("analysis_result", {}) or {}
    st.session_state.agent_results = flatten_agent_results(loaded)

    st.session_state.mode = "Replay"
    st.session_state.active_page = "Live Coach"


def extract_suggested_reply(payload):
    """Read the suggested response from all supported API response shapes."""
    if not isinstance(payload, dict):
        return ""
    for key in ("suggested_response", "suggested_reply", "answer", "last_answer"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for key in ("coaching_result", "analysis_result", "result", "session"):
        value = payload.get(key)
        if isinstance(value, dict):
            found = extract_suggested_reply(value)
            if found:
                return found
    turns = payload.get("milestone3_results")
    if isinstance(turns, list) and turns:
        for turn in reversed(turns):
            found = extract_suggested_reply(turn)
            if found:
                return found
    return ""


def safe(value, fallback="Not available"):
    if value is None or str(value).strip() == "":
        return fallback
    return str(value).strip()


def esc(value):
    return html.escape(str(value)).replace("\n", "<br>")


# ---------------------------- Session Management ----------------------------

def create_session(mode, scenario, persona="Frustrated customer"):
    created = api(
        "/sessions",
        "POST",
        json={
            "session_name": f"{mode} - {datetime.now().strftime('%d %b %Y %H:%M')}",
            "mode": mode,
            "scenario": scenario or "Customer support practice",
            "customer_message": "",
            "persona": persona,
            "difficulty": "Medium",
            "conversation_history": [],
            "retrieved_chunks": [],
        },
        timeout=20
    )

    st.session_state.active_session_id = created["id"]
    st.session_state.active_session = created
    st.session_state.conversation_messages = []
    st.session_state.analysis_result = {}
    st.session_state.agent_results = {}
    st.session_state.last_reply_feedback = {}
    st.session_state.reply_error = ""
    st.session_state.knowledge_results = []
    st.session_state.suggested_reply = ""
    st.session_state["reply_input"] = ""
    st.session_state["trainee_reply_input"] = ""

    return created


def run_first_simulation():
    if not st.session_state.scenario.strip():
        st.warning("Enter a customer situation first.")
        return

    with st.spinner(
        "Starting customer simulator and analysing the message..."
    ):
        session = create_session(
            "Simulator",
            st.session_state.scenario.strip(),
            st.session_state.persona
        )

        result = api(
            "/simulate",
            "POST",
            json={
                "session_id": session["id"],
                "mode": "Simulator",
                "scenario": st.session_state.scenario.strip(),
                "persona": st.session_state.persona,
                "conversation_history": [],
            },
            timeout=150
        )

        message = safe(result.get("customer_message"), "")

        history = (
            [{"role": "customer", "content": message}]
            if message else []
        )

        api(
            f"/sessions/{session['id']}",
            "PATCH",
            json={
                "customer_message": message,
                "conversation_history": history,
                "retrieved_chunks": result.get("retrieved_knowledge", []),
                "analysis_result": {key: result.get(key) for key in (
                    "intent", "sentiment", "emotion", "frustration_level",
                    "satisfaction_trend", "escalation_risk", "escalation_score",
                    "escalation_reason", "risk_reason", "risk_indicators",
                    "intervention", "recommended_intervention", "escalation_team",
                    "escalate_to", "urgency", "preventive_action",
                    "escalation_alert", "alert_message", "escalation_threshold",
                )},
                "milestone3_results": [{
                    "customer_message": message,
                    "trainee_response": "",
                    "analysis_result": {key: result.get(key) for key in (
                        "intent", "sentiment", "emotion", "frustration_level",
                        "satisfaction_trend",
                    )},
                    "coaching_result": {key: result.get(key) for key in (
                        "suggested_response", "suggested_response_sources",
                        "tone_feedback", "tone_score", "clarity_score",
                        "professionalism_score", "empathy_score",
                        "helpfulness_score", "coaching_guidance", "strengths",
                        "areas_to_improve", "customer_handling_plan",
                        "recommended_actions", "improved_response",
                        "communication_score", "coaching_tips",
                    )},
                    "escalation_result": {key: result.get(key) for key in (
                        "escalation_risk", "escalation_score", "escalation_reason",
                        "risk_reason", "risk_indicators", "intervention",
                        "recommended_intervention", "escalation_team", "escalate_to",
                        "urgency", "preventive_action", "escalation_alert",
                        "alert_message", "escalation_threshold",
                    )},
                    "retrieved_knowledge": result.get("retrieved_knowledge", []),
                    "agent_errors": result.get("agent_errors", []),
                }],
            },
            timeout=20
        )

        st.session_state.conversation_messages = history
        st.session_state.analysis_result = result
        st.session_state.agent_results = flatten_agent_results(result)
        st.session_state.suggested_reply = extract_suggested_reply(result)
        st.session_state.knowledge_results = (
            result.get("retrieved_knowledge", []) or []
        )

        st.session_state.notice = "Customer conversation started."


def send_simulator_reply(reply):
    sid = st.session_state.active_session_id
    clean_reply = str(reply or "").strip()

    if not sid:
        st.warning("Start a new simulator session first.")
        return False

    if not clean_reply:
        st.warning("Please type your reply before sending it.")
        return False

    with st.spinner("Generating the customer's next response..."):
        result = api(
            "/conversation/reply",
            "POST",
            json={
                "session_id": sid,
                "trainee_message": clean_reply
            },
            timeout=150
        )

        st.session_state.conversation_messages = (
            result.get("conversation_history", [])
        )
        st.session_state.analysis_result = result.get("analysis_result") or {}
        st.session_state.last_reply_feedback = result.get("previous_turn_coaching") or {}
        st.session_state.agent_results = {
            **(result.get("analysis_result") or {}),
            **(result.get("coaching_result") or {}),
            **(result.get("escalation_result") or {}),
        }
        st.session_state.suggested_reply = extract_suggested_reply(result)
        st.session_state.active_session = api(f"/sessions/{sid}")
        # Some deployments return the newest coaching output only in the
        # persisted session snapshot. Use it as a fallback so the next
        # suggestion never silently disappears after Send.
        if not st.session_state.suggested_reply:
            st.session_state.suggested_reply = extract_suggested_reply(
                st.session_state.active_session or {}
            )

        latest_customer = next(
            (
                m.get("content", "")
                for m in reversed(st.session_state.conversation_messages)
                if m.get("role") == "customer"
            ),
            ""
        )

        if latest_customer:
            try:
                kb = api(
                    "/knowledge-base/search",
                    "POST",
                    json={
                        "query": latest_customer,
                        "top_k": 3
                    },
                    timeout=60
                )

                st.session_state.knowledge_results = kb.get("results", [])

            except RuntimeError:
                pass

        st.session_state.notice = (
            "Reply sent. Customer response generated."
        )
        return True


def send_manual_message(message):
    if not message.strip():
        st.warning("Enter a customer message first.")
        return

    sid = st.session_state.active_session_id

    if (
        not sid
        or st.session_state.active_session.get("mode") != "Manual"
    ):
        create_session("Manual", "Manual customer conversation")
        sid = st.session_state.active_session_id

    with st.spinner(
        "Retrieving policy knowledge and preparing a suggested answer..."
    ):
        result = api(
            f"/sessions/{sid}/manual-answer",
            "POST",
            json={"question": message.strip()},
            timeout=150
        )

        st.session_state.conversation_messages = (
            result.get("session", {}).get("conversation_history", [])
        )

        st.session_state.knowledge_results = result.get("results", [])
        st.session_state.suggested_reply = extract_suggested_reply(result)

        # The Manual endpoint already runs the same intent-analysis and
        # knowledge agents. Keep the real agent output for the analysis panel.
        st.session_state.analysis_result = {
            "intent": result.get("intent", "Not available"),
            "sentiment": result.get("sentiment", "Not available"),
            "emotion": result.get("emotion", "Not available"),
            "frustration_level": result.get("frustration_level"),
            "satisfaction_trend": result.get("satisfaction_trend", "Unknown"),
        }
        st.session_state.agent_results = result
        st.session_state.suggested_reply = extract_suggested_reply(result)

        st.session_state.active_session = result.get("session", {})

        st.session_state.notice = (
            "Suggested response generated from retrieved knowledge."
        )


def submit_manual_reply(reply):
    sid = st.session_state.active_session_id
    if not sid or not str(reply).strip():
        st.warning("Analyse a customer message and enter a representative reply first.")
        return
    with st.spinner("Evaluating your response and updating escalation risk..."):
        result = api(f"/sessions/{sid}/manual-reply", "POST", json={"reply": str(reply).strip()}, timeout=150)
    st.session_state.active_session = result.get("session", {}) or api(f"/sessions/{sid}")
    st.session_state.conversation_messages = result.get("conversation_history", []) or st.session_state.active_session.get("conversation_history", [])
    st.session_state.agent_results = result
    st.session_state.last_reply_feedback = result
    st.session_state.analysis_result = {k: result.get(k) for k in ("intent", "sentiment", "emotion", "frustration_level", "satisfaction_trend")}
    st.session_state.suggested_reply = extract_suggested_reply(result)
    st.session_state.notice = "Representative response evaluated."


def flatten_agent_results(payload):
    """Normalize live API, saved-session and replay result shapes for the UI."""
    if not isinstance(payload, dict):
        return {}

    flattened = dict(payload)
    for nested_key in ("analysis_result", "coaching_result", "escalation_result",
                       "coaching", "escalation"):
        nested = payload.get(nested_key)
        if isinstance(nested, dict):
            flattened.update(nested)

    turns = payload.get("milestone3_results")
    if isinstance(turns, list) and turns:
        latest = turns[-1] if isinstance(turns[-1], dict) else {}
        for nested_key in ("analysis_result", "coaching_result", "escalation_result"):
            nested = latest.get(nested_key)
            if isinstance(nested, dict):
                flattened.update(nested)
        flattened.update({k: v for k, v in latest.items()
                          if k not in {"analysis_result", "coaching_result", "escalation_result"}})

    # A persisted analysis snapshot may contain the escalation values directly.
    return flattened


def risk_details(data):
    data = flatten_agent_results(data)
    risk = str(data.get("escalation_risk", "Not analysed"))
    score = data.get("escalation_score")
    alert = bool(data.get("escalation_alert")) or risk.lower() == "high"
    return risk, score, alert


# ---------------------------- Styling ----------------------------

st.markdown("""
<style>

:root {
    --ink:#292638;
    --muted:#777486;
    --plum:#574078;
    --plum2:#745d98;
    --bg:#e8e7e1;
    --surface:#f0efe9;
    --surface2:#e5e4dc;
    --lav:#e6e0ef;
    --sage:#dfe7dc;
    --sand:#e9e5da;
    --line:#d4d1c8;
}

.stApp {
    background:linear-gradient(
        135deg,
        #e8e7e1 0%,
        #eeede7 55%,
        #e3e5df 100%
    );
    color:var(--ink);
}

header[data-testid="stHeader"] {
    background:transparent;
}

.block-container {
    max-width:1740px;
    padding-top:2rem;
    padding-bottom:1rem;
    padding-left:2rem;
    padding-right:2rem;
}


/* ---------------- Sidebar ---------------- */

section[data-testid="stSidebar"] {
    background:#292738;
    border-right:1px solid #454153;
}

section[data-testid="stSidebar"] * {
    color:#f0edf5;
}

.sidebar-brand {
    font-family:Georgia,serif;
    font-size:22px;
    font-weight:700;
    line-height:1.2;
    color:#fff;
    padding:10px 2px 4px;
}

.sidebar-sub {
    font-size:10px;
    letter-spacing:2px;
    color:#bcb4d1!important;
    margin-bottom:25px;
}

.workspace-heading {
    font-size:11px;
    font-weight:800;
    letter-spacing:2px;
    color:#c8bddc!important;
    margin:0 0 12px 3px;
}

/* Equal-width sidebar navigation */

section[data-testid="stSidebar"] [data-testid="stRadio"],
section[data-testid="stSidebar"] [data-testid="stRadio"] > div,
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
    width:100%!important;
    box-sizing:border-box!important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
    display:flex!important;
    flex-direction:column!important;
    align-items:stretch!important;
    gap:10px!important;
    background:transparent!important;
    border:none!important;
    padding:0!important;
    box-shadow:none!important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label,
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
    background:#39364a!important;
    border:1px solid #4b465e!important;
    border-radius:12px!important;
    padding:11px 14px!important;
    margin:0!important;
    width:100%!important;
    min-width:100%!important;
    max-width:100%!important;
    flex:0 0 100%!important;
    align-self:stretch!important;
    height:54px!important;
    min-height:54px!important;
    max-height:54px!important;
    display:flex!important;
    align-items:center!important;
    box-sizing:border-box!important;
    overflow:hidden;
    box-shadow:0 3px 9px rgba(0,0,0,.13);
    transition:background .2s ease,
               border-color .2s ease,
               transform .2s ease,
               box-shadow .2s ease;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:hover,
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:#4a4560!important;
    border-color:#a99ac4!important;
    transform:translateY(-2px);
    box-shadow:0 7px 16px rgba(0,0,0,.24);
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    margin:0!important;
    line-height:1.25;
    color:#f0edf5!important;
    white-space:nowrap;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:focus-within {
    outline:2px solid #b8a7d4;
    outline-offset:2px;
}


/* ---------------- Header ---------------- */

.brand-title {
    font-family:Georgia,serif;
    font-size:30px;
    font-weight:700;
    line-height:1.12;
    color:#302a3d;
    letter-spacing:-.35px;
}

.brand-sub {
    font-size:11px;
    letter-spacing:3px;
    color:#777386;
    margin-top:8px;
}

.pill {
    display:inline-block;
    padding:9px 14px;
    border:1px solid #d5d2ca;
    border-radius:22px;
    background:#e9e8e1;
    color:#403b4d;
    font-size:13px;
}


/* ---------------- Panels ---------------- */

.panel-head {
    font-size:19px;
    font-weight:750;
    color:#342d43;
    padding-bottom:11px;
    margin-bottom:12px;
    border-bottom:1px solid #d9d6ce;
}

.chat-area {
    background:#e7e5df;
    border:1px solid #d4d1c8;
    border-radius:15px;
    padding:12px;
    height:440px;
    overflow-y:auto;
}

.bubble {
    padding:12px 15px;
    margin:10px 0;
    max-width:88%;
    border-radius:17px;
    font-size:14px;
    line-height:1.5;
    box-shadow:0 2px 7px rgba(40,38,48,.06);
    overflow-wrap:anywhere;
}

.customer {
    background:#e2dced;
    color:#302a3d;
    border-bottom-left-radius:5px;
    margin-right:auto;
}

.trainee {
    background:#dce6d9;
    color:#29372d;
    border-bottom-right-radius:5px;
    margin-left:auto;
}

.role {
    font-size:10px;
    letter-spacing:1px;
    font-weight:800;
    opacity:.68;
    margin-bottom:5px;
}

.suggestion {
    background:#e9e3d8;
    border:1px solid #d7d0c2;
    border-radius:14px;
    padding:14px;
    color:#302b3b;
    line-height:1.55;
}

.policy {
    background:#e5e5dc;
    border:1px solid #d2d3c8;
    border-radius:13px;
    padding:12px;
    margin:10px 0;
    color:#343344;
}

.metric {
    background:#e5e1eb;
    border:1px solid #d5cfdf;
    border-radius:12px;
    padding:12px;
    margin-bottom:8px;
    min-height:82px;
}

.analysis-panel {
    background:#e7e6df;
    border:1px solid #d4d1c8;
    border-radius:14px;
    padding:13px;
    margin-top:10px;
}

.summary-strip {
    background:#e5e4dc;
    border:1px solid #d4d1c8;
    border-radius:15px;
    padding:15px 18px;
    margin-top:14px;
}


/* ---------------- Welcome banner ---------------- */

.top-decoration {
    background:linear-gradient(
        110deg,
        #e9e5da,
        #e2e5df 58%,
        #e7e0ed
    );
    border:1px solid #d4d1c8;
    border-radius:18px;
    padding:20px 23px;
    margin:8px 0 18px;
    box-shadow:0 7px 20px rgba(43,40,50,.10);
    transition:transform .22s ease,
               box-shadow .22s ease;
}

.top-decoration:hover {
    transform:translateY(-2px);
    box-shadow:0 11px 24px rgba(43,40,50,.14);
}


/* ---------------- Dashboard statistics ---------------- */

.dashboard-stat {
    background:linear-gradient(145deg,#39364f,#51436d);
    border:1px solid #62547e;
    border-radius:15px;
    padding:17px 18px;
    min-height:104px;
    box-shadow:0 5px 14px rgba(42,35,61,.12);
    transition:transform .2s ease,box-shadow .2s ease;
}

.dashboard-stat:hover {
    transform:translateY(-2px);
    box-shadow:0 8px 18px rgba(43,40,50,.12);
}

.dashboard-stat-label {
    font-size:11px;
    letter-spacing:.7px;
    text-transform:uppercase;
    font-weight:800;
    color:#d9d1e8;
}

.dashboard-stat-value {
    font-size:25px;
    line-height:1.2;
    font-weight:800;
    color:#fff;
    margin-top:9px;
}

.dashboard-stat-note {
    font-size:11px;
    color:#e5dfef;
    margin-top:5px;
}


/* ---------------- Buttons ---------------- */

.stButton > button {
    border-radius:11px;
    border:1px solid #c9c4cf;
    background:#e5e2e9;
    color:#3d3548;
    font-weight:650;
    min-height:40px;
    box-shadow:0 3px 9px rgba(43,40,50,.07);
    transition:transform .2s ease,
               box-shadow .2s ease,
               border-color .2s ease,
               background .2s ease;
}

.stButton > button[kind="primary"] {
    background:#574078;
    color:#f5f2f8;
    border:1px solid #574078;
}

.stButton > button:hover {
    border-color:#745d98;
    color:#30283b;
    transform:translateY(-2px);
    box-shadow:0 7px 16px rgba(43,40,50,.14);
}


/* ---------------- Inputs ---------------- */

.stTextArea textarea,
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background:#e9e8e1!important;
    color:#302b3d!important;
    border:1px solid #d0cdc4!important;
    border-radius:11px!important;
}

.stRadio [role="radiogroup"] {
    gap:8px;
    background:#e5e3dc;
    border:1px solid #d4d1c8;
    padding:7px;
    border-radius:13px;
}

.stRadio label {
    background:#e9e7e0;
    border-radius:10px;
    padding:7px 11px;
}


/* ---------------- Expanders and bordered containers ---------------- */

div[data-testid="stExpander"] {
    background:#e9e8e1;
    border:1px solid #d4d1c8;
    border-radius:12px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background:#eeede7;
    border:1px solid #d4d1c8;
    border-radius:18px;
    padding:13px 14px;
    box-shadow:0 6px 18px rgba(43,40,50,.075);
    transition:transform .22s ease,
               box-shadow .22s ease,
               border-color .22s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform:translateY(-3px);
    box-shadow:0 11px 25px rgba(43,40,50,.13);
    border-color:#bcb3ca;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div {
    gap:.55rem;
}


/* =====================================================
   DASHBOARD CARD SIZE FIX

   All three Dashboard cards are given the same height.
   The inner vertical block is also stretched.
   ===================================================== */

div[data-testid="stVerticalBlockBorderWrapper"]:has(.dashboard-card-marker) {
    height:260px!important;
    min-height:260px!important;
    max-height:260px!important;
    box-sizing:border-box!important;
    display:flex!important;
    flex-direction:column!important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.dashboard-card-marker) > div {
    height:100%!important;
    min-height:100%!important;
    max-height:100%!important;
    flex:1 1 auto!important;
    display:flex!important;
    flex-direction:column!important;
    box-sizing:border-box!important;
}

/* Marker used to identify the three Dashboard cards */

.dashboard-card-marker {
    display:block!important;
    height:0!important;
    min-height:0!important;
    max-height:0!important;
    overflow:hidden!important;
    margin:0!important;
    padding:0!important;
}


/* ---------------- Other hover effects ---------------- */

.metric,
.analysis-panel,
.policy,
.summary-strip {
    box-shadow:0 4px 13px rgba(43,40,50,.07);
    transition:transform .2s ease,box-shadow .2s ease;
}

.metric:hover,
.analysis-panel:hover,
.policy:hover,
.summary-strip:hover {
    transform:translateY(-2px);
    box-shadow:0 8px 18px rgba(43,40,50,.12);
}

.stCaption,
small {
    color:#777486!important;
}


/* ---------------- Responsive layout ---------------- */

@media(max-width:1100px) {
    .block-container {
        padding-left:1rem;
        padding-right:1rem;
        padding-top:2rem;
    }

    .chat-area {
        height:350px;
    }
}

</style>
<style>
/* FINAL MERGED THEME — warm ivory, plum and muted lavender; high contrast */
:root { --ink:#29243a; --muted:#686477; --plum:#624887; --plum-dark:#493364; --line:#ddd7e7; }
.stApp { background:radial-gradient(ellipse at 12% 0%,#f8f4fc 0%,transparent 42%),linear-gradient(135deg,#f2f0f5 0%,#ebe9f0 55%,#f4f1ed 100%) !important; color:#29243a !important; }
.block-container { max-width:1800px !important; padding-top:1.35rem !important; }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"],
[data-testid="stExpander"] { background:linear-gradient(145deg,#fff 0%,#f8f6fb 100%) !important; border:1px solid #ded8e9 !important; border-radius:17px !important; box-shadow:0 5px 13px rgba(58,43,79,.08),0 12px 28px rgba(58,43,79,.06) !important; }
[data-testid="stVerticalBlockBorderWrapper"] { padding:12px !important; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, label, .stCaption, [data-testid="stMetricLabel"] { color:#373148 !important; }
h1,h2,h3,h4,strong,b { color:#352746 !important; font-weight:800 !important; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
 background:#fff !important; color:#29243a !important; border:1px solid #cfc6df !important; border-radius:11px !important; }
[data-testid="stSelectbox"] *, [data-testid="stRadio"] *, [data-testid="stCheckbox"] * { color:#302940 !important; }
[data-testid="stRadio"] [role="radiogroup"] { gap:8px !important; }
[data-testid="stRadio"] label { background:#f5f1fa !important; border:1px solid #d8cfe6 !important; border-radius:12px !important; padding:8px 12px !important; }
[data-testid="stRadio"] label:has(input:checked) { background:#e8def4 !important; border-color:#76599b !important; box-shadow:inset 0 0 0 1px #76599b,0 4px 10px #62488722 !important; }
.stButton > button, [data-testid="stFormSubmitButton"] button { background:linear-gradient(135deg,#76599d,#594078) !important; color:#fff !important; border:1px solid #594078 !important; border-radius:12px !important; font-weight:800 !important; box-shadow:0 4px 0 #3f2d57,0 7px 14px rgba(65,45,87,.18) !important; transition:all .18s ease !important; }
.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover { transform:translateY(-2px) !important; box-shadow:0 6px 0 #3f2d57,0 11px 18px rgba(65,45,87,.2) !important; }
[data-testid="stTabs"] button { color:#4b3c60 !important; font-weight:800 !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#624887 !important; border-bottom:3px solid #76599d !important; }
[data-testid="stAlert"] { border-radius:14px !important; box-shadow:0 4px 14px rgba(40,30,55,.08) !important; }
[data-testid="stProgress"] > div > div { background:#76599d !important; }
.bubble { box-shadow:0 4px 12px rgba(50,40,65,.08) !important; }
.panel-head { color:#39294d !important; font-size:19px !important; font-weight:900 !important; letter-spacing:-.2px; }
.suggestion { background:linear-gradient(135deg,#f4effa,#ebe4f4) !important; color:#2e2740 !important; border:1px solid #d6c9e5 !important; border-left:5px solid #76599d !important; border-radius:13px !important; padding:14px !important; box-shadow:0 5px 13px rgba(58,43,79,.08) !important; }
.metric-card { background:#fff; border:1px solid #ddd5e8; border-radius:13px; padding:10px 12px; box-shadow:0 4px 12px rgba(58,43,79,.07); }
/* Consistent, light controls: no black inactive mode/persona/scenario fields */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div { background:#fff !important; color:#302940 !important; border:1px solid #cfc6df !important; box-shadow:0 2px 7px rgba(58,43,79,.06) !important; }
[data-testid="stSelectbox"] input, [data-testid="stSelectbox"] span, [data-testid="stSelectbox"] div { color:#302940 !important; }
[data-testid="stRadio"] label { background:#f4f0f8 !important; color:#3a3049 !important; border:1px solid #d9d0e5 !important; }
[data-testid="stRadio"] label:hover { background:#ebe3f4 !important; color:#30243f !important; }
[data-testid="stRadio"] label:has(input:checked) { background:#e4d8f0 !important; color:#38264f !important; border-color:#76599d !important; }
/* Agent workspace tabs: separate raised boxes, styled like the New Session action */
[data-testid="stTabs"] [role="tablist"] { gap:9px !important; border-bottom:0 !important; padding:4px 2px 10px !important; }
[data-testid="stTabs"] [role="tab"] {
 background:linear-gradient(145deg,#fff,#f1eafa) !important;
 color:#49365f !important; border:1px solid #d5c8e4 !important;
 border-radius:12px !important; padding:10px 12px !important;
 margin:0 2px 4px 0 !important; font-weight:850 !important;
 box-shadow:0 3px 0 #d5c9e2,0 5px 11px rgba(65,45,87,.10) !important;
 transition:all .16s ease !important;
}
[data-testid="stTabs"] [role="tab"]:hover {
 background:linear-gradient(145deg,#f1e9fa,#e7dcf3) !important;
 color:#38264f !important; transform:translateY(-1px) !important;
 box-shadow:0 4px 0 #c7b7d9,0 7px 13px rgba(65,45,87,.13) !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
 background:linear-gradient(135deg,#76599d,#594078) !important;
 color:#fff !important; border:1px solid #594078 !important;
 box-shadow:0 4px 0 #3f2d57,0 7px 14px rgba(65,45,87,.18) !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] * { color:#fff !important; }
/* Keep selectbox fields and dropdown menus light and readable */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
 background:#fff !important; color:#302940 !important; border:1px solid #cfc6df !important;
 border-radius:12px !important; box-shadow:0 3px 0 #e3dbea,0 5px 11px rgba(65,45,87,.08) !important;
}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"],
[data-baseweb="popover"] ul { background:#fff !important; color:#302940 !important; }
[data-baseweb="popover"] [role="option"] { background:#fff !important; color:#302940 !important; }
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [aria-selected="true"] { background:#eee6f6 !important; color:#38264f !important; }
/* Dashboard cards share a common baseline; pin all actions to the bottom */
.dashboard-card-marker { flex:0 0 0 !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.dashboard-card-marker) [data-testid="stVerticalBlock"] { height:100% !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.dashboard-card-marker) .stButton { margin-top:auto !important; }
/* Composer and coaching information hierarchy */
.response-composer { background:#f7f3fb; border:1px solid #d9cde8; border-radius:14px; padding:12px; box-shadow:inset 0 1px 0 #fff,0 5px 14px rgba(58,43,79,.07); }
.coaching-guidance { background:#f4effa; border:1px solid #d9cde8; border-left:5px solid #76599d; border-radius:12px; padding:13px 15px; margin:8px 0; color:#302940; box-shadow:0 4px 12px rgba(58,43,79,.06); }
.coaching-alternative { background:#edf5f0; border:1px solid #cbded1; border-left:5px solid #5c9270; border-radius:12px; padding:13px 15px; margin:8px 0; color:#263b2e; }

/* FINAL OVERRIDES: pastel select controls + purple-only agent tabs */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
[data-testid="stSelectbox"] [data-baseweb="select"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] span {
    background-color:#f5effb !important;
    color:#30243f !important;
    -webkit-text-fill-color:#30243f !important;
    border-color:#cbb9df !important;
}
[data-baseweb="popover"], [data-baseweb="popover"] > div,
[data-baseweb="popover"] [data-baseweb="menu"],
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"],
[data-baseweb="menu"], [role="listbox"], [role="option"] {
    background:#fbf8ff !important;
    color:#30243f !important;
    -webkit-text-fill-color:#30243f !important;
}
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [aria-selected="true"],
[role="option"]:hover {
    background:#e9def5 !important;
    color:#30243f !important;
}
[data-testid="stTabs"] [role="tablist"] { border:0 !important; }
[data-testid="stTabs"] [role="tab"],
[data-testid="stTabs"] [role="tab"]:focus,
[data-testid="stTabs"] [role="tab"]:focus-visible {
    border-bottom:0 !important;
    outline:0 !important;
}
[data-testid="stTabs"] [role="tab"]::after,
[data-testid="stTabs"] [role="tab"]::before {
    display:none !important;
    border:0 !important;
    box-shadow:none !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background:linear-gradient(135deg,#76599d,#594078) !important;
    color:#fff !important;
    border:1px solid #594078 !important;
    border-bottom:0 !important;
    box-shadow:0 4px 0 #3f2d57,0 7px 14px rgba(65,45,87,.18) !important;
}


/* BaseWeb selectbox hard override (the menu is rendered outside the widget tree) */
div[data-baseweb="select"] > div,
div[data-baseweb="select"] [role="combobox"],
div[data-baseweb="select"] input,
div[data-baseweb="select"] span {
  background:#f5effb !important;
  color:#30243f !important;
  -webkit-text-fill-color:#30243f !important;
}
div[data-baseweb="popover"], div[data-baseweb="popover"] *,
div[data-baseweb="menu"], div[data-baseweb="menu"] *,
ul[role="listbox"], ul[role="listbox"] *,
li[role="option"], div[role="option"] {
  background-color:#fbf8ff !important;
  color:#30243f !important;
  -webkit-text-fill-color:#30243f !important;
}
div[data-baseweb="popover"] [aria-selected="true"],
div[data-baseweb="popover"] [role="option"]:hover {
  background-color:#e7dcf3 !important;
}
[data-testid="stTabs"] [role="tab"] { border-bottom:0 !important; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  border-bottom:0 !important;
  box-shadow:0 4px 0 #3f2d57,0 7px 14px rgba(65,45,87,.18) !important;
}

/* Button text visibility fix */
.stButton > button,
.stFormSubmitButton > button,
[data-testid="stDownloadButton"] > button {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-weight: 800 !important;
}

.stButton > button *,
.stFormSubmitButton > button *,
[data-testid="stDownloadButton"] > button * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Customer Persona, Select Scenario and Upload buttons */
.stSelectbox div[data-baseweb="select"] > div {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-weight: 700 !important;
    border-color: #a58bd0 !important;
}

/* Upload button */
[data-testid="stFileUploader"] button {
    background-color: #7656a8 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-weight: 800 !important;
}

/* Hover effect */
[data-testid="stFileUploader"] button:hover {
    background-color: #a078d0 !important;
    color: #ffffff !important;
}
/* Fix selected text inside dropdowns only */
.stSelectbox div[data-baseweb="select"] div[role="combobox"] {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------- Sidebar navigation ----------------------------

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">AI Customer<br>Support Coach</div>'
        '<div class="sidebar-sub">TRAIN · ANALYSE · IMPROVE</div>',
        unsafe_allow_html=True
    )

    if "active_page" not in st.session_state:
        st.session_state.active_page = "Dashboard"

    st.markdown(
        '<div class="workspace-heading">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "Live Coach",
            "Session Analysis",
            "Knowledge Base",
            "Session History"
        ],
        key="active_page",
        label_visibility="collapsed"
    )


# ---------------------------- Header ----------------------------

try:
    health = api("/health", timeout=3)
    connected = health.get("status") == "healthy"
except Exception:
    connected = False


head_l, head_r = st.columns(
    [3.2, 1.4],
    vertical_alignment="center"
)

with head_l:
    st.markdown(
        '<div class="brand-title">'
        'AI Customer Support Coaching Assistant'
        '</div>'
        '<div class="brand-sub">'
        'TRAIN&nbsp;&nbsp; · &nbsp;&nbsp;ANALYSE&nbsp;&nbsp; · &nbsp;&nbsp;IMPROVE'
        '</div>',
        unsafe_allow_html=True
    )

with head_r:
    st.markdown(
        f'<div style="text-align:right">'
        f'<span class="pill">● {"Backend connected" if connected else "Backend offline"}</span>'
        f'</div>',
        unsafe_allow_html=True
    )


# ---------------------------- Dashboard ----------------------------

if page == "Dashboard":

    st.markdown(
        '<div class="top-decoration">'
        '<span style="font-family:Georgia,serif;font-size:21px;'
        'font-weight:700;color:#342d43">'
        'Welcome to your Coaching Workspace'
        '</span>'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Practise customer conversations, understand customer emotions "
        "and find policy-grounded guidance."
    )

    a, b, c = st.columns(3)

    try:
        saved_sessions = api("/sessions").get("sessions", [])
    except RuntimeError:
        saved_sessions = []

    try:
        kb_status = api("/knowledge-base/status")
        chunk_count = kb_status.get("stored_chunks", 0)
    except RuntimeError:
        chunk_count = "—"

    with a:
        st.markdown(
            f'<div class="dashboard-stat">'
            f'<div class="dashboard-stat-label">Knowledge Chunks Indexed</div>'
            f'<div class="dashboard-stat-value">{esc(chunk_count)}</div>'
            f'<div class="dashboard-stat-note">Searchable policy knowledge</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with b:
        st.markdown(
            f'<div class="dashboard-stat">'
            f'<div class="dashboard-stat-label">Saved Practice Sessions</div>'
            f'<div class="dashboard-stat-value">{len(saved_sessions)}</div>'
            f'<div class="dashboard-stat-note">Your previous conversations</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with c:
        workspace_status = "Ready" if connected else "Backend offline"

        st.markdown(
            f'<div class="dashboard-stat">'
            f'<div class="dashboard-stat-label">Current Workspace</div>'
            f'<div class="dashboard-stat-value">{esc(workspace_status)}</div>'
            f'<div class="dashboard-stat-note">Live coaching environment</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("### Your workspace")

    d1, d2, d3 = st.columns(3, gap="medium")

    # Live Coach card

    with d1:
        with st.container(border=True):

            st.markdown(
                '<div class="dashboard-card-marker"></div>',
                unsafe_allow_html=True
            )

            st.markdown("#### ◉ Live Coach")

            st.write(
                "Practise realistic customer conversations "
                "with live AI assistance."
            )

            st.button(
                "Open Live Coach →",
                key="dash_live",
                type="primary",
                use_container_width=True,
                on_click=navigate_to,
                args=("Live Coach",)
            )

    # Knowledge Base card

    with d2:
        with st.container(border=True):

            st.markdown(
                '<div class="dashboard-card-marker"></div>',
                unsafe_allow_html=True
            )

            st.markdown("#### ▤ Knowledge Base")

            st.write(
                "Upload policy PDFs, index documents "
                "and search grounded answers."
            )

            st.button(
                "Open Knowledge Base →",
                key="dash_kb",
                use_container_width=True,
                on_click=navigate_to,
                args=("Knowledge Base",)
            )

    # Session History card

    with d3:
        with st.container(border=True):

            st.markdown(
                '<div class="dashboard-card-marker"></div>',
                unsafe_allow_html=True
            )

            st.markdown("#### ◷ Session History")

            st.write(
                "Browse and reopen previous practice conversations."
            )

            st.button(
                "Open Session History →",
                key="dash_history",
                use_container_width=True,
                on_click=navigate_to,
                args=("Session History",)
            )

    st.markdown("### Recent practice sessions")

    if saved_sessions:
        for item in saved_sessions[:5]:
            st.write(
                f"**{item.get('session_name', 'Untitled')}**  ·  "
                f"{item.get('mode', '')}  ·  "
                f"{str(item.get('created_at', ''))[:16]}"
            )
    else:
        st.info(
            "Your recent sessions will appear here "
            "after your first practice conversation."
        )

    st.stop()


# ---------------------------- Knowledge Base ----------------------------

if page == "Knowledge Base":

    st.markdown("## Knowledge Base")

    st.caption(
        "Upload policy documents and retrieve relevant passages "
        "for customer conversations."
    )

    try:
        status = api("/knowledge-base/status")
        st.metric(
            "Indexed knowledge chunks",
            status.get("stored_chunks", 0)
        )
    except RuntimeError as e:
        st.warning(str(e))

    uploaded = st.file_uploader(
        "Upload a policy PDF",
        type=["pdf"]
    )

    if uploaded and st.button(
        "Upload and index PDF",
        type="primary"
    ):
        try:
            with st.spinner("Indexing PDF..."):
                response = requests.post(
                    st.session_state.api_url.rstrip("/")
                    + "/knowledge-base/upload",
                    files={
                        "file": (
                            uploaded.name,
                            uploaded.getvalue(),
                            "application/pdf"
                        )
                    },
                    timeout=180
                )

            if response.ok:
                st.success(
                    response.json().get("message", "PDF indexed.")
                )
            else:
                st.error(
                    response.json().get("detail", response.text)
                )

        except requests.RequestException as e:
            st.error(str(e))

    query = st.text_input(
        "Search policy knowledge",
        placeholder="e.g. refund for delayed parcel"
    )

    if st.button("Search knowledge", type="primary") and query.strip():
        try:
            found = api(
                "/knowledge-base/search",
                "POST",
                json={
                    "query": query,
                    "top_k": 3
                }
            )

            for i, item in enumerate(found.get("results", []), 1):
                st.markdown(
                    f"**{i}. {safe(item.get('source') or item.get('filename'), 'Knowledge base')}**"
                )
                st.write(
                    safe(item.get("text") or item.get("content"))
                )

        except RuntimeError as e:
            st.error(str(e))

    st.stop()


# ---------------------------- Session History ----------------------------

if page == "Session History":

    st.markdown("## Session History")

    st.caption("Open a saved conversation in Replay mode.")

    try:
        saved = api("/sessions").get("sessions", [])

        if not saved:
            st.info("No saved sessions yet.")

        for item in saved:
            with st.container(border=True):

                left, right = st.columns([4, 1])

                with left:
                    st.markdown(
                        f"**{item.get('session_name', 'Untitled')}**"
                    )

                    st.caption(
                        f"{item.get('mode', '')} · "
                        f"{str(item.get('created_at', ''))[:16]} · "
                        f"{item.get('id', '')}"
                    )

                with right:
                    st.button(
                        "Open",
                        key=f"open_{item.get('id')}",
                        on_click=open_saved_session,
                        args=(item["id"],)
                    )

    except RuntimeError as e:
        st.error(str(e))

    st.stop()


# ---------------------------- Live Coach / Session Analysis ----------------------------

if page == "Session Analysis":
    st.info(
        "Live analysis is shown in the AI Intent & Emotion Analysis Agent "
        "panel beside the conversation."
    )

st.write("")


# ---------------------------- Mode and session controls ----------------------------
mode_col, persona_col, scenario_col, action_col = st.columns([1.0, 1.15, 2.0, 1.0], vertical_alignment="center")
with mode_col:
    st.session_state.mode = st.radio("Workspace mode", ["Simulator", "Manual", "Replay"], horizontal=True, label_visibility="collapsed", index=["Simulator", "Manual", "Replay"].index(st.session_state.mode))
with persona_col:
    personas = ["Frustrated customer", "Angry customer", "Confused customer", "Worried customer", "Calm customer"]
    st.session_state.persona = st.selectbox("Customer persona", personas, index=personas.index(st.session_state.persona) if st.session_state.persona in personas else 0)
with scenario_col:
    scenario_options = [
        "Delayed parcel — customer requests a refund",
        "Damaged product — customer requests a replacement",
        "Order cancellation — customer wants to cancel a shipment",
        "Payment issue — customer was charged but order is not confirmed",
    ]
    chosen = st.selectbox("Select scenario", scenario_options, index=0 if "late" in st.session_state.scenario.lower() else 1 if "damage" in st.session_state.scenario.lower() else 2 if "cancel" in st.session_state.scenario.lower() else 3)
    if st.session_state.mode == "Simulator":
        st.session_state.scenario = chosen
    else:
        st.caption("Manual: enter the customer's message in the conversation panel" if st.session_state.mode == "Manual" else "Replay: choose a saved session below")
with action_col:
    if st.session_state.mode == "Simulator":
        if st.button("▶ New session", type="primary", use_container_width=True):
            try:
                run_first_simulation(); st.rerun()
            except RuntimeError as e: st.error(str(e))
    elif st.session_state.mode == "Manual":
        if st.button("＋ New session", use_container_width=True):
            try: create_session("Manual", "Manual customer conversation"); st.rerun()
            except RuntimeError as e: st.error(str(e))
    else:
        if st.button("↻ Refresh", use_container_width=True): st.rerun()


# ---------------------------- Replay loader ----------------------------

if st.session_state.mode == "Replay":

    try:
        sessions = api("/sessions").get("sessions", [])

        if sessions:
            choices = {
                f"{s.get('session_name', 'Untitled')} · "
                f"{s.get('created_at', '')[:16]} · "
                f"{s.get('id')}": s
                for s in sessions
            }

            selected = st.selectbox(
                "Choose a saved session",
                list(choices.keys())
            )

            if st.button("Open replay", type="primary"):

                item = choices[selected]
                sid = item["id"]

                loaded = api(f"/sessions/{sid}")
                # Replay every saved customer turn through the  agents.
                try:
                    replay_data = api(
                        f"/sessions/{sid}/replay/analyze",
                        "POST",
                        timeout=240
                    )
                    loaded["milestone3_results"] = replay_data.get("milestone3_results", [])
                    if loaded["milestone3_results"]:
                        latest = loaded["milestone3_results"][-1]
                        st.session_state.analysis_result = latest.get("analysis_result", {})
                        st.session_state.agent_results = {
                            **latest.get("analysis_result", {}),
                            **latest.get("coaching_result", {}),
                            **latest.get("escalation_result", {}),
                        }
                        st.session_state.suggested_reply = extract_suggested_reply(latest)
                except RuntimeError as replay_error:
                    st.warning(f"Replay analysis could not run: {replay_error}")

                st.session_state.active_session_id = sid
                st.session_state.active_session = loaded

                st.session_state.conversation_messages = (
                    loaded.get("conversation_history", [])
                    or (
                        [{
                            "role": "customer",
                            "content": loaded.get("customer_message", "")
                        }]
                        if loaded.get("customer_message")
                        else []
                    )
                )

                st.session_state.knowledge_results = (
                    loaded.get("retrieved_chunks", []) or []
                )
                if not st.session_state.agent_results:
                    saved_turns = loaded.get("milestone3_results", []) or []
                    if saved_turns:
                        latest = saved_turns[-1]
                        st.session_state.analysis_result = latest.get("analysis_result", {})
                        st.session_state.agent_results = {
                            **latest.get("analysis_result", {}),
                            **latest.get("coaching_result", {}),
                            **latest.get("escalation_result", {}),
                        }
                        st.session_state.suggested_reply = extract_suggested_reply(latest)

                st.session_state.notice = "Saved conversation loaded."

                st.rerun()

        else:
            st.info(
                "No saved sessions yet. Start a Simulator "
                "or Manual session first."
            )

    except RuntimeError as e:
        st.error(str(e))


# ---------------------------- Notifications ----------------------------

if st.session_state.notice:
    st.success(st.session_state.notice)
    st.session_state.notice = ""


# ---------------------------- Three-panel renderers ----------------------------

def render_conversation_panel():
    st.markdown('<div class="panel-head">Live Conversation</div>', unsafe_allow_html=True)
    mode = st.session_state.mode
    messages = st.session_state.conversation_messages or []
    bubbles = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "customer")).lower()
        content = esc(msg.get("content", ""))
        is_agent = role in ("assistant", "trainee", "agent", "representative", "user", "support_agent")
        cls = "trainee" if is_agent else "customer"
        label = "SUPPORT REPRESENTATIVE" if is_agent else "CUSTOMER"
        bubbles.append(f'<div class="bubble {cls}"><div class="role">{label}</div>{content}</div>')
    if not bubbles:
        bubbles.append('<div style="padding:22px;text-align:center;color:#777486">Start a session or enter a customer message to begin.</div>')
    st.markdown('<div class="chat-area">' + ''.join(bubbles) + '</div>', unsafe_allow_html=True)

    if mode == "Manual":
        customer_text = st.text_area("Customer message", key="manual_customer_message", height=82,
                                     placeholder="Paste or type the customer's message...")
        if st.button("Analyse customer message", type="primary", use_container_width=True, key="analyse_manual_message"):
            try:
                send_manual_message(customer_text)
                st.rerun()
            except RuntimeError as exc:
                st.error(str(exc))

    if mode != "Replay":
        st.markdown("**YOUR REPLY TO THE CUSTOMER**")
        st.text_area("Edit your response here", key="trainee_reply_input", height=110,
                     placeholder="Use the suggested response or write your own reply...")
        if mode == "Simulator":
            st.button("Send reply to customer", type="primary", use_container_width=True,
                      key="send_simulator_reply", on_click=submit_simulator_reply)
        else:
            if st.button("Evaluate representative response", type="primary", use_container_width=True, key="evaluate_manual_reply"):
                try:
                    submit_manual_reply(st.session_state.get("trainee_reply_input", ""))
                    st.rerun()
                except RuntimeError as exc:
                    st.error(str(exc))
        if st.session_state.get("reply_error"):
            st.error(st.session_state.reply_error)
    else:
        st.caption("Replay mode — conversation is read-only.")


def render_coaching_panel():
    st.markdown('<div class="panel-head">AI Coaching &amp; Response Assistant</div>', unsafe_allow_html=True)
    suggestion = str(st.session_state.get("suggested_reply", "")).strip()
    if suggestion:
        st.markdown("**AI-GENERATED SUGGESTED RESPONSE**")
        st.markdown(f'<div class="suggestion">{esc(suggestion)}</div>', unsafe_allow_html=True)
        if st.session_state.mode != "Replay":
            st.button("Use suggested response ↓", key="use_suggestion", use_container_width=True,
                      on_click=use_suggestion_in_composer)
    else:
        st.info("A suggested response will appear here after the customer message is analysed.")

    # Coaching runs immediately after every customer message, before the trainee replies.
    # Prefer the latest explicit reply evaluation, then fall back to the live agent output.
    feedback = st.session_state.get("last_reply_feedback", {}) or {}
    live_agents = st.session_state.get("agent_results", {}) or {}
    feedback = feedback or live_agents
    coaching = feedback.get("coaching_result", feedback.get("coaching", feedback)) if isinstance(feedback, dict) else {}
    if isinstance(coaching, dict) and coaching:
        st.markdown("**RESPONSE QUALITY SCORECARD**")
        scores = coaching.get("scores") or coaching.get("evaluation") or coaching.get("criteria") or coaching.get("dimension_scores") or {}
        aliases = {"tone":("tone","tone_score"),"clarity":("clarity","clarity_score"),"professionalism":("professionalism","professionalism_score"),"empathy":("empathy","empathy_score"),"helpfulness":("helpfulness","helpfulness_score")}
        cols = st.columns(5)
        for col, (label, keys) in zip(cols, aliases.items()):
            value = next((scores.get(k) for k in keys if isinstance(scores,dict) and scores.get(k) is not None), None)
            if value is None: value = next((coaching.get(k) for k in keys if coaching.get(k) is not None), None)
            with col:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric(label.title(), safe(value, "—"))
                st.markdown('</div>', unsafe_allow_html=True)
        field_groups = [
            ("Overall assessment",("overall_feedback","overall_assessment","evaluation_summary","feedback","coaching_feedback","tone_feedback")),
            ("What you did well",("strengths","positive_points","what_went_well")),
            ("What to improve",("areas_to_improve","weaknesses","improvement_areas","gaps")),
            ("How to handle this customer",("customer_handling_plan","handling_steps","recommended_actions","how_to_handle")),
            ("Coaching guidance",("coaching_guidance","coaching_tip","guidance","recommendation","next_step")),
            ("Actionable improvement tips",("improvement_tips","suggestions","tips","coaching_tips","action_items")),
            ("Stronger alternative response",("better_alternative","suggested_rewrite","rewritten_response","improved_response")),
        ]
        for title, keys in field_groups:
            value = next((coaching.get(k) for k in keys if coaching.get(k) not in (None, "", [], {})), None)
            if value is None:
                continue
            if title == "Coaching guidance":
                st.markdown(f'<div class="coaching-guidance"><b>✦ {title}</b><br>{esc(value)}</div>', unsafe_allow_html=True)
            elif title == "Stronger alternative response":
                st.markdown(f'<div class="coaching-alternative"><b>✓ {title}</b><br>{esc(value)}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f"**{title}**")
                if isinstance(value, (list,tuple)):
                    for item in value: st.markdown(f"- {item}")
                elif isinstance(value, dict):
                    for k,v in value.items(): st.markdown(f"- **{str(k).replace('_',' ').title()}:** {v}")
                else: st.write(value)
    elif feedback:
        st.info("The coaching agent returned feedback, but its fields need mapping to the scorecard.")
        with st.expander("View returned coaching data"):
            st.json(feedback)
    else:
        st.caption("After you submit a representative reply, the coaching agent evaluates tone, clarity, professionalism, empathy and helpfulness, then provides strengths, improvement guidance and a stronger alternative.")


def render_knowledge_panel():
    st.markdown("**Retrieved policy references**")
    results = st.session_state.knowledge_results or []
    if not results:
        st.info("Relevant knowledge-base passages will appear here after analysis.")
        return
    for index, item in enumerate(results[:5], 1):
        if not isinstance(item, dict):
            st.write(item)
            continue
        source = item.get("source") or item.get("filename") or item.get("metadata", {}).get("source") if isinstance(item.get("metadata", {}), dict) else item.get("source")
        content = item.get("text") or item.get("content") or item.get("page_content") or item.get("chunk")
        with st.expander(f"{index}. {safe(source, 'Knowledge reference')}", expanded=index == 1):
            st.write(safe(content))


# ---------------------------- Live Support Console ----------------------------
analysis = st.session_state.analysis_result or {}
agent_data = st.session_state.agent_results or {}
reply_feedback = st.session_state.last_reply_feedback or {}
messages = st.session_state.conversation_messages or []
sid = st.session_state.active_session_id
suggestion = str(st.session_state.get("suggested_reply", "")).strip()

risk_source = flatten_agent_results({
    **analysis,
    **agent_data,
    "active_session": st.session_state.get("active_session") or {},
})
risk, risk_score, high_alert = risk_details(risk_source)
if high_alert:
    st.error(f"🚨 HIGH ESCALATION RISK{f' — {risk_score}/100' if risk_score is not None else ''}. {safe(risk_source.get('escalation_reason'), 'Immediate review recommended.')}  Recommended action: {safe(risk_source.get('intervention'), 'Escalate to a supervisor for review.')}")
elif risk.lower() == "medium":
    st.warning(f"⚠️ Medium escalation risk{f' — {risk_score}/100' if risk_score is not None else ''}. Monitor the conversation closely.")

left, centre, right = st.columns([1.0, 1.15, 1.0], gap="medium")
with left: render_conversation_panel()
with centre: render_coaching_panel()
with right:
    st.markdown("### Agent Workspace")
    knowledge_tab, intent_tab, escalation_tab = st.tabs(["Knowledge Agent", "Intent & Emotion", "Escalation Monitor"])
    with knowledge_tab: render_knowledge_panel()
    with intent_tab:
        st.markdown("**Customer intent and emotional state**")
        st.markdown(f"**Primary intent:** {safe(analysis.get('intent'))}")
        st.markdown(f"**Sentiment:** {safe(analysis.get('sentiment'))}")
        st.markdown(f"**Detected emotion:** {safe(analysis.get('emotion'))}")
        frustration = analysis.get("frustration_level")
        if frustration is not None:
            try:
                fscore = max(0, min(10, float(frustration)))
                st.markdown(f"**Frustration level · {fscore:g}/10**")
                st.progress(fscore / 10)
                if fscore >= 8: st.error("Very high frustration: acknowledge the impact, avoid scripted language, clarify ownership and consider supervisor support.")
                elif fscore >= 5: st.warning("Elevated frustration: respond with empathy, explain the next action and give a clear timeframe.")
                else: st.success("Low-to-moderate frustration: continue with clear, proactive and policy-grounded support.")
            except (TypeError, ValueError):
                st.write(f"**Frustration level:** {frustration}/10")
        trend = safe(analysis.get("satisfaction_trend"), "Unknown")
        st.markdown(f"**Satisfaction trend:** {trend}")
        st.markdown("**Satisfaction journey scale**")
        st.caption("1–3 · Very dissatisfied  |  4–6 · Neutral / uncertain  |  7–8 · Satisfied  |  9–10 · Very satisfied")
        trend_lower = trend.lower()
        if any(w in trend_lower for w in ("improv", "increas", "positive", "satisfied", "upward")):
            st.success("Customer satisfaction appears to be improving. Maintain the helpful approach and confirm that the resolution meets expectations.")
        elif any(w in trend_lower for w in ("declin", "wors", "negative", "dissatisfied", "downward")):
            st.warning("Customer satisfaction appears to be declining. Reassess the unresolved issue, acknowledge any delay and offer a concrete next step.")
        else:
            st.info("Trend is not yet clear. Re-check the customer's tone after the next representative response.")
        st.markdown("**Recommended agent action**")
        st.write("Acknowledge the customer's main concern, match the response tone to their emotional state, use the relevant policy guidance and state the next action with a realistic timeframe.")
    with escalation_tab:
        st.markdown("**Escalation risk assessment**")
        if high_alert: st.error(f"🚨 HIGH RISK ALERT — {safe(risk_score)}/100")
        elif risk.lower() == "medium": st.warning(f"⚠️ MEDIUM RISK — {safe(risk_score)}/100")
        else: st.success(f"Risk level: {risk}")
        if risk_score is not None:
            try: st.progress(max(0, min(100, int(float(risk_score)))) / 100)
            except (TypeError, ValueError): pass
        st.markdown(f"**Risk score:** {safe(risk_score, 'Not provided')} / 100")
        fields = [
            ("Reason for risk",("escalation_reason","risk_reason","reason","risk_explanation")),
            ("Risk indicators detected",("risk_factors","risk_indicators","trigger_signals","signals")),
            ("Customer impact",("customer_impact","impact_assessment","potential_impact")),
            ("Recommended intervention",("intervention","recommended_intervention","recommended_action","action")),
            ("Escalation destination",("escalation_team","escalate_to","recommended_team","owner")),
            ("Urgency / response timeframe",("urgency","priority","response_timeframe","sla")),
            ("Preventive next step",("preventive_action","next_step","follow_up_action")),
        ]
        shown = set()
        for title, keys in fields:
            value = next((risk_source.get(k) for k in keys if risk_source.get(k) not in (None, "", [], {})), None)
            if value is not None:
                shown.update(keys)
                st.markdown(f"**{title}**")
                if isinstance(value, (list,tuple)):
                    for item in value: st.markdown(f"- {item}")
                elif isinstance(value, dict): st.json(value)
                else: st.write(value)
        reason_value = next((risk_source.get(k) for k in ("escalation_reason","risk_reason","reason","risk_explanation") if risk_source.get(k) not in (None, "", [], {})), None)
        intervention_value = next((risk_source.get(k) for k in ("intervention","recommended_intervention","recommended_action","action") if risk_source.get(k) not in (None, "", [], {})), None)
        if not shown:
            st.info("The escalation agent has not returned its explanation or intervention details yet.")
        if risk.lower() == "high":
            st.error("Immediate supervisor review is recommended. Prioritise customer acknowledgement, take ownership of the issue, avoid promising an unverified outcome, and provide a specific follow-up commitment.")
        elif risk.lower() == "medium":
            st.warning("Monitor the next customer response closely. Use empathetic language, clarify the unresolved point and provide a time-bound update before frustration increases.")
        else:
            st.info("Continue normal handling while monitoring for repeated contact, unresolved policy exceptions, explicit cancellation threats or increasing frustration.")
        with st.expander("How to interpret the risk score", expanded=False):
            st.markdown("**0–30 · Low:** routine handling with clear updates.  **31–69 · Medium:** proactive follow-up and close monitoring.  **70–100 · High:** prioritise intervention and supervisor review. The agent's returned risk level and score remain the source of truth when available.")
        with st.expander("Raw escalation agent output", expanded=False):
            st.json(risk_source)


# ---------------------------- Milestone 4: Post-Interaction Report ----------------------------
st.markdown("## 📊 Post-Interaction Analysis")
st.caption("Generate a structured report from the saved conversation and the outputs already produced by the coaching agents.")
report_session = st.session_state.get("active_session") or {}
report_sid = st.session_state.get("active_session_id")
if report_sid:
    report_col, analytics_col = st.columns([1, 1])
    with report_col:
        if st.button("Generate / Refresh Analysis Report", type="primary", use_container_width=True):
            try:
                with st.spinner("Analysing conversation and preparing report..."):
                    payload = api(f"/sessions/{report_sid}/report", "POST", timeout=45)
                st.session_state["milestone4_report"] = payload.get("report", {})
                st.session_state["active_session"] = payload.get("session", report_session)
                st.success("Post-interaction report generated.")
            except RuntimeError as exc:
                st.error(str(exc))
    with analytics_col:
        if st.button("Refresh Multi-Session Analytics", use_container_width=True):
            try:
                st.session_state["milestone4_analytics"] = api("/analytics/performance")
            except RuntimeError as exc:
                st.error(str(exc))

    report = st.session_state.get("milestone4_report") or report_session.get("post_interaction_report") or {}
    if report:
        overview = report.get("conversation_overview", {})
        resolution = report.get("resolution_assessment", {})
        risk_data = report.get("risk_analytics", {})
        sentiment = report.get("sentiment_journey", {})
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Resolution quality", f"{resolution.get('quality_score_0_to_100', 0)}/100")
        k2.metric("Avg. frustration", f"{risk_data.get('average_frustration_0_to_10', 0)}/10")
        k3.metric("Peak frustration", f"{risk_data.get('peak_frustration_0_to_10', 0)}/10")
        k4.metric("High-risk turns", risk_data.get("high_risk_turns", 0))
        st.markdown("**Conversation summary**")
        st.write(overview.get("summary", "No summary available."))
        st.info(f"Resolution: {resolution.get('status', 'Not assessed')}  ·  Sentiment journey: {sentiment.get('journey', 'Unknown')}")
        trend = sentiment.get("frustration_trend", [])
        if trend:
            st.markdown("### Customer frustration trend")
            try:
                import pandas as pd
                chart_df = pd.DataFrame({"Customer turn": list(range(1, len(trend)+1)), "Frustration (0–10)": trend}).set_index("Customer turn")
                st.line_chart(chart_df, height=230)
            except Exception:
                st.write("Frustration by turn:", trend)
        turn_rows = sentiment.get("turns", [])
        if turn_rows:
            with st.expander("Turn-by-turn intent, sentiment and escalation analysis"):
                st.dataframe(turn_rows, use_container_width=True, hide_index=True)
        st.markdown("### Personalised coaching recommendations")
        for item in report.get("coaching_recommendations", []):
            st.markdown(f"- {item}")
        errors = (report.get("agent_health") or {}).get("agent_errors", [])
        if errors:
            with st.expander(f"Agent fallback / error log ({len(errors)})"):
                st.json(errors)
        # Downloads: canonical JSON, readable text, and a formatted PDF report.
        safe_name = (report.get("session", {}).get("name") or "support_session").replace(" ", "_")
        json_bytes = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
        text_lines = ["AI CUSTOMER SUPPORT COACHING ASSISTANT", "POST-INTERACTION ANALYSIS REPORT", "="*48,
                      f"Session: {report.get('session', {}).get('name')}", f"Mode: {report.get('session', {}).get('mode')}",
                      f"Summary: {overview.get('summary')}", f"Resolution status: {resolution.get('status')}",
                      f"Resolution quality: {resolution.get('quality_score_0_to_100')}/100",
                      f"Sentiment journey: {sentiment.get('journey')}",
                      f"Average frustration: {risk_data.get('average_frustration_0_to_10')}/10",
                      f"Peak frustration: {risk_data.get('peak_frustration_0_to_10')}/10",
                      "", "FRUSTRATION TREND", str(trend), "", "COACHING RECOMMENDATIONS"]
        text_lines += [f"- {x}" for x in report.get("coaching_recommendations", [])]
        text_bytes = "\n".join(text_lines).encode("utf-8")
        pdf_bytes = None
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from xml.sax.saxutils import escape
            buffer = BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=38, leftMargin=38, topMargin=38, bottomMargin=38)
            styles = getSampleStyleSheet()
            story = [Paragraph("Post-Interaction Analysis Report", styles["Title"]), Spacer(1, 12)]
            rows = [["Metric", "Result"], ["Session", escape(str(report.get("session", {}).get("name") or "-"))],
                    ["Mode", escape(str(report.get("session", {}).get("mode") or "-"))],
                    ["Resolution quality", f"{resolution.get('quality_score_0_to_100', 0)}/100"],
                    ["Resolution status", escape(str(resolution.get("status", "Unknown")))],
                    ["Average frustration", f"{risk_data.get('average_frustration_0_to_10', 0)}/10"],
                    ["Peak frustration", f"{risk_data.get('peak_frustration_0_to_10', 0)}/10"],
                    ["Sentiment journey", escape(str(sentiment.get("journey", "Unknown")))]]
            table = Table(rows, colWidths=[150, 350]); table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#6D4C7D")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("PADDING",(0,0),(-1,-1),7)]))
            story += [table, Spacer(1, 14), Paragraph("Conversation Summary", styles["Heading2"]), Paragraph(escape(str(overview.get("summary", ""))), styles["BodyText"]), Spacer(1, 10), Paragraph("Frustration Trend (0–10)", styles["Heading2"])]
            story.append(Paragraph("Turn values: " + escape(", ".join(str(x) for x in trend) if trend else "No turn-level data"), styles["BodyText"]))
            story += [Spacer(1, 10), Paragraph("Coaching Recommendations", styles["Heading2"])]
            story += [Paragraph("• " + escape(str(x)), styles["BodyText"]) for x in report.get("coaching_recommendations", [])]
            story += [Spacer(1, 8), Paragraph("Scoring note: " + escape(str(resolution.get("method", ""))), styles["Italic"])]
            doc.build(story); pdf_bytes = buffer.getvalue()
        except Exception:
            pdf_bytes = None
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇ Download JSON", json_bytes, f"{safe_name}_analysis.json", "application/json", use_container_width=True)
        d2.download_button("⬇ Download TXT", text_bytes, f"{safe_name}_analysis.txt", "text/plain", use_container_width=True)
        if pdf_bytes:
            d3.download_button("⬇ Download PDF", pdf_bytes, f"{safe_name}_analysis.pdf", "application/pdf", use_container_width=True)
        else:
            d3.caption("PDF export needs reportlab installed; JSON and TXT are available.")
    else:
        st.info("Generate the report after at least one customer message has been processed. The report uses saved turn-by-turn agent outputs.")

    analytics = st.session_state.get("milestone4_analytics") or {}
    if analytics:
        st.markdown("### Multi-session performance analytics")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Analysed sessions", analytics.get("session_count", 0))
        a2.metric("Likely resolution rate", f"{analytics.get('resolution_rate_percent', 0)}%")
        a3.metric("Avg. resolution score", f"{analytics.get('average_resolution_score', 0)}/100")
        a4.metric("High-risk sessions", analytics.get("high_risk_sessions", 0))
        if analytics.get("sessions"):
            st.dataframe(analytics["sessions"], use_container_width=True, hide_index=True)
else:
    st.info("Start or open a saved session to generate its post-interaction report.")


# ---------------------------- Full-width session summary ----------------------------

st.markdown(
    '<div class="summary-strip">'
    '<b>◷ &nbsp; Session Summary</b>'
    '</div>',
    unsafe_allow_html=True
)

sum1, sum2, sum3, sum4 = st.columns(4)

with sum1:
    st.caption("SESSION")
    st.write(st.session_state.active_session_id or "No active session")

with sum2:
    st.caption("MODE")
    st.write(st.session_state.mode)

with sum3:
    st.caption("MESSAGES")
    st.write(len(messages))

with sum4:
    st.caption("OVERALL INTENT")
    st.write(safe(analysis.get("intent")))


# ---------------------------- Advanced settings ----------------------------

with st.expander(
    "⚙️ Advanced settings",
    expanded=False
):

    st.caption("Connection settings")

    st.text_input(
        "API base URL",
        key="api_url"
    )

    if st.button("Check backend connection"):
        try:
            api("/health", timeout=5)
            st.success("Backend connected")
        except RuntimeError as e:
            st.error(str(e))

    if (
        st.button("Refresh current session")
        and st.session_state.active_session_id
    ):
        try:
            loaded = api(
                f"/sessions/{st.session_state.active_session_id}"
            )

            st.session_state.active_session = loaded
            st.session_state.conversation_messages = (
                loaded.get("conversation_history", []) or []
            )
            st.session_state.analysis_result = loaded.get("analysis_result", {}) or {}
            saved_turns = loaded.get("milestone3_results", []) or []
            if saved_turns:
                latest = saved_turns[-1]
                st.session_state.agent_results = {
                    **latest.get("analysis_result", {}),
                    **latest.get("coaching_result", {}),
                    **latest.get("escalation_result", {}),
                }
            st.rerun()

        except RuntimeError as e:
            st.error(str(e))


# ---------------------------- Footer ----------------------------

st.markdown(
    "<div style='text-align:center;color:#8b7b86;"
    "font-size:11px;padding:12px'>"
    "AI Customer Support Coaching Assistant · "
    "Grounded in your support knowledge base"
    "</div>",
    unsafe_allow_html=True
)