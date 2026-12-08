from langgraph.graph import StateGraph, START, END

from backend.state import SupportState
from backend.customer_simulator import generate_customer_message
from backend.intent_agent import analyze_customer
from backend.knowledge_agent import recommend_knowledge
from backend.coaching_agent import coach_interaction
from backend.escalation_agent import monitor_escalation


def customer_simulator(state: SupportState) -> dict:
    message = generate_customer_message(
        scenario=state["scenario"],
        persona=state.get("persona", "Frustrated customer"),
        conversation_history=state.get("conversation_history", []),
    )
    return {"customer_message": message}


def analyze_customer_node(state: SupportState) -> dict:
    return analyze_customer(state)


def recommend_knowledge_node(state: SupportState) -> dict:
    return recommend_knowledge(state)


def coaching_node(state: SupportState) -> dict:
    return coach_interaction(state)


def escalation_node(state: SupportState) -> dict:
    return monitor_escalation(state)


def build_graph():
    """Customer simulator -> intent -> knowledge -> coaching -> escalation."""
    workflow = StateGraph(SupportState)
    workflow.add_node("customer_simulator", customer_simulator)
    workflow.add_node("analyze_customer", analyze_customer_node)
    workflow.add_node("recommend_knowledge", recommend_knowledge_node)
    workflow.add_node("coaching_agent", coaching_node)
    workflow.add_node("escalation_monitor", escalation_node)

    workflow.add_edge(START, "customer_simulator")
    workflow.add_edge("customer_simulator", "analyze_customer")
    workflow.add_edge("analyze_customer", "recommend_knowledge")
    workflow.add_edge("recommend_knowledge", "coaching_agent")
    workflow.add_edge("coaching_agent", "escalation_monitor")
    workflow.add_edge("escalation_monitor", END)

    return workflow.compile()


support_graph = build_graph()
