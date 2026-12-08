from backend.state import SupportState
from backend.knowledge_base import search_knowledge_base


# ============================================================
# AGENT 3: KNOWLEDGE RECOMMENDATION
# ============================================================

def recommend_knowledge(state: SupportState) -> dict:
    """
    Retrieve relevant policy passages using the customer's
    message and the intent detected by the Intent Agent.
    """

    customer_message = state.get(
        "customer_message", ""
    ).strip()

    intent = state.get("intent", "").strip()

    if not customer_message:
        return {"retrieved_knowledge": []}

    # --------------------------------------------------------
    # BUILD CONTEXT-ENRICHED SEARCH QUERY
    # --------------------------------------------------------

    search_query = f"""
    Customer message: {customer_message}

    Detected customer intent: {intent}

    Related support policy topics:
    exchange, replacement, return, refund, sizing issue,
    wrong size, product fit, exchange eligibility,
    exchange procedure, return pickup.
    """

    # --------------------------------------------------------
    # SEARCH KNOWLEDGE BASE
    # --------------------------------------------------------

    results = search_knowledge_base(
        query=search_query,
        top_k=3,
    )

    retrieved_knowledge = []

    # --------------------------------------------------------
    # RETURN STRUCTURED POLICY INFORMATION
    # --------------------------------------------------------

    for result in results:

        retrieved_knowledge.append({
            "source": result.get(
                "source",
                "Unknown source",
            ),
            "text": result.get(
                "text",
                "",
            ),
            "relevance": result.get(
                "relevance",
                0,
            ),
            "chunk_index": result.get(
                "chunk_index",
                -1,
            ),
        })

    return {
        "retrieved_knowledge": retrieved_knowledge
    }


# ============================================================
# TEST THE KNOWLEDGE AGENT
# ============================================================

if __name__ == "__main__":

    test_state = {
        "customer_message": (
            "I want to exchange my order. "
            "The received order has sizing issue, it's so bad."
        ),
        "intent": (
            "Request to exchange order due to sizing issue"
        ),
    }

    print("\nKNOWLEDGE RECOMMENDATION AGENT")
    print("=" * 50)

    recommendations = recommend_knowledge(test_state)

    results = recommendations["retrieved_knowledge"]

    if results:

        for index, item in enumerate(results, start=1):

            print(f"\nRESULT {index}")
            print("-" * 50)
            print(f"Source: {item['source']}")
            print(f"Relevance: {item['relevance']}")
            print(f"Chunk: {item['chunk_index']}")
            print(f"\nContent:\n{item['text']}")

    else:
        print("\nNo relevant policy knowledge found.")
