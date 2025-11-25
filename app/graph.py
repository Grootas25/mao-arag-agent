from langgraph.graph import StateGraph, END
from app.state import AgentState
from app.nodes import (
    orchestrator_node, chitchat_node, qr_node, 
    qdp_node, search_node, generate_node, calculate_reward_node,
    calculate_node
)

workflow = StateGraph(AgentState)

# --- Nodes ---
workflow.add_node("Orchestrator", orchestrator_node)
workflow.add_node("Chitchat", chitchat_node)
workflow.add_node("Rewrite", qr_node)
workflow.add_node("Decompose", qdp_node)
workflow.add_node("Search", search_node)
workflow.add_node("Calculate", calculate_node)
workflow.add_node("Generate", generate_node)
workflow.add_node("Reward", calculate_reward_node)

# --- Flow ---
workflow.set_entry_point("Orchestrator")

def route_request(state):
    action = state["next_action"]
    if action == "chitchat": return "Chitchat"
    if action == "rewrite_query": return "Rewrite"
    if action == "decompose_query": return "Decompose"
    if action == "web_search": return "Search"
    if action == "calculate": return "Calculate"
    if action == "generate_answer": return "Generate"
    return "Generate"

workflow.add_conditional_edges("Orchestrator", route_request, 
    {
        "Chitchat": "Chitchat", "Rewrite": "Rewrite", "Decompose": "Decompose",
        "Search": "Search", "Calculate": "Calculate", "Generate": "Generate"
    }
)

# Loop back
workflow.add_edge("Rewrite", "Orchestrator")
workflow.add_edge("Decompose", "Orchestrator")
workflow.add_edge("Search", "Orchestrator")
workflow.add_edge("Calculate", "Orchestrator")

# End Path
workflow.add_edge("Chitchat", "Reward")
workflow.add_edge("Generate", "Reward")
workflow.add_edge("Reward", END)

app = workflow.compile()