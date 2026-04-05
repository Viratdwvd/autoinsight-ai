"""
backend/agents/graph.py  — Phase 2 update (12-node pipeline)
"""
from langgraph.graph import StateGraph, END
from backend.agents.state import AgentState
from backend.agents.nodes import (
    planner_node,
    tool_analysis_node,
    target_validation_node,
    data_quality_node,
    kpi_node,
    signal_ranking_node,
    model_comparison_node,
    shap_node,
    visualization_tool_node,
    ml_readiness_node,
    verifier_node,
    final_report_node,
)


def build_agent_graph():
    wf = StateGraph(AgentState)

    wf.add_node("planner",            planner_node)
    wf.add_node("tool_analysis",      tool_analysis_node)
    wf.add_node("target_validation",  target_validation_node)
    wf.add_node("data_quality",       data_quality_node)
    wf.add_node("kpi",                kpi_node)
    wf.add_node("signal_ranking",     signal_ranking_node)
    wf.add_node("model_comparison",   model_comparison_node)
    wf.add_node("shap",               shap_node)
    wf.add_node("visualization_tool", visualization_tool_node)
    wf.add_node("ml_readiness",       ml_readiness_node)
    wf.add_node("verifier",           verifier_node)
    wf.add_node("report",             final_report_node)

    wf.set_entry_point("planner")

    wf.add_edge("planner",            "tool_analysis")
    wf.add_edge("tool_analysis",      "target_validation")
    wf.add_edge("target_validation",  "data_quality")
    wf.add_edge("data_quality",       "kpi")
    wf.add_edge("kpi",                "signal_ranking")
    wf.add_edge("signal_ranking",     "model_comparison")
    wf.add_edge("model_comparison",   "shap")
    wf.add_edge("shap",               "visualization_tool")
    wf.add_edge("visualization_tool", "ml_readiness")
    wf.add_edge("ml_readiness",       "verifier")
    wf.add_edge("verifier",           "report")
    wf.add_edge("report",             END)

    return wf.compile()