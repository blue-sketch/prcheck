"""LangGraph StateGraph wiring and compilation for the PR review agent."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from pr_agent.nodes import (
    bug_and_test_auditor,
    ingest_pr,
    publish_review,
    route_after_ingest,
    security_auditor,
    validate_and_aggregate,
)
from pr_agent.schemas import ReviewState


def build_review_graph() -> CompiledStateGraph:
    """Compile the parallel fan-out / deterministic validation LangGraph pipeline."""
    builder = StateGraph(ReviewState)

    builder.add_node("ingest_pr", ingest_pr)
    builder.add_node("security_auditor", security_auditor)
    builder.add_node("bug_and_test_auditor", bug_and_test_auditor)
    builder.add_node("validate_and_aggregate", validate_and_aggregate)
    builder.add_node("publish_review", publish_review)

    builder.add_edge(START, "ingest_pr")
    builder.add_conditional_edges(
        "ingest_pr",
        route_after_ingest,
        ["security_auditor", "bug_and_test_auditor", END],
    )
    builder.add_edge("security_auditor", "validate_and_aggregate")
    builder.add_edge("bug_and_test_auditor", "validate_and_aggregate")
    builder.add_edge("validate_and_aggregate", "publish_review")
    builder.add_edge("publish_review", END)

    return builder.compile()
