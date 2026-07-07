from langgraph.graph import StateGraph, START, END

from graph.state import GraphState
from graph.nodes import (
    MAX_RETRY,
    retrieve_node,
    doc_grade_node,
    generate_node,
    answer_grade_node,
    fallback_node,
)


def route_after_doc_grade(state: GraphState) -> str:
    if state["relevance"] == "yes":
        return "generate"

    return "fallback"


def route_after_answer_grade(state: GraphState) -> str:
    if state["is_sufficient"] == "yes":
        return "end"

    if state["retry_count"] <= MAX_RETRY:
        return "retry"

    return "fallback"


def build_graph():
    graph_builder = StateGraph(GraphState)

    graph_builder.add_node("retrieve", retrieve_node)
    graph_builder.add_node("doc_grade", doc_grade_node)
    graph_builder.add_node("generate", generate_node)
    graph_builder.add_node("answer_grade", answer_grade_node)
    graph_builder.add_node("fallback", fallback_node)

    graph_builder.add_edge(START, "retrieve")
    graph_builder.add_edge("retrieve", "doc_grade")
    graph_builder.add_edge("generate", "answer_grade")
    graph_builder.add_edge("fallback", END)

    graph_builder.add_conditional_edges(
        "doc_grade",
        route_after_doc_grade,
        {
            "generate": "generate",
            "fallback": "fallback",
        },
    )

    graph_builder.add_conditional_edges(
        "answer_grade",
        route_after_answer_grade,
        {
            "end": END,
            "retry": "retrieve",
            "fallback": "fallback",
        },
    )

    return graph_builder.compile()