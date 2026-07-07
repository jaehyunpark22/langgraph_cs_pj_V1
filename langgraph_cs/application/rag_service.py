from graph.builder import build_graph
from graph.state import GraphState


graph = build_graph()


def ask(question: str) -> str:
    initial_state: GraphState = {
        "question": question,
        "chunks": [],
        "context": "",
        "answer": "",
        "relevance": "",
        "is_sufficient": "",
        "retry_count": 0,
    }

    result = graph.invoke(initial_state)

    return result["answer"]