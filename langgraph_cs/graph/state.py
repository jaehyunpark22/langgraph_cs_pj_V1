from typing import TypedDict


class GraphState(TypedDict):
    question: str
    chunks: list[str]
    context: str
    answer: str
    relevance: str
    is_sufficient: str
    retry_count: int