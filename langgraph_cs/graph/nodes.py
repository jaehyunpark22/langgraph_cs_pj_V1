from graph.state import GraphState
from infrastructure.llm_client import get_llm
from infrastructure.vector_store import search_similar_chunks
from prompts.rag_prompt import RAG_PROMPT, DOC_GRADE_PROMPT, ANSWER_GRADE_PROMPT

MAX_RETRY = 1


def normalize_yes_no(text: str) -> str:
    result = text.strip().lower()

    if result.startswith("yes"):
        return "yes"

    if result.startswith("no"):
        return "no"

    return "no"


def retrieve_node(state: GraphState) -> dict:
    question = state["question"]

    chunks = search_similar_chunks(question)
    context = "\n\n".join(chunks)

    return {
        "chunks": chunks,
        "context": context,
    }


def doc_grade_node(state: GraphState) -> dict:
    question = state["question"]
    context = state["context"]

    if not context.strip():
        return {"relevance": "no"}

    llm = get_llm()

    prompt = DOC_GRADE_PROMPT.format(
        question=question,
        context=context,
    )

    response = llm.invoke(prompt)
    relevance = normalize_yes_no(response.content)

    return {
        "relevance": relevance,
    }


def generate_node(state: GraphState) -> dict:
    question = state["question"]
    context = state["context"]

    llm = get_llm()

    prompt = RAG_PROMPT.format(
        question=question,
        context=context,
    )

    response = llm.invoke(prompt)

    return {
        "answer": response.content.strip(),
    }


def answer_grade_node(state: GraphState) -> dict:
    question = state["question"]
    answer = state["answer"]
    retry_count = state["retry_count"]

    llm = get_llm()

    prompt = ANSWER_GRADE_PROMPT.format(
        question=question,
        answer=answer,
    )

    response = llm.invoke(prompt)
    is_sufficient = normalize_yes_no(response.content)

    if is_sufficient == "no":
        retry_count += 1

    return {
        "is_sufficient": is_sufficient,
        "retry_count": retry_count,
    }


def fallback_node(state: GraphState) -> dict:
    return {
        "answer": "해당 내용은 고객센터로 문의 부탁드립니다.",
    }