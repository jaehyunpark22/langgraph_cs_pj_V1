from pathlib import Path

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_config import CHROMA_DIR, EMBEDDING_MODEL, TOP_K


def get_vector_store():
    if not Path(CHROMA_DIR).exists():
        raise FileNotFoundError(
            f"{CHROMA_DIR} 폴더를 찾을 수 없습니다. 먼저 python ingest.py를 실행해야 합니다."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
    )

    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )


def search_similar_chunks(question: str) -> list[str]:
    vector_store = get_vector_store()

    docs = vector_store.similarity_search(
        question,
        k=TOP_K,
    )

    chunks = [doc.page_content for doc in docs]

    return chunks