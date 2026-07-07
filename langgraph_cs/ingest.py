from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from rag_config import (
    DATA_DIR,
    CHROMA_DIR,
    FILES,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


load_dotenv()


def load_documents():
    documents = []

    for file_name in FILES:
        file_path = Path(DATA_DIR) / file_name

        if not file_path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

        text = file_path.read_text(encoding="utf-8")

        documents.append(
            Document(
                page_content=text,
                metadata={"source": file_name},
            )
        )

        print(f"{file_name} 로딩 완료")

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = splitter.split_documents(documents)
    print(f"총 {len(chunks)}개 청크로 분할 완료")

    return chunks


def save_to_chroma(chunks):
    print("임베딩 중... 잠시 기다려주세요")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )

    print(f"완료! 총 {len(chunks)}개 청크가 저장되었습니다.")


def main():
    documents = load_documents()
    chunks = split_documents(documents)
    save_to_chroma(chunks)

    print(f"ChromaDB 저장 완료: {CHROMA_DIR}")


if __name__ == "__main__":
    main()