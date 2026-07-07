from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException

from app.schemas import QuestionRequest, AnswerResponse
from application.rag_service import ask


app = FastAPI(
    title="쇼핑몰 고객상담 챗봇 API",
    description="LangGraph RAG 기반 고객상담 API",
    version="1.0.0",
)


@app.get("/")
def health_check():
    return {
        "message": "Customer Service LangGraph RAG API is running"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="질문을 입력해주세요.",
        )

    answer = ask(question)

    return AnswerResponse(
        question=question,
        answer=answer,
    )