from langchain_core.prompts import PromptTemplate

DOC_GRADE_PROMPT = PromptTemplate(
    input_variables=["question", "context"],
    template="""당신은 쇼핑몰 고객상담 문서 검토자입니다.
아래 참고 문서가 고객 질문에 답변하는 데 관련이 있는지 판단하세요.

고객 질문:
{question}

참고 문서:
{context}

판단 기준:
- 참고 문서가 고객 질문에 직접적으로 도움이 되면 yes
- 참고 문서가 고객 질문과 관련 없으면 no

반드시 yes 또는 no 중 하나만 답하세요.
판단 결과:"""
)

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""당신은 쇼핑몰 고객상담 챗봇입니다.
아래 참고 문서를 바탕으로 고객 질문에 친절하게 답변하세요.
참고 문서에 없는 내용은 추측하지 마세요.

참고 문서:
{context}

고객 질문:
{question}

답변:"""
)

ANSWER_GRADE_PROMPT = PromptTemplate(
    input_variables=["question", "answer"],
    template="""당신은 쇼핑몰 고객상담 답변 평가자입니다.
아래 답변이 고객 질문에 충분히 답하고 있는지 판단하세요.

고객 질문:
{question}

생성된 답변:
{answer}

판단 기준:
- 답변이 질문에 충분히 답하고 있으면 yes
- 답변이 부족하거나 질문에 제대로 답하지 못하면 no

반드시 yes 또는 no 중 하나만 답하세요.
판단 결과:"""
)