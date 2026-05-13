from fastapi import APIRouter, Depends

from app.models import AnswerRequest, AnswerResponse
from app.services.rag_service import RagService, get_rag_service


router = APIRouter(tags=["rag"])


@router.post("/ask", response_model=AnswerResponse)
def ask_question(
    payload: AnswerRequest,
    rag_service: RagService = Depends(get_rag_service),
) -> AnswerResponse:
    return rag_service.answer_question(payload)
