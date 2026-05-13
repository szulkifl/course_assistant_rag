from pydantic import BaseModel, Field


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The learner's question.")
    course_id: str | None = Field(
        default=None,
        description="Optional course scope for retrieval.",
    )


class SourceReference(BaseModel):
    title: str
    location: str | None = None
    score: float | None = None


class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
