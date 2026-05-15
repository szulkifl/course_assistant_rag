from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Page(BaseModel):
    """A single extracted page from a course document."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(..., ge=1)
    text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CourseDocument(BaseModel):
    """Course material grouped as page-level content."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1)
    title: str
    pages: list[Page] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text)


class TextChunk(BaseModel):
    """A retrievable section of a source document."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    text: str
    page_numbers: list[int] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Embeddings(BaseModel):
    """A validated embedding vector produced from text."""

    model_config = ConfigDict(frozen=True)

    values: list[float] = Field(..., min_length=1)
    model_name: str
    dimensions: int = Field(..., ge=1)
    source_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("values", mode="before")
    @classmethod
    def validate_values(cls, value: Any) -> list[float]:
        try:
            import numpy as np
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "numpy is required to validate embedding vectors. "
                "Install backend requirements first."
            ) from exc

        array = np.asarray(value, dtype=np.float32)

        if array.ndim != 1:
            raise ValueError("Embedding values must be a one-dimensional vector.")

        if array.size == 0:
            raise ValueError("Embedding values cannot be empty.")

        if not np.isfinite(array).all():
            raise ValueError("Embedding values must be finite numbers.")

        return array.astype(float).tolist()

    @model_validator(mode="after")
    def validate_dimensions(self) -> "Embeddings":
        if self.dimensions != len(self.values):
            raise ValueError("Embedding dimensions must match the vector length.")
        return self


class VectorSearchResult(BaseModel):
    """A scored chunk returned from vector search."""

    model_config = ConfigDict(frozen=True)

    chunk: TextChunk
    score: float
